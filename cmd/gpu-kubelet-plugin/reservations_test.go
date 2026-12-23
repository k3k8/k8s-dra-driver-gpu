/*
 * Copyright (c) 2025, NVIDIA CORPORATION.  All rights reserved.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

package main

import (
	"context"
	"fmt"
	"os"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/stretchr/testify/require"
	resourceapi "k8s.io/api/resource/v1"
	"k8s.io/apimachinery/pkg/api/resource"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/runtime"
	"k8s.io/apimachinery/pkg/watch"
	clienttesting "k8s.io/client-go/testing"
	"k8s.io/client-go/tools/cache"
	"k8s.io/dynamic-resource-allocation/resourceslice"

	configapi "github.com/NVIDIA/k8s-dra-driver-gpu/api/nvidia.com/resource/v1beta1"
	pkgflags "github.com/NVIDIA/k8s-dra-driver-gpu/pkg/flags"
	nvfake "github.com/NVIDIA/k8s-dra-driver-gpu/pkg/nvidia.com/clientset/versioned/fake"
)

var noon = time.Date(2030, 1, 1, 12, 0, 0, 0, time.UTC)

// newReservation returns a reservation from 3 to 6 hours after noon. Its memory is
// hidden since noon.
func newReservation(name string, gpuUUID string, memory string) *configapi.GpuReservation {
	return &configapi.GpuReservation{
		ObjectMeta: metav1.ObjectMeta{Name: name, Namespace: "ledger"},
		Spec: configapi.GpuReservationSpec{
			NodeName: "node-a",
			GpuUUID:  gpuUUID,
			Memory:   resource.MustParse(memory),
			HideAt:   metav1.NewTime(noon),
			StartAt:  metav1.NewTime(noon.Add(3 * time.Hour)),
			EndAt:    metav1.NewTime(noon.Add(6 * time.Hour)),
		},
	}
}

func enableReservations(t *testing.T, state *DeviceState) *reservations {
	setFeatureGates(t, map[string]bool{"GPUShelves": true, "GPUReservations": true})
	config := &Config{
		flags:      &Flags{nodeName: "node-a", ledgerNamespace: "ledger"},
		clientsets: pkgflags.ClientSets{Nvidia: nvfake.NewSimpleClientset()},
	}
	claims := newSyncedClaimInformer()
	if state.memoryLimits != nil {
		claims = state.memoryLimits.claims
	}
	state.reservations = newReservations(config, claims)
	state.reservations.informer = syncedInformer{state.reservations.informer}
	state.reservations.now = func() time.Time { return noon }
	return state.reservations
}

// memoryOf returns the memory of all devices that have any.
func memoryOf(devices []resourceapi.Device) map[string]string {
	result := make(map[string]string)
	for _, device := range devices {
		if memory, ok := device.Capacity["memory"]; ok {
			result[device.Name] = memory.Value.String()
		}
	}
	return result
}

func TestAdvertiseReservedMemory(t *testing.T) {
	state := newTestDeviceState(t)
	r := enableReservations(t, state)
	require.Equal(t, map[string]string{"gpu-0": "24Gi", "gpu-1": "12Gi"}, memoryOf(state.AdvertisedDevices()))

	reservations := r.informer.GetIndexer()
	require.NoError(t, reservations.Add(newReservation("a", "GPU-a", "12Gi")))
	otherNode := newReservation("other-node", "GPU-a", "1Gi")
	otherNode.Spec.NodeName = "node-b"
	require.NoError(t, reservations.Add(otherNode))
	require.NoError(t, reservations.Add(newReservation("other-gpu", "GPU-z", "1Gi")))
	require.NoError(t, reservations.Add(newReservation("a.b", "GPU-a", "1Gi")))

	devices := state.AdvertisedDevices()
	require.Equal(t, []string{"gpu-1", "gpu-1-view", "gpu-0", "gpu-0-view", "gpu-0-rsv-a"}, deviceNames(devices))
	require.Equal(t, map[string]string{"gpu-0": "12Gi", "gpu-0-rsv-a": "12Gi", "gpu-1": "12Gi"}, memoryOf(devices))

	// Claims that are allocated count, whether or not they are prepared.
	require.NoError(t, r.claims.GetIndexer().Add(newMemoryClaim("claim", "gpu-0", "18Gi")))
	require.NoError(t, r.claims.GetIndexer().Add(newMemoryClaim("view", "gpu-0-view", "")))
	require.Equal(t, map[string]string{"gpu-0": "12Gi", "gpu-0-rsv-a": "6Gi", "gpu-1": "12Gi"}, memoryOf(state.AdvertisedDevices()))
	require.NoError(t, r.claims.GetIndexer().Add(newMemoryClaim("whole", "gpu-0", "")))
	require.Equal(t, map[string]string{"gpu-0": "12Gi", "gpu-0-rsv-a": "0", "gpu-1": "12Gi"}, memoryOf(state.AdvertisedDevices()))

	r.now = func() time.Time { return noon.Add(6 * time.Hour) }
	require.Equal(t, map[string]string{"gpu-0": "24Gi", "gpu-1": "12Gi"}, memoryOf(state.AdvertisedDevices()))
}

func TestValidateReservation(t *testing.T) {
	require.NoError(t, validateReservation(newReservation(strings.Repeat("a", 40), "GPU-a", "1")))
	require.NoError(t, validateReservation(&configapi.GpuReservation{Spec: configapi.GpuReservationSpec{
		Memory: resource.MustParse("1Gi"), HideAt: metav1.NewTime(noon), StartAt: metav1.NewTime(noon), EndAt: metav1.NewTime(noon.Add(1)),
	}}))
	require.ErrorContains(t, validateReservation(newReservation(strings.Repeat("a", 41), "GPU-a", "1")), "40 characters")
	require.ErrorContains(t, validateReservation(newReservation("a.b", "GPU-a", "1")), "dots")
	require.ErrorContains(t, validateReservation(newReservation("a", "GPU-a", "0")), "greater than zero")
	require.ErrorContains(t, validateReservation(newReservation("a", "GPU-a", "-1Gi")), "greater than zero")
	r := newReservation("a", "GPU-a", "1Gi")
	r.Spec.HideAt = metav1.NewTime(r.Spec.StartAt.Add(1))
	require.ErrorContains(t, validateReservation(r), "hideAt")
	r = newReservation("a", "GPU-a", "1Gi")
	r.Spec.EndAt = r.Spec.StartAt
	require.ErrorContains(t, validateReservation(r), "endAt")
}

func TestPrepareReservedMemory(t *testing.T) {
	state := newTestDeviceState(t)
	enableReservations(t, state)

	outsider := newMemoryClaim("outsider", "gpu-0-rsv-a", "6Gi")
	_, err := state.Prepare(t.Context(), outsider)
	require.ErrorContains(t, err, "claims in namespace test may not use reserved GPU memory")
	checkpoint, err := state.getCheckpoint()
	require.NoError(t, err)
	require.Empty(t, checkpoint.V2.PreparedClaims)

	// The reservation may be over by now, but its claim was allocated before.
	claim := newMemoryClaim("claim", "gpu-0-rsv-a", "6Gi")
	claim.Namespace = "ledger"
	devices, err := state.Prepare(t.Context(), claim)
	require.NoError(t, err)
	require.Len(t, devices, 1)
	require.Equal(t, "gpu-0-rsv-a", devices[0].DeviceName)
	require.Equal(t, state.cdi.GetStandardDevice(state.allocatable["gpu-0"]), devices[0].CDIDeviceIDs[0])
	require.NoError(t, state.Unprepare(t.Context(), "claim"))

	state.reservations = nil
	_, err = state.Prepare(t.Context(), claim)
	require.ErrorContains(t, err, "requires the feature gate GPUReservations")
}

// Unlike a view, a reserved shelf is for computing on the GPU.
func TestReservedShelfHasGpuSettings(t *testing.T) {
	setFeatureGates(t, map[string]bool{"TimeSlicingSettings": true})
	state := newTestDeviceState(t)
	enableReservations(t, state)
	calls := fakeNvidiaSMI(t, state)

	claim := newMemoryClaim("claim", "gpu-0-rsv-a", "6Gi")
	claim.Namespace = "ledger"
	_, err := state.Prepare(t.Context(), claim)
	require.NoError(t, err)
	output, err := os.ReadFile(calls)
	require.NoError(t, err)
	require.Contains(t, string(output), "-i GPU-a --set-timeslice")
}

func TestReservedMemoryCannotBeUsedTwice(t *testing.T) {
	n := newLimitsTest(t)
	enableReservations(t, n.DeviceState)
	for _, pod := range []string{podA, podB, podC} {
		n.startPod(pod)
	}
	require.NoError(t, n.prepare(newMemoryClaim("view", "gpu-0-view", "", podA)))
	loan := newLoan("loan", "12Gi", podB, podA)
	loan.Status.Allocation.Devices.Results[0].Device = "gpu-0-rsv-a"
	require.NoError(t, n.prepare(loan))
	require.Equal(t, 12*gib, n.limit(podA))
	require.ErrorContains(t, n.prepare(newMemoryClaim("new", "gpu-0", "13Gi", podC)), "not enough GPU memory")

	// The memory remains in use when the feature gate is disabled.
	n.reservations = nil
	setFeatureGates(t, map[string]bool{"GPUShelves": false, "GPUReservations": false})
	require.ErrorContains(t, n.prepare(newMemoryClaim("new", "gpu-0", "13Gi", podC)), "not enough GPU memory")
	require.NoError(t, n.unprepare("loan"))
	require.NoError(t, n.prepare(newMemoryClaim("new", "gpu-0", "13Gi", podC)))

	enableReservations(t, n.DeviceState)
	require.ErrorContains(t, n.prepare(loan), "not enough GPU memory")
}

// fakePluginHelper records what is published.
type fakePluginHelper struct {
	sync.Mutex
	published []resourceapi.Device
}

func (f *fakePluginHelper) Stop() {}

func (f *fakePluginHelper) PublishResources(_ context.Context, resources resourceslice.DriverResources) error {
	f.Lock()
	defer f.Unlock()
	f.published = nil
	for _, slice := range resources.Pools["node-a"].Slices {
		f.published = append(f.published, slice.Devices...)
	}
	return nil
}

func (f *fakePluginHelper) memory() map[string]string {
	f.Lock()
	defer f.Unlock()
	return memoryOf(f.published)
}

func TestWatchReservations(t *testing.T) {
	setFeatureGates(t, map[string]bool{"GPUShelves": true, "GPUReservations": true})
	client := nvfake.NewSimpleClientset(newReservation("a", "GPU-a", "12Gi"))
	var installed sync.WaitGroup
	installed.Add(1)
	client.PrependReactor("list", "gpureservations", func(clienttesting.Action) (bool, runtime.Object, error) {
		installed.Wait()
		return false, nil, nil
	})
	config := &Config{
		flags:      &Flags{nodeName: "node-a", ledgerNamespace: "ledger"},
		clientsets: pkgflags.ClientSets{Nvidia: client},
	}
	claimEvents := watch.NewFake()
	claims := cache.NewSharedIndexInformer(&cache.ListWatch{
		ListWithContextFunc: func(context.Context, metav1.ListOptions) (runtime.Object, error) {
			return &resourceapi.ResourceClaimList{}, nil
		},
		WatchFuncWithContext: func(context.Context, metav1.ListOptions) (watch.Interface, error) {
			return claimEvents, nil
		},
	}, &resourceapi.ResourceClaim{}, 0, cache.Indexers{})

	state := newTestDeviceState(t)
	state.reservations = newReservations(config, claims)
	state.reservations.now = func() time.Time { return noon }
	helper := &fakePluginHelper{}
	d := &driver{state: state, pluginhelper: helper}

	ctx, cancel := context.WithCancel(t.Context())
	var wg sync.WaitGroup
	defer wg.Wait()
	defer cancel()
	wg.Go(func() { claims.RunWithContext(ctx) })
	wg.Go(func() { d.watchReservations(ctx, config) })

	// Whatever a previous instance of the plugin advertised must stay in place.
	require.Eventually(t, claims.HasSynced, 5*time.Second, time.Millisecond)
	require.NoError(t, d.publishResources(ctx, config))
	require.Empty(t, helper.memory())

	// All of this is faster than the interval.
	eventually := func(expected map[string]string) {
		t.Helper()
		deadline := time.Now().Add(reservationsInterval / 2)
		for fmt.Sprint(helper.memory()) != fmt.Sprint(expected) && time.Now().Before(deadline) {
			time.Sleep(time.Millisecond)
		}
		require.Equal(t, expected, helper.memory())
	}
	installed.Done()
	eventually(map[string]string{"gpu-0": "12Gi", "gpu-0-rsv-a": "12Gi", "gpu-1": "12Gi"})

	claimEvents.Add(newMemoryClaim("claim", "gpu-0", "18Gi"))
	eventually(map[string]string{"gpu-0": "12Gi", "gpu-0-rsv-a": "6Gi", "gpu-1": "12Gi"})

	require.NoError(t, client.ResourceV1beta1().GpuReservations("ledger").Delete(ctx, "a", metav1.DeleteOptions{}))
	eventually(map[string]string{"gpu-0": "24Gi", "gpu-1": "12Gi"})
}

func TestPoolSlices(t *testing.T) {
	require.Len(t, poolSlices(nil), 1, "an empty slice says that there are no devices")
	devices := make([]resourceapi.Device, 2*resourceapi.ResourceSliceMaxDevices+1)
	pool := poolSlices(devices)
	require.Len(t, pool, 3)
	require.Len(t, pool[2].Devices, 1)
	require.Len(t, poolSlices(devices[:resourceapi.ResourceSliceMaxDevices]), 1)
}
