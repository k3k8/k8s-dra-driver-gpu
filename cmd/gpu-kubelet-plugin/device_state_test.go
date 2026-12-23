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
	"os"
	"path/filepath"
	"testing"

	"github.com/stretchr/testify/require"
	resourceapi "k8s.io/api/resource/v1"
	"k8s.io/apimachinery/pkg/api/resource"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/runtime"
	"k8s.io/apimachinery/pkg/types"
	"k8s.io/apimachinery/pkg/util/version"
	"k8s.io/kubernetes/pkg/kubelet/checkpointmanager"
	cdiapi "tags.cncf.io/container-device-interface/pkg/cdi"

	"github.com/NVIDIA/k8s-dra-driver-gpu/pkg/featuregates"
)

const gib = uint64(1) << 30

// setFeatureGates sets the given feature gates for the duration of the test.
func setFeatureGates(t *testing.T, gates map[string]bool) {
	t.Helper()
	fg := featuregates.FeatureGates()
	require.NoError(t, fg.SetEmulationVersion(version.MajorMinor(999, 999)))
	before := make(map[string]bool)
	for name := range gates {
		before[name] = featuregates.ToMap()[name]
	}
	require.NoError(t, fg.SetFromMap(gates))
	t.Cleanup(func() { require.NoError(t, fg.SetFromMap(before)) })
}

func newTestGpu(minor int, uuid string, memoryBytes uint64) *AllocatableDevice {
	return &AllocatableDevice{Gpu: &GpuInfo{
		UUID:                  uuid,
		minor:                 minor,
		memoryBytes:           memoryBytes,
		productName:           "Test GPU",
		brand:                 "Test",
		architecture:          "Test",
		cudaComputeCapability: "8.6",
		driverVersion:         "615.71.9",
		cudaDriverVersion:     "13.4",
		pcieBusID:             "0000:01:00.0",
		Health:                Healthy,
	}}
}

// newTestDeviceState returns a state with a 24 GiB gpu-0 and a 12 GiB gpu-1.
func newTestDeviceState(t *testing.T) *DeviceState {
	t.Helper()
	cache, err := cdiapi.NewCache(cdiapi.WithSpecDirs(t.TempDir()))
	require.NoError(t, err)
	checkpoints, err := checkpointmanager.NewCheckpointManager(t.TempDir())
	require.NoError(t, err)

	state := &DeviceState{
		cdi: &CDIHandler{cache: cache},
		allocatable: AllocatableDevices{
			"gpu-0": newTestGpu(0, "GPU-a", 24*gib),
			"gpu-1": newTestGpu(1, "GPU-b", 12*gib),
		},
		checkpointManager: checkpoints,
	}
	require.NoError(t, state.createCheckpoint(&Checkpoint{}))
	return state
}

// newTestClaim returns a claim whose requests r0, r1, ... were allocated the
// given devices.
func newTestClaim(uid string, devices ...string) *resourceapi.ResourceClaim {
	claim := &resourceapi.ResourceClaim{
		ObjectMeta: metav1.ObjectMeta{Name: uid, Namespace: "test", UID: types.UID(uid)},
		Status:     resourceapi.ResourceClaimStatus{Allocation: &resourceapi.AllocationResult{}},
	}
	for i, device := range devices {
		claim.Status.Allocation.Devices.Results = append(claim.Status.Allocation.Devices.Results,
			resourceapi.DeviceRequestAllocationResult{
				Request: "r" + string(rune('0'+i)),
				Driver:  DriverName,
				Pool:    "node-a",
				Device:  device,
			})
	}
	return claim
}

func deviceNames(devices []resourceapi.Device) []string {
	var names []string
	for _, device := range devices {
		names = append(names, device.Name)
	}
	return names
}

func TestAdvertisedDevices(t *testing.T) {
	t.Run("by default only the GPUs are advertised", func(t *testing.T) {
		state := newTestDeviceState(t)
		require.Equal(t, []resourceapi.Device{
			state.allocatable["gpu-0"].GetDevice(),
			state.allocatable["gpu-1"].GetDevice(),
		}, state.AdvertisedDevices())
	})

	t.Run("views are added without changing the GPUs", func(t *testing.T) {
		setFeatureGates(t, map[string]bool{"GPUShelves": true})
		state := newTestDeviceState(t)
		devices := state.AdvertisedDevices()
		require.Equal(t, []string{"gpu-0", "gpu-0-view", "gpu-1", "gpu-1-view"}, deviceNames(devices))
		require.Equal(t, state.allocatable["gpu-0"].GetDevice(), devices[0])
		memory := devices[0].Capacity["memory"].Value
		require.Zero(t, memory.Cmp(resource.MustParse("24Gi")))
		require.Empty(t, devices[1].Capacity)
	})

	t.Run("an unhealthy GPU disappears together with its view", func(t *testing.T) {
		setFeatureGates(t, map[string]bool{"GPUShelves": true, "NVMLDeviceHealthCheck": true})
		state := newTestDeviceState(t)
		state.UpdateDeviceHealthStatus(state.allocatable["gpu-0"], Unhealthy)
		require.Equal(t, []string{"gpu-1", "gpu-1-view"}, deviceNames(state.AdvertisedDevices()))
	})

	t.Run("no views with passthrough support", func(t *testing.T) {
		setFeatureGates(t, map[string]bool{"GPUShelves": true, "PassthroughSupport": true, "NVMLDeviceHealthCheck": true})
		state := newTestDeviceState(t)
		state.allocatable["gpu-vfio-0"] = &AllocatableDevice{Vfio: &VfioDeviceInfo{UUID: "vfio-a"}}
		require.Equal(t, []string{"gpu-0", "gpu-1", "gpu-vfio-0"}, deviceNames(state.AdvertisedDevices()))
	})
}

func TestPrepareView(t *testing.T) {
	setFeatureGates(t, map[string]bool{"GPUShelves": true})
	state := newTestDeviceState(t)

	devices, err := state.Prepare(t.Context(), newTestClaim("view", "gpu-0-view", "gpu-1-view"))
	require.NoError(t, err)
	require.Len(t, devices, 2)
	for i, gpu := range []string{"gpu-0", "gpu-1"} {
		require.Equal(t, gpu+"-view", devices[i].DeviceName, "the kubelet must see the allocated device")
		require.Equal(t, []string{"k8s.gpu.nvidia.com/device=" + gpu}, devices[i].CDIDeviceIDs, "the container must get the physical GPU")
	}

	again, err := state.Prepare(t.Context(), newTestClaim("view", "gpu-0-view", "gpu-1-view"))
	require.NoError(t, err)
	require.Equal(t, devices, again)

	require.NoError(t, state.Unprepare(t.Context(), "view"))
	checkpoint, err := state.getCheckpoint()
	require.NoError(t, err)
	require.Empty(t, checkpoint.V2.PreparedClaims)
}

func TestPrepareViewRefused(t *testing.T) {
	t.Run("feature gate disabled", func(t *testing.T) {
		_, err := newTestDeviceState(t).Prepare(t.Context(), newTestClaim("view", "gpu-0-view"))
		require.ErrorContains(t, err, "requested device is not allocatable: gpu-0-view")
	})

	t.Run("unknown GPU", func(t *testing.T) {
		setFeatureGates(t, map[string]bool{"GPUShelves": true})
		_, err := newTestDeviceState(t).Prepare(t.Context(), newTestClaim("view", "gpu-7-view"))
		require.ErrorContains(t, err, "requested device is not allocatable: gpu-7-view")
	})

	t.Run("unhealthy GPU", func(t *testing.T) {
		setFeatureGates(t, map[string]bool{"GPUShelves": true, "NVMLDeviceHealthCheck": true})
		state := newTestDeviceState(t)
		state.UpdateDeviceHealthStatus(state.allocatable["gpu-0"], Unhealthy)
		_, err := state.Prepare(t.Context(), newTestClaim("view", "gpu-0-view"))
		require.ErrorContains(t, err, "requested device is not healthy: gpu-0-view")
	})

	t.Run("sharing settings for a view", func(t *testing.T) {
		setFeatureGates(t, map[string]bool{"GPUShelves": true, "TimeSlicingSettings": true})
		claim := newTestClaim("view", "gpu-0-view")
		claim.Status.Allocation.Devices.Config = []resourceapi.DeviceAllocationConfiguration{{
			Source:   resourceapi.AllocationConfigSourceClaim,
			Requests: []string{"r0"},
			DeviceConfiguration: resourceapi.DeviceConfiguration{Opaque: &resourceapi.OpaqueDeviceConfiguration{
				Driver: DriverName,
				Parameters: runtime.RawExtension{Raw: []byte(`{
					"apiVersion": "resource.nvidia.com/v1beta1", "kind": "GpuConfig",
					"sharing": {"strategy": "TimeSlicing", "timeSlicingConfig": {"interval": "Long"}}}`)},
			}},
		}}
		_, err := newTestDeviceState(t).Prepare(t.Context(), claim)
		require.ErrorContains(t, err, "cannot apply GPU sharing config to request for a view device: r0")
	})
}

// With TimeSlicingSettings, preparing and unpreparing a GPU resets its time
// slice through nvidia-smi. A view must not do that to pods computing on the GPU.
func TestViewLeavesGpuSettingsAlone(t *testing.T) {
	setFeatureGates(t, map[string]bool{"GPUShelves": true, "TimeSlicingSettings": true})
	state := newTestDeviceState(t)

	dir := t.TempDir()
	calls := filepath.Join(dir, "calls")
	nvidiaSMI := filepath.Join(dir, "nvidia-smi")
	require.NoError(t, os.WriteFile(nvidiaSMI, []byte("#!/bin/sh\necho \"$@\" >> "+calls+"\n"), 0o755))
	state.tsManager = NewTimeSlicingManager(&deviceLib{nvidiaSMIPath: nvidiaSMI})

	_, err := state.Prepare(t.Context(), newTestClaim("view", "gpu-0-view"))
	require.NoError(t, err)
	require.NoError(t, state.Unprepare(t.Context(), "view"))
	require.NoFileExists(t, calls)

	// A claim for both only touches the GPU it can compute on.
	_, err = state.Prepare(t.Context(), newTestClaim("both", "gpu-0-view", "gpu-1"))
	require.NoError(t, err)
	require.NoError(t, state.Unprepare(t.Context(), "both"))
	output, err := os.ReadFile(calls)
	require.NoError(t, err)
	require.Contains(t, string(output), "GPU-b")
	require.NotContains(t, string(output), "GPU-a")
}
