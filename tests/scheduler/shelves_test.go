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

// Package scheduler tests how the scheduler of Kubernetes deals with the devices that
// the driver advertises for a shared GPU.
package scheduler

import (
	"fmt"
	"maps"
	"math/rand"
	"os"
	"regexp"
	"slices"
	"testing"
	"time"

	"github.com/stretchr/testify/require"
	corev1 "k8s.io/api/core/v1"
	resourceapi "k8s.io/api/resource/v1"
	"k8s.io/apimachinery/pkg/api/resource"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/types"
	"k8s.io/apimachinery/pkg/util/sets"
	"k8s.io/dynamic-resource-allocation/cel"
	"k8s.io/dynamic-resource-allocation/structured"
	"k8s.io/utils/ptr"

	"github.com/NVIDIA/k8s-dra-driver-gpu/internal/shelf"
)

const (
	driverName = "gpu.nvidia.com"
	nodeName   = "node-a"

	ordinary = "gpu.nvidia.com"
	view     = "view.gpu.nvidia.com"
	reserved = "reserved.gpu.nvidia.com"

	gib = int64(1 << 30)
)

var celCache = cel.NewCache(100, cel.Features{EnableConsumableCapacity: true})

// deviceClasses are the ones in the Helm chart.
type deviceClasses map[string]*resourceapi.DeviceClass

func newDeviceClasses(t *testing.T) deviceClasses {
	expression := regexp.MustCompile(`expression: "(.*)"`)
	classes := make(deviceClasses)
	for name, file := range map[string]string{ordinary: "gpu", view: "gpu-view", reserved: "gpu-reserved"} {
		data, err := os.ReadFile("../../deployments/helm/nvidia-dra-driver-gpu/templates/deviceclass-" + file + ".yaml")
		require.NoError(t, err)
		require.Contains(t, string(data), "name: "+name+"\n")
		match := expression.FindSubmatch(data)
		require.NotNil(t, match)
		classes[name] = &resourceapi.DeviceClass{
			ObjectMeta: metav1.ObjectMeta{Name: name},
			Spec:       resourceapi.DeviceClassSpec{Selectors: []resourceapi.DeviceSelector{{CEL: &resourceapi.CELDeviceSelector{Expression: string(match[1])}}}},
		}
	}
	return classes
}

func (c deviceClasses) Get(name string) (*resourceapi.DeviceClass, error) {
	if class, ok := c[name]; ok {
		return class, nil
	}
	return nil, fmt.Errorf("no device class %s", name)
}

func (c deviceClasses) List() ([]*resourceapi.DeviceClass, error) {
	return slices.Collect(maps.Values(c)), nil
}

// node has one GPU with 12 GiB and one with 24 GiB, in the order in which the
// driver advertises them.
type node struct {
	*testing.T
	classes      deviceClasses
	reservations map[string][]shelf.Reservation
	claims       []*resourceapi.ResourceClaim
	now          time.Time
	created      int
}

func newNode(t *testing.T) *node {
	return &node{T: t, classes: newDeviceClasses(t), reservations: map[string][]shelf.Reservation{}, now: at(0)}
}

func at(hour float64) time.Time {
	return time.Date(2030, 1, 1, 0, 0, 0, 0, time.UTC).Add(time.Duration(hour * float64(time.Hour)))
}

var gpus = []struct {
	name string
	gibs int64
}{{"gpu-1", 12}, {"gpu-0", 24}}

// reserve adds a reservation that is hidden 6 hours ahead.
func (n *node) reserve(gpu string, name string, gibs int64, start float64, end float64) {
	n.reservations[gpu] = append(n.reservations[gpu], shelf.Reservation{
		Name: name, MemoryBytes: uint64(gibs * gib), HideAt: at(start - 6), StartAt: at(start), EndAt: at(end),
	})
}

func (n *node) devices() []resourceapi.Device {
	used := shelf.Used(n.claims, driverName, nodeName, func(string) uint64 { return 0 })
	var devices []resourceapi.Device
	for _, gpu := range gpus {
		memory := resource.NewQuantity(gpu.gibs*gib, resource.BinarySI)
		devices = append(devices, shelf.Devices(resourceapi.Device{
			Name: gpu.name,
			Attributes: map[resourceapi.QualifiedName]resourceapi.DeviceAttribute{
				"type": {StringValue: ptr.To("gpu")},
				"uuid": {StringValue: ptr.To("GPU-" + gpu.name)},
			},
			Capacity: map[resourceapi.QualifiedName]resourceapi.DeviceCapacity{
				"memory": {Value: *memory, RequestPolicy: &resourceapi.CapacityRequestPolicy{Default: memory}},
			},
			AllowMultipleAllocations: ptr.To(true),
		}, shelf.Divide(gpu.name, uint64(gpu.gibs*gib), n.reservations[gpu.name], used, n.now))...)
	}
	return devices
}

type request struct {
	class string
	// memory is left out if empty.
	memory string
	// gpu is the name of the GPU, any GPU if empty.
	gpu         string
	reservation string
	all         bool
}

// allocate returns the names of the allocated devices, none if the claim does not fit.
func (n *node) allocate(r request) []string {
	n.Helper()

	state := structured.AllocatedState{
		AllocatedDevices:         sets.New[structured.DeviceID](),
		AllocatedSharedDeviceIDs: sets.New[structured.SharedDeviceID](),
		AggregatedCapacity:       structured.NewConsumedCapacityCollection(),
	}
	for _, claim := range n.claims {
		for _, result := range claim.Status.Allocation.Devices.Results {
			id := structured.MakeDeviceID(result.Driver, result.Pool, result.Device)
			require.NotNil(n, result.ShareID, "all devices can be shared")
			state.AllocatedSharedDeviceIDs.Insert(structured.MakeSharedDeviceID(id, result.ShareID))
			state.AggregatedCapacity.Insert(structured.NewDeviceConsumedCapacity(id, result.ConsumedCapacity))
		}
	}
	allocator, err := structured.NewAllocator(n.Context(),
		structured.Features{AdminAccess: true, PrioritizedList: true, ConsumableCapacity: true},
		state, n.classes, []*resourceapi.ResourceSlice{{
			ObjectMeta: metav1.ObjectMeta{Name: "slice"},
			Spec: resourceapi.ResourceSliceSpec{
				Driver:   driverName,
				NodeName: ptr.To(nodeName),
				Pool:     resourceapi.ResourcePool{Name: nodeName, Generation: 1, ResourceSliceCount: 1},
				Devices:  n.devices(),
			},
		}}, celCache)
	require.NoError(n, err)

	exactly := &resourceapi.ExactDeviceRequest{DeviceClassName: r.class, AllocationMode: resourceapi.DeviceAllocationModeExactCount, Count: 1}
	if r.all {
		exactly.AllocationMode, exactly.Count = resourceapi.DeviceAllocationModeAll, 0
	}
	selectBy := func(attribute string, value string) {
		exactly.Selectors = append(exactly.Selectors, resourceapi.DeviceSelector{CEL: &resourceapi.CELDeviceSelector{
			Expression: fmt.Sprintf("device.attributes['%s'].%s == '%s'", driverName, attribute, value),
		}})
	}
	if r.gpu != "" {
		selectBy("uuid", "GPU-"+r.gpu)
	}
	if r.reservation != "" {
		selectBy("reservation", r.reservation)
	}
	if r.memory != "" {
		exactly.Capacity = &resourceapi.CapacityRequirements{Requests: map[resourceapi.QualifiedName]resource.Quantity{"memory": resource.MustParse(r.memory)}}
	}
	n.created++
	claim := &resourceapi.ResourceClaim{
		ObjectMeta: metav1.ObjectMeta{Name: fmt.Sprintf("claim-%d", n.created), UID: types.UID(fmt.Sprint(n.created))},
		Spec:       resourceapi.ResourceClaimSpec{Devices: resourceapi.DeviceClaim{Requests: []resourceapi.DeviceRequest{{Name: "gpu", Exactly: exactly}}}},
	}
	results, err := allocator.Allocate(n.Context(), &corev1.Node{ObjectMeta: metav1.ObjectMeta{Name: nodeName}}, []*resourceapi.ResourceClaim{claim})
	require.NoError(n, err)
	if len(results) == 0 {
		return nil
	}
	claim.Status.Allocation = &results[0]
	n.claims = append(n.claims, claim)
	var devices []string
	for _, result := range results[0].Devices.Results {
		devices = append(devices, result.Device)
	}
	return devices
}

func TestWithoutReservations(t *testing.T) {
	n := newNode(t)
	require.Equal(t, []string{"gpu-1"}, n.allocate(request{class: ordinary, memory: "6Gi"}), "the smaller GPU comes first")
	require.Equal(t, []string{"gpu-1"}, n.allocate(request{class: ordinary, memory: "6Gi"}))
	require.Equal(t, []string{"gpu-0"}, n.allocate(request{class: ordinary, memory: "18Gi"}))
	require.Nil(t, n.allocate(request{class: ordinary, memory: "7Gi"}), "it must not get a view instead")
	require.Nil(t, n.allocate(request{class: ordinary}), "this is for a whole GPU")
	require.Equal(t, []string{"gpu-0"}, n.allocate(request{class: ordinary, memory: "6Gi"}))
	require.Equal(t, []string{"gpu-1-view", "gpu-0-view"}, n.allocate(request{class: view, all: true}), "a view is possible at any time")
	require.Nil(t, n.allocate(request{class: reserved}))
}

func TestReservation(t *testing.T) {
	n := newNode(t)
	require.Equal(t, []string{"gpu-0"}, n.allocate(request{class: ordinary, memory: "18Gi", gpu: "gpu-0"}))
	n.reserve("gpu-0", "a", 12, 15, 18)
	n.reserve("gpu-0", "b", 12, 18, 21)

	n.now = at(8)
	require.Nil(t, n.allocate(request{class: reserved, memory: "1Gi"}), "it is too early")
	n.now = at(9)
	require.Nil(t, n.allocate(request{class: ordinary, memory: "6Gi", gpu: "gpu-0"}), "6 GiB are free, but reserved")
	require.Nil(t, n.allocate(request{class: ordinary, memory: "0", gpu: "gpu-0"}), "not even this fits on an exceeded shelf")
	require.Equal(t, []string{"gpu-0-view"}, n.allocate(request{class: view, gpu: "gpu-0"}))
	require.Equal(t, []string{"gpu-1"}, n.allocate(request{class: ordinary, memory: "6Gi"}), "another GPU is free")
	require.Nil(t, n.allocate(request{class: reserved, memory: "12Gi", reservation: "a"}), "others are still using it")

	n.claims = nil
	require.Nil(t, n.allocate(request{class: ordinary, gpu: "gpu-0"}), "there is no whole GPU anymore")
	require.Equal(t, []string{"gpu-0"}, n.allocate(request{class: ordinary, memory: "12Gi", gpu: "gpu-0"}))
	require.Nil(t, n.allocate(request{class: reserved, memory: "12Gi", reservation: "z"}))
	require.Nil(t, n.allocate(request{class: reserved, memory: "13Gi", reservation: "a"}))
	require.Equal(t, []string{"gpu-0-rsv-a"}, n.allocate(request{class: reserved, reservation: "a"}), "this is for the whole reservation")

	n.now = at(18)
	require.Nil(t, n.allocate(request{class: reserved, memory: "1Gi", reservation: "a"}), "it is over")
	require.Nil(t, n.allocate(request{class: reserved, memory: "1Gi", reservation: "b"}), "the previous one is still in use")
	n.claims = n.claims[:1]
	require.Equal(t, []string{"gpu-0-rsv-b"}, n.allocate(request{class: reserved, memory: "12Gi", reservation: "b"}))
}

func TestWholeGpuReserved(t *testing.T) {
	n := newNode(t)
	n.reserve("gpu-1", "a", 12, 0, 1)
	require.Nil(t, n.allocate(request{class: ordinary, memory: "1Gi", gpu: "gpu-1"}))
	require.Equal(t, []string{"gpu-0"}, n.allocate(request{class: ordinary, memory: "1Gi"}))
	require.Equal(t, []string{"gpu-1-view"}, n.allocate(request{class: view, gpu: "gpu-1"}))
}

// Whatever happens, the scheduler must not allocate more memory than a GPU has.
func TestNeverExceedsMemory(t *testing.T) {
	allocated := map[string]int{}
	for seed := range int64(60) {
		random := rand.New(rand.NewSource(seed))
		n := newNode(t)
		history, hour := "", 0.0
		for step := range 50 {
			gpu := gpus[random.Intn(len(gpus))]
			switch random.Intn(8) {
			case 0:
				hour += random.Float64() * 4
				n.now = at(hour)
				history += fmt.Sprintf("time is %.1f\n", hour)
			case 1:
				start := hour + random.Float64()*8
				name, gibs := fmt.Sprintf("r%d", step), 1+random.Int63n(gpu.gibs)
				n.reserve(gpu.name, name, gibs, start, start+1+random.Float64()*4)
				history += fmt.Sprintf("reserve %d on %s from %.1f: %s\n", gibs, gpu.name, start, name)
			case 2:
				if r := n.reservations[gpu.name]; len(r) > 0 {
					i := random.Intn(len(r))
					history += fmt.Sprintf("cancel %s\n", r[i].Name)
					n.reservations[gpu.name] = slices.Delete(r, i, i+1)
				}
			case 3:
				if len(n.claims) > 0 {
					i := random.Intn(len(n.claims))
					history += fmt.Sprintf("release %s\n", n.claims[i].Name)
					n.claims = slices.Delete(n.claims, i, i+1)
				}
			default:
				r := request{class: []string{ordinary, reserved}[random.Intn(2)], memory: fmt.Sprintf("%dGi", 1+random.Intn(12))}
				if random.Intn(4) == 0 {
					r.memory = ""
				}
				devices := n.allocate(r)
				allocated[r.class] += len(devices)
				history += fmt.Sprintf("claim %d: %+v gets %v\n", n.created, r, devices)
			}

			used := shelf.Used(n.claims, driverName, nodeName, func(string) uint64 { return 0 })
			for _, gpu := range gpus {
				sum := used[gpu.name]
				for device, bytes := range used {
					if name, _, ok := shelf.ParseReservedName(device); ok && name == gpu.name {
						sum += bytes
					}
				}
				require.LessOrEqual(t, sum, uint64(gpu.gibs*gib), "seed %d: %s\n%s", seed, gpu.name, history)
			}
		}
	}
	require.Greater(t, allocated[ordinary], 100)
	require.Greater(t, allocated[reserved], 100)
}
