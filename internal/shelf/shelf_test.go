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

package shelf

import (
	"testing"

	"github.com/stretchr/testify/require"
	resourceapi "k8s.io/api/resource/v1"
	"k8s.io/apimachinery/pkg/api/resource"
	"k8s.io/utils/ptr"
)

func newGpu() resourceapi.Device {
	return resourceapi.Device{
		Name: "gpu-0",
		Attributes: map[resourceapi.QualifiedName]resourceapi.DeviceAttribute{
			"type": {StringValue: ptr.To("gpu")},
			"uuid": {StringValue: ptr.To("GPU-0")},
		},
		Capacity: map[resourceapi.QualifiedName]resourceapi.DeviceCapacity{
			"memory": {
				Value:         resource.MustParse("24Gi"),
				RequestPolicy: &resourceapi.CapacityRequestPolicy{Default: ptr.To(resource.MustParse("24Gi"))},
			},
		},
		AllowMultipleAllocations: ptr.To(true),
	}
}

func TestView(t *testing.T) {
	gpu := newGpu()
	before := gpu.DeepCopy()

	view := View(gpu)

	require.Equal(t, "gpu-0-view", view.Name)
	require.Equal(t, ViewDeviceType, *view.Attributes["type"].StringValue)
	require.Equal(t, "GPU-0", *view.Attributes["uuid"].StringValue, "a view must identify the physical GPU")
	require.Empty(t, view.Capacity, "a view must not account for memory")
	require.True(t, *view.AllowMultipleAllocations)
	require.Equal(t, *before, gpu, "the ordinary shelf must not be modified")
}

func TestParseViewName(t *testing.T) {
	for name, expected := range map[string]struct {
		gpuName string
		ok      bool
	}{
		"gpu-0-view":          {gpuName: "gpu-0", ok: true},
		ViewName("gpu-12"):    {gpuName: "gpu-12", ok: true},
		"gpu-0":               {gpuName: "gpu-0"},
		"gpu-0-mig-19-0-1":    {gpuName: "gpu-0-mig-19-0-1"},
		"gpu-vfio-0":          {gpuName: "gpu-vfio-0"},
		"-view":               {},
		"gpu-0-view-of-stuff": {gpuName: "gpu-0-view-of-stuff"},
		"gpu-0-rsv-a-view":    {gpuName: "gpu-0-rsv-a-view"},
	} {
		t.Run(name, func(t *testing.T) {
			gpuName, ok := ParseViewName(name)
			require.Equal(t, expected.ok, ok)
			require.Equal(t, expected.gpuName, gpuName)
		})
	}
}

func TestParseReservedName(t *testing.T) {
	for name, expected := range map[string]struct {
		gpuName     string
		reservation string
	}{
		"gpu-0-rsv-a":                    {"gpu-0", "a"},
		ReservedName("gpu-12", "a-view"): {"gpu-12", "a-view"},
		ReservedName("gpu-0", "a-rsv-b"): {"gpu-0", "a-rsv-b"},
		"gpu-0":                          {},
		"gpu-0-view":                     {},
		"gpu-0-rsv-":                     {},
		"-rsv-a":                         {},
	} {
		t.Run(name, func(t *testing.T) {
			gpuName, reservation, ok := ParseReservedName(name)
			require.Equal(t, expected.gpuName != "", ok)
			require.Equal(t, expected.gpuName, gpuName)
			require.Equal(t, expected.reservation, reservation)
		})
	}
}

func TestDevices(t *testing.T) {
	gpu := newGpu()
	before := gpu.DeepCopy()

	devices := Devices(gpu, Division{
		OrdinaryBytes: 12 * gib,
		Reserved:      []Reserved{{Reservation: Reservation{Name: "a", MemoryBytes: 12 * gib}, Bytes: 6 * gib}},
	})

	require.Equal(t, *before, gpu, "the GPU device must not be modified")
	require.Len(t, devices, 3)
	ordinary, view, reserved := devices[0], devices[1], devices[2]

	require.Equal(t, gpu.Name, ordinary.Name)
	require.Equal(t, gpu.Attributes, ordinary.Attributes)
	require.True(t, resource.MustParse("12Gi").Equal(ordinary.Capacity["memory"].Value))
	require.True(t, resource.MustParse("24Gi").Equal(*ordinary.Capacity["memory"].RequestPolicy.Default),
		"a claim that does not say how much memory it needs must not fit anymore")

	require.Equal(t, View(gpu), view)

	require.Equal(t, "gpu-0-rsv-a", reserved.Name)
	require.Equal(t, ReservedDeviceType, *reserved.Attributes["type"].StringValue)
	require.Equal(t, "a", *reserved.Attributes["reservation"].StringValue)
	require.Equal(t, "GPU-0", *reserved.Attributes["uuid"].StringValue)
	require.True(t, resource.MustParse("6Gi").Equal(reserved.Capacity["memory"].Value))
	require.True(t, resource.MustParse("12Gi").Equal(*reserved.Capacity["memory"].RequestPolicy.Default))
	require.True(t, *reserved.AllowMultipleAllocations)

	require.Equal(t, []resourceapi.Device{gpu, View(gpu)}, Devices(gpu, Division{OrdinaryBytes: 24 * gib}),
		"without reservations, nothing changes")
}
