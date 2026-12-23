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

// Package shelf describes the devices ("shelves") under which one physical GPU
// is advertised when it is shared between pods.
//
// The ordinary shelf is the GPU device itself: it keeps its name, its type, and
// its memory capacity, so that existing claims keep working unchanged. Further
// shelves are derived from it and refer to the same physical GPU.
package shelf

import (
	"strings"

	resourceapi "k8s.io/api/resource/v1"
	"k8s.io/apimachinery/pkg/api/resource"
	"k8s.io/utils/ptr"
)

const (
	// ViewDeviceType is the value of the "type" attribute of a view shelf. It
	// differs from the type of the ordinary shelf so that requests using the
	// default GPU device class never land on a view shelf.
	ViewDeviceType = "gpu-view"

	// ReservedDeviceType is the value of the "type" attribute of a reserved shelf.
	ReservedDeviceType = "gpu-reserved"

	typeAttribute        = "type"
	reservationAttribute = "reservation"
	memoryCapacity       = "memory"
	viewSuffix           = "-view"
	reservedInfix        = "-rsv-"
)

// ViewName returns the name of the view shelf of the GPU device `gpuName`.
func ViewName(gpuName string) string {
	return gpuName + viewSuffix
}

// ParseViewName returns the name of the GPU device that the view shelf `name`
// belongs to. It returns false if `name` is not the name of a view shelf.
func ParseViewName(name string) (string, bool) {
	if _, _, isReserved := ParseReservedName(name); isReserved {
		// The name of a reservation may end like that of a view.
		return name, false
	}
	gpuName, ok := strings.CutSuffix(name, viewSuffix)
	return gpuName, ok && gpuName != ""
}

// ReservedName returns the name of the reserved shelf of the GPU device `gpuName`
// for the reservation `reservation`.
func ReservedName(gpuName string, reservation string) string {
	return gpuName + reservedInfix + reservation
}

// ParseReservedName returns the names of the GPU device and of the reservation
// that the reserved shelf `name` belongs to. It returns false if `name` is not the
// name of a reserved shelf.
func ParseReservedName(name string) (gpuName string, reservation string, ok bool) {
	gpuName, reservation, ok = strings.Cut(name, reservedInfix)
	if !ok || gpuName == "" || reservation == "" {
		return "", "", false
	}
	return gpuName, reservation, true
}

// Devices returns all shelves of the GPU device `gpu`. The ordinary shelf comes
// first, and reserved shelves are in the order of `division`.
func Devices(gpu resourceapi.Device, division Division) []resourceapi.Device {
	ordinary := gpu
	if capacity, ok := gpu.Capacity[memoryCapacity]; ok {
		// The request policy stays as it is: by default, a claim is for the memory
		// of the whole GPU, and must not fit if some of it is reserved.
		capacity.Value = *quantity(division.OrdinaryBytes)
		ordinary = *gpu.DeepCopy()
		ordinary.Capacity[memoryCapacity] = capacity
	}
	devices := []resourceapi.Device{ordinary, View(gpu)}
	for _, reserved := range division.Reserved {
		devices = append(devices, reservedShelf(gpu, reserved))
	}
	return devices
}

func reservedShelf(gpu resourceapi.Device, reserved Reserved) resourceapi.Device {
	device := View(gpu)
	device.Name = ReservedName(gpu.Name, reserved.Reservation.Name)
	device.Attributes[typeAttribute] = resourceapi.DeviceAttribute{StringValue: ptr.To(ReservedDeviceType)}
	device.Attributes[reservationAttribute] = resourceapi.DeviceAttribute{StringValue: ptr.To(reserved.Reservation.Name)}
	device.Capacity = map[resourceapi.QualifiedName]resourceapi.DeviceCapacity{
		memoryCapacity: {
			Value:         *quantity(reserved.Bytes),
			RequestPolicy: &resourceapi.CapacityRequestPolicy{Default: quantity(reserved.Reservation.MemoryBytes)},
		},
	}
	return device
}

func quantity(bytes uint64) *resource.Quantity {
	return resource.NewQuantity(int64(bytes), resource.BinarySI)
}

// View derives the view shelf from the ordinary shelf `gpu`.
//
// A view makes the GPU visible to a pod without accounting for any memory: it
// has no capacity, and any number of claims can be allocated to it, even when
// the ordinary shelf is full.
func View(gpu resourceapi.Device) resourceapi.Device {
	view := *gpu.DeepCopy()
	view.Name = ViewName(gpu.Name)
	if view.Attributes == nil {
		view.Attributes = make(map[resourceapi.QualifiedName]resourceapi.DeviceAttribute)
	}
	view.Attributes[typeAttribute] = resourceapi.DeviceAttribute{StringValue: ptr.To(ViewDeviceType)}
	view.Capacity = nil
	view.AllowMultipleAllocations = ptr.To(true)
	return view
}
