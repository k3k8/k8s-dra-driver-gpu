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

package v1beta1

import (
	"k8s.io/apimachinery/pkg/api/resource"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
)

// GpuReservationNameMaxLength limits the length of the name of a GpuReservation.
// It becomes a part of the name of a device, which must not exceed 63 characters.
const GpuReservationNameMaxLength = 40

// +genclient
// +k8s:deepcopy-gen:interfaces=k8s.io/apimachinery/pkg/runtime.Object
// +k8s:openapi-gen=true
// +kubebuilder:resource:scope=Namespaced
// +kubebuilder:printcolumn:name="Node",type=string,JSONPath=`.spec.nodeName`
// +kubebuilder:printcolumn:name="GPU",type=string,JSONPath=`.spec.gpuUUID`
// +kubebuilder:printcolumn:name="Memory",type=string,JSONPath=`.spec.memory`
// +kubebuilder:printcolumn:name="Start",type=string,JSONPath=`.spec.startAt`
// +kubebuilder:printcolumn:name="End",type=string,JSONPath=`.spec.endAt`
// +kubebuilder:validation:XValidation:rule="size(self.metadata.name) <= 40 && !self.metadata.name.contains('.')",message="the name must not have more than 40 characters, and must not contain dots"

// GpuReservation keeps memory of a GPU free for a period of time.
//
// The memory is advertised as a device of its own, whose "reservation" attribute is
// the name of the GpuReservation. Only claims in the namespace of the GpuReservation
// can use this device.
//
// This only affects new claims: whoever already uses the GPU can go on. Deleting a
// GpuReservation makes the memory available to everyone, except for what is still
// in use.
type GpuReservation struct {
	metav1.TypeMeta   `json:",inline"`
	metav1.ObjectMeta `json:"metadata,omitempty"`

	Spec GpuReservationSpec `json:"spec"`
}

// +k8s:deepcopy-gen:interfaces=k8s.io/apimachinery/pkg/runtime.Object

// GpuReservationList provides a list of GpuReservations.
type GpuReservationList struct {
	metav1.TypeMeta `json:",inline"`
	metav1.ListMeta `json:"metadata,omitempty"`

	Items []GpuReservation `json:"items"`
}

// +kubebuilder:validation:XValidation:rule="self.hideAt <= self.startAt",message="hideAt must not be after startAt"
// +kubebuilder:validation:XValidation:rule="self.startAt < self.endAt",message="endAt must be after startAt"
// +kubebuilder:validation:XValidation:rule="quantity(string(self.memory)).isGreaterThan(quantity('0'))",message="memory must be greater than zero"

// GpuReservationSpec provides the spec for a GpuReservation.
type GpuReservationSpec struct {
	// NodeName is the name of the node that has the GPU.
	// +kubebuilder:validation:MinLength=1
	NodeName string `json:"nodeName"`

	// GpuUUID identifies the GPU, like the "uuid" attribute of its device.
	// +kubebuilder:validation:MinLength=1
	GpuUUID string `json:"gpuUUID"`

	// Memory is how much memory of the GPU is reserved. More than what the GPU has
	// reserves all of it.
	Memory resource.Quantity `json:"memory"`

	// HideAt is when the memory stops being available to new claims of others.
	// Claims are never revoked. The earlier this is, the more likely the memory is
	// free when the reservation starts.
	HideAt metav1.Time `json:"hideAt"`

	// StartAt is when the memory is needed. If reservations overlap, those that
	// start first get memory first. Reservations that do not overlap can share the
	// same memory.
	StartAt metav1.Time `json:"startAt"`

	// EndAt is when the memory becomes available to everyone again, except for what
	// is still in use.
	EndAt metav1.Time `json:"endAt"`
}
