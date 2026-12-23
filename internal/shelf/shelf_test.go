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

func TestView(t *testing.T) {
	gpu := resourceapi.Device{
		Name: "gpu-0",
		Attributes: map[resourceapi.QualifiedName]resourceapi.DeviceAttribute{
			"type": {StringValue: ptr.To("gpu")},
			"uuid": {StringValue: ptr.To("GPU-0")},
		},
		Capacity: map[resourceapi.QualifiedName]resourceapi.DeviceCapacity{
			"memory": {Value: resource.MustParse("24Gi")},
		},
		AllowMultipleAllocations: ptr.To(true),
	}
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
	} {
		t.Run(name, func(t *testing.T) {
			gpuName, ok := ParseViewName(name)
			require.Equal(t, expected.ok, ok)
			require.Equal(t, expected.gpuName, gpuName)
		})
	}
}
