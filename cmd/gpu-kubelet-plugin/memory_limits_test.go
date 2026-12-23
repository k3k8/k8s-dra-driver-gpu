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
	"errors"
	"slices"
	"testing"

	"github.com/NVIDIA/go-nvml/pkg/nvml"
	"github.com/stretchr/testify/require"
	resourceapi "k8s.io/api/resource/v1"
	"k8s.io/apimachinery/pkg/api/resource"
	"k8s.io/apimachinery/pkg/types"
	"k8s.io/client-go/kubernetes"
	"k8s.io/client-go/rest"
	draclient "k8s.io/dynamic-resource-allocation/client"

	"github.com/NVIDIA/k8s-dra-driver-gpu/internal/memlimit"
)

type fakeNvml struct {
	nvml.Interface
	symbols fakeSymbols
	gpu     fakeGpu
	open    int
}

type fakeSymbols struct {
	nvml.ExtendedInterface
	names []string
}

type fakeGpu struct {
	nvml.Device
	limits nvml.MemoryLimits_v1
	ret    nvml.Return
}

func (f *fakeNvml) Init() nvml.Return                  { f.open++; return nvml.SUCCESS }
func (f *fakeNvml) Shutdown() nvml.Return              { f.open--; return nvml.SUCCESS }
func (f *fakeNvml) Extensions() nvml.ExtendedInterface { return f.symbols }
func (f fakeSymbols) LookupSymbol(name string) error {
	if !slices.Contains(f.names, name) {
		return errors.New("undefined symbol: " + name)
	}
	return nil
}
func (f *fakeNvml) DeviceGetHandleByUUID(uuid string) (nvml.Device, nvml.Return) {
	if uuid != "GPU-a" {
		return nil, nvml.ERROR_NOT_FOUND
	}
	return f.gpu, nvml.SUCCESS
}
func (f fakeGpu) GetMemoryLimits_v1(string) (nvml.MemoryLimits_v1, nvml.Return) {
	return f.limits, f.ret
}

func TestNvmlLimits(t *testing.T) {
	get := func(f *fakeNvml, uuid string) (usage memlimit.Usage, err error) {
		err = deviceLib{nvmllib: f}.WithLimits(func(limits memlimit.Limits) error {
			require.Equal(t, 1, f.open)
			usage, err = limits.Get(uuid, "/cgroup")
			return err
		})
		require.Zero(t, f.open, "NVML must be shut down")
		return usage, err
	}
	symbols := fakeSymbols{names: []string{"nvmlDeviceGetMemoryLimits_v1"}}

	usage, err := get(&fakeNvml{symbols: symbols, gpu: fakeGpu{limits: nvml.MemoryLimits_v1{HardLimit: 7, CurrentUsed: 5}}}, "GPU-a")
	require.NoError(t, err)
	require.Equal(t, memlimit.Usage{UsedBytes: 5, LimitBytes: 7}, usage)

	usage, err = get(&fakeNvml{symbols: symbols, gpu: fakeGpu{ret: nvml.ERROR_NOT_FOUND}}, "GPU-a")
	require.NoError(t, err)
	require.Equal(t, memlimit.Usage{LimitBytes: memlimit.NoLimit}, usage)

	_, err = get(&fakeNvml{}, "GPU-a")
	require.ErrorIs(t, err, memlimit.ErrNotSupported, "an old driver must not crash the plugin")

	_, err = get(&fakeNvml{symbols: symbols, gpu: fakeGpu{ret: nvml.ERROR_NOT_SUPPORTED}}, "GPU-a")
	require.ErrorIs(t, err, memlimit.ErrNotSupported)

	_, err = get(&fakeNvml{symbols: symbols, gpu: fakeGpu{ret: nvml.ERROR_OPERATING_SYSTEM}}, "GPU-a")
	require.ErrorIs(t, err, nvml.ERROR_OPERATING_SYSTEM)
	require.NotErrorIs(t, err, memlimit.ErrNotSupported)

	_, err = get(&fakeNvml{symbols: symbols}, "GPU-z")
	require.ErrorIs(t, err, nvml.ERROR_NOT_FOUND)
}

func TestMemoryGrants(t *testing.T) {
	setFeatureGates(t, map[string]bool{"GPUShelves": true, "GPUMemoryLimits": true})
	state := newTestDeviceState(t)
	claims := newClaimInformer(draclient.New(kubernetes.NewForConfigOrDie(&rest.Config{}))).GetIndexer()
	consumer := func(name string) resourceapi.ResourceClaimConsumerReference {
		return resourceapi.ResourceClaimConsumerReference{Resource: "pods", Name: name, UID: types.UID("uid-" + name)}
	}

	claim := newTestClaim("claim", "gpu-0", "gpu-1-view")
	claim.Status.Allocation.Devices.Results[0].ConsumedCapacity = map[resourceapi.QualifiedName]resource.Quantity{"memory": resource.MustParse("6Gi")}
	claim.Status.ReservedFor = []resourceapi.ResourceClaimConsumerReference{consumer("a")}
	_, err := state.Prepare(t.Context(), claim)
	require.NoError(t, err)

	gpu0 := memlimit.GPU{UUID: "GPU-a", MemoryBytes: 24 * gib}
	gpu1 := memlimit.GPU{UUID: "GPU-b", MemoryBytes: 12 * gib}
	podA, podB := memlimit.Pod{Name: "a", UID: "uid-a"}, memlimit.Pod{Name: "b", UID: "uid-b"}

	grants, err := state.MemoryGrants(claims)
	require.NoError(t, err)
	require.Equal(t, []memlimit.Grant{
		{ClaimUID: "claim", GPU: gpu0, Pods: []memlimit.Pod{podA}, Bytes: 6 * gib},
		{ClaimUID: "claim", GPU: gpu1, Pods: []memlimit.Pod{podA}, Bytes: 0},
	}, grants, "without the claim in the cache, the checkpoint must do")

	// Another pod starts to use the claim. Nobody calls Prepare for it. A new claim
	// of the same name is not the one that was prepared.
	shared := claim.DeepCopy()
	shared.Status.ReservedFor = append(shared.Status.ReservedFor, consumer("b"))
	require.NoError(t, claims.Add(shared))
	other := claim.DeepCopy()
	other.Name, other.UID, other.Status.ReservedFor = "other", "other", nil
	require.NoError(t, claims.Add(other))
	grants, err = state.MemoryGrants(claims)
	require.NoError(t, err)
	require.Len(t, grants, 2)
	require.Equal(t, []memlimit.Pod{podA, podB}, grants[0].Pods)

	require.NoError(t, state.Unprepare(t.Context(), "claim"))
	grants, err = state.MemoryGrants(claims)
	require.NoError(t, err)
	require.Empty(t, grants)
}

func TestCheckOvercommit(t *testing.T) {
	setFeatureGates(t, map[string]bool{"GPUShelves": true, "GPUMemoryLimits": true})
	state := newTestDeviceState(t)
	newClaim := func(uid string, device string, memory string) *resourceapi.ResourceClaim {
		claim := newTestClaim(uid, device)
		claim.Status.Allocation.Devices.Results[0].ConsumedCapacity = map[resourceapi.QualifiedName]resource.Quantity{"memory": resource.MustParse(memory)}
		return claim
	}
	check := func(claim *resourceapi.ResourceClaim) error {
		checkpoint, err := state.getCheckpoint()
		require.NoError(t, err)
		return state.checkOvercommit(checkpoint, claim)
	}

	_, err := state.Prepare(t.Context(), newClaim("a", "gpu-1", "8Gi"))
	require.NoError(t, err)
	require.NoError(t, check(newClaim("a", "gpu-1", "8Gi")), "a claim must not be counted twice")
	require.NoError(t, check(newClaim("b", "gpu-1", "4Gi")))
	require.NoError(t, check(newClaim("b", "gpu-0", "24Gi")), "another GPU")
	require.NoError(t, check(newTestClaim("b", "gpu-1-view")))

	tooMuch := newClaim("b", "gpu-1", "5Gi")
	var overcommit *memlimit.OvercommitError
	require.ErrorAs(t, check(tooMuch), &overcommit)
	require.Equal(t, 13*gib, overcommit.Granted)

	_, err = state.Prepare(t.Context(), tooMuch)
	require.NoError(t, err, "this is only logged for now")
}
