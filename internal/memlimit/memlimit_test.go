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

package memlimit

import (
	"os"
	"path/filepath"
	"testing"

	"github.com/stretchr/testify/require"
	resourceapi "k8s.io/api/resource/v1"
	"k8s.io/apimachinery/pkg/api/resource"
	"k8s.io/utils/ptr"
)

const (
	gib    = uint64(1) << 30
	driver = "gpu.example.com"

	podA = "aaaaaaaa-0000-4000-8000-000000000001"
	podB = "bbbbbbbb-0000-4000-8000-000000000002"
	podC = "cccccccc-0000-4000-8000-000000000003"
)

var (
	gpu0 = GPU{UUID: "GPU-a", MemoryBytes: 24 * gib}
	gpu1 = GPU{UUID: "GPU-b", MemoryBytes: 12 * gib}
)

func lookup(device string) (GPU, bool) {
	gpu, ok := map[string]GPU{"gpu-0": gpu0, "gpu-0-view": gpu0, "gpu-1": gpu1, "gpu-1-view": gpu1}[device]
	return gpu, ok
}

func nobody(string) string { return "" }

func result(device string, memory string) resourceapi.DeviceRequestAllocationResult {
	r := resourceapi.DeviceRequestAllocationResult{Driver: driver, Device: device}
	if memory != "" {
		r.ConsumedCapacity = map[resourceapi.QualifiedName]resource.Quantity{"memory": resource.MustParse(memory)}
	}
	return r
}

func status(results ...resourceapi.DeviceRequestAllocationResult) *resourceapi.ResourceClaimStatus {
	return &resourceapi.ResourceClaimStatus{
		Allocation:  &resourceapi.AllocationResult{Devices: resourceapi.DeviceAllocationResult{Results: results}},
		ReservedFor: []resourceapi.ResourceClaimConsumerReference{{Resource: "pods", Name: "a", UID: podA}},
	}
}

func TestGrants(t *testing.T) {
	pods := []Pod{{Namespace: "test", Name: "a", UID: podA}}

	t.Run("not allocated", func(t *testing.T) {
		require.Empty(t, Grants("claim", "test", &resourceapi.ResourceClaimStatus{}, driver, lookup, nobody))
	})

	t.Run("the consumed memory is granted", func(t *testing.T) {
		require.Equal(t,
			[]Grant{{ClaimUID: "claim", GPU: gpu0, Pods: pods, Bytes: 6 * gib}},
			Grants("claim", "test", status(result("gpu-0", "6Gi")), driver, lookup, nobody))
	})

	t.Run("the capacity may be qualified with the driver name", func(t *testing.T) {
		r := result("gpu-0", "")
		r.ConsumedCapacity = map[resourceapi.QualifiedName]resource.Quantity{driver + "/memory": resource.MustParse("6Gi")}
		require.Equal(t, 6*gib, Grants("claim", "test", status(r), driver, lookup, nobody)[0].Bytes)
	})

	t.Run("a GPU allocated as a whole", func(t *testing.T) {
		require.Equal(t, 24*gib, Grants("claim", "test", status(result("gpu-0", "")), driver, lookup, nobody)[0].Bytes)
	})

	t.Run("a view grants nothing", func(t *testing.T) {
		grants := Grants("claim", "test", status(result("gpu-0-view", "")), driver, lookup, nobody)
		require.Equal(t, []Grant{{ClaimUID: "claim", GPU: gpu0, Pods: pods, Bytes: 0}}, grants)
	})

	t.Run("admin access", func(t *testing.T) {
		r := result("gpu-0", "")
		r.AdminAccess = ptr.To(true)
		require.True(t, Grants("claim", "test", status(r), driver, lookup, nobody)[0].Unlimited)
	})

	t.Run("other drivers, devices and consumers are ignored", func(t *testing.T) {
		other := result("gpu-0", "6Gi")
		other.Driver = "other.example.com"
		s := status(other, result("mig-0", ""), result("gpu-1", "1Gi"))
		s.ReservedFor = append(s.ReservedFor, resourceapi.ResourceClaimConsumerReference{APIGroup: "example.com", Resource: "pods", Name: "x", UID: podB})
		require.Equal(t,
			[]Grant{{ClaimUID: "claim", GPU: gpu1, Pods: pods, Bytes: 1 * gib}},
			Grants("claim", "test", s, driver, lookup, nobody))
	})
}

func TestGrantsLending(t *testing.T) {
	s := status(result("gpu-0", "6Gi"), result("gpu-1", "2Gi"))
	s.Allocation.Devices.Results[0].Request = "lent"
	s.Allocation.Devices.Results[1].Request = "own"
	grants := Grants("claim", "test", s, driver, lookup, func(request string) string {
		return map[string]string{"lent": podB}[request]
	})
	pods := []Pod{{Namespace: "test", Name: "a", UID: podA}}
	require.Equal(t, []Grant{
		{ClaimUID: "claim", GPU: gpu0, Pods: pods, Bytes: 6 * gib, Borrower: podB},
		{ClaimUID: "claim", GPU: gpu1, Pods: pods, Bytes: 2 * gib},
	}, grants)
}

func TestPodLimits(t *testing.T) {
	a, b := Pod{Namespace: "x", Name: "a", UID: podA}, Pod{Name: "b", UID: podB}
	limits := PodLimits([]Grant{
		{ClaimUID: "1", GPU: gpu0, Pods: []Pod{a}, Bytes: 0},
		{ClaimUID: "2", GPU: gpu0, Pods: []Pod{a, b}, Bytes: 6 * gib},
		{ClaimUID: "3", GPU: gpu0, Pods: []Pod{a}, Bytes: 2 * gib},
		{ClaimUID: "4", GPU: gpu1, Pods: []Pod{a}, Bytes: 10 * gib},
		{ClaimUID: "5", GPU: gpu1, Pods: []Pod{a}, Bytes: 10 * gib},
		{ClaimUID: "6", GPU: gpu1, Pods: []Pod{b}, Unlimited: true},
		{ClaimUID: "7", GPU: gpu1, Pods: nil, Bytes: 1 * gib},
	})
	require.Equal(t, map[Key]Limit{
		{podA, "GPU-a"}: {PodName: "x/a", Bytes: 8 * gib},
		{podB, "GPU-a"}: {PodName: "b", Bytes: 6 * gib},
		{podA, "GPU-b"}: {PodName: "x/a", Bytes: 12 * gib, Whole: true}, // not more than the GPU has
		{podB, "GPU-b"}: {PodName: "b", Unlimited: true},
	}, limits)
}

func TestPodLimitsLending(t *testing.T) {
	a, b, c := Pod{Name: "a", UID: podA}, Pod{Name: "b", UID: podB}, Pod{Name: "c", UID: podC}
	view := Grant{ClaimUID: "view", GPU: gpu0, Pods: []Pod{a}, Enforced: true}
	loan := Grant{ClaimUID: "loan", GPU: gpu0, Pods: []Pod{b}, Bytes: 6 * gib, Borrower: podA, Enforced: true}

	require.Equal(t, map[Key]Limit{
		{podA, "GPU-a"}: {PodName: "a", Bytes: 6 * gib, Enforced: true},
		{podB, "GPU-a"}: {PodName: "b", Bytes: 0, Enforced: true},
	}, PodLimits([]Grant{loan, view}), "only the borrower may use the memory")

	withdrawn := loan
	withdrawn.Withdrawn = true
	require.Zero(t, PodLimits([]Grant{view, withdrawn})[Key{podA, "GPU-a"}].Bytes)
	require.Error(t, CheckOvercommit([]Grant{withdrawn}, []Grant{{ClaimUID: "new", GPU: gpu0, Bytes: 19 * gib}}), "withdrawn memory may still be in use")

	elsewhere := loan
	elsewhere.Borrower = podC
	require.NotContains(t, PodLimits([]Grant{view, elsewhere}), Key{podC, "GPU-a"}, "the borrower cannot see the GPU")

	// Being lent memory does not turn a pod from before into one with limits, and
	// one claim from before is enough to leave a pod alone on all GPUs.
	old := view
	old.Enforced = false
	require.False(t, PodLimits([]Grant{old, loan})[Key{podA, "GPU-a"}].Enforced)
	limits := PodLimits([]Grant{
		{ClaimUID: "old", GPU: gpu0, Pods: []Pod{c}, Bytes: 1 * gib},
		{ClaimUID: "new", GPU: gpu1, Pods: []Pod{c, a}, Bytes: 1 * gib, Enforced: true},
	})
	require.False(t, limits[Key{podC, "GPU-b"}].Enforced)
	require.True(t, limits[Key{podA, "GPU-b"}].Enforced)
}

func TestCheckOvercommit(t *testing.T) {
	existing := []Grant{
		{ClaimUID: "old", GPU: gpu0, Pods: []Pod{{UID: podA}, {UID: podB}}, Bytes: 18 * gib},
		{ClaimUID: "view", GPU: gpu0, Bytes: 0},
		{ClaimUID: "admin", GPU: gpu0, Bytes: 24 * gib, Unlimited: true},
		// Not the business of those who only want gpu-0.
		{ClaimUID: "other", GPU: gpu1, Bytes: 13 * gib},
	}

	require.NoError(t, CheckOvercommit(existing, nil))
	require.NoError(t, CheckOvercommit(existing, []Grant{{ClaimUID: "new", GPU: gpu0, Bytes: 6 * gib}}))

	err := CheckOvercommit(existing, []Grant{{ClaimUID: "new", GPU: gpu0, Bytes: 6*gib + 1}})
	var overcommit *OvercommitError
	require.ErrorAs(t, err, &overcommit)
	require.Equal(t, &OvercommitError{GPU: gpu0, Granted: 24*gib + 1, ClaimUIDs: []string{"old", "new"}}, overcommit)
	require.ErrorContains(t, err, "GPU-a")

	// Two parts of the same claim add up.
	err = CheckOvercommit(nil, []Grant{{ClaimUID: "new", GPU: gpu1, Bytes: 7 * gib}, {ClaimUID: "new", GPU: gpu1, Bytes: 7 * gib}})
	require.ErrorAs(t, err, &overcommit)
	require.Equal(t, []string{"new"}, overcommit.ClaimUIDs)
}

func TestPodCgroup(t *testing.T) {
	for name, path := range map[string]string{
		"systemd, guaranteed":   "kubepods.slice/kubepods-podaaaaaaaa_0000_4000_8000_000000000001.slice",
		"systemd, burstable":    "kubepods.slice/kubepods-burstable.slice/kubepods-burstable-podaaaaaaaa_0000_4000_8000_000000000001.slice",
		"systemd, best effort":  "kubepods.slice/kubepods-besteffort.slice/kubepods-besteffort-podaaaaaaaa_0000_4000_8000_000000000001.slice",
		"cgroupfs, guaranteed":  "kubepods/podaaaaaaaa-0000-4000-8000-000000000001",
		"cgroupfs, burstable":   "kubepods/burstable/podaaaaaaaa-0000-4000-8000-000000000001",
		"cgroupfs, best effort": "kubepods/besteffort/podaaaaaaaa-0000-4000-8000-000000000001",
	} {
		t.Run(name, func(t *testing.T) {
			root := t.TempDir()
			require.NoError(t, os.MkdirAll(filepath.Join(root, path), 0o755))

			cgroup, err := PodCgroup(root, podA)
			require.NoError(t, err)
			require.Equal(t, filepath.Join(root, path), cgroup)

			_, err = PodCgroup(root, podB)
			require.ErrorIs(t, err, ErrNoPodCgroup)
		})
	}

	for _, uid := range []string{"", "..", "../../system.slice", podA + "/..", "AAAAAAAA-0000-4000-8000-000000000001", podA + "\n"} {
		_, err := PodCgroup(t.TempDir(), uid)
		require.ErrorContains(t, err, "invalid pod UID", uid)
	}
}
