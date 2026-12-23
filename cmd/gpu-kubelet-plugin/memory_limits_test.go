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
	"maps"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"slices"
	"testing"

	"github.com/NVIDIA/go-nvml/pkg/nvml"
	"github.com/stretchr/testify/require"
	resourceapi "k8s.io/api/resource/v1"
	"k8s.io/apimachinery/pkg/api/resource"
	"k8s.io/apimachinery/pkg/runtime"
	"k8s.io/apimachinery/pkg/types"
	"k8s.io/client-go/kubernetes"
	"k8s.io/client-go/rest"
	"k8s.io/client-go/tools/cache"
	draclient "k8s.io/dynamic-resource-allocation/client"
	"k8s.io/utils/ptr"

	"github.com/NVIDIA/k8s-dra-driver-gpu/internal/memlimit"
	pkgflags "github.com/NVIDIA/k8s-dra-driver-gpu/pkg/flags"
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
	set    *[]uint64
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

func (f fakeGpu) SetMemoryLimits_v1(_ string, soft uint64, hard uint64) nvml.Return {
	if f.set != nil {
		*f.set = append(*f.set, soft, hard)
	}
	return f.ret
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
	symbols := fakeSymbols{names: []string{"nvmlDeviceGetMemoryLimits_v1", "nvmlDeviceSetMemoryLimits_v1"}}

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

	_, err = get(&fakeNvml{symbols: fakeSymbols{names: symbols.names[:1]}}, "GPU-a")
	require.ErrorIs(t, err, memlimit.ErrNotSupported)

	set := func(ret nvml.Return) (values []uint64, err error) {
		f := &fakeNvml{symbols: symbols, gpu: fakeGpu{ret: ret, set: &values}}
		err = deviceLib{nvmllib: f}.WithLimits(func(limits memlimit.Limits) error { return limits.Set("GPU-a", "/cgroup", 7) })
		return values, err
	}
	values, err := set(nvml.SUCCESS)
	require.NoError(t, err)
	require.Equal(t, []uint64{0, 7}, values, "the soft limit must stay 0")
	_, err = set(nvml.ERROR_INVALID_ARGUMENT)
	require.ErrorIs(t, err, memlimit.ErrRefused)
	_, err = set(nvml.ERROR_NO_PERMISSION)
	require.NotErrorIs(t, err, memlimit.ErrRefused)
	require.NotErrorIs(t, err, memlimit.ErrNotSupported)
	// This happens while the NVIDIA driver is being replaced.
	_, err = set(nvml.ERROR_LIB_RM_VERSION_MISMATCH)
	require.NotErrorIs(t, err, memlimit.ErrNotSupported)
}

const (
	podA = "aaaaaaaa-0000-4000-8000-000000000001"
	podB = "bbbbbbbb-0000-4000-8000-000000000002"
	podC = "cccccccc-0000-4000-8000-000000000003"
)

// fakeLimits behaves like the NVIDIA driver: limits belong to a cgroup, and cannot
// be lower than what is in use.
type fakeLimits struct {
	err error
	// lostGpu is the UUID of a GPU that does not respond.
	lostGpu string
	used    map[string]uint64
	limits  map[string]uint64
}

func (f *fakeLimits) WithLimits(fn func(memlimit.Limits) error) error {
	if f.err != nil {
		return f.err
	}
	return fn(f)
}

func (f *fakeLimits) Get(gpuUUID string, cgroup string) (memlimit.Usage, error) {
	if gpuUUID == f.lostGpu {
		return memlimit.Usage{}, nvml.ERROR_GPU_IS_LOST
	}
	id := filepath.Base(cgroup) + " " + gpuUUID
	limit, ok := f.limits[id]
	if !ok {
		limit = memlimit.NoLimit
	}
	return memlimit.Usage{UsedBytes: f.used[id], LimitBytes: limit}, nil
}

func (f *fakeLimits) Set(gpuUUID string, cgroup string, limitBytes uint64) error {
	id := filepath.Base(cgroup) + " " + gpuUUID
	if f.used[id] > limitBytes {
		return memlimit.ErrRefused
	}
	f.limits[id] = limitBytes
	return nil
}

type syncedInformer struct{ cache.SharedIndexInformer }

func (syncedInformer) HasSynced() bool { return true }

// newSyncedClaimInformer returns an informer that only knows what is added to its
// indexer.
func newSyncedClaimInformer() cache.SharedIndexInformer {
	return syncedInformer{newClaimInformer(draclient.New(kubernetes.NewForConfigOrDie(&rest.Config{})))}
}

// limitsTest is a node on which limits are enforced.
type limitsTest struct {
	*testing.T
	*DeviceState
	driver *fakeLimits
}

func newLimitsTest(t *testing.T) *limitsTest {
	setFeatureGates(t, map[string]bool{"GPUShelves": true, "GPUMemoryLimits": true})
	root := t.TempDir()
	require.NoError(t, os.WriteFile(filepath.Join(root, "cgroup.controllers"), nil, 0o644))
	require.NoError(t, os.Mkdir(filepath.Join(root, "kubepods"), 0o755))
	driver := &fakeLimits{used: map[string]uint64{}, limits: map[string]uint64{}}
	state := newTestDeviceState(t)
	state.memoryLimits = &memoryLimits{
		driver:             driver,
		cgroupRoot:         root,
		enforce:            true,
		ledgerNamespace:    "ledger",
		claims:             newSyncedClaimInformer(),
		enforcedClaimsPath: filepath.Join(t.TempDir(), enforcedClaimsFileName),
	}
	return &limitsTest{T: t, DeviceState: state, driver: driver}
}

func (t *limitsTest) startPod(uid string) {
	require.NoError(t, os.MkdirAll(filepath.Join(t.memoryLimits.cgroupRoot, "kubepods", "pod"+uid), 0o755))
}

func (t *limitsTest) stopPod(uid string) {
	require.NoError(t, os.Remove(filepath.Join(t.memoryLimits.cgroupRoot, "kubepods", "pod"+uid)))
}

func (t *limitsTest) setUsed(uid string, bytes uint64) { t.driver.used["pod"+uid+" GPU-a"] = bytes }

// limit returns the limit of a pod for gpu-0.
func (t *limitsTest) limit(uid string) uint64 {
	limit, ok := t.driver.limits["pod"+uid+" GPU-a"]
	if !ok {
		return memlimit.NoLimit
	}
	return limit
}

func (t *limitsTest) prepare(claim *resourceapi.ResourceClaim) error {
	_, err := t.Prepare(t.Context(), claim)
	return err
}

func (t *limitsTest) unprepare(uid string) error { return t.Unprepare(t.Context(), uid) }

func (t *limitsTest) reconcile() {
	_, err := t.ReconcileMemoryLimits()
	require.NoError(t, err)
}

func (t *limitsTest) preparedClaims() []string {
	checkpoint, err := t.getCheckpoint()
	require.NoError(t, err)
	return slices.Sorted(maps.Keys(checkpoint.V2.PreparedClaims))
}

func newMemoryClaim(uid string, device string, memory string, pods ...string) *resourceapi.ResourceClaim {
	claim := newTestClaim(uid, device)
	if memory != "" {
		claim.Status.Allocation.Devices.Results[0].ConsumedCapacity = map[resourceapi.QualifiedName]resource.Quantity{"memory": resource.MustParse(memory)}
	}
	for _, pod := range pods {
		claim.Status.ReservedFor = append(claim.Status.ReservedFor, resourceapi.ResourceClaimConsumerReference{Resource: "pods", Name: "pod-" + pod[:1], UID: types.UID(pod)})
	}
	return claim
}

func newLoan(uid string, memory string, pod string, borrower string) *resourceapi.ResourceClaim {
	claim := newMemoryClaim(uid, "gpu-0", memory, pod)
	claim.Namespace = "ledger"
	claim.Status.Allocation.Devices.Config = []resourceapi.DeviceAllocationConfiguration{{
		Source:   resourceapi.AllocationConfigSourceClaim,
		Requests: []string{"r0"},
		DeviceConfiguration: resourceapi.DeviceConfiguration{Opaque: &resourceapi.OpaqueDeviceConfiguration{
			Driver: DriverName,
			Parameters: runtime.RawExtension{Raw: []byte(`{
				"apiVersion": "resource.nvidia.com/v1beta1", "kind": "GpuConfig", "lendTo": {"podUID": "` + borrower + `"}}`)},
		}},
	}}
	return claim
}

func TestEnforceLimitOfClaim(t *testing.T) {
	n := newLimitsTest(t)
	require.ErrorIs(t, n.prepare(newMemoryClaim("a", "gpu-0", "6Gi", podA)), memlimit.ErrNoPodCgroup, "the pod would run without a limit")

	n.startPod(podA)
	require.NoError(t, n.prepare(newMemoryClaim("a", "gpu-0", "6Gi", podA)))
	require.Equal(t, 6*gib, n.limit(podA))
	n.startPod(podB)
	require.NoError(t, n.prepare(newMemoryClaim("b", "gpu-0-view", "", podB)))
	require.Zero(t, n.limit(podB))

	n.stopPod(podA)
	n.driver.err = errors.New("NVML is not needed for this")
	require.NoError(t, n.unprepare("a"))
	require.NoError(t, n.unprepare("b"))
	require.Empty(t, n.preparedClaims())
	enforced, err := n.memoryLimits.loadEnforcedClaims()
	require.NoError(t, err)
	require.Empty(t, enforced)
}

func TestEnforceLeavesPodsFromBeforeAlone(t *testing.T) {
	n := newLimitsTest(t)
	n.startPod(podA)
	limits := n.memoryLimits
	n.memoryLimits = nil
	old := newMemoryClaim("old", "gpu-0", "6Gi", podA)
	require.NoError(t, n.prepare(old))
	n.memoryLimits = limits
	n.setUsed(podA, 8*gib)

	n.reconcile()
	require.NoError(t, n.prepare(old))
	require.Equal(t, uint64(memlimit.NoLimit), n.limit(podA))

	// It can be lent memory, and the memory of its claim is accounted for.
	n.startPod(podB)
	require.NoError(t, n.prepare(newLoan("loan", "18Gi", podB, podA)))
	n.reconcile()
	require.Equal(t, uint64(memlimit.NoLimit), n.limit(podA))
	require.NoError(t, n.unprepare("loan"))
	require.Equal(t, uint64(memlimit.NoLimit), n.limit(podA))
	require.ErrorContains(t, n.prepare(newMemoryClaim("new", "gpu-0", "19Gi", podB)), "not enough GPU memory")
	require.NoError(t, n.unprepare("old"))
}

func TestLending(t *testing.T) {
	n := newLimitsTest(t)
	n.startPod(podA)
	n.startPod(podB)
	require.NoError(t, n.prepare(newMemoryClaim("view", "gpu-0-view", "", podA)))
	loan := newLoan("loan", "6Gi", podB, podA)
	require.NoError(t, n.prepare(loan))
	require.Equal(t, 6*gib, n.limit(podA))
	require.Zero(t, n.limit(podB), "whoever lends memory cannot use it")
	require.NoError(t, n.memoryLimits.claims.GetIndexer().Add(loan))

	// The pod that lent the memory is gone, but the memory is still in use.
	n.stopPod(podB)
	n.setUsed(podA, 4*gib)
	require.ErrorContains(t, n.unprepare("loan"), "still in use")
	require.Equal(t, 4*gib, n.limit(podA), "the borrower must not get more")
	require.Equal(t, []string{"loan", "view"}, n.preparedClaims())
	n.startPod(podC)
	require.ErrorContains(t, n.prepare(newMemoryClaim("new", "gpu-0", "19Gi", podC)), "not enough GPU memory")

	n.setUsed(podA, 1*gib)
	n.reconcile()
	require.Equal(t, 1*gib, n.limit(podA), "freed memory is taken back in the background")

	n.setUsed(podA, 0)
	require.NoError(t, n.unprepare("loan"))
	require.Zero(t, n.limit(podA))
	require.NoError(t, n.prepare(newMemoryClaim("new", "gpu-0", "19Gi", podC)))
}

func TestLendingAgainAfterWithdrawal(t *testing.T) {
	n := newLimitsTest(t)
	n.startPod(podA)
	n.startPod(podB)
	require.NoError(t, n.prepare(newMemoryClaim("view", "gpu-0-view", "", podA)))
	require.NoError(t, n.prepare(newLoan("loan", "6Gi", podB, podA)))
	n.setUsed(podA, 4*gib)
	require.Error(t, n.unprepare("loan"))
	require.NoError(t, n.prepare(newLoan("loan", "6Gi", podB, podA)))
	n.reconcile()
	require.Equal(t, 6*gib, n.limit(podA))
}

// This happens when the pod is deleted by force. Its containers may still run.
func TestWithdrawFromPodMissingInClaim(t *testing.T) {
	n := newLimitsTest(t)
	n.startPod(podA)
	n.startPod(podB)
	require.NoError(t, n.prepare(newMemoryClaim("view", "gpu-0-view", "", podA)))
	require.NoError(t, n.prepare(newLoan("loan", "6Gi", podB, podA)))
	require.NoError(t, n.memoryLimits.claims.GetIndexer().Add(newMemoryClaim("view", "gpu-0-view", "")))
	n.setUsed(podA, 5*gib)

	require.ErrorContains(t, n.unprepare("loan"), "still in use")
	require.Equal(t, 5*gib, n.limit(podA))
	n.setUsed(podA, 0)
	require.NoError(t, n.unprepare("loan"))
	require.Zero(t, n.limit(podA))
}

func TestLendingToFinishedPod(t *testing.T) {
	n := newLimitsTest(t)
	n.startPod(podA)
	n.startPod(podB)
	require.NoError(t, n.prepare(newMemoryClaim("view", "gpu-0-view", "", podA)))
	require.NoError(t, n.prepare(newLoan("loan", "6Gi", podB, podA)))
	n.stopPod(podA)
	require.NoError(t, n.unprepare("view"))
	require.NoError(t, n.unprepare("loan"))
}

func TestLendingRefused(t *testing.T) {
	n := newLimitsTest(t)
	n.startPod(podA)
	n.startPod(podB)
	require.NoError(t, n.prepare(newMemoryClaim("view", "gpu-0-view", "", podA)))
	refused := func(claim *resourceapi.ResourceClaim, message string) {
		t.Helper()
		require.ErrorContains(t, n.prepare(claim), message)
		require.Equal(t, []string{"view"}, n.preparedClaims())
		require.Zero(t, n.limit(podA))
	}

	other := newLoan("loan", "6Gi", podB, podA)
	other.Namespace = "test"
	refused(other, "claims in namespace test may not lend GPU memory")

	refused(newLoan("loan", "6Gi", podB, podC), "pod has no cgroup on this node")
	n.startPod(podC)
	refused(newLoan("loan", "6Gi", podB, podC), "the pod has no claim for this GPU")

	view := newLoan("loan", "", podB, podA)
	view.Status.Allocation.Devices.Results[0].Device = "gpu-0-view"
	refused(view, "the claim does not account for any")

	admin := newLoan("loan", "6Gi", podB, podA)
	admin.Status.Allocation.Devices.Results[0].AdminAccess = ptr.To(true)
	refused(admin, "the claim does not account for any")

	unused := newLoan("loan", "6Gi", podB, podA)
	unused.Status.Allocation.Devices.Config[0].Requests = []string{"other"}
	refused(unused, "the configuration does not apply to any allocated GPU")

	n.allocatable["gpu-0-mig"] = &AllocatableDevice{Mig: &MigDeviceInfo{UUID: "MIG-a", parent: n.allocatable["gpu-0"].Gpu}}
	mig := newLoan("loan", "6Gi", podB, podA)
	mig.Status.Allocation.Devices.Results[0].Device = "gpu-0-mig"
	mig.Status.Allocation.Devices.Config[0].Requests = nil
	refused(mig, "the configuration does not apply to any allocated GPU")

	refused(newLoan("loan", "25Gi", podB, podA), "not enough GPU memory")

	n.memoryLimits.ledgerNamespace = ""
	noNamespace := newLoan("loan", "6Gi", podB, podA)
	noNamespace.Namespace = ""
	refused(noNamespace, "may not lend GPU memory")

	n.memoryLimits = nil
	require.ErrorContains(t, n.prepare(newLoan("loan", "6Gi", podB, podA)), "requires the feature gate GPUMemoryLimits")
}

// Memory may already be lent when the preparation of a claim is interrupted.
func TestInterruptedPreparation(t *testing.T) {
	n := newLimitsTest(t)
	for _, pod := range []string{podA, podB, podC} {
		n.startPod(pod)
	}
	require.NoError(t, n.prepare(newMemoryClaim("view", "gpu-0-view", "", podA)))
	loan := newLoan("loan", "20Gi", podB, podA)
	require.NoError(t, n.prepare(loan))
	require.NoError(t, n.updateCheckpoint(func(checkpoint *Checkpoint) {
		checkpoint.V2.PreparedClaims["loan"] = PreparedClaim{CheckpointState: ClaimCheckpointStatePrepareStarted, Status: loan.Status}
	}))
	n.setUsed(podA, 1*gib)

	require.ErrorContains(t, n.prepare(newMemoryClaim("new", "gpu-0", "5Gi", podC)), "not enough GPU memory")
	n.reconcile()
	require.Equal(t, 1*gib, n.limit(podA))
	require.NoError(t, n.prepare(loan), "trying again must not count the claim twice")
	require.Equal(t, 20*gib, n.limit(podA))

	require.NoError(t, n.updateCheckpoint(func(checkpoint *Checkpoint) {
		checkpoint.V2.PreparedClaims["loan"] = PreparedClaim{CheckpointState: ClaimCheckpointStatePrepareStarted, Status: loan.Status}
	}))
	require.ErrorContains(t, n.unprepare("loan"), "still in use")
	n.setUsed(podA, 0)
	require.NoError(t, n.unprepare("loan"))
	require.Zero(t, n.limit(podA))
	require.NotContains(t, n.preparedClaims(), "loan")
}

func TestAbandonedClaims(t *testing.T) {
	n := newLimitsTest(t)
	n.startPod(podA)
	require.NoError(t, n.prepare(newMemoryClaim("gone", "gpu-0", "20Gi", podA)))
	n.startPod(podB)
	next := newMemoryClaim("next", "gpu-0", "20Gi", podB)
	require.ErrorContains(t, n.prepare(next), "claims: gone, next", "its pod is still here")

	n.stopPod(podA)
	claim := newMemoryClaim("gone", "gpu-0", "20Gi", podA)
	require.NoError(t, n.memoryLimits.claims.GetIndexer().Add(claim))
	require.ErrorContains(t, n.prepare(next), "claims: gone, next", "the claim still exists")
	require.NoError(t, n.memoryLimits.claims.GetIndexer().Delete(claim))
	require.NoError(t, n.prepare(next))

	// A borrower may still use the memory when everything else is gone.
	n = newLimitsTest(t)
	n.startPod(podA)
	n.startPod(podB)
	require.NoError(t, n.prepare(newMemoryClaim("view", "gpu-0-view", "", podA)))
	require.NoError(t, n.prepare(newLoan("loan", "20Gi", podB, podA)))
	n.stopPod(podB)
	n.startPod(podC)
	require.ErrorContains(t, n.prepare(newMemoryClaim("next", "gpu-0", "20Gi", podC)), "claims: loan, next")
	n.reconcile()
	require.Zero(t, n.limit(podA))
}

// The kubelet does not ask to prepare a claim again for another pod.
func TestEnforceSharedClaim(t *testing.T) {
	n := newLimitsTest(t)
	n.startPod(podA)
	require.NoError(t, n.prepare(newMemoryClaim("shared", "gpu-0", "6Gi", podA)))
	n.startPod(podB)
	require.NoError(t, n.memoryLimits.claims.GetIndexer().Add(newMemoryClaim("shared", "gpu-0", "6Gi", podA, podB)))
	// A new claim of the same name is not the one that was prepared.
	other := newMemoryClaim("other", "gpu-0", "6Gi")
	other.Name = "shared"
	other.Namespace = "elsewhere"
	require.NoError(t, n.memoryLimits.claims.GetIndexer().Add(other))

	grants, err := n.ReconcileMemoryLimits()
	require.NoError(t, err)
	require.Equal(t, 6*gib, n.limit(podA))
	require.Equal(t, 6*gib, n.limit(podB))
	require.Equal(t, []memlimit.Grant{{
		ClaimUID: "shared",
		GPU:      memlimit.GPU{UUID: "GPU-a", MemoryBytes: 24 * gib},
		Pods:     []memlimit.Pod{{Namespace: "test", Name: "pod-a", UID: podA}, {Namespace: "test", Name: "pod-b", UID: podB}},
		Bytes:    6 * gib,
		Enforced: true,
	}}, grants)
}

func TestEnforceAfterReboot(t *testing.T) {
	n := newLimitsTest(t)
	n.startPod(podA)
	n.startPod(podB)
	view, loan := newMemoryClaim("view", "gpu-0-view", "", podA), newLoan("loan", "6Gi", podB, podA)
	require.NoError(t, n.prepare(view))
	require.NoError(t, n.prepare(loan))

	clear(n.driver.limits)
	require.NoError(t, n.prepare(view))
	require.Equal(t, 6*gib, n.limit(podA))
	require.NoError(t, n.prepare(loan))
	require.Zero(t, n.limit(podB))
}

func TestEnforceWithoutSupport(t *testing.T) {
	n := newLimitsTest(t)
	require.Empty(t, n.AdvertisedDevices(), "it is not known yet whether limits are supported")
	n.reconcile()
	require.Len(t, n.AdvertisedDevices(), 4)
	n.startPod(podA)
	n.startPod(podB)
	require.NoError(t, n.prepare(newMemoryClaim("a", "gpu-0", "6Gi", podA)))

	// NVML fails while the NVIDIA driver is being replaced.
	n.driver.err = nvml.ERROR_LIB_RM_VERSION_MISMATCH
	_, err := n.ReconcileMemoryLimits()
	require.ErrorIs(t, err, nvml.ERROR_LIB_RM_VERSION_MISMATCH)
	require.Len(t, n.AdvertisedDevices(), 4)
	require.ErrorContains(t, n.prepare(newMemoryClaim("b", "gpu-0", "6Gi", podB)), "GPU memory limits cannot be enforced on this node")
	require.Len(t, n.AdvertisedDevices(), 4, "this says nothing about whether limits are supported")

	n.driver.err = memlimit.ErrNotSupported
	grants, err := n.ReconcileMemoryLimits()
	require.ErrorIs(t, err, memlimit.ErrNotSupported)
	require.Len(t, grants, 1)
	require.Empty(t, n.AdvertisedDevices())
	require.ErrorIs(t, n.prepare(newMemoryClaim("b", "gpu-0", "6Gi", podB)), memlimit.ErrNotSupported)
	require.NoError(t, n.unprepare("a"), "pods must be able to terminate")

	n.driver.err = nil
	n.reconcile()
	require.Len(t, n.AdvertisedDevices(), 4)
	require.NoError(t, n.prepare(newMemoryClaim("b", "gpu-0", "6Gi", podB)))
}

func TestEnforceNextToLostGpu(t *testing.T) {
	n := newLimitsTest(t)
	n.reconcile()
	n.driver.lostGpu = "GPU-b"
	n.startPod(podA)
	n.startPod(podB)
	require.NoError(t, n.prepare(newMemoryClaim("a", "gpu-0", "6Gi", podA)))
	require.Equal(t, 6*gib, n.limit(podA))
	require.ErrorIs(t, n.prepare(newMemoryClaim("b", "gpu-1", "6Gi", podB)), nvml.ERROR_GPU_IS_LOST)

	// One GPU says nothing about the others.
	n.memoryLimits.supported.Store(false)
	require.NoError(t, n.prepare(newMemoryClaim("c", "gpu-0", "6Gi", podB)))
	require.Empty(t, n.AdvertisedDevices())
}

func TestWithdrawWithoutSupport(t *testing.T) {
	n := newLimitsTest(t)
	n.startPod(podA)
	n.startPod(podB)
	require.NoError(t, n.prepare(newMemoryClaim("view", "gpu-0-view", "", podA)))
	require.NoError(t, n.prepare(newLoan("loan", "6Gi", podB, podA)))
	n.driver.err = nvml.ERROR_LIB_RM_VERSION_MISMATCH
	require.ErrorIs(t, n.unprepare("loan"), nvml.ERROR_LIB_RM_VERSION_MISMATCH)
	n.driver.err = memlimit.ErrNotSupported
	require.NoError(t, n.unprepare("loan"))
}

func TestLogOnly(t *testing.T) {
	n := newLimitsTest(t)
	n.startPod(podA)
	require.NoError(t, n.prepare(newMemoryClaim("a", "gpu-0", "6Gi", podA)))

	// Going back to logging lifts limits, once.
	n.memoryLimits.enforce = false
	n.reconcile()
	require.Equal(t, uint64(memlimit.NoLimit), n.limit(podA))
	n.driver.limits["pod"+podA+" GPU-a"] = 5
	n.reconcile()
	require.Equal(t, uint64(5), n.limit(podA))
	delete(n.driver.limits, "pod"+podA+" GPU-a")

	// Too much memory is not a reason to refuse a claim, and nothing is limited.
	n.startPod(podB)
	require.NoError(t, n.prepare(newMemoryClaim("b", "gpu-0", "20Gi", podB)))
	require.NoError(t, n.prepare(newLoan("loan", "1Gi", podB, podA)))
	n.driver.err = memlimit.ErrNotSupported
	n.reconcile()
	require.Len(t, n.AdvertisedDevices(), 4)
	require.NoError(t, n.unprepare("loan"))
	require.Empty(t, n.driver.limits)

	// These pods were started without limits.
	n.driver.err = nil
	n.memoryLimits.enforce = true
	n.reconcile()
	require.Empty(t, n.driver.limits)
}

func TestEnforcedClaimsFile(t *testing.T) {
	n := newLimitsTest(t)
	n.startPod(podA)
	require.NoError(t, n.prepare(newMemoryClaim("a", "gpu-0", "6Gi", podA)))

	// An older version unprepares the claim, and does not know about the file.
	require.NoError(t, n.createCheckpoint(&Checkpoint{}))
	n.reconcile()
	enforced, err := n.memoryLimits.loadEnforcedClaims()
	require.NoError(t, err)
	require.Empty(t, enforced)

	require.NoError(t, n.prepare(newMemoryClaim("a", "gpu-0", "6Gi", podA)))
	require.NoError(t, os.WriteFile(n.memoryLimits.enforcedClaimsPath, []byte("{"), 0o600))
	require.NoError(t, n.unprepare("a"), "pods must be able to terminate")
}

func TestMemoryLimitsMode(t *testing.T) {
	label := ""
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		require.Equal(t, "/api/v1/nodes/node-a", r.URL.Path)
		if label == "unavailable" {
			w.WriteHeader(http.StatusServiceUnavailable)
			return
		}
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{"kind": "Node", "apiVersion": "v1", "metadata": {"name": "node-a", "labels": {` + label + `}}}`))
	}))
	defer server.Close()
	client := kubernetes.NewForConfigOrDie(&rest.Config{Host: server.URL})

	for _, tc := range []struct {
		mode, label string
		enforce     bool
	}{
		{MemoryLimitsModeLog, "", false},
		{MemoryLimitsModeEnforce, "", true},
		{MemoryLimitsModeLog, `"resource.nvidia.com/gpu-memory-limits-mode": "Enforce"`, true},
		{MemoryLimitsModeEnforce, `"resource.nvidia.com/gpu-memory-limits-mode": "Log"`, false},
		{MemoryLimitsModeEnforce, `"resource.nvidia.com/gpu-memory-limits-mode": "log"`, true},
	} {
		label = tc.label
		config := &Config{
			flags:      &Flags{nodeName: "node-a", memoryLimitsMode: tc.mode, kubeletPluginsDirectoryPath: t.TempDir()},
			clientsets: pkgflags.ClientSets{Core: client},
		}
		limits, err := newMemoryLimits(t.Context(), config, nil, nil)
		require.NoError(t, err)
		require.Equal(t, tc.enforce, limits.enforce, "%+v", tc)

		label = "unavailable"
		_, err = newMemoryLimits(t.Context(), config, nil, nil)
		require.Error(t, err, "the mode of the node must not be guessed")
	}
}
