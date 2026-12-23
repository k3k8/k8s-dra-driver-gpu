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
	"encoding/json"
	"errors"
	"fmt"
	"maps"
	"os"
	"path/filepath"
	"slices"
	"sync/atomic"
	"time"

	resourceapi "k8s.io/api/resource/v1"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/runtime"
	"k8s.io/apimachinery/pkg/util/wait"
	"k8s.io/apimachinery/pkg/watch"
	"k8s.io/client-go/tools/cache"
	"k8s.io/klog/v2"

	"github.com/NVIDIA/go-nvml/pkg/nvml"
	draclient "k8s.io/dynamic-resource-allocation/client"

	configapi "github.com/NVIDIA/k8s-dra-driver-gpu/api/nvidia.com/resource/v1beta1"
	"github.com/NVIDIA/k8s-dra-driver-gpu/internal/memlimit"
	"github.com/NVIDIA/k8s-dra-driver-gpu/pkg/flock"
)

const (
	// MemoryLimitsModeLabel is a label of nodes that overrides the mode. The
	// plugin needs to be restarted to apply a change.
	MemoryLimitsModeLabel = "resource.nvidia.com/gpu-memory-limits-mode"
	// MemoryLimitsModeLog only logs which pods use more memory than they may.
	MemoryLimitsModeLog = "Log"
	// MemoryLimitsModeEnforce also keeps them from doing so.
	MemoryLimitsModeEnforce = "Enforce"

	enforcedClaimsFileName = "memory-limits.json"
	claimUIDIndex          = "uid"
)

// WithLimits implements [memlimit.Driver].
func (l deviceLib) WithLimits(fn func(memlimit.Limits) error) error {
	if err := l.Init(); err != nil {
		return err
	}
	defer l.alwaysShutdown()

	// Calling a function that the installed library does not have would crash
	// this process.
	for _, symbol := range []string{"nvmlDeviceGetMemoryLimits_v1", "nvmlDeviceSetMemoryLimits_v1"} {
		if err := l.nvmllib.Extensions().LookupSymbol(symbol); err != nil {
			return fmt.Errorf("%w by the installed NVIDIA driver: %w", memlimit.ErrNotSupported, err)
		}
	}
	return fn(nvmlLimits{l.nvmllib})
}

type nvmlLimits struct {
	nvmllib nvml.Interface
}

func (l nvmlLimits) Get(gpuUUID string, cgroup string) (memlimit.Usage, error) {
	device, ret := l.nvmllib.DeviceGetHandleByUUID(gpuUUID)
	if ret != nvml.SUCCESS {
		return memlimit.Usage{}, fmt.Errorf("error getting GPU: %w", nvmlLimitsError(ret))
	}
	limits, ret := device.GetMemoryLimits_v1(cgroup)
	switch ret {
	case nvml.SUCCESS:
		return memlimit.Usage{UsedBytes: limits.CurrentUsed, LimitBytes: limits.HardLimit}, nil
	case nvml.ERROR_NOT_FOUND:
		return memlimit.Usage{LimitBytes: memlimit.NoLimit}, nil
	}
	return memlimit.Usage{}, fmt.Errorf("error getting memory limits of cgroup %s: %w", cgroup, nvmlLimitsError(ret))
}

func (l nvmlLimits) Set(gpuUUID string, cgroup string, limitBytes uint64) error {
	device, ret := l.nvmllib.DeviceGetHandleByUUID(gpuUUID)
	if ret != nvml.SUCCESS {
		return fmt.Errorf("error getting GPU: %w", nvmlLimitsError(ret))
	}
	// The soft limit protects memory from others. It stays unused, because
	// protected memory would be missing for the graphics of the host.
	switch ret := device.SetMemoryLimits_v1(cgroup, 0, limitBytes); ret {
	case nvml.SUCCESS:
		return nil
	case nvml.ERROR_INVALID_ARGUMENT:
		return fmt.Errorf("%w: %w", memlimit.ErrRefused, ret)
	default:
		return fmt.Errorf("error setting memory limit of cgroup %s: %w", cgroup, nvmlLimitsError(ret))
	}
}

func nvmlLimitsError(ret nvml.Return) error {
	if ret == nvml.ERROR_NOT_SUPPORTED || ret == nvml.ERROR_FUNCTION_NOT_FOUND {
		return fmt.Errorf("%w: %w", memlimit.ErrNotSupported, ret)
	}
	return ret
}

// newClaimInformer returns an informer for all claims, indexed by their UID.
func newClaimInformer(client *draclient.Client) cache.SharedIndexInformer {
	claims := client.ResourceClaims(metav1.NamespaceAll)
	return cache.NewSharedIndexInformer(
		&cache.ListWatch{
			ListWithContextFunc: func(ctx context.Context, options metav1.ListOptions) (runtime.Object, error) {
				return claims.List(ctx, options)
			},
			WatchFuncWithContext: func(ctx context.Context, options metav1.ListOptions) (watch.Interface, error) {
				return claims.Watch(ctx, options)
			},
		},
		&resourceapi.ResourceClaim{},
		0,
		cache.Indexers{claimUIDIndex: func(obj any) ([]string, error) {
			claim, ok := obj.(*resourceapi.ResourceClaim)
			if !ok {
				return nil, fmt.Errorf("unexpected type: %T", obj)
			}
			return []string{string(claim.UID)}, nil
		}},
	)
}

// memoryLimits holds the settings and the state of GPU memory limits.
type memoryLimits struct {
	driver     memlimit.Driver
	cgroupRoot string
	// enforce is false if limits are only logged.
	enforce bool
	// supported is false until the NVIDIA driver is known to support limits.
	supported atomic.Bool
	// ledgerNamespace is the only namespace whose claims may lend memory.
	ledgerNamespace string
	// claims are all claims in the cluster.
	claims cache.SharedIndexInformer
	// enforcedClaimsPath is a file next to the checkpoint. The format of the
	// checkpoint itself cannot be extended: older versions of this plugin verify
	// a checksum over all fields they know.
	enforcedClaimsPath string
}

// enforcedClaims are the claims that were prepared while limits were enforced, by
// their UID. Pods with any other claim were started without limits.
type enforcedClaims map[string]enforcedClaim

type enforcedClaim struct {
	// Withdrawn is set as soon as the claim was asked to be unprepared, which may
	// have to wait until its memory is no longer in use.
	Withdrawn bool `json:"withdrawn,omitempty"`
}

func validMemoryLimitsMode(mode string) bool {
	return mode == MemoryLimitsModeLog || mode == MemoryLimitsModeEnforce
}

func newMemoryLimits(ctx context.Context, config *Config, driver memlimit.Driver) (*memoryLimits, error) {
	// Falling back to the common mode upon an error would lift the limits of a
	// node that is meant to enforce them.
	node, err := config.clientsets.Core.CoreV1().Nodes().Get(ctx, config.flags.nodeName, metav1.GetOptions{})
	if err != nil {
		return nil, fmt.Errorf("error getting node %s: %w", config.flags.nodeName, err)
	}
	mode := config.flags.memoryLimitsMode
	if label, ok := node.Labels[MemoryLimitsModeLabel]; ok {
		if validMemoryLimitsMode(label) {
			mode = label
		} else {
			klog.Errorf("Ignoring label %s of node %s, it must be %s or %s: %q", MemoryLimitsModeLabel, node.Name, MemoryLimitsModeLog, MemoryLimitsModeEnforce, label)
		}
	}
	klog.Infof("GPU memory limits: mode is %s", mode)

	return &memoryLimits{
		driver:             driver,
		cgroupRoot:         memlimit.DefaultCgroupRoot,
		enforce:            mode == MemoryLimitsModeEnforce,
		ledgerNamespace:    config.flags.ledgerNamespace,
		claims:             newClaimInformer(config.clientsets.Resource),
		enforcedClaimsPath: filepath.Join(config.DriverPluginPath(), enforcedClaimsFileName),
	}, nil
}

// enforced returns true if pods cannot use more memory than they may.
func (m *memoryLimits) enforced() bool {
	return m != nil && m.enforce
}

// usable returns false if limits are to be enforced, but cannot be. No pod must be
// scheduled to the GPUs of this node then.
//
// The plugin keeps running in this case. Otherwise, the kubelet could not
// unprepare claims, and pods that are already running could not terminate.
func (m *memoryLimits) usable() bool {
	return !m.enforced() || m.supported.Load()
}

func (m *memoryLimits) loadEnforcedClaims() (enforcedClaims, error) {
	data, err := os.ReadFile(m.enforcedClaimsPath)
	if errors.Is(err, os.ErrNotExist) {
		return enforcedClaims{}, nil
	}
	if err != nil {
		return nil, fmt.Errorf("error reading claims with GPU memory limits: %w", err)
	}
	claims := enforcedClaims{}
	if err := json.Unmarshal(data, &claims); err != nil {
		// Failing would keep all pods on this node from terminating.
		klog.Errorf("GPU memory limits: starting over, the limits of pods that are already running will not be changed anymore: error reading %s: %v", m.enforcedClaimsPath, err)
		return enforcedClaims{}, nil
	}
	return claims, nil
}

func (m *memoryLimits) saveEnforcedClaims(claims enforcedClaims) error {
	data, err := json.Marshal(claims)
	if err != nil {
		return fmt.Errorf("error saving claims with GPU memory limits: %w", err)
	}
	if err := writeFileAtomically(m.enforcedClaimsPath, data); err != nil {
		return fmt.Errorf("error saving claims with GPU memory limits: %w", err)
	}
	return nil
}

// updateEnforcedClaims saves the claims if f changed them.
func (m *memoryLimits) updateEnforcedClaims(f func(enforcedClaims)) error {
	claims, err := m.loadEnforcedClaims()
	if err != nil {
		return err
	}
	before := maps.Clone(claims)
	f(claims)
	if maps.Equal(before, claims) {
		return nil
	}
	return m.saveEnforcedClaims(claims)
}

func writeFileAtomically(path string, data []byte) error {
	file, err := os.CreateTemp(filepath.Dir(path), filepath.Base(path)+".tmp-")
	if err != nil {
		return err
	}
	defer os.Remove(file.Name())
	_, err = file.Write(data)
	err = errors.Join(err, file.Sync(), file.Close())
	if err != nil {
		return err
	}
	return os.Rename(file.Name(), path)
}

// checkMemoryLimitsSupport finds out whether the NVIDIA driver supports limits for
// all GPUs of this node.
func (s *DeviceState) checkMemoryLimitsSupport() error {
	var uuids []string
	for _, allocatable := range s.allocatable {
		if allocatable.Type() == GpuDeviceType {
			uuids = append(uuids, allocatable.Gpu.UUID)
		}
	}
	slices.Sort(uuids)

	if err := s.memoryLimits.checkSupport(uuids); err != nil {
		return err
	}
	s.memoryLimits.supported.Store(true)
	return nil
}

// checkSupport returns an error if limits cannot be enforced for some of the GPUs.
//
// Only a lack of support changes [memoryLimits.supported]. Other errors may be
// temporary: NVML also fails while the NVIDIA driver is being replaced.
func (m *memoryLimits) checkSupport(gpuUUIDs []string) error {
	err := memlimit.CheckSupport(m.driver, m.cgroupRoot, gpuUUIDs)
	if errors.Is(err, memlimit.ErrNotSupported) {
		m.supported.Store(false)
	}
	return err
}

// memoryGrants returns the grants given by one claim.
func (s *DeviceState) memoryGrants(claimUID string, namespace string, status *resourceapi.ResourceClaimStatus) ([]memlimit.Grant, error) {
	if status.Allocation == nil {
		return nil, nil
	}
	// Unknown fields are refused when the claim is prepared.
	configs, err := GetOpaqueDeviceConfigs(configapi.NonstrictDecoder, DriverName, status.Allocation.Devices.Config)
	if err != nil {
		return nil, fmt.Errorf("error getting opaque device configs: %w", err)
	}
	return memlimit.Grants(claimUID, namespace, status, DriverName, s.memoryLimitedGpu, func(request string) string {
		if gpuConfig := gpuConfigFor(configs, request); gpuConfig != nil && gpuConfig.LendTo != nil {
			return string(gpuConfig.LendTo.PodUID)
		}
		return ""
	}), nil
}

func (s *DeviceState) memoryLimitedGpu(device string) (memlimit.GPU, bool) {
	allocatable, ok := s.getAllocatable(device)
	if !ok || allocatable.Type() != GpuDeviceType {
		// The NVIDIA driver does not support limits for MIG devices.
		return memlimit.GPU{}, false
	}
	return memlimit.GPU{UUID: allocatable.Gpu.UUID, MemoryBytes: allocatable.Gpu.memoryBytes}, true
}

// gpuConfigFor returns the config that applies to a GPU allocated for `request`,
// in line with prepareDevices().
func gpuConfigFor(configs []*OpaqueDeviceConfig, request string) *configapi.GpuConfig {
	for _, c := range slices.Backward(configs) {
		gpuConfig, ok := c.Config.(*configapi.GpuConfig)
		if ok && (len(c.Requests) == 0 || slices.Contains(c.Requests, request)) {
			return gpuConfig
		}
	}
	return nil
}

// preparedMemoryGrants returns the grants given by all claims on this node, except
// for the claim `exclude`.
//
// This includes claims whose preparation did not complete: memory may already be
// lent by then. Such claims are only accounted for.
func (s *DeviceState) preparedMemoryGrants(checkpoint *Checkpoint, exclude string) ([]memlimit.Grant, error) {
	enforced, err := s.memoryLimits.loadEnforcedClaims()
	if err != nil {
		return nil, err
	}

	var grants []memlimit.Grant
	for _, claimUID := range slices.Sorted(maps.Keys(checkpoint.V2.PreparedClaims)) {
		if claimUID == exclude {
			continue
		}
		prepared := checkpoint.V2.PreparedClaims[claimUID]
		status := prepared.Status

		// The kubelet does not ask to prepare a claim again when another pod
		// starts to use it, so the checkpoint may not know all of them. The
		// claim may in turn not list a pod anymore that was deleted by force, and
		// whose containers are still running.
		namespace := ""
		claim, err := s.memoryLimits.getClaim(claimUID)
		if err != nil {
			return nil, err
		}
		if claim != nil {
			namespace = claim.Namespace
			status.ReservedFor = mergeConsumers(status.ReservedFor, claim.Status.ReservedFor)
		}
		abandoned := claim == nil && s.memoryLimits.isAbandoned(status.ReservedFor)

		claimGrants, err := s.memoryGrants(claimUID, namespace, &status)
		if err != nil {
			// The version of this plugin that prepared it did not mind. One such
			// claim must not keep others from being prepared.
			klog.V(4).Infof("GPU memory limits: ignoring claim %s: %v", claimUID, err)
			continue
		}
		state, isEnforced := enforced[claimUID]
		for _, grant := range claimGrants {
			if abandoned && s.memoryLimits.isGone(grant.Borrower) {
				klog.V(4).Infof("GPU memory limits: not accounting for claim %s: neither the claim nor its pods exist anymore", claimUID)
				continue
			}
			grant.Enforced = isEnforced
			grant.Withdrawn = abandoned || state.Withdrawn || prepared.CheckpointState != ClaimCheckpointStatePrepareCompleted
			grants = append(grants, grant)
		}
	}
	return grants, nil
}

func mergeConsumers(a []resourceapi.ResourceClaimConsumerReference, b []resourceapi.ResourceClaimConsumerReference) []resourceapi.ResourceClaimConsumerReference {
	merged := slices.Clone(a)
	for _, consumer := range b {
		if !slices.ContainsFunc(merged, func(other resourceapi.ResourceClaimConsumerReference) bool { return other.UID == consumer.UID }) {
			merged = append(merged, consumer)
		}
	}
	return merged
}

func (m *memoryLimits) getClaim(uid string) (*resourceapi.ResourceClaim, error) {
	objs, err := m.claims.GetIndexer().ByIndex(claimUIDIndex, uid)
	if err != nil {
		return nil, fmt.Errorf("unable to look up claim %s: %w", uid, err)
	}
	for _, obj := range objs {
		if claim, ok := obj.(*resourceapi.ResourceClaim); ok {
			return claim, nil
		}
	}
	return nil, nil
}

// isAbandoned returns true for claims that do not exist in the cluster if none of
// their pods is on this node anymore. The kubelet may never ask to unprepare them.
//
// A claim that was just created may not be known yet, but then its pod is here.
func (m *memoryLimits) isAbandoned(consumers []resourceapi.ResourceClaimConsumerReference) bool {
	return m.claims.HasSynced() && !slices.ContainsFunc(consumers, func(consumer resourceapi.ResourceClaimConsumerReference) bool {
		return !m.isGone(string(consumer.UID))
	})
}

// isGone returns true if the pod is not on this node, or if podUID is empty.
func (m *memoryLimits) isGone(podUID string) bool {
	if podUID == "" {
		return true
	}
	_, err := memlimit.PodCgroup(m.cgroupRoot, podUID)
	return errors.Is(err, memlimit.ErrNoPodCgroup)
}

// admitMemory decides whether a claim can be prepared, before anything is changed.
func (s *DeviceState) admitMemory(checkpoint *Checkpoint, claim *resourceapi.ResourceClaim) error {
	m := s.memoryLimits
	if m == nil || claim.Status.Allocation == nil {
		return nil
	}
	claimUID := string(claim.UID)

	grants, err := s.memoryGrants(claimUID, claim.Namespace, &claim.Status)
	if err != nil {
		return err
	}
	if m.enforce && len(grants) > 0 {
		// Another GPU of this node may be broken.
		var uuids []string
		for _, grant := range grants {
			uuids = append(uuids, grant.GPU.UUID)
		}
		if err := m.checkSupport(uuids); err != nil {
			return fmt.Errorf("GPU memory limits cannot be enforced on this node: %w", err)
		}
	}
	existing, err := s.preparedMemoryGrants(checkpoint, claimUID)
	if err != nil {
		return err
	}
	if err := s.checkLending(claim, grants, existing); err != nil {
		return err
	}

	if err := memlimit.CheckOvercommit(existing, grants); err != nil {
		if m.enforce {
			return fmt.Errorf("not enough GPU memory: %w", err)
		}
		klog.Warningf("GPU memory limits (log only): claim %s/%s: %v", claim.Namespace, claim.Name, err)
	}
	if !m.enforce || len(grants) == 0 {
		return nil
	}
	return m.updateEnforcedClaims(func(claims enforcedClaims) { claims[claimUID] = enforcedClaim{} })
}

// checkLending refuses to lend memory on behalf of someone who may not do so, or to
// a pod that would not be able to use it.
func (s *DeviceState) checkLending(claim *resourceapi.ResourceClaim, grants []memlimit.Grant, existing []memlimit.Grant) error {
	configs, err := GetOpaqueDeviceConfigs(configapi.StrictDecoder, DriverName, claim.Status.Allocation.Devices.Config)
	if err != nil {
		return fmt.Errorf("error getting opaque device configs: %w", err)
	}
	for _, c := range configs {
		gpuConfig, ok := c.Config.(*configapi.GpuConfig)
		if !ok || gpuConfig.LendTo == nil {
			continue
		}
		if s.memoryLimits.ledgerNamespace == "" || claim.Namespace != s.memoryLimits.ledgerNamespace {
			return fmt.Errorf("claims in namespace %s may not lend GPU memory to other pods", claim.Namespace)
		}
		if !slices.ContainsFunc(claim.Status.Allocation.Devices.Results, func(result resourceapi.DeviceRequestAllocationResult) bool {
			_, isGpu := s.memoryLimitedGpu(result.Device)
			return result.Driver == DriverName && isGpu && gpuConfigFor(configs, result.Request) == gpuConfig
		}) {
			return fmt.Errorf("cannot lend GPU memory to pod %s: the configuration does not apply to any allocated GPU", gpuConfig.LendTo.PodUID)
		}
	}

	for _, grant := range grants {
		if grant.Borrower == "" {
			continue
		}
		if grant.Bytes == 0 || grant.Unlimited {
			return fmt.Errorf("cannot lend memory of GPU %s: the claim does not account for any", grant.GPU.UUID)
		}
		if _, err := memlimit.PodCgroup(s.memoryLimits.cgroupRoot, grant.Borrower); err != nil {
			return fmt.Errorf("cannot lend memory of GPU %s: %w", grant.GPU.UUID, err)
		}
		if !slices.ContainsFunc(existing, func(other memlimit.Grant) bool {
			return other.GPU.UUID == grant.GPU.UUID && slices.ContainsFunc(other.Pods, func(pod memlimit.Pod) bool { return pod.UID == grant.Borrower })
		}) {
			return fmt.Errorf("cannot lend memory of GPU %s to pod %s: the pod has no claim for this GPU", grant.GPU.UUID, grant.Borrower)
		}
	}
	return nil
}

// grantMemory sets the limits that result from preparing a claim. The containers of
// its pods are only started afterwards.
func (s *DeviceState) grantMemory(checkpoint *Checkpoint, claim *resourceapi.ResourceClaim) error {
	m := s.memoryLimits
	if !m.enforced() {
		return nil
	}
	claimUID := string(claim.UID)

	grants, err := s.memoryGrants(claimUID, claim.Namespace, &claim.Status)
	if err != nil {
		return err
	}
	if len(grants) == 0 {
		return nil
	}
	existing, err := s.preparedMemoryGrants(checkpoint, claimUID)
	if err != nil {
		return err
	}
	for i := range grants {
		grants[i].Enforced = true
	}
	limits := memlimit.PodLimits(slices.Concat(existing, grants))

	// Without a cgroup, the pod would run without a limit. Other pods that share
	// the claim may not have started yet, and get their limit later.
	if !slices.ContainsFunc(claim.Status.ReservedFor, func(consumer resourceapi.ResourceClaimConsumerReference) bool {
		_, err := memlimit.PodCgroup(m.cgroupRoot, string(consumer.UID))
		return err == nil
	}) {
		return fmt.Errorf("cannot limit GPU memory: %w", memlimit.ErrNoPodCgroup)
	}
	// A pod that still uses memory which was withdrawn from it is no reason to fail.
	if _, err := memlimit.Enforce(m.driver, m.cgroupRoot, limitsOf(limits, consumersOf(grants))); err != nil {
		return err
	}
	_, err = memlimit.Enforce(m.driver, m.cgroupRoot, limitsOf(limits, borrowersOf(grants)))
	return err
}

// renewMemory sets the limits of a claim that is already prepared. After a reboot,
// the cgroups of its pods are new.
func (s *DeviceState) renewMemory(checkpoint *Checkpoint, claim *resourceapi.ResourceClaim) error {
	if !s.memoryLimits.enforced() {
		return nil
	}
	enforced, err := s.memoryLimits.loadEnforcedClaims()
	if err != nil {
		return err
	}
	state, ok := enforced[string(claim.UID)]
	if !ok {
		return nil
	}
	if state.Withdrawn {
		// Someone started to use the claim again before it was unprepared.
		if err := s.memoryLimits.updateEnforcedClaims(func(claims enforcedClaims) { claims[string(claim.UID)] = enforcedClaim{} }); err != nil {
			return err
		}
	}
	return s.grantMemory(checkpoint, claim)
}

// withdrawMemory takes back the memory that a claim lent to another pod. It returns
// an error as long as that pod uses it. The scheduler keeps accounting for the
// memory until the claim is unprepared.
func (s *DeviceState) withdrawMemory(checkpoint *Checkpoint, claimUID string) error {
	m := s.memoryLimits
	if !m.enforced() {
		return nil
	}
	enforced, err := m.loadEnforcedClaims()
	if err != nil {
		return err
	}
	if _, ok := enforced[claimUID]; !ok {
		return nil
	}
	status := checkpoint.V2.PreparedClaims[claimUID].Status
	grants, err := s.memoryGrants(claimUID, "", &status)
	if err != nil {
		return err
	}
	borrowers := borrowersOf(grants)
	if len(borrowers) == 0 {
		return nil
	}

	if err := m.updateEnforcedClaims(func(claims enforcedClaims) { claims[claimUID] = enforcedClaim{Withdrawn: true} }); err != nil {
		return err
	}
	existing, err := s.preparedMemoryGrants(checkpoint, claimUID)
	if err != nil {
		return err
	}
	inUse, err := memlimit.Enforce(m.driver, m.cgroupRoot, limitsOf(memlimit.PodLimits(existing), borrowers))
	if errors.Is(err, memlimit.ErrNotSupported) {
		// The NVIDIA driver was replaced since. There are no limits to lower.
		klog.Warningf("Not withdrawing the GPU memory lent by claim %s: %v", claimUID, err)
		return nil
	}
	if err != nil {
		return fmt.Errorf("error withdrawing the GPU memory lent by claim %s: %w", claimUID, err)
	}
	if len(inUse) > 0 {
		return fmt.Errorf("the GPU memory lent by claim %s is still in use: %w", claimUID, inUse[0])
	}
	return nil
}

// forgetMemory is called once a claim is unprepared. If `checkpoint` is not nil,
// then the claim is also removed from there.
func (s *DeviceState) forgetMemory(checkpoint *Checkpoint, claimUID string) error {
	if s.memoryLimits == nil {
		return nil
	}
	if checkpoint != nil {
		delete(checkpoint.V2.PreparedClaims, claimUID)
		if err := s.createCheckpoint(checkpoint); err != nil {
			return fmt.Errorf("unable to sync to checkpoint: %w", err)
		}
	}
	return s.memoryLimits.updateEnforcedClaims(func(claims enforcedClaims) { delete(claims, claimUID) })
}

func consumersOf(grants []memlimit.Grant) []memlimit.Key {
	var keys []memlimit.Key
	for _, grant := range grants {
		for _, pod := range grant.Pods {
			keys = append(keys, memlimit.Key{PodUID: pod.UID, GPUUUID: grant.GPU.UUID})
		}
	}
	return keys
}

func borrowersOf(grants []memlimit.Grant) []memlimit.Key {
	var keys []memlimit.Key
	for _, grant := range grants {
		if grant.Borrower != "" {
			keys = append(keys, memlimit.Key{PodUID: grant.Borrower, GPUUUID: grant.GPU.UUID})
		}
	}
	return keys
}

func limitsOf(limits map[memlimit.Key]memlimit.Limit, keys []memlimit.Key) map[memlimit.Key]memlimit.Limit {
	selected := make(map[memlimit.Key]memlimit.Limit)
	for _, key := range keys {
		if limit, ok := limits[key]; ok {
			selected[key] = limit
		}
	}
	return selected
}

// ReconcileMemoryLimits brings the limits of all pods on this node in line with
// their claims, and returns their grants. This covers what does not happen upon
// preparing or unpreparing a claim:
//
//   - Another pod starts to use a claim that is already prepared.
//   - A pod frees memory that was withdrawn from it.
//   - Limits are not enforced anymore. They are lifted, because nobody would raise
//     them for memory that is lent from now on.
func (s *DeviceState) ReconcileMemoryLimits() ([]memlimit.Grant, error) {
	s.Lock()
	defer s.Unlock()
	m := s.memoryLimits

	checkpoint, err := s.getCheckpoint()
	if err != nil {
		return nil, fmt.Errorf("unable to get checkpoint: %w", err)
	}
	// An older version of this plugin may have unprepared claims in the meantime.
	if err := m.updateEnforcedClaims(func(claims enforcedClaims) {
		maps.DeleteFunc(claims, func(uid string, _ enforcedClaim) bool {
			_, ok := checkpoint.V2.PreparedClaims[uid]
			return !ok
		})
	}); err != nil {
		return nil, err
	}
	grants, err := s.preparedMemoryGrants(checkpoint, "")
	if err != nil {
		return nil, err
	}
	limits := memlimit.PodLimits(grants)

	if m.enforce {
		if !m.supported.Load() {
			if err := s.checkMemoryLimitsSupport(); err != nil {
				return grants, fmt.Errorf("limits cannot be enforced, no GPUs are advertised: %w", err)
			}
		}
		// Whoever still uses more than they may shows up in the log anyway.
		_, err := memlimit.Enforce(m.driver, m.cgroupRoot, limits)
		if errors.Is(err, memlimit.ErrNotSupported) {
			m.supported.Store(false)
		}
		return grants, err
	}

	enforced, err := m.loadEnforcedClaims()
	if err != nil || len(enforced) == 0 {
		return grants, err
	}
	for key, limit := range limits {
		limit.Unlimited = true
		limits[key] = limit
	}
	if _, err := memlimit.Enforce(m.driver, m.cgroupRoot, limits); err != nil && !errors.Is(err, memlimit.ErrNotSupported) {
		return grants, fmt.Errorf("error lifting limits: %w", err)
	}
	klog.Infof("GPU memory limits: lifted all limits, as they are not enforced anymore")
	return grants, m.saveEnforcedClaims(enforcedClaims{})
}

// watchMemoryLimits keeps limits up to date, and logs which pods use more memory
// than they may.
func (d *driver) watchMemoryLimits(ctx context.Context, config *Config) {
	m := d.state.memoryLimits
	go m.claims.RunWithContext(ctx)
	if !cache.WaitForCacheSync(ctx.Done(), m.claims.HasSynced) {
		return
	}

	prefix := "GPU memory limits (log only)"
	if m.enforce {
		prefix = "GPU memory limits"
	}
	monitor := memlimit.NewMonitor(m.driver, m.cgroupRoot)
	failure := ""
	wait.UntilWithContext(ctx, func(ctx context.Context) {
		grants, err := d.reconcileMemoryLimits(ctx, config)
		if err == nil {
			failure = ""
		} else if err.Error() != failure {
			// Do not repeat this until something changes.
			failure = err.Error()
			klog.Errorf("%s: %v", prefix, err)
		}
		if grants == nil && err != nil {
			return
		}
		for _, event := range monitor.Observe(grants) {
			if event.IsWarning() {
				klog.Warningf("%s: %v", prefix, event)
			} else {
				klog.Infof("%s: %v", prefix, event)
			}
		}
	}, config.flags.memoryLimitsInterval)
}

func (d *driver) reconcileMemoryLimits(ctx context.Context, config *Config) ([]memlimit.Grant, error) {
	// While the plugin is updated, another instance of it may be running.
	release, err := d.pulock.Acquire(ctx, flock.WithTimeout(10*time.Second))
	if err != nil {
		return nil, fmt.Errorf("error acquiring prep/unprep lock: %w", err)
	}
	defer release()

	grants, err := d.state.ReconcileMemoryLimits()
	if usable := d.state.memoryLimits.usable(); usable != d.gpusAdvertised.Load() {
		klog.Infof("GPU memory limits: the GPUs of this node are now advertised: %t", usable)
		err = errors.Join(err, d.publishResources(ctx, config))
	}
	return grants, err
}
