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
	"fmt"

	resourceapi "k8s.io/api/resource/v1"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/runtime"
	"k8s.io/apimachinery/pkg/util/wait"
	"k8s.io/apimachinery/pkg/watch"
	"k8s.io/client-go/tools/cache"
	"k8s.io/klog/v2"

	"github.com/NVIDIA/go-nvml/pkg/nvml"
	draclient "k8s.io/dynamic-resource-allocation/client"

	"github.com/NVIDIA/k8s-dra-driver-gpu/internal/memlimit"
)

const claimUIDIndex = "uid"

// WithLimits implements [memlimit.Driver].
func (l deviceLib) WithLimits(fn func(memlimit.Limits) error) error {
	if err := l.Init(); err != nil {
		return err
	}
	defer l.alwaysShutdown()

	// Calling a function that the installed library does not have would crash
	// this process.
	if err := l.nvmllib.Extensions().LookupSymbol("nvmlDeviceGetMemoryLimits_v1"); err != nil {
		return fmt.Errorf("%w by the installed NVIDIA driver: %w", memlimit.ErrNotSupported, err)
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

// monitorMemoryLimits logs what pods may use of the GPUs, and which of them use
// more. It does not limit anything.
func (d *driver) monitorMemoryLimits(ctx context.Context, config *Config) {
	claims := newClaimInformer(config.clientsets.Resource)
	go claims.RunWithContext(ctx)
	if !cache.WaitForCacheSync(ctx.Done(), claims.HasSynced) {
		return
	}

	monitor := memlimit.NewMonitor(d.state.nvdevlib, memlimit.DefaultCgroupRoot)
	wait.UntilWithContext(ctx, func(ctx context.Context) {
		grants, err := d.state.MemoryGrants(claims.GetIndexer())
		if err != nil {
			klog.Errorf("GPU memory limits (log only): %v", err)
			return
		}
		for _, event := range monitor.Observe(grants) {
			if event.IsWarning() {
				klog.Warningf("GPU memory limits (log only): %v", event)
			} else {
				klog.Infof("GPU memory limits (log only): %v", event)
			}
		}
	}, config.flags.memoryLimitsInterval)
}

// MemoryGrants returns the grants given by all claims prepared on this node.
//
// The kubelet does not ask to prepare a claim again when another pod starts to
// use it. Pods that share a claim are therefore looked up in `claims`.
func (s *DeviceState) MemoryGrants(claims cache.Indexer) ([]memlimit.Grant, error) {
	s.Lock()
	defer s.Unlock()

	checkpoint, err := s.getCheckpoint()
	if err != nil {
		return nil, fmt.Errorf("unable to get checkpoint: %w", err)
	}

	var grants []memlimit.Grant
	for claimUID, prepared := range checkpoint.V2.PreparedClaims {
		if prepared.CheckpointState != ClaimCheckpointStatePrepareCompleted {
			continue
		}
		status := prepared.Status
		current, err := claims.ByIndex(claimUIDIndex, claimUID)
		if err != nil {
			return nil, fmt.Errorf("unable to look up claim %s: %w", claimUID, err)
		}
		for _, obj := range current {
			if claim, ok := obj.(*resourceapi.ResourceClaim); ok {
				status.ReservedFor = claim.Status.ReservedFor
			}
		}
		grants = append(grants, s.memoryGrants(claimUID, &status)...)
	}
	return grants, nil
}

func (s *DeviceState) memoryGrants(claimUID string, status *resourceapi.ResourceClaimStatus) []memlimit.Grant {
	return memlimit.Grants(claimUID, status, DriverName, func(device string) (memlimit.GPU, bool) {
		allocatable, ok := s.getAllocatable(device)
		if !ok || allocatable.Type() != GpuDeviceType {
			// The NVIDIA driver does not support limits for MIG devices.
			return memlimit.GPU{}, false
		}
		return memlimit.GPU{UUID: allocatable.Gpu.UUID, MemoryBytes: allocatable.Gpu.memoryBytes}, true
	})
}

// checkOvercommit returns a [memlimit.OvercommitError] if the claims that are
// already prepared and `claim` account for more memory than a GPU has.
func (s *DeviceState) checkOvercommit(checkpoint *Checkpoint, claim *resourceapi.ResourceClaim) error {
	var existing []memlimit.Grant
	for claimUID, prepared := range checkpoint.V2.PreparedClaims {
		if claimUID == string(claim.UID) || prepared.CheckpointState != ClaimCheckpointStatePrepareCompleted {
			continue
		}
		existing = append(existing, s.memoryGrants(claimUID, &prepared.Status)...)
	}

	return memlimit.CheckOvercommit(existing, s.memoryGrants(string(claim.UID), &claim.Status))
}
