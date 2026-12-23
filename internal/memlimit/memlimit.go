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

// Package memlimit derives from the claims prepared on a node how much memory
// each pod may use on each GPU.
package memlimit

import (
	"fmt"
	"slices"
	"strings"

	resourceapi "k8s.io/api/resource/v1"

	"github.com/NVIDIA/k8s-dra-driver-gpu/internal/shelf"
)

const memoryCapacity = "memory"

// GPU is a physical GPU.
type GPU struct {
	UUID        string
	MemoryBytes uint64
}

// Pod is a pod that may use the devices of a claim.
type Pod struct {
	// Namespace is empty if it is not known.
	Namespace string
	Name      string
	UID       string
}

func (p Pod) String() string {
	if p.Namespace == "" {
		return p.Name
	}
	return p.Namespace + "/" + p.Name
}

// Grant is the permission to use some memory of one GPU, given by one claim.
type Grant struct {
	ClaimUID string
	GPU      GPU
	// Pods share the claim. Each of them may use up to Bytes, unless the memory
	// is lent to someone else.
	Pods  []Pod
	Bytes uint64
	// Borrower is the UID of the pod that the memory is lent to, if any. The pods
	// of the claim then may not use it themselves: they only make the scheduler
	// account for it.
	Borrower string
	// Unlimited is set for claims with admin access. They exist for monitoring
	// and maintenance, and the scheduler does not account for them.
	Unlimited bool
	// Enforced is set for claims that were prepared while limits were enforced.
	Enforced bool
	// Withdrawn is set for claims that no longer entitle anyone to use the
	// memory. It is still accounted for, because it may still be in use.
	Withdrawn bool
}

// Grants returns the grants given by a claim.
//
// lookup returns the full GPU behind a device of the claim, also if that device
// is a view. It returns false for devices that memory limits do not apply to.
// borrowerOf returns who the memory allocated for a request is lent to, if anyone.
func Grants(claimUID string, namespace string, status *resourceapi.ResourceClaimStatus, driverName string, lookup func(device string) (GPU, bool), borrowerOf func(request string) string) []Grant {
	if status.Allocation == nil {
		return nil
	}

	var pods []Pod
	for _, consumer := range status.ReservedFor {
		if consumer.APIGroup == "" && consumer.Resource == "pods" {
			pods = append(pods, Pod{Namespace: namespace, Name: consumer.Name, UID: string(consumer.UID)})
		}
	}

	var grants []Grant
	for _, result := range status.Allocation.Devices.Results {
		if result.Driver != driverName {
			continue
		}
		gpu, ok := lookup(result.Device)
		if !ok {
			continue
		}
		grants = append(grants, Grant{
			ClaimUID:  claimUID,
			GPU:       gpu,
			Pods:      pods,
			Bytes:     grantedBytes(result, driverName, gpu),
			Borrower:  borrowerOf(result.Request),
			Unlimited: result.AdminAccess != nil && *result.AdminAccess,
		})
	}
	return grants
}

func grantedBytes(result resourceapi.DeviceRequestAllocationResult, driverName string, gpu GPU) uint64 {
	if _, isView := shelf.ParseViewName(result.Device); isView {
		return 0
	}
	for _, name := range []resourceapi.QualifiedName{memoryCapacity, resourceapi.QualifiedName(driverName + "/" + memoryCapacity)} {
		if quantity, ok := result.ConsumedCapacity[name]; ok {
			return uint64(max(quantity.Value(), 0))
		}
	}
	// The GPU was allocated as a whole.
	return gpu.MemoryBytes
}

// Key identifies the memory usage of one pod on one GPU.
type Key struct {
	PodUID  string
	GPUUUID string
}

// Limit is how much memory a pod may use on a GPU.
type Limit struct {
	PodName string
	Bytes   uint64
	// Unlimited is set if any claim of the pod gives admin access to the GPU.
	Unlimited bool
	// Whole is set if the pod may use all memory of the GPU.
	Whole bool
	// Enforced is set if all claims of the pod were prepared while limits were
	// enforced. Any other pod may have been started without limits, and must not
	// be surprised by one.
	Enforced bool
}

func (l Limit) String() string {
	if l.Unlimited {
		return "any amount (admin access)"
	}
	return fmt.Sprintf("%d bytes", l.Bytes)
}

// PodLimits adds up the grants of each pod on each GPU. The result never exceeds
// the memory of the GPU: the driver refuses such a limit.
//
// Only pods that have a claim for a GPU get a limit for it. Lending memory to any
// other pod has no effect, as it cannot see the GPU.
func PodLimits(grants []Grant) map[Key]Limit {
	limits := make(map[Key]Limit)
	notEnforced := make(map[string]bool)
	add := func(key Key, grant Grant) {
		limit := limits[key]
		if grant.Unlimited {
			limit.Unlimited = true
		} else {
			limit.Bytes = min(limit.Bytes+grant.Bytes, grant.GPU.MemoryBytes)
		}
		limit.Whole = limit.Bytes >= grant.GPU.MemoryBytes
		limits[key] = limit
	}

	for _, grant := range grants {
		if grant.Withdrawn || grant.Borrower != "" {
			grant.Bytes, grant.Unlimited = 0, false
		}
		for _, pod := range grant.Pods {
			key := Key{PodUID: pod.UID, GPUUUID: grant.GPU.UUID}
			add(key, grant)
			limit := limits[key]
			limit.PodName = pod.String()
			limits[key] = limit
			notEnforced[pod.UID] = notEnforced[pod.UID] || !grant.Enforced
		}
	}
	for _, grant := range grants {
		key := Key{PodUID: grant.Borrower, GPUUUID: grant.GPU.UUID}
		if _, ok := limits[key]; ok && !grant.Withdrawn {
			add(key, grant)
		}
	}
	for key, limit := range limits {
		limit.Enforced = !notEnforced[key.PodUID]
		limits[key] = limit
	}
	return limits
}

// OvercommitError describes a GPU of which more memory was granted than it has.
type OvercommitError struct {
	GPU     GPU
	Granted uint64
	// ClaimUIDs are the claims that were granted a part of the memory.
	ClaimUIDs []string
}

func (e *OvercommitError) Error() string {
	return fmt.Sprintf("%d bytes of the memory of GPU %s are granted, but it only has %d bytes (claims: %s)",
		e.Granted, e.GPU.UUID, e.GPU.MemoryBytes, strings.Join(e.ClaimUIDs, ", "))
}

// CheckOvercommit returns an *OvercommitError for the first GPU (by UUID) of
// `added` that has less memory than `existing` and `added` grant in total.
//
// A claim counts once, no matter how many pods share it.
func CheckOvercommit(existing, added []Grant) error {
	var uuids []string
	totals := make(map[string]*OvercommitError)
	for _, grant := range added {
		if _, ok := totals[grant.GPU.UUID]; !ok {
			totals[grant.GPU.UUID] = &OvercommitError{GPU: grant.GPU}
			uuids = append(uuids, grant.GPU.UUID)
		}
	}

	for _, grant := range slices.Concat(existing, added) {
		total, ok := totals[grant.GPU.UUID]
		if !ok || grant.Unlimited || grant.Bytes == 0 {
			continue
		}
		total.Granted += grant.Bytes
		if !slices.Contains(total.ClaimUIDs, grant.ClaimUID) {
			total.ClaimUIDs = append(total.ClaimUIDs, grant.ClaimUID)
		}
	}

	slices.Sort(uuids)
	for _, uuid := range uuids {
		if total := totals[uuid]; total.Granted > total.GPU.MemoryBytes {
			return total
		}
	}
	return nil
}
