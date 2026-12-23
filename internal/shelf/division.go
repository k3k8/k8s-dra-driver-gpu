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
	"cmp"
	"slices"
	"strings"
	"time"

	resourceapi "k8s.io/api/resource/v1"
	"k8s.io/utils/ptr"
)

// Reservation keeps memory of one GPU free for whoever holds the reservation.
type Reservation struct {
	Name        string
	MemoryBytes uint64
	// HideAt is when the memory is taken off the ordinary shelf. This is before
	// StartAt, because claims that are already allocated are never revoked.
	HideAt  time.Time
	StartAt time.Time
	EndAt   time.Time
}

func (r Reservation) isHiding(now time.Time) bool {
	return !now.Before(r.HideAt) && now.Before(r.EndAt)
}

// Division says how the memory of one GPU is split between its shelves.
type Division struct {
	OrdinaryBytes uint64
	Reserved      []Reserved
}

// Reserved is the shelf of one reservation.
type Reserved struct {
	Reservation Reservation
	// Bytes is less than what was reserved while others still use the memory.
	Bytes uint64
}

// Divide splits the memory of the GPU device `gpuName` between its shelves. `used`
// is the memory allocated on each device, by its name, see [Used].
//
// The larger of what is advertised and what is used, added up over all shelves,
// never exceeds the memory of the GPU. So nothing that the scheduler allocates
// takes more than there is, no matter to which shelf. The one exception is memory
// that was already used twice before.
func Divide(gpuName string, totalBytes uint64, reservations []Reservation, used map[string]uint64, now time.Time) Division {
	var hiding []Reserved
	for _, r := range reservations {
		if r.isHiding(now) {
			r.MemoryBytes = min(r.MemoryBytes, totalBytes)
			hiding = append(hiding, Reserved{Reservation: r, Bytes: used[ReservedName(gpuName, r.Name)]})
		}
	}
	slices.SortFunc(hiding, func(a, b Reserved) int {
		return cmp.Or(a.Reservation.StartAt.Compare(b.Reservation.StartAt), strings.Compare(a.Reservation.Name, b.Reservation.Name))
	})

	// Memory may still be used on the shelves of reservations that have ended, or
	// that do not exist anymore. Such shelves are not advertised.
	var usedReserved uint64
	for device, bytes := range used {
		if gpu, _, ok := ParseReservedName(device); ok && gpu == gpuName {
			usedReserved += bytes
		}
	}
	leftover := usedReserved
	for _, r := range hiding {
		leftover -= r.Bytes
	}

	division := Division{
		OrdinaryBytes: totalBytes - min(peak(hiding, now)+leftover, totalBytes),
		Reserved:      hiding,
	}
	taken := max(division.OrdinaryBytes, used[gpuName]) + usedReserved
	free := totalBytes - min(taken, totalBytes)
	for i := range division.Reserved {
		r := &division.Reserved[i]
		share := min(r.Reservation.MemoryBytes-min(r.Bytes, r.Reservation.MemoryBytes), free)
		free -= share
		r.Bytes += share
	}
	return division
}

// peak returns how much memory the reservations take at the same time at most,
// from `now` on. Their Bytes are what is used at this moment.
func peak(reservations []Reserved, now time.Time) uint64 {
	// The total only ever goes up when a reservation starts.
	times := []time.Time{now}
	for _, r := range reservations {
		if r.Reservation.StartAt.After(now) {
			times = append(times, r.Reservation.StartAt)
		}
	}

	var result uint64
	for _, at := range times {
		var bytes uint64
		for _, r := range reservations {
			switch {
			case at.Before(r.Reservation.StartAt):
				// Lent to someone else until the reservation starts.
				bytes += r.Bytes
			case at.Before(r.Reservation.EndAt):
				bytes += max(r.Reservation.MemoryBytes, r.Bytes)
			default:
				// Expected not to be used anymore. This way, reservations that follow
				// each other share the same memory.
			}
		}
		result = max(result, bytes)
	}
	return result
}

// Used returns how much memory the scheduler has allocated on each device of a
// pool, by the name of the device. `total` returns the memory of the whole GPU
// behind an ordinary shelf.
//
// This includes claims of pods that have not started yet.
func Used(claims []*resourceapi.ResourceClaim, driverName string, poolName string, total func(device string) uint64) map[string]uint64 {
	used := make(map[string]uint64)
	for _, claim := range claims {
		if claim.Status.Allocation == nil {
			continue
		}
		for _, result := range claim.Status.Allocation.Devices.Results {
			// The scheduler does not account for admin access either.
			if result.Driver != driverName || result.Pool != poolName || ptr.Deref(result.AdminAccess, false) {
				continue
			}
			if consumed, ok := result.ConsumedCapacity[memoryCapacity]; ok {
				used[result.Device] += uint64(max(consumed.Value(), 0))
			} else {
				// Allocated when the GPU could not be shared yet. Zero for a view.
				used[result.Device] += total(result.Device)
			}
		}
	}
	return used
}
