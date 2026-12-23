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
	"fmt"
	"maps"
	"math/rand"
	"slices"
	"testing"
	"time"

	"github.com/stretchr/testify/require"
	resourceapi "k8s.io/api/resource/v1"
	"k8s.io/apimachinery/pkg/api/resource"
	"k8s.io/utils/ptr"
)

const gib = uint64(1 << 30)

var midnight = time.Date(2030, 1, 1, 0, 0, 0, 0, time.UTC)

func at(hour float64) time.Time {
	return midnight.Add(time.Duration(hour * float64(time.Hour)))
}

// reserve returns a reservation that hides its memory 6 hours ahead.
func reserve(name string, gibs uint64, start float64, end float64) Reservation {
	return Reservation{Name: name, MemoryBytes: gibs * gib, HideAt: at(start - 6), StartAt: at(start), EndAt: at(end)}
}

func TestDivide(t *testing.T) {
	type shelves map[string]uint64
	afternoon := reserve("a", 12, 15, 18)

	for name, tc := range map[string]struct {
		reservations []Reservation
		used         shelves
		now          float64
		// By the name of the device, all in GiB. The GPU has 24.
		expected shelves
	}{
		"no reservations": {
			used:     shelves{"gpu-0": 6},
			expected: shelves{"gpu-0": 24},
		},
		"not hidden yet": {
			reservations: []Reservation{afternoon},
			now:          8.99,
			expected:     shelves{"gpu-0": 24},
		},
		"hidden before it starts": {
			reservations: []Reservation{afternoon},
			now:          9,
			expected:     shelves{"gpu-0": 12, "gpu-0-rsv-a": 12},
		},
		"over": {
			reservations: []Reservation{afternoon},
			now:          18,
			expected:     shelves{"gpu-0": 24},
		},
		"others still use the memory": {
			reservations: []Reservation{afternoon},
			used:         shelves{"gpu-0": 18, "gpu-1": 6, "gpu-0-view": 0},
			now:          15,
			expected:     shelves{"gpu-0": 12, "gpu-0-rsv-a": 6},
		},
		"more than the GPU has": {
			reservations: []Reservation{reserve("a", 100, 15, 18)},
			now:          15,
			expected:     shelves{"gpu-0": 0, "gpu-0-rsv-a": 24},
		},
		"one after the other share memory": {
			reservations: []Reservation{reserve("b", 12, 18, 21), afternoon},
			now:          15,
			expected:     shelves{"gpu-0": 12, "gpu-0-rsv-a": 12, "gpu-0-rsv-b": 0},
		},
		"one after the other share memory in use": {
			reservations: []Reservation{afternoon, reserve("b", 12, 18, 21)},
			used:         shelves{"gpu-0-rsv-a": 12},
			now:          16,
			expected:     shelves{"gpu-0": 12, "gpu-0-rsv-a": 12, "gpu-0-rsv-b": 0},
		},
		"at the same time": {
			reservations: []Reservation{reserve("b", 6, 17, 21), afternoon},
			now:          15,
			expected:     shelves{"gpu-0": 6, "gpu-0-rsv-a": 12, "gpu-0-rsv-b": 6},
		},
		"a peak that is over does not count": {
			reservations: []Reservation{reserve("a", 6, 10, 12), reserve("b", 6, 11, 18), reserve("c", 6, 14, 18)},
			now:          13,
			expected:     shelves{"gpu-0": 12, "gpu-0-rsv-b": 6, "gpu-0-rsv-c": 6},
		},
		"used after the end": {
			reservations: []Reservation{afternoon, reserve("b", 12, 18, 21)},
			used:         shelves{"gpu-0-rsv-a": 8},
			now:          18,
			expected:     shelves{"gpu-0": 4, "gpu-0-rsv-b": 12},
		},
		"used although cancelled": {
			used:     shelves{"gpu-0-rsv-a": 8, "gpu-1-rsv-a": 3},
			expected: shelves{"gpu-0": 16},
		},
		// Someone uses the memory of "b" until it is needed, then "a" is added.
		"an earlier reservation is added": {
			reservations: []Reservation{afternoon, reserve("b", 12, 18, 21)},
			used:         shelves{"gpu-0-rsv-b": 6},
			now:          14,
			expected:     shelves{"gpu-0": 6, "gpu-0-rsv-a": 12, "gpu-0-rsv-b": 6},
		},
		// The memory of "b" is lent to someone until it starts.
		"lent while others need theirs": {
			reservations: []Reservation{reserve("a", 4, 15, 16), reserve("b", 4, 16, 17), reserve("c", 12, 15, 16)},
			used:         shelves{"gpu-0-rsv-a": 4, "gpu-0-rsv-b": 4},
			now:          15,
			expected:     shelves{"gpu-0": 4, "gpu-0-rsv-a": 4, "gpu-0-rsv-b": 4, "gpu-0-rsv-c": 12},
		},
		// While "c" existed, 8 GiB were reserved at the same time.
		"used by two that do not overlap": {
			reservations: []Reservation{reserve("a", 4, 15, 16), reserve("b", 4, 16, 17)},
			used:         shelves{"gpu-0-rsv-a": 4, "gpu-0-rsv-b": 4},
			now:          14,
			expected:     shelves{"gpu-0": 16, "gpu-0-rsv-a": 4, "gpu-0-rsv-b": 4},
		},
		"used twice before": {
			reservations: []Reservation{afternoon},
			used:         shelves{"gpu-0": 30, "gpu-0-rsv-a": 2},
			now:          15,
			expected:     shelves{"gpu-0": 12, "gpu-0-rsv-a": 2},
		},
		"reduced below what is used": {
			reservations: []Reservation{afternoon},
			used:         shelves{"gpu-0-rsv-a": 20},
			now:          15,
			expected:     shelves{"gpu-0": 4, "gpu-0-rsv-a": 20},
		},
	} {
		t.Run(name, func(t *testing.T) {
			used := make(map[string]uint64)
			for device, gibs := range tc.used {
				used[device] = gibs * gib
			}
			actual := make(shelves)
			for name, bytes := range advertised(Divide("gpu-0", 24*gib, tc.reservations, used, at(tc.now))) {
				actual[name] = bytes / gib
			}
			require.Equal(t, tc.expected, actual)
		})
	}
}

func TestDivideOrder(t *testing.T) {
	division := Divide("gpu-0", 24*gib, []Reservation{reserve("c", 2, 16, 18), reserve("b", 1, 15, 18), reserve("a", 3, 16, 18)}, nil, at(15))
	var names []string
	for _, r := range division.Reserved {
		names = append(names, r.Reservation.Name)
	}
	require.Equal(t, []string{"b", "a", "c"}, names)
}

// Whatever happens (time passes, reservations come, change and go, and claims are
// allocated and released), the memory of a GPU must never be given away twice. A
// reservation has all of its memory once it starts, if that is possible at all.
func TestDivideHistories(t *testing.T) {
	const total = 24 * gib
	checked := 0
	defer func() { require.Greater(t, checked, 1000) }()
	for seed := range int64(3000) {
		random := rand.New(rand.NewSource(seed))
		var reservations []Reservation
		used := make(map[string]uint64)
		now, created := 0.0, 0
		history := ""

		for range 40 {
			switch random.Intn(7) {
			case 0:
				now += random.Float64() * 5
				history += fmt.Sprintf("time is %.1f\n", now)
			case 1, 2:
				created++
				start := now + random.Float64()*10
				r := reserve(fmt.Sprintf("r%d", created), 1+uint64(random.Intn(26)), start, start+0.1+random.Float64()*6)
				reservations = append(reservations, r)
				history += fmt.Sprintf("add %+v\n", r)
			case 3:
				if i := random.Intn(len(reservations) + 1); i < len(reservations) {
					history += fmt.Sprintf("cancel %s\n", reservations[i].Name)
					reservations = append(reservations[:i], reservations[i+1:]...)
				}
			case 4:
				if i := random.Intn(len(reservations) + 1); i < len(reservations) {
					start := now + random.Float64()*10
					reservations[i] = reserve(reservations[i].Name, 1+uint64(random.Intn(26)), start, start+1)
					history += fmt.Sprintf("change %+v\n", reservations[i])
				}
			case 5:
				for _, device := range slices.Sorted(maps.Keys(used)) {
					if random.Intn(2) == 0 {
						continue
					}
					used[device] = uint64(random.Intn(int(used[device]/gib)+1)) * gib
					history += fmt.Sprintf("use of %s drops to %d\n", device, used[device]/gib)
				}
			}

			// The scheduler allocates whatever fits.
			shelves := advertised(Divide("gpu-0", total, reservations, used, at(now)))
			for _, device := range slices.Sorted(maps.Keys(shelves)) {
				bytes := shelves[device]
				if free := bytes - min(used[device], bytes); random.Intn(2) == 0 {
					used[device] += uint64(random.Intn(int(free/gib)+1)) * gib
					history += fmt.Sprintf("use of %s rises to %d of %d\n", device, used[device]/gib, bytes/gib)
				}
			}

			for _, shelves := range []map[string]uint64{shelves, advertised(Divide("gpu-0", total, reservations, used, at(now)))} {
				sum := uint64(0)
				for device, bytes := range shelves {
					sum += max(bytes, used[device])
				}
				for device, bytes := range used {
					if _, ok := shelves[device]; !ok {
						sum += bytes
					}
				}
				require.LessOrEqual(t, sum, total, "seed %d\n%s%v", seed, history, shelves)
			}

			shelves = advertised(Divide("gpu-0", total, reservations, used, at(now)))
			needed := make(map[string]uint64)
			for device, bytes := range used {
				if device != "gpu-0" {
					needed[device] = bytes
				}
			}
			for _, r := range reservations {
				if !at(now).Before(r.StartAt) && at(now).Before(r.EndAt) {
					name := ReservedName("gpu-0", r.Name)
					needed[name] = max(needed[name], r.MemoryBytes)
				}
			}
			sum := uint64(0)
			for _, bytes := range needed {
				sum += bytes
			}
			if sum > total || used["gpu-0"] > shelves["gpu-0"] {
				continue
			}
			for _, r := range reservations {
				if name := ReservedName("gpu-0", r.Name); !at(now).Before(r.StartAt) && at(now).Before(r.EndAt) {
					checked++
					require.Equal(t, needed[name], shelves[name], "seed %d: %s\n%s%v", seed, name, history, shelves)
				}
			}
		}
	}
}

func advertised(division Division) map[string]uint64 {
	shelves := map[string]uint64{"gpu-0": division.OrdinaryBytes}
	for _, r := range division.Reserved {
		shelves[ReservedName("gpu-0", r.Reservation.Name)] = r.Bytes
	}
	return shelves
}

func TestUsed(t *testing.T) {
	claim := func(results ...resourceapi.DeviceRequestAllocationResult) *resourceapi.ResourceClaim {
		return &resourceapi.ResourceClaim{Status: resourceapi.ResourceClaimStatus{
			Allocation: &resourceapi.AllocationResult{Devices: resourceapi.DeviceAllocationResult{Results: results}},
		}}
	}
	result := func(device string, memory string) resourceapi.DeviceRequestAllocationResult {
		r := resourceapi.DeviceRequestAllocationResult{Driver: "driver", Pool: "node-a", Device: device}
		if memory != "" {
			r.ConsumedCapacity = map[resourceapi.QualifiedName]resource.Quantity{"memory": resource.MustParse(memory)}
		}
		return r
	}
	otherDriver, otherPool, admin := result("gpu-0", "1Gi"), result("gpu-0", "1Gi"), result("gpu-0", "1Gi")
	otherDriver.Driver = "other"
	otherPool.Pool = "node-b"
	admin.AdminAccess = ptr.To(true)

	require.Equal(t, map[string]uint64{"gpu-0": 8 * gib, "gpu-0-view": 0, "gpu-0-rsv-a": 3 * gib, "gpu-1": 24 * gib}, Used(
		[]*resourceapi.ResourceClaim{
			{},
			claim(result("gpu-0", "6Gi"), result("gpu-0-view", ""), otherDriver, otherPool, admin),
			claim(result("gpu-0", "2Gi"), result("gpu-0-rsv-a", "3Gi")),
			claim(result("gpu-1", "")),
		},
		"driver", "node-a",
		func(device string) uint64 {
			if device == "gpu-1" {
				return 24 * gib
			}
			return 0
		},
	))
}
