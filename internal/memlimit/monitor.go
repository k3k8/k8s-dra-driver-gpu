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
	"errors"
	"fmt"
	"maps"
	"math"
	"os"
	"path/filepath"
	"slices"
	"strings"
)

// NoLimit is what the NVIDIA driver reports as the limit of a cgroup without one.
const NoLimit = math.MaxUint64

// ErrNotSupported is returned if the NVIDIA driver or the GPU does not support
// memory limits. Trying again does not help, unlike for any other error.
var ErrNotSupported = errors.New("GPU memory limits are not supported")

// Usage is what the NVIDIA driver reports for one cgroup on one GPU. It covers
// all processes in the cgroup and below, but not managed memory.
type Usage struct {
	UsedBytes  uint64
	LimitBytes uint64
}

// Limits gives access to the memory limits of the NVIDIA driver.
type Limits interface {
	Get(gpuUUID string, cgroup string) (Usage, error)
}

// Driver is the NVIDIA driver.
type Driver interface {
	// WithLimits calls fn, unless the limits are not accessible.
	WithLimits(fn func(Limits) error) error
}

type EventType string

const (
	// EventGranted means that a pod may use a (new) amount of memory.
	EventGranted EventType = "Granted"
	// EventExceeded means that a pod started to use more than it may.
	EventExceeded EventType = "Exceeded"
	// EventRecovered means that a pod went back to what it may use.
	EventRecovered EventType = "Recovered"
	// EventReleased means that a pod may no longer use any memory.
	EventReleased EventType = "Released"
	// EventShared means that more than one pod uses the same claim, and that
	// each of them may use the whole amount.
	EventShared EventType = "Shared"
	// EventFailed means that the usage could not be read.
	EventFailed EventType = "Failed"
)

// Event is a change that is worth to be logged.
type Event struct {
	Type EventType
	// Key and Limit are set for all events about one pod on one GPU.
	Key   Key
	Limit Limit
	// UsedBytes is set for EventExceeded and EventRecovered.
	UsedBytes uint64
	// PeakBytes is the highest usage that was seen. It is set for EventReleased.
	// Usage between two observations goes unnoticed.
	PeakBytes uint64
	// Grant is set for EventShared.
	Grant Grant
	// Err is set for EventFailed.
	Err error
}

// IsWarning returns true if someone should look at the event.
func (e Event) IsWarning() bool {
	return e.Type == EventExceeded || e.Type == EventShared || e.Type == EventFailed
}

func (e Event) String() string {
	pod := fmt.Sprintf("pod %s (%s) on GPU %s", e.Limit.PodName, e.Key.PodUID, e.Key.GPUUUID)
	switch e.Type {
	case EventGranted:
		return fmt.Sprintf("%s may use %s", pod, e.Limit)
	case EventExceeded:
		return fmt.Sprintf("%s uses %d bytes, but may only use %s", pod, e.UsedBytes, e.Limit)
	case EventRecovered:
		return fmt.Sprintf("%s is back to %d bytes, and may use %s", pod, e.UsedBytes, e.Limit)
	case EventReleased:
		return fmt.Sprintf("%s is done: the highest usage seen was %d bytes, it was allowed to use %s", pod, e.PeakBytes, e.Limit)
	case EventShared:
		var names []string
		for _, p := range e.Grant.Pods {
			names = append(names, p.Name)
		}
		return fmt.Sprintf("claim %s is shared by the pods %s: each of them may use %d bytes of GPU %s, together they may exceed what the claim accounts for",
			e.Grant.ClaimUID, strings.Join(names, ", "), e.Grant.Bytes, e.Grant.GPU.UUID)
	case EventFailed:
		return fmt.Sprintf("error reading GPU memory usage: %v", e.Err)
	}
	return string(e.Type)
}

// Monitor compares what pods use with what they may use.
type Monitor struct {
	driver     Driver
	cgroupRoot string
	pods       map[Key]*observedPod
	shared     map[string]int
	failure    string
}

type observedPod struct {
	limit    Limit
	peak     uint64
	exceeded bool
}

func NewMonitor(driver Driver, cgroupRoot string) *Monitor {
	return &Monitor{
		driver:     driver,
		cgroupRoot: cgroupRoot,
		pods:       make(map[Key]*observedPod),
		shared:     make(map[string]int),
	}
}

// Observe takes all grants on this node, and returns what changed since the
// previous call. An error that persists is only reported once.
func (m *Monitor) Observe(grants []Grant) []Event {
	limits := PodLimits(grants)

	events := m.observeShared(grants)
	for _, key := range sortedKeys(m.pods) {
		if _, ok := limits[key]; !ok {
			pod := m.pods[key]
			events = append(events, Event{Type: EventReleased, Key: key, Limit: pod.limit, PeakBytes: pod.peak})
			delete(m.pods, key)
		}
	}
	for _, key := range sortedKeys(limits) {
		pod, ok := m.pods[key]
		if ok && pod.limit == limits[key] {
			continue
		}
		if !ok {
			pod = &observedPod{}
			m.pods[key] = pod
		}
		pod.limit = limits[key]
		events = append(events, Event{Type: EventGranted, Key: key, Limit: pod.limit})
	}

	usageEvents, err := m.observeUsage()
	events = append(events, usageEvents...)

	failure := ""
	if err != nil {
		failure = err.Error()
	}
	if failure != m.failure && err != nil {
		events = append(events, Event{Type: EventFailed, Err: err})
	}
	m.failure = failure
	return events
}

func (m *Monitor) observeShared(grants []Grant) []Event {
	var events []Event
	shared := make(map[string]int)
	for _, grant := range grants {
		if len(grant.Pods) < 2 || grant.Unlimited || grant.Bytes == 0 {
			continue
		}
		id := grant.ClaimUID + "/" + grant.GPU.UUID
		shared[id] = len(grant.Pods)
		if m.shared[id] < len(grant.Pods) {
			events = append(events, Event{Type: EventShared, Grant: grant})
		}
	}
	m.shared = shared
	return events
}

func (m *Monitor) observeUsage() ([]Event, error) {
	if len(m.pods) == 0 {
		// Do not wake up the GPUs for nothing.
		return nil, nil
	}
	if err := checkCgroupRoot(m.cgroupRoot); err != nil {
		return nil, err
	}

	var events []Event
	err := m.driver.WithLimits(func(limits Limits) error {
		var errs []error
		for _, key := range sortedKeys(m.pods) {
			cgroup, err := PodCgroup(m.cgroupRoot, key.PodUID)
			if errors.Is(err, ErrNoPodCgroup) {
				// The pod is about to start, or has just finished.
				continue
			}
			var usage Usage
			if err == nil {
				usage, err = limits.Get(key.GPUUUID, cgroup)
			}
			if err != nil {
				errs = append(errs, fmt.Errorf("pod %s on GPU %s: %w", key.PodUID, key.GPUUUID, err))
				continue
			}

			pod := m.pods[key]
			pod.peak = max(pod.peak, usage.UsedBytes)
			exceeded := !pod.limit.Unlimited && usage.UsedBytes > pod.limit.Bytes
			if exceeded != pod.exceeded {
				event := Event{Type: EventRecovered, Key: key, Limit: pod.limit, UsedBytes: usage.UsedBytes}
				if exceeded {
					event.Type = EventExceeded
				}
				events = append(events, event)
			}
			pod.exceeded = exceeded
		}
		return errors.Join(errs...)
	})
	return events, err
}

// checkCgroupRoot tells a misconfiguration from pods that are not running.
func checkCgroupRoot(root string) error {
	if _, err := os.Stat(filepath.Join(root, "cgroup.controllers")); err != nil {
		return fmt.Errorf("%s is not a cgroup v2 hierarchy: %w", root, err)
	}
	for _, name := range []string{"kubepods.slice", "kubepods"} {
		if _, err := os.Stat(filepath.Join(root, name)); err == nil {
			return nil
		}
	}
	return fmt.Errorf("no cgroups of pods in %s: it must be the cgroup hierarchy of the host", root)
}

func sortedKeys[V any](m map[Key]V) []Key {
	return slices.SortedFunc(maps.Keys(m), func(a, b Key) int {
		return strings.Compare(a.PodUID+a.GPUUUID, b.PodUID+b.GPUUUID)
	})
}
