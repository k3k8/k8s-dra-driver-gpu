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
	"os"
	"path/filepath"
	"testing"

	"github.com/stretchr/testify/require"
)

// fakeDriver reports usage by pod cgroup and GPU.
type fakeDriver struct {
	err    error
	used   map[string]uint64
	errs   map[string]error
	calls  int
	limits map[string]uint64
	sets   []string
	// onSet is called before a limit is set.
	onSet func(id string)
	// round returns what becomes of a limit.
	round func(uint64) uint64
}

func (d *fakeDriver) WithLimits(fn func(Limits) error) error {
	d.calls++
	if d.err != nil {
		return d.err
	}
	return fn(d)
}

func (d *fakeDriver) Get(gpuUUID string, cgroup string) (Usage, error) {
	id := filepath.Base(cgroup) + " " + gpuUUID
	limit, ok := d.limits[id]
	if !ok {
		limit = NoLimit
	}
	return Usage{UsedBytes: d.used[id], LimitBytes: limit}, d.errs[id]
}

func (d *fakeDriver) Set(gpuUUID string, cgroup string, limitBytes uint64) error {
	id := filepath.Base(cgroup) + " " + gpuUUID
	if d.onSet != nil {
		d.onSet(id)
	}
	if d.used[id] > limitBytes {
		return fmt.Errorf("%w: test", ErrRefused)
	}
	if d.round != nil && limitBytes != NoLimit {
		limitBytes = d.round(limitBytes)
	}
	d.sets = append(d.sets, fmt.Sprintf("%s = %d", id, limitBytes))
	if d.limits == nil {
		d.limits = make(map[string]uint64)
	}
	d.limits[id] = limitBytes
	return nil
}

// newTestRoot returns a cgroup hierarchy with the given running pods.
func newTestRoot(t *testing.T, podUIDs ...string) string {
	t.Helper()
	root := t.TempDir()
	require.NoError(t, os.WriteFile(filepath.Join(root, "cgroup.controllers"), nil, 0o644))
	require.NoError(t, os.Mkdir(filepath.Join(root, "kubepods"), 0o755))
	for _, uid := range podUIDs {
		require.NoError(t, os.Mkdir(filepath.Join(root, "kubepods", "pod"+uid), 0o755))
	}
	return root
}

func strs(events []Event) []string {
	var s []string
	for _, event := range events {
		s = append(s, fmt.Sprintf("%s: %v", event.Type, event))
	}
	return s
}

func TestMonitorLifecycle(t *testing.T) {
	usage := "pod" + podA + " GPU-a"
	driver := &fakeDriver{used: map[string]uint64{}}
	monitor := NewMonitor(driver, newTestRoot(t, podA))
	grants := []Grant{{ClaimUID: "claim", GPU: gpu0, Pods: []Pod{{Name: "a", UID: podA}}, Bytes: 100}}
	pod := "pod a (" + podA + ") on GPU GPU-a"

	require.Equal(t, []string{"Granted: " + pod + " may use 100 bytes"}, strs(monitor.Observe(grants)))

	driver.used[usage] = 100
	require.Empty(t, monitor.Observe(grants), "the whole amount may be used")

	driver.used[usage] = 150
	events := monitor.Observe(grants)
	require.Equal(t, []string{"Exceeded: " + pod + " uses 150 bytes, but may only use 100 bytes"}, strs(events))
	require.True(t, events[0].IsWarning())
	driver.used[usage] = 140
	require.Empty(t, monitor.Observe(grants), "only changes are reported")

	driver.used[usage] = 80
	require.Equal(t, []string{"Recovered: " + pod + " is back to 80 bytes, and may use 100 bytes"}, strs(monitor.Observe(grants)))

	grants[0].Bytes = 60
	require.Equal(t, []string{
		"Granted: " + pod + " may use 60 bytes",
		"Exceeded: " + pod + " uses 80 bytes, but may only use 60 bytes",
	}, strs(monitor.Observe(grants)))

	require.Equal(t, []string{"Released: " + pod + " is done: the highest usage seen was 150 bytes, it was allowed to use 60 bytes"}, strs(monitor.Observe(nil)))
	calls := driver.calls
	require.Empty(t, monitor.Observe(nil))
	require.Equal(t, calls, driver.calls, "the driver is not needed without pods")
}

func TestMonitorViewAndAdminAccess(t *testing.T) {
	driver := &fakeDriver{used: map[string]uint64{"pod" + podA + " GPU-a": 1, "pod" + podB + " GPU-a": 24 * gib}}
	monitor := NewMonitor(driver, newTestRoot(t, podA, podB))
	events := monitor.Observe([]Grant{
		{ClaimUID: "view", GPU: gpu0, Pods: []Pod{{Name: "a", UID: podA}}, Bytes: 0},
		{ClaimUID: "admin", GPU: gpu0, Pods: []Pod{{Name: "b", UID: podB}}, Unlimited: true},
	})
	require.Len(t, events, 3)
	require.Equal(t, EventExceeded, events[2].Type)
	require.Equal(t, podA, events[2].Key.PodUID)
	require.Contains(t, events[1].String(), "may use any amount (admin access)")
}

func TestMonitorSharedClaim(t *testing.T) {
	monitor := NewMonitor(&fakeDriver{}, newTestRoot(t))
	a, b := Pod{Name: "a", UID: podA}, Pod{Name: "b", UID: podB}
	grant := func(bytes uint64, pods ...Pod) []Grant {
		return []Grant{{ClaimUID: "claim", GPU: gpu0, Pods: pods, Bytes: bytes}}
	}
	count := func(events []Event) int {
		n := 0
		for _, event := range events {
			if event.Type == EventShared {
				require.True(t, event.IsWarning())
				n++
			}
		}
		return n
	}

	require.Zero(t, count(monitor.Observe(grant(5, a))))
	require.Equal(t, 1, count(monitor.Observe(grant(5, a, b))))
	require.Zero(t, count(monitor.Observe(grant(5, a, b))), "only reported once")
	require.Zero(t, count(NewMonitor(&fakeDriver{}, newTestRoot(t)).Observe(grant(0, a, b))), "sharing a view is fine")
}

func TestMonitorFailures(t *testing.T) {
	pods := []Pod{{Name: "a", UID: podA}, {Name: "b", UID: podB}}
	grants := []Grant{{ClaimUID: "1", GPU: gpu0, Pods: pods[:1], Bytes: 5}, {ClaimUID: "2", GPU: gpu0, Pods: pods[1:], Bytes: 5}}

	t.Run("an error is reported once, and again after it was gone", func(t *testing.T) {
		driver := &fakeDriver{err: errors.New("oops")}
		monitor := NewMonitor(driver, newTestRoot(t))
		events := monitor.Observe(grants)
		require.Len(t, events, 3)
		require.Equal(t, "error reading GPU memory usage: oops", events[2].String())
		require.True(t, events[2].IsWarning())
		require.Empty(t, monitor.Observe(grants))
		driver.err = nil
		require.Empty(t, monitor.Observe(grants))
		driver.err = errors.New("oops")
		require.Len(t, monitor.Observe(grants), 1)
	})

	t.Run("one pod does not hide another", func(t *testing.T) {
		driver := &fakeDriver{
			used: map[string]uint64{"pod" + podB + " GPU-a": 6},
			errs: map[string]error{"pod" + podA + " GPU-a": errors.New("oops")},
		}
		events := NewMonitor(driver, newTestRoot(t, podA, podB)).Observe(grants)
		require.Len(t, events, 4)
		require.Equal(t, EventExceeded, events[2].Type)
		require.Equal(t, podB, events[2].Key.PodUID)
		require.ErrorContains(t, events[3].Err, "pod "+podA+" on GPU GPU-a: oops")
	})

	t.Run("a pod without a cgroup is not an error", func(t *testing.T) {
		events := NewMonitor(&fakeDriver{}, newTestRoot(t)).Observe(grants)
		require.Len(t, events, 2)
	})

	t.Run("wrong cgroup hierarchy", func(t *testing.T) {
		root := t.TempDir()
		events := NewMonitor(&fakeDriver{}, root).Observe(grants)
		require.ErrorContains(t, events[2].Err, "not a cgroup v2 hierarchy")

		require.NoError(t, os.WriteFile(filepath.Join(root, "cgroup.controllers"), nil, 0o644))
		events = NewMonitor(&fakeDriver{}, root).Observe(grants)
		require.ErrorContains(t, events[2].Err, "no cgroups of pods")
	})
}
