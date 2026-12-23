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
	"testing"

	"github.com/stretchr/testify/require"
)

const (
	usageA = "pod" + podA + " GPU-a"
	usageB = "pod" + podB + " GPU-a"
	mib    = uint64(1) << 20
)

func TestEnforce(t *testing.T) {
	key := Key{podA, "GPU-a"}
	one := func(limit Limit) map[Key]Limit {
		limit.PodName = "a"
		return map[Key]Limit{key: limit}
	}

	t.Run("limits are set once", func(t *testing.T) {
		driver, root := &fakeDriver{}, newTestRoot(t, podA, podB)
		limits := map[Key]Limit{
			key:             {Bytes: 6 * gib, Enforced: true},
			{podB, "GPU-a"}: {Bytes: 0, Enforced: true},
		}
		for range 2 {
			inUse, err := Enforce(driver, root, limits)
			require.NoError(t, err)
			require.Empty(t, inUse)
		}
		require.Equal(t, []string{usageA + " = 6442450944", usageB + " = 0"}, driver.sets)
	})

	t.Run("other pods are left alone", func(t *testing.T) {
		driver := &fakeDriver{}
		_, err := Enforce(driver, newTestRoot(t, podA), one(Limit{Bytes: 5}))
		require.NoError(t, err)
		require.Zero(t, driver.calls)
	})

	t.Run("pods that are not here are skipped", func(t *testing.T) {
		driver := &fakeDriver{}
		_, err := Enforce(driver, newTestRoot(t), one(Limit{Bytes: 5, Enforced: true}))
		require.NoError(t, err)
		require.Zero(t, driver.calls)
	})

	t.Run("no limit for admin access and whole GPUs", func(t *testing.T) {
		for _, limit := range []Limit{{Unlimited: true, Enforced: true}, {Bytes: 24 * gib, Whole: true, Enforced: true}} {
			driver := &fakeDriver{limits: map[string]uint64{usageA: 5}}
			_, err := Enforce(driver, newTestRoot(t, podA), one(limit))
			require.NoError(t, err)
			require.Equal(t, uint64(NoLimit), driver.limits[usageA])
		}
	})

	t.Run("memory in use is taken back bit by bit", func(t *testing.T) {
		driver, root := &fakeDriver{used: map[string]uint64{usageA: 500 * mib}, limits: map[string]uint64{usageA: 900 * mib}}, newTestRoot(t, podA)
		limit := one(Limit{Bytes: 100 * mib, Enforced: true})
		for _, used := range []uint64{500 * mib, 300 * mib} {
			driver.used[usageA] = used
			inUse, err := Enforce(driver, root, limit)
			require.NoError(t, err)
			require.Equal(t, []*InUseError{{Key: key, PodName: "a", UsedBytes: used, LimitBytes: 100 * mib}}, inUse)
			require.Equal(t, used, driver.limits[usageA], "it must not get more")
		}
		driver.used[usageA] = 100 * mib
		inUse, err := Enforce(driver, root, limit)
		require.NoError(t, err)
		require.Empty(t, inUse)
		require.Equal(t, 100*mib, driver.limits[usageA])
	})

	t.Run("a limit is never raised to what is in use", func(t *testing.T) {
		// This is a pod from before that was lent memory by hand, for example.
		driver := &fakeDriver{used: map[string]uint64{usageA: 500 * mib}, limits: map[string]uint64{usageA: 300 * mib}}
		inUse, err := Enforce(driver, newTestRoot(t, podA), one(Limit{Bytes: 100 * mib, Enforced: true}))
		require.NoError(t, err)
		require.Len(t, inUse, 1)
		require.Equal(t, 300*mib, driver.limits[usageA])
	})

	t.Run("usage that goes up and down", func(t *testing.T) {
		driver := &fakeDriver{used: map[string]uint64{usageA: 500 * mib}}
		n := 0
		driver.onSet = func(id string) {
			if n++; n == 4 {
				driver.used[id] = 50 * mib
			}
		}
		inUse, err := Enforce(driver, newTestRoot(t, podA), one(Limit{Bytes: 100 * mib, Enforced: true}))
		require.NoError(t, err)
		require.Empty(t, inUse)
		require.Equal(t, 100*mib, driver.limits[usageA])
	})

	t.Run("the driver may round, but not ignore a limit", func(t *testing.T) {
		driver, root := &fakeDriver{round: func(b uint64) uint64 { return b &^ (2*mib - 1) }}, newTestRoot(t, podA)
		for range 2 {
			_, err := Enforce(driver, root, one(Limit{Bytes: 6_000_000_000, Enforced: true}))
			require.NoError(t, err)
		}
		require.Len(t, driver.sets, 1)

		driver = &fakeDriver{round: func(uint64) uint64 { return NoLimit }}
		_, err := Enforce(driver, root, one(Limit{Bytes: 0, Enforced: true}))
		require.ErrorIs(t, err, ErrRefused)
	})

	t.Run("an error for one pod does not affect others", func(t *testing.T) {
		driver := &fakeDriver{errs: map[string]error{usageA: errors.New("oops")}}
		_, err := Enforce(driver, newTestRoot(t, podA, podB), map[Key]Limit{
			key:             {PodName: "a", Bytes: 1, Enforced: true},
			{podB, "GPU-a"}: {PodName: "b", Bytes: 0, Enforced: true},
		})
		require.ErrorContains(t, err, "error limiting pod a ("+podA+") on GPU GPU-a: oops")
		require.Equal(t, []string{usageB + " = 0"}, driver.sets)
	})
}

func TestCheckSupport(t *testing.T) {
	root := newTestRoot(t)
	require.NoError(t, CheckSupport(&fakeDriver{}, root, []string{"GPU-a"}))
	require.ErrorIs(t, CheckSupport(&fakeDriver{err: ErrNotSupported}, root, []string{"GPU-a"}), ErrNotSupported)
	err := CheckSupport(&fakeDriver{errs: map[string]error{"kubepods GPU-b": ErrNotSupported}}, root, []string{"GPU-a", "GPU-b"})
	require.ErrorIs(t, err, ErrNotSupported)
	require.ErrorContains(t, err, "GPU-b")

	err = CheckSupport(&fakeDriver{}, t.TempDir(), nil)
	require.Error(t, err)
	require.NotErrorIs(t, err, ErrNotSupported, "this may be fixed without another driver")
}
