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
	"time"
)

// ErrRefused is returned by [Limits.Set] if the NVIDIA driver refuses a limit.
var ErrRefused = errors.New("limit refused by the NVIDIA driver")

const (
	// The usage of a pod that computes goes up and down all the time.
	lowerAttempts = 5
	lowerInterval = 10 * time.Millisecond

	// The NVIDIA driver may round limits.
	limitGranularity = uint64(2) << 20
)

// InUseError means that a pod uses more memory than it may from now on. It keeps
// what it has, but cannot get more.
type InUseError struct {
	Key       Key
	PodName   string
	UsedBytes uint64
	// LimitBytes is the limit that could not be set.
	LimitBytes uint64
}

func (e *InUseError) Error() string {
	return fmt.Sprintf("pod %s (%s) still uses %d bytes of GPU %s, it may only use %d bytes",
		e.PodName, e.Key.PodUID, e.UsedBytes, e.Key.GPUUUID, e.LimitBytes)
}

// CheckSupport returns an error if the limits of the given GPUs are not
// accessible. This is [ErrNotSupported] if it will stay like that until the
// NVIDIA driver is replaced.
func CheckSupport(driver Driver, cgroupRoot string, gpuUUIDs []string) error {
	cgroup, err := podsCgroup(cgroupRoot)
	if err != nil {
		return err
	}
	return driver.WithLimits(func(limits Limits) error {
		var errs []error
		for _, uuid := range gpuUUIDs {
			if _, err := limits.Get(uuid, cgroup); err != nil {
				errs = append(errs, fmt.Errorf("GPU %s: %w", uuid, err))
			}
		}
		return errors.Join(errs...)
	})
}

// Enforce makes the NVIDIA driver enforce the limits, except those that are not
// marked as [Limit.Enforced]. Pods without a cgroup on this node are skipped.
//
// Pods that use more than their limit are limited to what they use, and returned.
// Calling this again takes back what they freed since.
func Enforce(driver Driver, cgroupRoot string, podLimits map[Key]Limit) ([]*InUseError, error) {
	var errs []error
	var allInUse []*InUseError
	cgroups := make(map[Key]string)
	for _, key := range sortedKeys(podLimits) {
		if !podLimits[key].Enforced {
			continue
		}
		cgroup, err := PodCgroup(cgroupRoot, key.PodUID)
		switch {
		case err == nil:
			cgroups[key] = cgroup
		case !errors.Is(err, ErrNoPodCgroup):
			errs = append(errs, err)
		}
	}
	if len(cgroups) == 0 {
		return nil, errors.Join(errs...)
	}

	err := driver.WithLimits(func(limits Limits) error {
		var errs []error
		for _, key := range sortedKeys(cgroups) {
			limit := podLimits[key]
			want := limit.Bytes
			if limit.Unlimited || limit.Whole {
				want = NoLimit
			}
			err := setLimit(limits, key.GPUUUID, cgroups[key], want)
			var inUse *InUseError
			if errors.As(err, &inUse) {
				inUse.Key, inUse.PodName = key, limit.PodName
				allInUse = append(allInUse, inUse)
				continue
			}
			if err != nil {
				if _, e := PodCgroup(cgroupRoot, key.PodUID); errors.Is(e, ErrNoPodCgroup) {
					// The pod has just finished.
					continue
				}
				err = fmt.Errorf("error limiting pod %s (%s) on GPU %s: %w", limit.PodName, key.PodUID, key.GPUUUID, err)
			}
			errs = append(errs, err)
		}
		return errors.Join(errs...)
	})
	return allInUse, errors.Join(append(errs, err)...)
}

func setLimit(limits Limits, gpuUUID string, cgroup string, want uint64) error {
	for attempt := 0; ; attempt++ {
		usage, err := limits.Get(gpuUUID, cgroup)
		if err != nil {
			return err
		}
		if sameLimit(usage.LimitBytes, want) {
			return nil
		}
		if attempt == lowerAttempts {
			if usage.UsedBytes > want {
				return &InUseError{UsedBytes: usage.UsedBytes, LimitBytes: want}
			}
			return fmt.Errorf("%w: %d bytes, while %d bytes are used", ErrRefused, want, usage.UsedBytes)
		}
		if attempt > 0 {
			time.Sleep(lowerInterval)
		}

		err = limits.Set(gpuUUID, cgroup, want)
		if err == nil {
			// Read it back, rather than letting a pod start without a limit.
			continue
		}
		if !errors.Is(err, ErrRefused) {
			return err
		}
		// Keep the pod from getting even more in the meantime.
		if usage.UsedBytes > want && usage.UsedBytes < usage.LimitBytes {
			if err := limits.Set(gpuUUID, cgroup, usage.UsedBytes); err != nil && !errors.Is(err, ErrRefused) {
				return err
			}
		}
	}
}

func sameLimit(a, b uint64) bool {
	if a == b {
		return true
	}
	// "Nothing" and "everything" must be exact.
	if min(a, b) == 0 || max(a, b) == NoLimit {
		return false
	}
	return max(a, b)-min(a, b) < limitGranularity
}
