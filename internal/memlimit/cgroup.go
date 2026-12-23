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
	"regexp"
	"strings"
)

// DefaultCgroupRoot is where the cgroup v2 hierarchy of the host is expected.
// The NVIDIA driver is given full paths, so it should be mounted at the same path
// as on the host.
const DefaultCgroupRoot = "/sys/fs/cgroup"

// ErrNoPodCgroup is returned if a pod has no cgroup on this node: it does not
// run here, or not anymore.
var ErrNoPodCgroup = errors.New("pod has no cgroup on this node")

var podUIDPattern = regexp.MustCompile(`^[0-9a-f]{8}(-[0-9a-f]{4}){3}-[0-9a-f]{12}$`)

// PodCgroup returns the path of the cgroup that contains all containers of a
// pod. It supports the layouts of both kubelet cgroup drivers.
//
// The kubelet creates this cgroup before it asks a DRA driver to prepare the
// claims of the pod, and keeps it when containers are restarted.
func PodCgroup(root string, podUID string) (string, error) {
	// The UID may come from a claim. Do not let it point anywhere else.
	if !podUIDPattern.MatchString(podUID) {
		return "", fmt.Errorf("invalid pod UID: %q", podUID)
	}

	systemdUID := strings.ReplaceAll(podUID, "-", "_")
	candidates := []string{
		// Guaranteed pods are not nested in a cgroup for their QoS class.
		filepath.Join("kubepods.slice", "kubepods-pod"+systemdUID+".slice"),
		filepath.Join("kubepods", "pod"+podUID),
	}
	for _, qos := range []string{"burstable", "besteffort"} {
		candidates = append(candidates,
			filepath.Join("kubepods.slice", "kubepods-"+qos+".slice", "kubepods-"+qos+"-pod"+systemdUID+".slice"),
			filepath.Join("kubepods", qos, "pod"+podUID),
		)
	}

	for _, candidate := range candidates {
		path := filepath.Join(root, candidate)
		info, err := os.Stat(path)
		switch {
		case err == nil && info.IsDir():
			return path, nil
		case err != nil && !errors.Is(err, os.ErrNotExist):
			return "", fmt.Errorf("error looking up cgroup of pod %s: %w", podUID, err)
		}
	}
	return "", fmt.Errorf("%w: %s", ErrNoPodCgroup, podUID)
}

// podsCgroup returns the path of the cgroup that contains all pods. It is there as
// long as the kubelet runs, which tells a misconfiguration from a missing pod.
func podsCgroup(root string) (string, error) {
	if _, err := os.Stat(filepath.Join(root, "cgroup.controllers")); err != nil {
		return "", fmt.Errorf("%s is not a cgroup v2 hierarchy: %w", root, err)
	}
	for _, name := range []string{"kubepods.slice", "kubepods"} {
		path := filepath.Join(root, name)
		if _, err := os.Stat(path); err == nil {
			return path, nil
		}
	}
	return "", fmt.Errorf("no cgroups of pods in %s: it must be the cgroup hierarchy of the host", root)
}
