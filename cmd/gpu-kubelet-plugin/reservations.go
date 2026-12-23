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
	"reflect"
	"strings"
	"time"

	resourceapi "k8s.io/api/resource/v1"
	"k8s.io/client-go/tools/cache"
	"k8s.io/klog/v2"

	configapi "github.com/NVIDIA/k8s-dra-driver-gpu/api/nvidia.com/resource/v1beta1"
	"github.com/NVIDIA/k8s-dra-driver-gpu/internal/shelf"
	"github.com/NVIDIA/k8s-dra-driver-gpu/pkg/featuregates"
	nvinformers "github.com/NVIDIA/k8s-dra-driver-gpu/pkg/nvidia.com/informers/externalversions"
)

// reservationsInterval is how late memory may be hidden or made available again
// when a reservation says so. Changes of reservations and claims apply at once.
const reservationsInterval = 5 * time.Second

// reservations is what the division of GPUs between their shelves depends on.
type reservations struct {
	nodeName        string
	ledgerNamespace string
	// informer has the GpuReservations in the ledger namespace.
	informer cache.SharedIndexInformer
	// claims are all claims in the cluster.
	claims cache.SharedIndexInformer
	now    func() time.Time
}

func newReservations(config *Config, claims cache.SharedIndexInformer) *reservations {
	factory := nvinformers.NewSharedInformerFactoryWithOptions(config.clientsets.Nvidia, 0, nvinformers.WithNamespace(config.flags.ledgerNamespace))
	return &reservations{
		nodeName:        config.flags.nodeName,
		ledgerNamespace: config.flags.ledgerNamespace,
		informer:        factory.Resource().V1beta1().GpuReservations().Informer(),
		claims:          claims,
		now:             time.Now,
	}
}

// synced returns false until all reservations are known. Advertising GPUs before
// that would give reserved memory away.
func (r *reservations) synced() bool {
	return r == nil || (r.informer.HasSynced() && r.claims.HasSynced())
}

// divideGpu returns how the memory of a full GPU is split between its shelves.
func (s *DeviceState) divideGpu(gpu *GpuInfo) shelf.Division {
	r := s.reservations
	if r == nil {
		return shelf.Division{OrdinaryBytes: gpu.memoryBytes}
	}

	var reserved []shelf.Reservation
	for _, obj := range r.informer.GetIndexer().List() {
		reservation, ok := obj.(*configapi.GpuReservation)
		if !ok || reservation.Spec.NodeName != r.nodeName || reservation.Spec.GpuUUID != gpu.UUID || validateReservation(reservation) != nil {
			continue
		}
		reserved = append(reserved, shelf.Reservation{
			Name:        reservation.Name,
			MemoryBytes: uint64(reservation.Spec.Memory.Value()),
			HideAt:      reservation.Spec.HideAt.Time,
			StartAt:     reservation.Spec.StartAt.Time,
			EndAt:       reservation.Spec.EndAt.Time,
		})
	}

	var claims []*resourceapi.ResourceClaim
	for _, obj := range r.claims.GetIndexer().List() {
		if claim, ok := obj.(*resourceapi.ResourceClaim); ok {
			claims = append(claims, claim)
		}
	}
	used := shelf.Used(claims, DriverName, r.nodeName, func(device string) uint64 {
		if allocatable, ok := s.allocatable[device]; ok && allocatable.Type() == GpuDeviceType {
			return allocatable.Gpu.memoryBytes
		}
		return 0
	})
	return shelf.Divide(gpu.CanonicalName(), gpu.memoryBytes, reserved, used, r.now())
}

// DivideGpus returns how the memory of each full GPU is split between its shelves,
// by the name of the GPU device.
func (s *DeviceState) DivideGpus() map[string]shelf.Division {
	s.Lock()
	defer s.Unlock()

	divisions := make(map[string]shelf.Division)
	for name, allocatable := range s.allocatable {
		if allocatable.Type() == GpuDeviceType {
			divisions[name] = s.divideGpu(allocatable.Gpu)
		}
	}
	return divisions
}

// validateReservation repeats what the API server checks if its definition of
// GpuReservations is up to date. The API server refuses all devices of this node if
// the name of one of them is not valid.
func validateReservation(r *configapi.GpuReservation) error {
	switch {
	case len(r.Name) > configapi.GpuReservationNameMaxLength || strings.Contains(r.Name, "."):
		return fmt.Errorf("the name must not have more than %d characters, and must not contain dots", configapi.GpuReservationNameMaxLength)
	case r.Spec.Memory.Sign() <= 0:
		return fmt.Errorf("memory must be greater than zero: %s", r.Spec.Memory.String())
	case r.Spec.HideAt.After(r.Spec.StartAt.Time):
		return fmt.Errorf("hideAt must not be after startAt")
	case !r.Spec.StartAt.Before(&r.Spec.EndAt):
		return fmt.Errorf("endAt must be after startAt")
	}
	return nil
}

// checkReservation logs why a reservation for this node has no effect.
func (s *DeviceState) checkReservation(reservation *configapi.GpuReservation) {
	if reservation.Spec.NodeName != s.reservations.nodeName {
		return
	}
	if err := validateReservation(reservation); err != nil {
		klog.Errorf("GPU reservations: ignoring %s: %v", reservation.Name, err)
		return
	}
	s.Lock()
	defer s.Unlock()
	for _, allocatable := range s.allocatable {
		if allocatable.Type() == GpuDeviceType && allocatable.Gpu.UUID == reservation.Spec.GpuUUID {
			return
		}
	}
	klog.Errorf("GPU reservations: ignoring %s: this node has no full GPU %s", reservation.Name, reservation.Spec.GpuUUID)
}

// checkReservedShelves refuses to prepare reserved memory for anyone but whoever
// keeps the ledger. The name of a reservation is not a secret: it is part of the
// devices that are advertised.
func (s *DeviceState) checkReservedShelves(claim *resourceapi.ResourceClaim) error {
	if claim.Status.Allocation == nil {
		return nil
	}
	for _, result := range claim.Status.Allocation.Devices.Results {
		if result.Driver != DriverName {
			continue
		}
		if _, _, isReserved := shelf.ParseReservedName(result.Device); !isReserved {
			continue
		}
		if s.reservations == nil {
			return fmt.Errorf("device %s requires the feature gate %s", result.Device, featuregates.GPUReservations)
		}
		if claim.Namespace != s.reservations.ledgerNamespace {
			return fmt.Errorf("claims in namespace %s may not use reserved GPU memory: %s", claim.Namespace, result.Device)
		}
	}
	return nil
}

// watchReservations keeps the advertised devices in line with reservations, and
// with the claims that use them.
func (d *driver) watchReservations(ctx context.Context, config *Config) {
	r := d.state.reservations

	changed := make(chan struct{}, 1)
	notify := func(any) {
		select {
		case changed <- struct{}{}:
		default:
		}
	}
	check := func(obj any) {
		if reservation, ok := obj.(*configapi.GpuReservation); ok {
			d.state.checkReservation(reservation)
		}
		notify(obj)
	}
	for informer, handler := range map[cache.SharedIndexInformer]cache.ResourceEventHandlerFuncs{
		r.informer: {AddFunc: check, UpdateFunc: func(_, obj any) { check(obj) }, DeleteFunc: notify},
		r.claims:   {AddFunc: notify, UpdateFunc: func(_, obj any) { notify(obj) }, DeleteFunc: notify},
	} {
		if _, err := informer.AddEventHandler(handler); err != nil {
			klog.Errorf("GPU reservations: changes apply up to %s late: %v", reservationsInterval, err)
		}
	}

	go r.informer.RunWithContext(ctx)
	for !waitUntilSynced(ctx, r.synced) {
		if ctx.Err() != nil {
			return
		}
		klog.Errorf("GPU reservations: still unknown, so the devices of this node are not advertised, or not updated. Is the CustomResourceDefinition of GpuReservation installed?")
	}

	var published map[string]shelf.Division
	for {
		divisions := d.state.DivideGpus()
		if !reflect.DeepEqual(divisions, published) {
			if err := d.publishResources(ctx, config); err != nil {
				klog.Errorf("GPU reservations: failed to publish resources: %v", err)
			} else {
				klog.Infof("GPU reservations: memory is now divided as follows: %+v", divisions)
				published = divisions
			}
		}

		select {
		case <-ctx.Done():
			return
		case <-changed:
		case <-time.After(reservationsInterval):
		}
	}
}

func waitUntilSynced(ctx context.Context, synced cache.InformerSynced) bool {
	ctx, cancel := context.WithTimeout(ctx, time.Minute)
	defer cancel()
	return cache.WaitForCacheSync(ctx.Done(), synced)
}
