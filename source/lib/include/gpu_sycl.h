// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once
#include <assert.h>
#include <stdio.h>

#include <string>
#include <vector>

#include <sycl/sycl.hpp>

#include "errors.h"

namespace deepmd {

inline sycl::queue& dp_sycl_queue() {
  static sycl::queue q(sycl::gpu_selector_v);
  return q;
}

template <typename FPTYPE>
void memcpy_host_to_device(FPTYPE* device, const std::vector<FPTYPE>& host) {
  dp_sycl_queue()
      .memcpy(device, &host[0], sizeof(FPTYPE) * host.size())
      .wait();
}

template <typename FPTYPE>
void memcpy_host_to_device(FPTYPE* device, const FPTYPE* host, const int size) {
  dp_sycl_queue().memcpy(device, host, sizeof(FPTYPE) * size).wait();
}

template <typename FPTYPE>
void memcpy_device_to_host(const FPTYPE* device, std::vector<FPTYPE>& host) {
  dp_sycl_queue()
      .memcpy(&host[0], device, sizeof(FPTYPE) * host.size())
      .wait();
}

template <typename FPTYPE>
void memcpy_device_to_host(const FPTYPE* device, FPTYPE* host, const int size) {
  dp_sycl_queue().memcpy(host, device, sizeof(FPTYPE) * size).wait();
}

template <typename FPTYPE>
void malloc_device_memory(FPTYPE*& device, const std::vector<FPTYPE>& host) {
  device = sycl::malloc_device<FPTYPE>(host.size(), dp_sycl_queue());
}

template <typename FPTYPE>
void malloc_device_memory(FPTYPE*& device, const int size) {
  device = sycl::malloc_device<FPTYPE>(size, dp_sycl_queue());
}

template <typename FPTYPE>
void malloc_device_memory_sync(FPTYPE*& device,
                               const std::vector<FPTYPE>& host) {
  device = sycl::malloc_device<FPTYPE>(host.size(), dp_sycl_queue());
  memcpy_host_to_device(device, host);
}

template <typename FPTYPE>
void malloc_device_memory_sync(FPTYPE*& device,
                               const FPTYPE* host,
                               const int size) {
  device = sycl::malloc_device<FPTYPE>(size, dp_sycl_queue());
  memcpy_host_to_device(device, host, size);
}

template <typename FPTYPE>
void delete_device_memory(FPTYPE*& device) {
  if (device != NULL) {
    sycl::free(device, dp_sycl_queue());
  }
}

template <typename FPTYPE>
void memset_device_memory(FPTYPE* device, const int var, const int size) {
  dp_sycl_queue().memset(device, var, sizeof(FPTYPE) * size).wait();
}

}  // namespace deepmd