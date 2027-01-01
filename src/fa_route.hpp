#pragma once
// Capability-aware FA prefill routing decision (Phase 3B.4D.2A).
//
// The production dense FA shaders (attn_fa / attn_fa_rdna2, split-K aware)
// declare Shared-variable shared memory that exceeds the AMD Radeon 780M
// maxComputeSharedMemorySize of 32768 B. The numerically-verified low-memory
// dense kernel (attn_fa_lowmem) declares only ~512 B, so it fits where the
// production dense shader cannot. This header decides, purely from shared-memory
// numbers and device limits, which dense prefill path to use without creating a
// Vulkan pipeline. It is intentionally free of Vulkan so the routing test
// (tests/fa_route_test.cpp) runs on any host.

#include <cstdint>

namespace eng {

// SPIR-V Shared-variable reflection result (M3: distinguish "unknown" from
// verified "zero"). `reflected` is true iff the module was parsed cleanly and
// `bytes` is then a verified requirement (possibly 0). `reflected` is false when
// the module could not be walked: `bytes` is unreliable and must never be
// treated as a verified zero, so routing prefers the numerically-verified
// low-memory kernel rather than an unverified incompatible one.
struct SharedMem {
  bool reflected = false;
  uint64_t bytes = 0;
};

// Outcome of the FA prefill routing decision.
struct FaRoute {
  enum Kind { Production, Lowmem, Unsupported };
  Kind kind = Production;
  uint64_t denseSharedBytes = 0;    // production dense FA shader's Shared requirement
  uint64_t lowmemSharedBytes = 0;   // low-memory dense kernel's Shared requirement
  uint64_t deviceSharedLimit = 0;   // device maxComputeSharedMemorySize (0 = not reported)
  bool knownLimit = false;          // device limit was reported (>0)
};

// Decide the dense prefill FA path.
//   denseShared : production dense FA shader's Shared-variable requirement (bytes).
//   lowmemShared: low-memory dense kernel's Shared-variable requirement (bytes).
//   deviceSharedLimit : device maxComputeSharedMemorySize (0 = not reported).
// Returns Production when the production dense shader fits, Lowmem when it does
// not fit but the low-memory kernel does (and when the device limit is unknown),
// and Unsupported when neither fits the device limit.
// Route using the production dense shader's reflection tri-state. If the dense
// requirement is unverified (reflected == false), prefer Lowmem; never route an
// unverified incompatible shader to Production.
inline FaRoute fa_route(const SharedMem &dense, uint64_t lowmemShared,
                        uint64_t deviceSharedLimit) {
  FaRoute r;
  r.denseSharedBytes = dense.bytes;
  r.lowmemSharedBytes = lowmemShared;
  r.deviceSharedLimit = deviceSharedLimit;
  r.knownLimit = (deviceSharedLimit > 0u);
  if (!dense.reflected) {
    // Unknown dense requirement: the production dense shader's Shared
    // requirement is unverified, so prefer the numerically-verified
    // low-memory kernel (fits wherever it runs).
    r.kind = FaRoute::Lowmem;
    return r;
  }
  if (!r.knownLimit) {
    // Unknown device limit: prefer the numerically-verified low-memory kernel.
    r.kind = FaRoute::Lowmem;
    return r;
  }
  if (dense.bytes <= deviceSharedLimit) {
    r.kind = FaRoute::Production;  // production dense shader fits -> keep it
  } else if (lowmemShared <= deviceSharedLimit) {
    r.kind = FaRoute::Lowmem;      // dense too big; low-memory kernel fits
  } else {
    r.kind = FaRoute::Unsupported; // neither fits the device limit
  }
  return r;
}

// Convenience overload for verified dense byte counts (routing test).
inline FaRoute fa_route(uint64_t denseShared, uint64_t lowmemShared,
                        uint64_t deviceSharedLimit) {
  return fa_route(SharedMem{true, denseShared}, lowmemShared, deviceSharedLimit);
}

// The low-memory dense kernel requires a clean GQA split: nh must be divisible
// by nkv so that kvh = h / (nh / nkv) is integral for every query head h.
// Returns true when the geometry is acceptable for the low-memory dense
// dispatch. (gl_WorkGroupID.x up to denseT and gl_WorkGroupID.y up to nh-1 are
// within every Vulkan device's workgroup limits; 128 threads per workgroup is
// trivially supported.)
inline bool fa_lowmem_geometry_ok(uint32_t nh, uint32_t nkv) {
  return (nh > 0u) && (nkv > 0u) && (nh % nkv == 0u);
}

} // namespace eng
