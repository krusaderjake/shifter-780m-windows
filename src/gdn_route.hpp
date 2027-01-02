#pragma once
// Capability-aware GDN recurrent routing decision (Phase 3B.4E.2C.4A).
//
// The chunkwise parallel GDN recurrence kernel (gdn_rec_b.spv) declares
// Shared-variable shared memory (59520 B) that exceeds the AMD Radeon 780M
// maxComputeSharedMemorySize of 32768 B. The small-batch sequential kernel
// (gdn_rec_s.spv) declares only 1536 B, so it fits where the cooperative kernel
// cannot. This header decides, purely from shared-memory numbers and device
// limits, which GDN recurrence path to use without creating a Vulkan pipeline.
// It is intentionally free of Vulkan so the routing test
// (tests/gdn_route_test.cpp) runs on any host. Reuses the eng::SharedMem
// tri-state from src/fa_route.hpp (verified "zero" vs unknown).

#include <cstdint>
#include "fa_route.hpp"

namespace eng {

// Outcome of the GDN recurrence routing decision.
enum class GdnRoute { Cooperative, Sequential, Unsupported };

// Decide the GDN recurrence path.
//   cooperativeMatrix : device supports the cooperative-matrix extension.
//   cooperativeShared : gdn_rec_b.spv's verified Shared-variable requirement.
//   sequentialShared  : gdn_rec_s.spv's verified Shared-variable requirement.
//   deviceSharedLimit : device maxComputeSharedMemorySize (0 = not reported).
// Returns Cooperative first when the cooperative matrix kernel is supported,
// verified, the device limit is known nonzero, and its requirement fits; else
// Sequential when only the sequential kernel is verified, the limit is known
// nonzero, and its requirement fits; else Unsupported. An unknown requirement
// (reflected == false) is never treated as a verified zero, so an unverified
// cooperative kernel never routes Cooperative.
inline GdnRoute gdn_route(bool cooperativeMatrix, SharedMem cooperativeShared,
                          SharedMem sequentialShared, uint64_t deviceSharedLimit) {
  bool knownLimit = (deviceSharedLimit > 0u);
  // Cooperative only when the extension is supported, the cooperative kernel's
  // requirement is verified, the device limit is known, and the requirement fits.
  bool cooperative_ok = cooperativeMatrix && cooperativeShared.reflected &&
                        knownLimit && (cooperativeShared.bytes <= deviceSharedLimit);
  if (cooperative_ok)
    return GdnRoute::Cooperative;
  // Sequential only when the sequential kernel's requirement is verified, the
  // device limit is known, and the requirement fits.
  bool sequential_ok = sequentialShared.reflected && knownLimit &&
                       (sequentialShared.bytes <= deviceSharedLimit);
  if (sequential_ok)
    return GdnRoute::Sequential;
  return GdnRoute::Unsupported;
}

} // namespace eng
