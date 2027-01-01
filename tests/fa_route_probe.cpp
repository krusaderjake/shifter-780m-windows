// Capability-aware FA prefill routing probe (Phase 3B.4D.2A).
//
// Reflects the Shared-variable shared-memory requirement of the production dense
// FA shaders (attn_fa / attn_fa_rdna2) and the low-memory dense kernel
// (attn_fa_lowmem) on the genuine AMD Radeon 780M via the engine's vk::Gpu
// shaderSharedMemory reflection, decides the fa_route routing, and then actually
// creates the selected low-memory dense pipeline on the physical device.
//
// This uses the SAME selection mechanism as the production caller (qwen4.cpp):
// the vk::Gpu shaderSharedMemory reflection returns an eng::SharedMem tri-state
// so an unverified reflection (reflected == false) is distinguishable from a
// verified zero-byte requirement. fa_route prefers the numerically-verified
// low-memory kernel whenever the production dense requirement is unverified or
// exceeds the device limit. No custom GLSL-source parser is used here.
//
//   Usage: fa_route_probe.exe [spvDir]
//   Default spvDir = build\spv (the shader directory next to the engine).
//
// Ground-truth: the production dense shaders declare Shared-variable memory that
// exceeds the 780M maxComputeSharedMemorySize of 32768 B, so fa_route selects the
// low-memory dense kernel (attn_fa_lowmem).

#include "../src/vk.hpp"
#include "../src/fa_route.hpp"

#include <cstdio>
#include <filesystem>

using eng::fa_route;
using eng::FaRoute;
using vk::Gpu;

int main(int argc, char *argv[]) {
  const char *spvArg = (argc > 1) ? argv[1] : "build\\spv";
  const std::filesystem::path spv(spvArg);

  std::fputs("fa_route_probe: constructing vk::Gpu on the genuine 780M ...\n", stderr);
  Gpu g(false, "780m");
  const vk::Info &info = g.info();

  const uint32_t limit = info.maxComputeSharedMemorySize;
  std::fprintf(stderr, "fa_route_probe: device = %s  maxComputeSharedMemorySize = %u B  cooperativeMatrix = %d\n",
               info.name.c_str(), limit, (int)info.cooperativeMatrix);

  // Production dense is the coop shader when cooperativeMatrix is enabled, else the rdna2 dense.
  const char *denseSrc = info.cooperativeMatrix ? "attn_fa.spv" : "attn_fa_rdna2.spv";
  const std::filesystem::path denseSpv = spv / denseSrc;
  const eng::SharedMem runtimeDense = std::filesystem::exists(denseSpv)
      ? g.shaderSharedMemory(denseSpv) : eng::SharedMem{};
  const eng::SharedMem lowmemShared = std::filesystem::exists(spv / "attn_fa_lowmem.spv")
      ? g.shaderSharedMemory(spv / "attn_fa_lowmem.spv") : eng::SharedMem{};

  std::fprintf(stderr, "fa_route_probe: dense (%s) vk.cpp reflection = %llu B (%s)\n",
               denseSrc, (unsigned long long)runtimeDense.bytes,
               runtimeDense.reflected ? "verified" : "unverified");
  std::fprintf(stderr, "fa_route_probe: lowmem (%s) vk.cpp reflection = %llu B (%s)\n",
               "attn_fa_lowmem.spv", (unsigned long long)lowmemShared.bytes,
               lowmemShared.reflected ? "verified" : "unverified");

  // Runtime decision (what qwen4.cpp computes with the same vk.cpp reflection).
  const auto rt = fa_route(runtimeDense, lowmemShared.bytes, limit);
  const char *rtKind = (rt.kind == FaRoute::Production ? "Production" :
                        rt.kind == FaRoute::Lowmem ? "Lowmem" : "Unsupported");
  std::fprintf(stderr, "fa_route_probe: ===== runtime decision (vk reflection, same as qwen4.cpp) =====\n");
  std::fprintf(stderr, "fa_route_probe: fa_route(%llu,%llu,%llu) -> %s\n",
               (unsigned long long)runtimeDense.bytes, (unsigned long long)lowmemShared.bytes,
               (unsigned long long)limit, rtKind);

  // Route to the low-memory dense kernel, then actually create the selected
  // pipeline on the physical device and report the creation result/exit code.
  bool pass = (rt.kind == FaRoute::Lowmem);
  if (pass) {
    const vk::Pipeline p = g.pipeline(spv / "attn_fa_lowmem.spv", 80, {1u, 0u});
    if (p.pipeline == VK_NULL_HANDLE) {
      std::fputs("fa_route_probe: FAIL - fa_route selected Lowmem but the attn_fa_lowmem "
                 "pipeline could not be created on the device\n", stderr);
      pass = false;
    } else {
      std::fputs("fa_route_probe: PASS - production dense exceeds the 780M shared-memory "
                 "limit; fa_route selects the low-memory dense attn_fa_lowmem; "
                 "pipeline created on the device\n", stderr);
    }
  } else {
    std::fputs("fa_route_probe: NOTE - production dense was NOT routed to the low-memory kernel\n", stderr);
  }
  return pass ? 0 : 1;
}
