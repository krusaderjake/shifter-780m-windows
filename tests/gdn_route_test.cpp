// Capability-aware GDN recurrent routing decision (Phase 3B.4E.2C.4A).
//
// Host (pure C++, no Vulkan) exercises eng::gdn_route from src/gdn_route.hpp and
// reports the exact decision for 11 deterministic cases. The physical probe
// reflects gdn_rec_b/gdn_rec_s via vk::Gpu shaderSharedMemory on the genuine AMD
// Radeon 780M, decides gdn_route, and creates ONLY the device-compatible
// gdn_rec_s pipeline (never gdn_rec_b).
#include "../src/gdn_route.hpp"
#include "../src/vk.hpp"

#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <string>

using eng::gdn_route;
using eng::GdnRoute;

static int checks = 0;

static const char *routeName(GdnRoute r) {
  switch (r) {
    case GdnRoute::Cooperative: return "Cooperative";
    case GdnRoute::Sequential: return "Sequential";
    case GdnRoute::Unsupported: return "Unsupported";
  }
  return "?";
}

// Host case: gdn_route(coopMatrix, SharedMem{reflected, coop}, SharedMem{reflected, seq}, limit).
static void expect(bool coopMatrix, bool coopReflected, uint64_t coop,
                   bool seqReflected, uint64_t seq, uint64_t limit,
                   GdnRoute expected, const char *label) {
  const eng::SharedMem cs{coopReflected, coop};
  const eng::SharedMem ss{seqReflected, seq};
  const auto r = gdn_route(coopMatrix, cs, ss, limit);
  checks++;
  std::fprintf(stderr, "[%s] %s -> %s (coop=%s,%llu seq=%s,%llu limit=%llu)\n",
      (r == expected ? "ok  " : "FAIL"), label, routeName(r),
      coopReflected ? "verified" : "unknown", (unsigned long long)coop,
      seqReflected ? "verified" : "unknown", (unsigned long long)seq,
      (unsigned long long)limit);
  if (r != expected)
    throw std::runtime_error("gdn_route: wrong decision for " + std::string(label));
}

int main(int argc, char *argv[]) {
  // ---- Host decision table (11 cases). ----
  //   Cooperative first when supported+verified+limit known nonzero+req<=limit;
  //   else Sequential when verified+known nonzero+req<=limit; else Unsupported.
  //   Unknown (reflected==false) is never treated as a verified zero.

  // 1. coop supported, verified, limit known, coop req fits -> Cooperative.
  expect(true, true, 1000, true, 500, 32768, GdnRoute::Cooperative, "coop fits (coop=true)");
  // 2. coop exceeds, seq fits, limit known -> Sequential.
  expect(true, true, 59520, true, 1536, 32768, GdnRoute::Sequential, "coop exceeds, seq fits (780M)");
  // 3. both exceed, limit known -> Unsupported.
  expect(true, true, 40000, true, 40000, 32768, GdnRoute::Unsupported, "both exceed");
  // 4. limit unknown (0), both verified -> Unsupported (limit not known nonzero).
  expect(true, true, 1000, true, 500, 0, GdnRoute::Unsupported, "unknown limit");
  // 5. coop supported but unverified (reflected=false), seq fits -> Sequential.
  expect(true, false, 1000, true, 1536, 32768, GdnRoute::Sequential, "coop unknown, seq verified");
  // 6. coop verified == limit -> Cooperative (boundary equal).
  expect(true, true, 32768, true, 500, 32768, GdnRoute::Cooperative, "coop == limit");
  // 7. coop verified == limit+1, seq fits -> Sequential.
  expect(true, true, 32769, true, 1536, 32768, GdnRoute::Sequential, "coop == limit+1");
  // 8. coop NOT supported, seq verified fits -> Sequential.
  expect(false, true, 1000, true, 1536, 32768, GdnRoute::Sequential, "coop unsupported, seq fits");
  // 9. coop NOT supported, seq unverified -> Unsupported (seq unverified).
  expect(false, true, 1000, false, 1536, 32768, GdnRoute::Unsupported, "seq unknown");
  // 10. coop verified exceeds, seq verified-zero (0 B) -> Sequential.
  expect(true, true, 59520, true, 0, 32768, GdnRoute::Sequential, "seq verified-zero");
  // 11. both unverified -> Unsupported.
  expect(true, false, 1000, false, 1536, 32768, GdnRoute::Unsupported, "both unknown");

  std::fprintf(stderr, "gdn_route_test host: %d checks passed\n", checks);

  // ---- Physical 780M probe (AMD Radeon 780M). ----
  const char *spvArg = (argc > 1) ? argv[1] : "build\\spv";
  const std::filesystem::path spv(spvArg);

  std::fputs("gdn_route_test: constructing vk::Gpu on the genuine 780M ...\n", stderr);
  vk::Gpu g(false, "780m");
  const vk::Info &info = g.info();

  // Vendor identity (AMD = 0x1002): enumerate devices, gather caps, match the
  // exact device the Gpu reports and confirm its vendor ID.
  const std::string devName = info.name;
  bool foundVendor = false; uint32_t vendor = 0;
  {
    const auto inv = vk::enumerate_vulkan_devices();
    for (auto& phys : inv.devices) {
      vk::DeviceCaps caps;
      vk::gather_device_caps(phys, caps);
      std::fprintf(stderr, "gdn_route_test: enumerated device vendor=%u (%X) name='%s' cooperativeMatrix=%d maxComputeSharedMemorySize=%u\n",
                     caps.vendorID, caps.vendorID, caps.name.c_str(),
                     (int)caps.cooperativeMatrix, caps.maxComputeSharedMemorySize);
      if (caps.name == devName) {
        vendor = caps.vendorID; foundVendor = (caps.vendorID == 0x1002u);
      }
    }
  }
  std::fprintf(stderr, "gdn_route_test: genuine 780M vendor = %X (expect 0x1002) %s\n",
               vendor, foundVendor ? "OK" : "FAIL");
  bool pass = foundVendor;

  // Device capabilities reported by the Gpu.
  std::fprintf(stderr, "gdn_route_test: device = %s cooperativeMatrix = %d maxComputeSharedMemorySize = %u B\n",
               info.name.c_str(), (int)info.cooperativeMatrix, info.maxComputeSharedMemorySize);
  if (!(info.cooperativeMatrix && info.maxComputeSharedMemorySize == 32768u)) {
    std::fputs("gdn_route_test: FAIL - device capabilities not as expected\n", stderr);
    pass = false;
  }

  // Shader Shared-variable reflection via vk::Gpu shaderSharedMemory.
  const auto rtB = std::filesystem::exists(spv / "gdn_rec_b.spv")
      ? g.shaderSharedMemory(spv / "gdn_rec_b.spv") : eng::SharedMem{};
  const auto rtS = std::filesystem::exists(spv / "gdn_rec_s.spv")
      ? g.shaderSharedMemory(spv / "gdn_rec_s.spv") : eng::SharedMem{};
  std::fprintf(stderr, "gdn_route_test: gdn_rec_b.spv reflection = %llu B (%s)\n",
               (unsigned long long)rtB.bytes, rtB.reflected ? "verified" : "unverified");
  std::fprintf(stderr, "gdn_route_test: gdn_rec_s.spv reflection = %llu B (%s)\n",
               (unsigned long long)rtS.bytes, rtS.reflected ? "verified" : "unverified");
  if (!(rtB.reflected && rtB.bytes == 59520ull && rtS.reflected && rtS.bytes == 1536ull)) {
    std::fputs("gdn_route_test: FAIL - shaderSharedMemory reflection mismatch\n", stderr);
    pass = false;
  }

  // Routing decision on the physical device.
  const auto d = gdn_route(info.cooperativeMatrix, rtB, rtS, info.maxComputeSharedMemorySize);
  std::fprintf(stderr, "gdn_route_test: gdn_route(cooperativeMatrix=%d, b=%llu, s=%llu, limit=%llu) -> %s\n",
               (int)info.cooperativeMatrix, (unsigned long long)rtB.bytes,
               (unsigned long long)rtS.bytes, (unsigned long long)info.maxComputeSharedMemorySize,
               routeName(d));
  bool decidedSequential = (d == GdnRoute::Sequential);
  std::fprintf(stderr, "gdn_route_test: decision = %s\n", routeName(d));
  if (!decidedSequential) {
    std::fputs("gdn_route_test: FAIL - expected Sequential on the genuine 780M\n", stderr);
    pass = false;
  }

  // Create the device-compatible gdn_rec_s pipelines on the physical 780M:
  // the {0u} probe AND the production sequential {1u} specialization (both
  // 96-byte RecSPush ABI). Require BOTH pipeline handles valid. Never create
  // the oversized cooperative gdn_rec_b on the 780M.
  vk::Pipeline p0 = vk::Pipeline{};
  vk::Pipeline p1 = vk::Pipeline{};
  if (decidedSequential) {
    p0 = g.pipeline(spv / "gdn_rec_s.spv", 96, {0u});
    p1 = g.pipeline(spv / "gdn_rec_s.spv", 96, {1u});
    if (p0.pipeline == VK_NULL_HANDLE) {
      std::fputs("gdn_route_test: FAIL - gdn_rec_s {0u} pipeline could not be created on the device\n", stderr);
      pass = false;
    } else if (p1.pipeline == VK_NULL_HANDLE) {
      std::fputs("gdn_route_test: FAIL - gdn_rec_s {1u} production pipeline could not be created on the device\n", stderr);
      pass = false;
    } else {
      std::fputs("gdn_route_test: PASS - genuine AMD Radeon 780M: cooperative gdn_rec_b (59520 B) exceeds the 32768 B limit; "
                 "both the {0u} probe and the production {1u} gdn_rec_s pipelines created on the device; gdn_rec_b NOT created\n", stderr);
    }
  }
  std::fprintf(stderr, "gdn_route_test: %d checks passed\n", checks);
  return pass ? 0 : 1;
}
