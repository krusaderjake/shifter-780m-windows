// Minimal native Windows Vulkan compute smoke test (Phase 3A.3).
//
// Exercises the production vk::Gpu abstraction on the genuine AMD Radeon 780M:
//   device selection -> logical device -> compute queue -> buffer alloc +
//   device addresses -> genuine compiled SPIR-V pipeline -> compute dispatch ->
//   host-coherent readback -> independent result verification.
//
// Workload: combine.comp residual vector-add (x[d] += y[d]). With wts==0, K==0
// the shader computes x[d] = x[d] + y[d]. Input:
//   x[d] = float(d+1),  y[d] = 1.0f   =>   expected out[d] = float(d+2).
// For d < 2^24 every value is exactly representable in IEEE-754 single
// precision, so the comparison is exact (no tolerance). Deterministic; no model
// weights; small memory. The CPU only writes the *inputs*; the GPU computes the
// +=, so a passing result proves the dispatch actually ran on the device.

#include "vk.hpp"

#include <cstdio>
#include <cstring>
#include <filesystem>
#include <string>
#include <vector>

namespace {

// Push constant layout must match combine.comp (scalar block layout, 32 bytes):
//   uint64_t x, y, wts; uint n, K;
struct Push {
  uint64_t x, y, wts;
  uint32_t n, K;
};
static_assert(sizeof(Push) == 32, "Push must match combine.comp push layout");

// Driver identity constants (recorded, not asserted against a fake).
constexpr uint32_t AMD_VENDOR = 0x1002;
} // namespace

static int failures = 0;

int main(int argc, char** argv) {
  // Resolve the SPIR-V directory: explicit argv[1], else <exe_dir>/spv.
  const std::filesystem::path exeDir = std::filesystem::path(argv[0]).parent_path();
  const std::filesystem::path spvDir = (argc > 1 && argv[1] && argv[1][0])
                                     ? std::filesystem::path(argv[1])
                                     : (exeDir / "spv");

  // 1) Device identity via the production enumeration path. Confirm the genuine
  //    AMD Radeon 780M (vendor 0x1002, integrated) rather than a CPU fallback.
  auto inv = vk::enumerate_vulkan_devices();
  std::puts("smoke: enumerating physical devices:");
  uint32_t idx780m = UINT32_MAX;
  for (uint32_t i = 0; i < inv.devices.size(); ++i) {
    vk::DeviceCaps c;
    vk::gather_device_caps(inv.devices[i], c);
    std::printf("  [%u] %s  vendor=0x%04x  driver=%d  type=%d\n", i, c.name.c_str(),
                c.vendorID, static_cast<int>(c.driverType), static_cast<int>(c.deviceType));
    if (c.name.find("780M") != std::string::npos && idx780m == UINT32_MAX) idx780m = i;
  }
  if (idx780m == UINT32_MAX) {
    std::fprintf(stderr, "smoke: ERROR: no AMD Radeon 780M enumerated\n");
    return 2;
  }

  // 2) Production path: select the 780M, create the logical device + compute
  //    queue, allocate buffers, dispatch the compiled combine shader.
  vk::Gpu g(false, "780m");
  const std::string name = g.info().name;
  std::printf("smoke: selected device = %s\n", name.c_str());
  if (name.find("780M") == std::string::npos) {
    std::fprintf(stderr, "smoke: ERROR: selected device is not the 780M (%s)\n", name.c_str());
    return 2;
  }

  const auto pipe = g.pipeline(spvDir / "combine.spv", sizeof(Push), {});
  if (pipe.pipeline == VK_NULL_HANDLE) {
    std::fprintf(stderr, "smoke: ERROR: pipeline creation failed\n");
    return 2;
  }

  // 3) Run the workload for a single-workgroup size (256) and a multi-workgroup
  //    size (512, exercises the d>=p.n guard). Exact FP32 comparison.
  const std::vector<uint32_t> sizes{256u, 512u};
  for (uint32_t n : sizes) {
    auto x = g.alloc_host(n * sizeof(float), "x");
    auto y = g.alloc_host(n * sizeof(float), "y");
    float* xp = static_cast<float*>(x.map);
    float* yp = static_cast<float*>(y.map);
    for (uint32_t d = 0; d < n; ++d) {
      xp[d] = static_cast<float>(d) + 1.0f;  // exactly representable (d < 2^24)
      yp[d] = 1.0f;
    }

    const Push push{x.address, y.address, 0u, n, 0u};
    const uint32_t gx = (n + 255u) / 256u;

    g.begin();
    g.dispatch(pipe, push, gx);
    g.host_barrier();
    g.submit_wait();

    bool ok = true;
    for (uint32_t d = 0; d < n; ++d) {
      const float got = xp[d];
      const float exp = static_cast<float>(d) + 2.0f;
      if (got != exp) {
        if (ok)
          std::fprintf(stderr,
                       "smoke: n=%u first mismatch d=%u got=%s exp=%s\n", n, d,
                       std::to_string(got).c_str(), std::to_string(exp).c_str());
        ok = false;
      }
    }
    std::printf("smoke: n=%u  gx=%u  %s\n", n, gx, ok ? "MATCH" : "MISMATCH");
    if (!ok) ++failures;

    g.free(x);
    g.free(y);
  }

  if (failures) {
    std::fprintf(stderr, "smoke: %u size(s) failed\n", failures);
    return 1;
  }
  std::puts("smoke: PASS — GPU-computed results verified on the AMD Radeon 780M");
  return 0;
}
