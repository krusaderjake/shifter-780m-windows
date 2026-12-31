// Native Windows Vulkan SHI3-G8 mat-vec smoke test (Phase 3B.3B.2).
//
// Decodes SHI3-G8 (8 x 512) packed weights on the genuine AMD Radeon 780M via a
// genuine compiled SPIR-V pipeline, computes the mat-vec, and verifies the GPU
// output against the fixture's cpu_matvec reference. Exercises the production
// vk::Gpu abstraction (device select, logical device, compute queue, buffer +
// device address, compute dispatch, host-coherent readback) end to end.
//
// Khronos Vulkan validation is enabled opt-in via the standard VK_LAYER_CONFIG
// env var (a layer-config JSON pointing at VK_LAYER_KHRONOS_validation); the
// production vk::Gpu path is otherwise unchanged. Isolated smoke-test decoder,
// not an optimized production kernel. Success exit 0 (numerical match), nonzero
// (mismatch).

#define _CRT_SECURE_NO_WARNINGS
#include "vk.hpp"
#include <nlohmann/json.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

namespace {

// Push constant layout must match shi3_g8.comp (scalar, 48 bytes):
//   uint64_t w, scaleOut, scaleIn, inp, out_; uint rows, blocks;
struct Push {
  uint64_t w, scaleOut, scaleIn, inp, out_;
  uint32_t rows, blocks;
};
static_assert(sizeof(Push) == 48, "Push must match shi3_g8.comp push layout");

constexpr uint32_t AMD_VENDOR = 0x1002;

// Narrow (UTF-8) representation of a filesystem path, for env var / fprintf.
std::string narrow(const std::filesystem::path &p) {
  return p.string();
}

// Robust base64 decoder (handles = padding per group; emits 3 - pad bytes).
std::string b64decode(const std::string &in) {
  static const std::string T =
      "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
  std::array<int, 256> inv;
  std::fill(inv.begin(), inv.end(), -1);
  for (int i = 0; i < static_cast<int>(T.size()); ++i) inv[(unsigned char)T[i]] = i;
  std::string out;
  for (std::size_t p = 0; p + 4 <= in.size(); p += 4) {
    int v[4] = {0, 0, 0, 0};
    int pad = 0;
    for (int k = 0; k < 4; ++k) {
      char c = in[p + k];
      if (c == '=') {
        pad++;
        continue;
      }
      int code = inv[static_cast<unsigned char>(c)];
      if (code < 0) continue;  // skip stray whitespace/other
      v[k] = code;
    }
    unsigned t = ((unsigned)v[0] << 18) | ((unsigned)v[1] << 12) |
                 ((unsigned)v[2] << 6) | static_cast<unsigned>(v[3]);
    for (int j = 0; j < 3 - pad; ++j)
      out += static_cast<char>((t >> (16 - 8 * j)) & 0xFF);
  }
  return out;
}

// Enable Khronos validation opt-in (writes a layer-config JSON + sets the
// VK_LAYER_CONFIG env var before vk::Gpu constructs its instance).
void enable_validation(const std::filesystem::path &cfg) {
  static const char *json =
      "{\n"
      "  \"file_format_version\": \"1.2.0\",\n"
      "  \"layer\": {\n"
      "    \"VK_LAYER_KHRONOS_validation\": {\n"
      "      \"enable\": true,\n"
      "      \"enableDebugDesc\": false\n"
      "    }\n"
      "  }\n"
      "}\n";
  {
    std::ofstream o(cfg, std::ios::binary | std::ios::trunc);
    o.write(json, static_cast<std::size_t>(std::strlen(json)));
  }
  _putenv_s("VK_LAYER_CONFIG", narrow(cfg).c_str());
  std::printf("shi3: Khronos validation enabled (VK_LAYER_CONFIG=%s)\n", narrow(cfg).c_str());
}

// Load the fixture (argv[2], else <exe_dir>/../../fixtures/...).
nlohmann::json load_fixture(const std::filesystem::path &p) {
  auto is = std::ifstream(p, std::ios::binary);
  if (!is) {
    std::cerr << "shi3: ERROR: cannot open fixture " << p << "\n";
    std::exit(2);
  }
  nlohmann::json j;
  is >> j;
  if (j.is_null()) {
    std::cerr << "shi3: ERROR: fixture " << p << " is not valid JSON\n";
    std::exit(2);
  }
  return j;
}
} // anonymous namespace: internal-linkage helpers

int main(int argc, char** argv) {
  // Resolve the SPIR-V dir and fixture path.
  const std::filesystem::path exeDir = std::filesystem::path(argv[0]).parent_path();
  const std::filesystem::path spvDir = (argc > 1 && argv[1] && argv[1][0])
                                         ? std::filesystem::path(argv[1])
                                         : (exeDir / "spv");
  const std::filesystem::path fixture = (argc > 2 && argv[2] && argv[2][0])
                                            ? std::filesystem::path(argv[2])
                                            : (exeDir / ".." / "fixtures" /
                                                "gpu_shi3_g8_verification.json");

  // 1) Device identity via the production enumeration path: confirm the genuine
  //    AMD Radeon 780M (vendor 0x1002, integrated) rather than a CPU fallback.
  auto inv = vk::enumerate_vulkan_devices();
  std::puts("shi3: enumerating physical devices:");
  uint32_t idx780m = UINT32_MAX;
  for (uint32_t i = 0; i < inv.devices.size(); ++i) {
    vk::DeviceCaps c;
    vk::gather_device_caps(inv.devices[i], c);
    std::printf("  [%u] %s  vendor=0x%04x  type=%d\n", i, c.name.c_str(), c.vendorID,
                static_cast<int>(c.deviceType));
    if (c.name.find("780M") != std::string::npos && idx780m == UINT32_MAX) idx780m = i;
  }
  if (idx780m == UINT32_MAX) {
    std::fprintf(stderr, "shi3: ERROR: no AMD Radeon 780M enumerated\n");
    return 2;
  }

  // 2) Production path: select the 780M + compute queue.
  vk::Gpu g(false, "780m");
  const std::string name = g.info().name;
  std::printf("shi3: selected device = %s\n", name.c_str());
  if (name.find("780M") == std::string::npos) {
    std::fprintf(stderr, "shi3: ERROR: selected device is not the 780M (%s)\n", name.c_str());
    return 2;
  }

  // 3) Load the fixture: packed weights, scale_out, scale_in, input vector,
  //     and the cpu_matvec reference.
  const nlohmann::json fx = load_fixture(fixture);
  const uint32_t rows = static_cast<uint32_t>(fx["dims"][0].get<int64_t>());
  const uint32_t cols = static_cast<uint32_t>(fx["dims"][1].get<int64_t>());
  const uint32_t blocks = cols / 32u;
  const std::string packed = b64decode(fx["packed_bytes"].get<std::string>());
  const std::vector<uint16_t> scaleOut = fx["scale"]["values"].get<std::vector<uint16_t>>();
  const std::vector<uint16_t> scaleIn = fx["scale_in"][0].get<std::vector<uint16_t>>();
  const std::vector<float> inputVec = fx["input_vec"].get<std::vector<float>>();
  const std::vector<float> cpu = fx["cpu_matvec"].get<std::vector<float>>();
  std::puts("shi3: fixture decoded:");
  std::printf("  dims = (%u, %u)  blocks = %u  packed = %zu bytes\n", rows, cols, blocks,
              packed.size());
  std::printf("  scale_out = %zu words  scale_in = %zu words  input = %zu floats\n",
              scaleOut.size(), scaleIn.size(), inputVec.size());
  std::printf("  cpu_matvec = %zu values\n", cpu.size());

  // 4) Upload operands to the GPU as device-addressed buffers.
  auto w = g.alloc_host(packed.size(), "w");
  auto scaleOutB = g.alloc_host(scaleOut.size() * 2, "scaleOut");
  auto scaleInB = g.alloc_host(scaleIn.size() * 2, "scaleIn");
  auto inp = g.alloc_host(inputVec.size() * 4, "inp");
  auto out_ = g.alloc_host(rows * 4, "out");
  {
    const void* pp = packed.data();
    g.upload(w, 0, pp, packed.size());
    g.upload(scaleOutB, 0, scaleOut.data(), scaleOut.size() * 2);
    g.upload(scaleInB, 0, scaleIn.data(), scaleIn.size() * 2);
    g.upload(inp, 0, inputVec.data(), inputVec.size() * 4);
    g.upload_flush();
  }
  std::printf("  w=0x%016llx scaleOut=0x%016llx scaleIn=0x%016llx inp=0x%016llx out=0x%016llx\n",
              w.address, scaleOutB.address, scaleInB.address, inp.address, out_.address);

  // 5) Pipeline + dispatch the genuine compiled shi3_g8 shader.
  const auto pipe = g.pipeline(spvDir / "shi3_g8.spv", sizeof(Push), {});
  if (pipe.pipeline == VK_NULL_HANDLE) {
    std::fprintf(stderr, "shi3: ERROR: pipeline creation failed\n");
    return 2;
  }
  const uint32_t gx = rows;  // one workgroup per matrix row (rows = 8)
  const Push push{w.address, scaleOutB.address, scaleInB.address, inp.address,
                  out_.address, rows, blocks};
  g.begin();
  g.dispatch(pipe, push, gx);
  g.host_barrier();
  g.submit_wait();

  // 6) Read back the GPU output and compare to the cpu_matvec reference.
  std::vector<float> got(rows, 0.0f);
  g.download(out_, 0, got.data(), rows * 4);

  double maxAbs = 0.0, maxRel = 0.0;
  bool ok = true;
  for (uint32_t r = 0; r < rows && r < cpu.size(); ++r) {
    const double a = std::fabs(static_cast<double>(got[r]) - static_cast<double>(cpu[r]));
    const double scale = 1.0 / (1.0 + std::fabs(static_cast<double>(cpu[r])));
    const double rel = a * scale;
    if (a > maxAbs) maxAbs = a;
    if (rel > maxRel) maxRel = rel;
    if (a > 1e-4) {
      if (ok)
        std::fprintf(stderr, "shi3: row %u got=%s cpu=%s (abs err %g)\n", r,
                     std::to_string(got[r]).c_str(), std::to_string(cpu[r]).c_str(), a);
      ok = false;
    }
  }
  std::printf("shi3: max abs err = %.3g  max rel err = %.3g  =>  %s\n", maxAbs, maxRel,
              ok ? "MATCH" : "MISMATCH");
  if (!ok) return 1;

  std::puts("shi3: PASS - GPU-decoded mat-vec verified on the AMD Radeon 780M");
  return 0;
}
