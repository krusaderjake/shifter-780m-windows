// Native Windows Vulkan SHI3-G8 production-dispatch test (Phase 3B.3C.2).
//
// Exercises the production Model::probe dispatch path on a synthetic GGUF that
// carries a single SHI3-G8 probe weight ("text.shi3g8_probe"). The weight's
// core/scale tensors resolve through the production upload/addr path, and probe
// dispatches the shi3_g8 pipeline (not a standalone vk::Gpu decoder). The 8-row
// mat-vec output is compared against the fixture's cpu_matvec reference: max abs
// error must be <= 1e-4 with no NaN/inf. Success exit 0 (PASS), nonzero (FAIL).
//
// Usage: shi3_g8_dispatch_test <gguf> <fixture> <spvDir>
//   gguf     : synthetic pack_shi3_g8_probe.py GGUF  (default: build/shi3_g8_probe.gguf)
//   fixture  : gpu_shi3_g8_verification.json         (default: fixtures/...)
//   spvDir   : dir of compiled SPIR-V (build/spv)    (default: <exe_dir>/../spv)

#define _CRT_SECURE_NO_WARNINGS
#include "model.hpp"
#include <nlohmann/json.hpp>
#include <cstdio>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

namespace {

// Robust narrow (UTF-8) path representation, for env var / fprintf usage.
// Mirrors the smoke test's helper: MSVC's path::string() returns std::string.
std::string narrow(const std::filesystem::path &p) {
  return p.string();
}

// Load a JSON fixture from a binary stream.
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

bool is_bad(double x) {
  return std::isnan(x) || std::isinf(x);
}
} // anonymous namespace

int main(int argc, char **argv) {
  std::setvbuf(stdout, nullptr, _IONBF, 0);
  using namespace std::filesystem;
  const path exeDir = path(argv[0]).parent_path();
  const path gguf = (argc > 1 && argv[1] && argv[1][0]) ? path(argv[1])
                                                         : (exeDir / "shi3_g8_probe.gguf");
  const path fixture = (argc > 2 && argv[2] && argv[2][0]) ? path(argv[2])
                                                           : (exeDir / ".." / "fixtures" /
                                                                 "gpu_shi3_g8_verification.json");
  const path spvDir = (argc > 3 && argv[3] && argv[3][0]) ? path(argv[3])
                                                          : (exeDir / ".." / "build" / "spv");

  if (!exists(gguf)) {
    std::fprintf(stderr, "shi3: ERROR: synthetic GGUF not found: %s\n", narrow(gguf).c_str());
    std::fprintf(stderr, "   run: python tools/pack_shi3_g8_probe.py %s\n", narrow(gguf).c_str());
    return 2;
  }

  // Load the SHI3-G8 verification fixture.
  const nlohmann::json fx = load_fixture(fixture);
  const std::vector<float> inputVec = fx["input_vec"].get<std::vector<float>>();
  const std::vector<float> cpu = fx["cpu_matvec"].get<std::vector<float>>();
  const uint32_t rows = uint32_t(fx["dims"][0].get<int64_t>());
  std::puts("shi3: production dispatch test:");
  std::printf("  gguf = %s\n", narrow(gguf).c_str());
  std::printf("  fixture = %s\n", narrow(fixture).c_str());
  std::printf("  probe weight = 'text.shi3g8_probe'  rows = %u  input = %zu floats\n", rows,
              inputVec.size());
  if (inputVec.size() != 512u) {
    std::fprintf(stderr, "shi3: ERROR: input_vec must be 512 floats (got %zu)\n", inputVec.size());
    return 2;
  }

  // Construct the production Model from the synthetic GGUF. device "780m" selects
  // the genuine AMD Radeon 780M; mtp left off so no MTP weights are required.
  eng::Options opts;
  opts.device = "780m";
  opts.mtp = false;
  opts.specK = 0;
  std::puts("shi3: constructing Model (production dispatcher):");

  {
    std::wstring full = std::filesystem::absolute(gguf).wstring();
    std::wprintf(L"  exact absolute path = %s\n", full.c_str());
    std::puts(std::filesystem::exists(gguf) ? "  exists=yes" : "  exists=no");
    std::printf("  file_size = %zu\n", std::filesystem::file_size(gguf));
    std::wprintf(L"  path arg (exeDir/shi3_g8_probe.gguf) = %s\n", gguf.wstring().c_str());
  }

  try {
    eng::Model model(gguf, spvDir, opts);
    std::puts("  Model constructed OK");

    const auto &w = model.checkpoint().weight("text.shi3g8_probe");
    std::printf("  weight codec = %s  shape = (%u, %u)\n", sq::codec_descriptor(w.codec).c_str(),
                uint32_t(w.n), uint32_t(w.k));

    // Exercise the production probe dispatch path.
    auto got = model.probe("text.shi3g8_probe", 0u, inputVec);
    std::printf("  probe returned %zu values\n", got.size());

    // Validate: count matches, no NaN/inf, and compare against cpu_matvec.
    uint32_t n = rows;
    if (got.size() < n) n = uint32_t(got.size());
    double maxAbs = 0.0;
    bool shapeOk = got.size() == rows;
    bool finite = true;
    bool match = true;
    for (uint32_t r = 0; r < n; ++r) {
      double g = static_cast<double>(got[r]);
      double c = static_cast<double>(cpu[r]);
      if (is_bad(g) || is_bad(c)) {
        std::fprintf(stderr, "shi3: row %u got=%s cpu=%s\n", r,
                     std::to_string(g).c_str(), std::to_string(c).c_str());
        finite = false;
      }
      double a = std::fabs(g - c);
      if (a > maxAbs) maxAbs = a;
      if (a > 1e-4) match = false;
    }

    std::printf("shi3: shape_ok=%d finite=%d match(<=1e-4)=%d  max abs err = %.3g\n", shapeOk,
                finite, match && finite, maxAbs);
    if (!shapeOk)
      std::fprintf(stderr, "shi3: ERROR: probe returned %zu values, expected %u\n", got.size(),
                   rows);

    bool pass = shapeOk && finite && match;
    std::puts(pass ? "shi3: PASS - SHI3-G8 decoded through the production Model::probe path"
                   : "shi3: FAIL");
    std::fflush(stdout);
    return pass ? 0 : 1;
  } catch (const std::exception &e) {
    std::fprintf(stderr, "shi3: ERROR: Model construction/probe failed: %s\n", e.what());
    return 2;
  }
}
