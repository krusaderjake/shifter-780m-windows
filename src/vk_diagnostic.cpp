// Standalone Windows-port Vulkan diagnostic. Enumerates every physical device,
// gathers its DeviceCaps, converts each to the vulkan-free vkdiag report,
// classifies suitability for the AMD integrated-GPU / UMA target, and renders
// human-readable + JSON. Independent of the inference engine.
//
//   vk_diagnostic [--json <dir>] [--text <dir>]
//     --json <dir>   write <dir>/<name>.json (per device) + <dir>/index.json
//     --text <dir>   write <dir>/<name>.txt  (per device)
//     (no flags: print a summary to stdout)

#include <algorithm>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

#include "vk.hpp"
#include "vk_diag_report.hpp"

namespace fs = std::filesystem;

// Collapse a device name into a filesystem-safe file stem (spaces -> _,
// path separators -> _).
static std::string safeFileName(const std::string& in) {
  std::string o;
  for (char c : in) {
    if (c == '/') {
      o += "_";
    } else if (std::isalnum(static_cast<unsigned char>(c)) || c == ' ') {
      o += (c == ' ') ? '_' : static_cast<char>(c);
    }
  }
  return o;
}

int main(int argc, char** argv) {
  std::string jsonDir, textDir;
  bool wantJson = false, wantText = false;
  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    if (a == "--json") { jsonDir = argv[++i]; wantJson = true; }
    else if (a == "--text") { textDir = argv[++i]; wantText = true; }
    else if (a == "--help" || a == "-h") {
      std::fprintf(stdout, "usage: vk_diagnostic [--json <dir>] [--text <dir>]\n");
      return 0;
    }
  }

  std::vector<vkdiag::DeviceReport> reps;
  std::vector<vkdiag::Verdict> verdicts;

  const auto inv = vk::enumerate_vulkan_devices();
  for (auto& phys : inv.devices) {
    vk::DeviceCaps caps;
    vk::gather_device_caps(phys, caps);
    vkdiag::DeviceReport rep;
    vk::diagnose_into(caps, rep);
    const vkdiag::Verdict v = vkdiag::classify(rep);
    reps.push_back(rep);
    verdicts.push_back(v);
    std::fprintf(stdout, "%s", vkdiag::renderText(rep, v).c_str());
    std::fprintf(stdout, "Suitability: %s\n",
                 v.suitability == vkdiag::Suitability::Suitable ? "SUITABLE" :
                 v.suitability == vkdiag::Suitability::Marginal ? "MARGINAL" : "UNSUITABLE");
    std::fprintf(stdout, "---\n");
  }
  if (inv.instance != VK_NULL_HANDLE) {
    vkDestroyInstance(inv.instance, nullptr);
  }

  // Aggregate: the most severe per-device verdict across all devices wins.
  enum { SUITABLE = 0, MARGINAL = 1, UNSUITABLE = 2 } overall = UNSUITABLE;
  for (const auto& v : verdicts) {
    const int rank = v.suitability == vkdiag::Suitability::Suitable ? SUITABLE
                     : v.suitability == vkdiag::Suitability::Marginal ? MARGINAL : UNSUITABLE;
    if (rank < overall) overall = static_cast<decltype(overall)>(rank);
  }
  const char* overallName = overall == SUITABLE ? "SUITABLE"
                            : overall == MARGINAL ? "MARGINAL" : "UNSUITABLE";
  std::fprintf(stdout, "Devices enumerated: %zu\n", reps.size());
  std::fprintf(stdout, "Overall: %s\n", overallName);

  if (wantJson) {
    const fs::path jdir(jsonDir);
    fs::create_directories(jdir);
    std::vector<std::string> indexEntries;
    for (size_t i = 0; i < reps.size(); ++i) {
      const fs::path f = jdir / (safeFileName(reps[i].name) + ".json");
      {
        std::ofstream out(f, std::ios::binary | std::ios::trunc);
        out << vkdiag::renderJson(reps[i], verdicts[i]);
      }
      indexEntries.push_back("    { \"name\": \"" + reps[i].name +
                             "\", \"file\": \"" + f.string() +
                             "\", \"suitability\": \"" +
                             (verdicts[i].suitability == vkdiag::Suitability::Suitable ? "suitable"
                              : verdicts[i].suitability == vkdiag::Suitability::Marginal ? "marginal"
                              : "unsuitable") + "\" }");
    }
    std::string index = "{\n  \"devices\": [\n";
    for (size_t i = 0; i < indexEntries.size(); ++i) {
      index += indexEntries[i];
      index += (i + 1 < indexEntries.size()) ? "," : "";
      index += "\n";
    }
    index += "  ]\n}\n";
    {
      std::ofstream out(jdir / "index.json", std::ios::binary | std::ios::trunc);
      out << index;
    }
    std::fprintf(stdout, "Wrote JSON reports to %s\n", jdir.string().c_str());
  }

  if (wantText) {
    const fs::path tdir(textDir);
    fs::create_directories(tdir);
    for (size_t i = 0; i < reps.size(); ++i) {
      const fs::path f = tdir / (safeFileName(reps[i].name) + ".txt");
      {
        std::ofstream out(f, std::ios::binary | std::ios::trunc);
        out << vkdiag::renderText(reps[i], verdicts[i]);
      }
    }
    std::fprintf(stdout, "Wrote text reports to %s\n", tdir.string().c_str());
  }

  return overall == SUITABLE ? 0 : 1;
}
