// Pure C++ (no <vulkan/vulkan.h>) device report + classification for the
// Windows-port diagnostic. The vulkan-dependent gathering lives in vk.cpp;
// this module accepts a vulkan-free DeviceReport so it compiles and unit-tests
// on the Mac. The engine's real device record (vk::DeviceCaps) is converted to
// this shape by vk::diagnose_into (see vk.cpp) — that conversion is the only
// place that touches Vulkan types.
#pragma once

#include <string>
#include <vector>

namespace vkdiag {

// Vulkan-free diagnostic record. Every field carries a plain default so an
// unsupported capability is never inferred; 0 / false / empty == "absent".
struct DeviceReport {
  std::string name;
  uint32_t vendorID = 0, deviceID = 0;
  std::string deviceType;       // "integrated" | "discrete" | "cpu" | "other"
  uint32_t apiVersion = 0;      // packed VK_MAKE_VERSION(major,minor,patch)
  std::string driverName;
  uint32_t driverVersion = 0;
  std::string driverType;       // "unknown" | "amd" | "linux" | "windows" | "other"
  uint64_t deviceLocalBytes = 0;
  uint64_t hostBytes = 0;
  uint64_t deviceLocalBudget = 0;
  uint64_t hostBudget = 0;
  bool computeQueue = false;
  bool subgroup = false;        // size + supported operations reported
  uint32_t subgroupSize = 32;
  bool integerDotProduct = false;
  bool integerDot4x8Accelerated = false;
  bool cooperativeMatrix = false;
  uint32_t coopMinSubgroupSize = 0;
  std::vector<std::string> extensions;
  std::vector<std::string> features;
};

enum class Suitability { Unsuitable, Marginal, Suitable };

struct Verdict {
  Suitability suitability = Suitability::Unsuitable;
  std::vector<std::string> reasons;  // human-readable notes, ordered by severity
};

// Classify a report against the AMD integrated-GPU / UMA engine target.
Verdict classify(const DeviceReport&);

// Human-readable + JSON renderings of the same record and verdict.
std::string renderText(const DeviceReport&, const Verdict&);
std::string renderJson(const DeviceReport&, const Verdict&);

} // namespace vkdiag
