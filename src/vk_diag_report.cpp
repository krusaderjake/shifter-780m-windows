#include "vk_diag_report.hpp"

#include <cstdio>

namespace vkdiag {

namespace {
// Decode a packed VK_MAKE_VERSION into "major.minor.patch".
std::string apiVer(uint32_t v) {
  const uint32_t major = (v >> 16) & 0xFF;
  const uint32_t minor = (v >> 8) & 0xFF;
  const uint32_t patch = v & 0xFF;
  return std::to_string(major) + "." + std::to_string(minor) + "." + std::to_string(patch);
}

const char *suitName(Suitability s) {
  switch (s) {
    case Suitability::Unsuitable: return "unsuitable";
    case Suitability::Marginal: return "marginal";
    case Suitability::Suitable: return "suitable";
  }
  return "unsuitable";
}

// Minimal JSON string escaper (no external lib).
std::string jsonEscape(const std::string& s) {
  std::string o;
  for (unsigned char c : s) {
    switch (c) {
      case '"': o += "\\\""; break;
      case '\\': o += "\\\\"; break;
      default:
        if (c < 0x20) {
          char b[8];
          std::snprintf(b, sizeof(b), "\\u%04x", c);
          o += b;
        } else {
          o += static_cast<char>(c);
        }
    }
  }
  return o;
}

std::string joinReasons(const std::vector<std::string>& reasons, const char* sep) {
  std::string o;
  for (size_t i = 0; i < reasons.size(); ++i) {
    if (i) o += sep;
    o += reasons[i];
  }
  return o;
}
} // namespace

Verdict classify(const DeviceReport& r) {
  Verdict v;

  // Required by the engine's compute shaders: a GPU with a compute queue and
  // subgroup support. A CPU device or the absence of either disqualifies it.
  if (r.deviceType == "cpu") {
    v.suitability = Suitability::Unsuitable;
    v.reasons.push_back("CPU device; the Vulkan engine requires a GPU.");
    return v;
  }
  if (!r.computeQueue) {
    v.suitability = Suitability::Unsuitable;
    v.reasons.push_back("No compute queue; the engine's shaders require one.");
    return v;
  }
  if (!r.subgroup) {
    v.suitability = Suitability::Unsuitable;
    v.reasons.push_back("No subgroup size/operations; shader invocations need subgroups.");
    return v;
  }

  // Engine matmul / matrix paths lean on hardware integer-dot-product or
  // cooperative-matrix acceleration; without either they degrade to a scalar
  // fallback (marginal), though the device still runs the core path.
  const bool hasDot = r.integerDotProduct || r.integerDot4x8Accelerated;
  const bool hasCoop = r.cooperativeMatrix;
  if (!hasDot && !hasCoop) {
    v.suitability = Suitability::Marginal;
    v.reasons.push_back(
        "No integer-dot-product or cooperative-matrix acceleration; "
        "matrix paths fall back to scalar matmul.");
    return v;
  }

  v.suitability = Suitability::Suitable;
  if (hasDot)
    v.reasons.push_back("Integer dot product available.");
  if (hasCoop)
    v.reasons.push_back("Cooperative matrix available.");
  v.reasons.push_back(r.deviceType + " GPU with compute queue and subgroup support.");
  return v;
}

std::string renderText(const DeviceReport& r, const Verdict& v) {
  std::string o;
  o += "Shifter 780m Windows-port Vulkan device report\n";
  o += "================================================\n";
  o += "Name:            " + r.name + "\n";
  o += "Vendor/Device:   " + std::to_string(r.vendorID) + " / " + std::to_string(r.deviceID) + "\n";
  o += "Type:            " + r.deviceType + "\n";
  o += "Vulkan:          " + apiVer(r.apiVersion) + "\n";
  o += "Driver:          " + r.driverName + "  (v" + std::to_string(r.driverVersion) + ")  [" + r.driverType + "]\n";
  o += "Compute queue:   " + std::string(r.computeQueue ? "yes" : "no") + "\n";
  o += "Subgroup:        " + std::string(r.subgroup ? "yes" : "no");
  if (r.subgroup) o += " size=" + std::to_string(r.subgroupSize);
  o += "\n";
  o += "Integer dot:     " + std::string(r.integerDotProduct ? "yes" : "no");
  if (r.integerDot4x8Accelerated) o += " (4x8 accelerated)";
  o += "\n";
  o += "Cooperative:     " + std::string(r.cooperativeMatrix ? "yes" : "no");
  if (r.cooperativeMatrix) o += " min subgroup=" + std::to_string(r.coopMinSubgroupSize);
  o += "\n";
  o += "Memory:          device-local " + std::to_string(r.deviceLocalBytes) +
           " bytes (budget " + std::to_string(r.deviceLocalBudget) +
           "), host " + std::to_string(r.hostBytes) + " bytes (budget " + std::to_string(r.hostBudget) + ")\n";
  if (!r.features.empty()) {
    o += "Features:        " + joinReasons(r.features, ", ") + "\n";
  }
  if (!r.extensions.empty()) {
    o += "Extensions:      " + joinReasons(r.extensions, ", ") + "\n";
  }
  o += "Suitability:     " + std::string(suitName(v.suitability)) + "\n";
  for (const auto& reason : v.reasons) o += "  - " + reason + "\n";
  return o;
}

std::string renderJson(const DeviceReport& r, const Verdict& v) {
  std::string o;
  o += "{\n";
  o += "  \"name\": \"" + jsonEscape(r.name) + "\",\n";
  o += "  \"vendorID\": " + std::to_string(r.vendorID) + ",\n";
  o += "  \"deviceID\": " + std::to_string(r.deviceID) + ",\n";
  o += "  \"deviceType\": \"" + jsonEscape(r.deviceType) + "\",\n";
  o += "  \"apiVersion\": " + std::to_string(r.apiVersion) + ",\n";
  o += "  \"driverName\": \"" + jsonEscape(r.driverName) + "\",\n";
  o += "  \"driverVersion\": " + std::to_string(r.driverVersion) + ",\n";
  o += "  \"driverType\": \"" + jsonEscape(r.driverType) + "\",\n";
  o += "  \"computeQueue\": " + std::string(r.computeQueue ? "true" : "false") + ",\n";
  o += "  \"subgroup\": " + std::string(r.subgroup ? "true" : "false") + ",\n";
  o += "  \"subgroupSize\": " + std::to_string(r.subgroupSize) + ",\n";
  o += "  \"integerDotProduct\": " + std::string(r.integerDotProduct ? "true" : "false") + ",\n";
  o += "  \"integerDot4x8Accelerated\": " + std::string(r.integerDot4x8Accelerated ? "true" : "false") + ",\n";
  o += "  \"cooperativeMatrix\": " + std::string(r.cooperativeMatrix ? "true" : "false") + ",\n";
  o += "  \"coopMinSubgroupSize\": " + std::to_string(r.coopMinSubgroupSize) + ",\n";
  o += "  \"deviceLocalBytes\": " + std::to_string(r.deviceLocalBytes) + ",\n";
  o += "  \"deviceLocalBudget\": " + std::to_string(r.deviceLocalBudget) + ",\n";
  o += "  \"hostBytes\": " + std::to_string(r.hostBytes) + ",\n";
  o += "  \"hostBudget\": " + std::to_string(r.hostBudget) + ",\n";
  o += "  \"suitability\": \"" + std::string(suitName(v.suitability)) + "\"\n";
  o += "}\n";
  return o;
}

} // namespace vkdiag
