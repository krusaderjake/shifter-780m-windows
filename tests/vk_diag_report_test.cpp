#include "../src/vk_diag_report.hpp"

#include <cstdio>
#include <string>

static int failures = 0;
#define CHECK(cond)                                                                    \
  do {                                                                                 \
    if (!(cond)) {                                                                     \
      std::fprintf(stderr, "%s:%d: CHECK failed: %s\n", __FILE__, __LINE__, #cond);     \
      ++failures;                                                                      \
    }                                                                                  \
  } while (0)

#define CHECK_EQ(a, b)                                                                 \
  do {                                                                                 \
    auto va = (a);                                                                     \
    auto vb = (b);                                                                     \
    if (va != vb) {                                                                    \
      std::fprintf(stderr, "%s:%d: CHECK_EQ failed: %s != %s\n", __FILE__, __LINE__,    \
                   #a, #b);                                                             \
      ++failures;                                                                      \
    }                                                                                  \
  } while (0)

// VK_API_VERSION_1_3 packed: (major<<16)|(minor<<8)|patch = (1<<16)|(3<<8)|1
static uint32_t VK_API_VERSION_1_3 = (1u << 16) | (3u << 8) | 1u;
static const int64_t GB(long long g) { return g << 20; }

static vkdiag::DeviceReport amd780m() {
  vkdiag::DeviceReport r;
  r.name = "Radeon 780M";
  r.vendorID = 0x1002;
  r.deviceID = 0x165E;
  r.deviceType = "integrated";
  r.apiVersion = VK_API_VERSION_1_3;
  r.driverName = "RADV";
  r.driverType = "amd";
  r.computeQueue = true;
  r.subgroup = true;
  r.subgroupSize = 64;
  r.integerDotProduct = true;
  r.integerDot4x8Accelerated = true;
  r.cooperativeMatrix = true;
  r.coopMinSubgroupSize = 32;
  r.deviceLocalBytes = (uint64_t)GB(4);
  r.deviceLocalBudget = (uint64_t)GB(4);
  r.hostBytes = (uint64_t)GB(1);
  r.hostBudget = (uint64_t)GB(1);
  r.extensions = {"VK_EXT_shader_integer_dot_product", "VK_KHR_cooperative_matrix"};
  return r;
}

static void test_suitable() {
  vkdiag::DeviceReport r = amd780m();
  const vkdiag::Verdict v = vkdiag::classify(r);
  CHECK_EQ(v.suitability, vkdiag::Suitability::Suitable);
  CHECK(v.reasons.size() >= 2);
  const std::string t = vkdiag::renderText(r, v);
  CHECK(t.find("Radeon 780M") != std::string::npos);
  CHECK(t.find("suitable") != std::string::npos);
  const std::string j = vkdiag::renderJson(r, v);
  CHECK(j.find("\"name\": \"Radeon 780M\"") != std::string::npos);
  CHECK(j.find("\"suitability\": \"suitable\"") != std::string::npos);
}

static void test_cpu_unsuitable() {
  vkdiag::DeviceReport r;
  r.deviceType = "cpu";
  r.computeQueue = false;
  r.subgroup = false;
  const vkdiag::Verdict v = vkdiag::classify(r);
  CHECK_EQ(v.suitability, vkdiag::Suitability::Unsuitable);
  CHECK(!v.reasons.empty());
}

static void test_no_compute_unsuitable() {
  vkdiag::DeviceReport r = amd780m();
  r.computeQueue = false;
  const vkdiag::Verdict v = vkdiag::classify(r);
  CHECK_EQ(v.suitability, vkdiag::Suitability::Unsuitable);
}

static void test_no_subgroup_unsuitable() {
  vkdiag::DeviceReport r = amd780m();
  r.subgroup = false;
  const vkdiag::Verdict v = vkdiag::classify(r);
  CHECK_EQ(v.suitability, vkdiag::Suitability::Unsuitable);
}

static void test_accel_absent_marginal() {
  vkdiag::DeviceReport r = amd780m();
  r.integerDotProduct = false;
  r.integerDot4x8Accelerated = false;
  r.cooperativeMatrix = false;
  const vkdiag::Verdict v = vkdiag::classify(r);
  CHECK_EQ(v.suitability, vkdiag::Suitability::Marginal);
  const std::string t = vkdiag::renderText(r, v);
  CHECK(t.find("marginal") != std::string::npos);
}

static void test_discrete_coop_suitable() {
  vkdiag::DeviceReport r;
  r.deviceType = "discrete";
  r.computeQueue = true;
  r.subgroup = true;
  r.cooperativeMatrix = true;
  r.integerDotProduct = false;
  const vkdiag::Verdict v = vkdiag::classify(r);
  CHECK_EQ(v.suitability, vkdiag::Suitability::Suitable);
}

static void test_api_ver_decode() {
  CHECK_EQ(VK_API_VERSION_1_3, (1u << 16) | (3u << 8) | 1u);
}

int main() {
  test_suitable();
  test_cpu_unsuitable();
  test_no_compute_unsuitable();
  test_no_subgroup_unsuitable();
  test_accel_absent_marginal();
  test_discrete_coop_suitable();
  test_api_ver_decode();
  if (failures == 0)
    std::fprintf(stdout, "vk_diag_report_test: all checks passed\n");
  else
    std::fprintf(stderr, "vk_diag_report_test: %d check(s) failed\n", failures);
  return failures ? 1 : 0;
}
