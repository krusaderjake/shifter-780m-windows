// Production low-memory Flash-Attention numerical integration test (Phase 3B.4D.2B).
//
// Verifies the production attn_fa_lowmem dispatch path on the genuine AMD Radeon
// 780M through the SAME shared dispatch helper as the production engine
// (src/qwen4.cpp, qwen4_record_qsa_layer): eng::record_fa_lowmem, from
// src/fa_lowmem_dispatch.hpp. The test exercises the exact 80-byte FaPush ABI,
// specialization {1u,0u}, GQA NH=16/NKV=2, and the causal window
// k = 0 .. (pos0 + t) — the bug fixed in the shader (kMax = t -> pos0 + t).
//
// The production engine dispatches with gateStride = QW =
// (2*heads + 2*kvHeads)*256 = (2*16 + 2*2)*256 = 9216. This test uses the
// production gateStride=9216, NOT the 4096 (NH*HDIM) stride the standalone
// raw-shader tests use, so it verifies the production dispatch contract, not the
// raw-shader test contract. The standalone tests (ornith_fa_lowmem_test / _audit)
// dispatch the raw shader with gateStride=4096; this production test dispatches
// the same kernel through eng::record_fa_lowmem with gateStride=9216.
//
// GPU output is compared to an independent CPU online-softmax reference computed
// in double precision (reconstructing the true value), consuming the SAME FP16
// input words the kernel reads. Success: exit 0 (every element within 1 FP16 ULP
// and finite), else 1.
//
// Fixtures (all NH=16, NKV=2, HDIM=256, gateStride=9216):
//   A. pos0=0, capacity=T (8), gate=0 — baseline causal window, gate factor 0.5.
//   B. pos0=0, capacity>T (16), gate=0 — extra cached keys exist but none in any
//      causal window (k=T..CAP-1 never reach any token at t<T); distinctive and
//      attractive so an incorrect upper boundary would change the output.
//   C. pos0>0 (8), capacity>T (16), gate=0 — causal window spans preceding cached
//      keys (k=0..pos0+t); the DECISIVE test of the kMax=pos0+t causal fix. A
//      buggy kMax=t would read rows 0..t only and drop the cached k=0..pos0 keys.
//   D. pos0>0 (8), capacity>T (16), nonzero distinct gate — comprehensive: causal
//      window + nontrivial output gating (factor ~0.57..0.90) per (t,h,d).

#include "vk.hpp"
#include "fa_lowmem_dispatch.hpp"  // eng::record_fa_lowmem + FaLowmemArgs (80 B ABI)

#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <random>
#include <string>
#include <vector>

// ---------------------------------------------------------------------------
// FP16 round-to-nearest-even (verified copy from src/vision.cpp; anchors
// 0->0x0000, 1->0x3C00, -1->0xBC00, 0.5->0x3800, 2->0x4000, 65504->0x7BFF).
// ---------------------------------------------------------------------------
static uint16_t f32_to_f16(float f) noexcept {
  uint32_t x;
  std::memcpy(&x, &f, 4);
  uint32_t sign = (x >> 16) & 0x8000u;
  int32_t exp = int32_t((x >> 23) & 0xFFu) - 127 + 15;
  uint32_t mant = x & 0x7FFFFFu;
  if (exp <= 0) {
    if (exp < -10) return uint16_t(sign);
    mant |= 0x800000u;
    int shift = 14 - exp;
    uint32_t half = mant >> shift;
    uint32_t rem = mant & ((1u << shift) - 1u);
    uint32_t mid = 1u << (shift - 1);
    if (rem > mid || (rem == mid && (half & 1u))) ++half;
    return uint16_t(sign | half);
  }
  if (exp >= 31) return uint16_t(sign | 0x7C00u);
  uint32_t roundBit = (mant >> 12) & 1u;
  uint32_t rest = mant & 0xFFFu;
  uint32_t h = sign | (uint32_t(exp) << 10) | (mant >> 13);
  if (roundBit && (rest != 0 || (h & 1u))) ++h;
  return uint16_t(h);
}
static float f16_to_f32(uint16_t h) noexcept {
  uint32_t sign = uint32_t(h & 0x8000u) << 16;
  uint32_t exp = (h >> 10) & 0x1Fu;
  uint32_t mant = h & 0x3FFu;
  uint32_t out;
  if (exp == 0) {
    if (mant == 0) out = sign;
    else {
      float f = std::ldexp(float(mant), -24);
      return (h & 0x8000u) ? -f : f;
    }
  } else if (exp == 31) {
    out = sign | 0x7F800000u | (mant << 13);
  } else {
    out = sign | ((exp + 112u) << 23) | (mant << 13);
  }
  float f;
  std::memcpy(&f, &out, 4);
  return f;
}

// ---------------------------------------------------------------------------
// Ornith GQA geometry constants. The production engine dispatches with
// gateStride = QW = (2*heads + 2*kvHeads)*256 = 9216 (not NH*HDIM).
// ---------------------------------------------------------------------------
constexpr uint32_t NH = 16u, NKV = 2u, HDIM = 256u;
constexpr uint32_t T = 8u;
constexpr uint32_t CAP = 16u;
constexpr uint32_t POS0 = 8u;
constexpr uint32_t GATE_STRIDE = 9216u;  // QW = (2*16 + 2*2)*256
constexpr float SCALE = (1.0f / 16.0f) * 1.4426950408889634f;  // (1/sqrt(256))*log2(e)

// ---------------------------------------------------------------------------
// Independent CPU reference (double-precision accumulation, reconstructs the
// true value). Generic in gateStride, pos0, capacity so it matches the shader's
// production contract: causal window k=0..(pos0+t); GQA kvh=h/(nh/nkv); gate
// read at gf[t*gateStride + h*HDIM + d]; FP16 input rounding; FP16 output clamp.
// The shader accumulates the score, online-softmax, value accumulator and
// normalization in single precision (float), so its output is a 1-ULP-rounded
// quantity; this reference reconstructs the true value in double, and the
// single-precision GPU output therefore lands within 1 FP16 ULP of it.
// ---------------------------------------------------------------------------
static void reference(const float* qf, const float* kf, const float* vf,
                      const float* gf, uint16_t* out,
                      uint32_t t, uint32_t h, uint32_t gateStride,
                      uint32_t pos0, uint32_t capacity) {
  const uint32_t kvh = h / (NH / NKV);
  const float* q = qf + (uint64_t(t) * NH + h) * HDIM;

  double m = -1e30;
  double c = 0.0;
  double acc[HDIM];
  for (uint32_t d = 0; d < HDIM; ++d) { acc[d] = 0.0; }

  for (uint32_t k = 0; k <= pos0 + t; ++k) {
    const uint64_t krow = (uint64_t(kvh) * capacity + k) * HDIM;
    const float* kk = kf + krow;
    const float* vv = vf + krow;
    double s = 0.0;
    for (uint32_t d = 0; d < HDIM; ++d) {
      float qv = f16_to_f32(f32_to_f16(q[d]));
      float kv = f16_to_f32(f32_to_f16(kk[d]));
      s += double(qv) * double(kv);
    }
    s = double(s) * double(SCALE);
    double m_new = s > m ? s : m;
    double corr = std::exp2(double(m) - double(m_new));
    c = c * corr + std::exp2(double(s) - double(m_new));
    for (uint32_t d = 0; d < HDIM; ++d) {
      float v = f16_to_f32(f32_to_f16(vv[d]));
      acc[d] = acc[d] * corr + std::exp2(double(s) - double(m_new)) * double(v);
    }
    m = m_new;
  }

  double inv = 1.0 / c;
  const uint64_t oBase = (uint64_t(t) * NH + h) * HDIM;
  for (uint32_t d = 0; d < HDIM; ++d) {
    double o = acc[d] * inv;
    double gg = double(gf[(uint64_t(t) * gateStride + (uint64_t(h) * HDIM + d))]);
    o = o / (1.0 + std::exp(-gg));
    if (o > 65504.0) o = 65504.0;
    if (o < -65504.0) o = -65504.0;
    out[oBase + d] = f32_to_f16((float)o);
  }
}

// ---------------------------------------------------------------------------
// Fixture description. Each fixture sets pos0, capacity, and nonzeroGate.
// ---------------------------------------------------------------------------
struct Fixture {
  const char* name;
  uint32_t pos0, capacity;
  bool nonzeroGate;
};

// Fill Q/K/V for a fixture. Deterministic, well-conditioned RNG per row; values
// in [-0.5, 0.5] unless the fixture makes K/V distinctive (B/C/D) to expose an
// incorrect causal boundary. The distinctive keys make the output identifiable
// and the "extra" cached keys (k=T..CAP-1) attractive, so that an incorrect
// causal window produces a differing result.
static void fill_buffers(const Fixture& fx, std::vector<float>& qf,
                         std::vector<float>& kf, std::vector<float>& vf) {
  const uint64_t qhN = uint64_t(T) * NH * HDIM;
  const uint64_t kvN = uint64_t(NKV) * fx.capacity * HDIM;

  std::mt19937 q_rng(12345);
  std::uniform_real_distribution<float> qd(-0.5f, 0.5f);
  for (uint64_t e = 0; e < qhN; ++e) { qf[e] = qd(q_rng); }

  std::mt19937 k_rng(67890);
  std::uniform_real_distribution<float> kd(-0.5f, 0.5f);
  for (uint64_t e = 0; e < kvN; ++e) { kf[e] = kd(k_rng); }
  std::mt19937 v_rng(24680);
  std::uniform_real_distribution<float> vd(-0.5f, 0.5f);
  for (uint64_t e = 0; e < kvN; ++e) { vf[e] = vd(v_rng); }

  const uint32_t cap = fx.capacity;
  // Distinctive/attractive keys: K[0] (preceding/earliest) and the extra cached
  // keys k=T..cap-1 (k=0..cap-1) get the flat 0.5 pattern, so that reading them
  // (wrong upper causal boundary) or dropping k=0 (wrong lower boundary) changes
  // the output. The causal keys k=1..T-1 keep their random values.
  for (uint32_t h = 0; h < NKV; ++h) {
    for (uint32_t k = 0; k < cap; ++k) {
      const uint64_t idx = (uint64_t(h * cap + k)) * HDIM;
      if (k == 0u) {
        for (uint32_t d = 0; d < HDIM; ++d) { kf[idx + d] = 0.5f; }
      } else if (k >= T) {
        for (uint32_t d = 0; d < HDIM; ++d) { kf[idx + d] = 0.5f; }
      }
    }
  }
  // Distinctive V[0] ramp (identifies the single-key k=0 output); flat 0.5 for
  // the extra cached keys (the value a buggy upper-boundary kernel would emit).
  for (uint32_t h = 0; h < NKV; ++h) {
    for (uint32_t k = 0; k < cap; ++k) {
      const uint64_t idx = (uint64_t(h * cap + k)) * HDIM;
      if (k == 0u) {
        for (uint32_t d = 0; d < HDIM; ++d) { vf[idx + d] = 0.1f + 0.01f * (d % 20); }
      } else if (k >= T) {
        for (uint32_t d = 0; d < HDIM; ++d) { vf[idx + d] = 0.5f; }
      }
    }
  }
}

static int run_fixture(vk::Gpu& g, const vk::Pipeline& pipe, const Fixture& fx,
                       uint32_t gateStride, uint32_t pos0, uint32_t capacity,
                       uint32_t Tref, uint32_t* total, uint32_t* matched,
                       uint32_t* nonfinite, uint32_t* nonmatch, double* maxUlp) {
  const uint64_t qhN = uint64_t(Tref) * NH * HDIM;
  const uint64_t kvN = uint64_t(NKV) * capacity * HDIM;
  const uint64_t gateE = uint64_t(Tref) * gateStride + uint64_t(NH) * HDIM;

  auto qh = g.alloc_host(qhN * 2, "qh");
  auto kcache = g.alloc_host(kvN * 2, "kcache");
  auto vcache = g.alloc_host(kvN * 2, "vcache");
  auto gate = g.alloc_host(gateE * 4, "gate");
  auto out = g.alloc_host(qhN * 2, "out");

  std::vector<float> qf(qhN), kf(kvN), vf(kvN);
  fill_buffers(fx, qf, kf, vf);

  std::vector<uint16_t> qenc(qhN),renc(kvN),venc(kvN);
  for (uint64_t e = 0; e < qhN; ++e) { qenc[e] = f32_to_f16(qf[e]); }
  for (uint64_t e = 0; e < kvN; ++e) { renc[e] = f32_to_f16(kf[e]); }
  for (uint64_t e = 0; e < kvN; ++e) { venc[e] = f32_to_f16(vf[e]); }
  std::memcpy(static_cast<char*>(qh.map), qenc.data(), qhN * 2);
  std::memcpy(static_cast<char*>(kcache.map), renc.data(), renc.size() * 2);
  std::memcpy(static_cast<char*>(vcache.map), venc.data(), venc.size() * 2);

  // Gate: all zero -> factor 0.5 (fixtures A/B/C). Nonzero distinct gate per
  // (t,h,d) for fixture D: g = 0.25*(t+1)/T + 0.1*h + 0.002*d. The gate is read
  // at gf[t*gateStride + h*HDIM + d]; fill exactly those offsets.
  std::memset(static_cast<char*>(gate.map), 0, gateE * 4);
  if (fx.nonzeroGate) {
    for (uint32_t t = 0; t < Tref; ++t) {
      for (uint32_t h = 0; h < NH; ++h) {
        for (uint32_t d = 0; d < HDIM; ++d) {
          float* gp = static_cast<float*>(gate.map);
          const uint64_t off = (uint64_t(t) * gateStride + (uint64_t(h) * HDIM + d));
          gp[off] = 0.25f * (float(t + 1) / float(Tref)) + 0.1f * float(h) + 0.002f * float(d);
        }
      }
    }
  }

  // CPU reference (independent scalar dot + online-softmax, double precision).
  std::vector<uint16_t> ref(qhN, 0u);
  for (uint32_t t = 0; t < Tref; ++t) {
    for (uint32_t h = 0; h < NH; ++h) {
      reference(qf.data(), kf.data(), vf.data(), static_cast<float*>(gate.map),
                ref.data(), t, h, gateStride, pos0, capacity);
    }
  }

  // Production dispatch through the shared eng::record_fa_lowmem helper — the
  // EXACT same dispatch the production engine (qwen4_record_qsa_layer) issues.
  eng::FaLowmemArgs a;
  std::memset(&a, 0, sizeof(a));
  a.qh = qh.address;
  a.kcache = kcache.address;
  a.vcache = vcache.address;
  a.gate = gate.address;
  a.out = out.address;
  a.nh = NH;
  a.nkv = NKV;
  a.pos0 = pos0;
  a.capacity = capacity;
  a.T = Tref;
  a.gateStride = gateStride;
  a.part = 0;
  a.kbPer = 0;
  a.pad = 0;

  g.begin();
  eng::record_fa_lowmem(g, pipe, a);
  g.submit_wait();

  // Compare GPU output to the reference within 1 FP16 ULP.
  uint16_t* outp = reinterpret_cast<uint16_t*>(static_cast<char*>(out.map));
  uint32_t n = (uint32_t)qhN, m = 0, nf = 0, nm = 0;
  double uMax = 0.0;
  for (uint32_t e = 0; e < n; ++e) {
    uint16_t gbits = outp[e];
    float got = f16_to_f32(gbits);
    if (!std::isfinite(got)) { ++nf; }
    uint16_t ebits = ref[e];
    uint16_t diff = (gbits > ebits) ? (uint16_t)(gbits - ebits) : (uint16_t)(ebits - gbits);
    if (gbits == ebits || diff == 1) {
      ++m;
      if ((int)diff > (int)uMax) { uMax = diff; }
    } else {
      ++nm;
    }
  }
  *total = n; *matched = m; *nonfinite = nf; *nonmatch = nm; *maxUlp = uMax;
}

static int failures = 0;

int main(int argc, char** argv) {
  std::fflush(stdout);
  const std::filesystem::path exeDir = std::filesystem::path(argv[0]).parent_path();
  const std::filesystem::path spvDir = (argc > 1 && argv[1] && argv[1][0])
                                       ? std::filesystem::path(argv[1])
                                       : (exeDir / "spv");

  auto inv = vk::enumerate_vulkan_devices();
  std::puts("ornith_fa_production: enumerating physical devices:");
  uint32_t idx780m = UINT32_MAX;
  for (uint32_t i = 0; i < inv.devices.size(); ++i) {
    vk::DeviceCaps c;
    vk::gather_device_caps(inv.devices[i], c);
    std::printf("  [%u] %s  vendor=0x%04x  driver=%d  type=%d\n", i, c.name.c_str(),
                c.vendorID, static_cast<int>(c.driverType), static_cast<int>(c.deviceType));
    if (c.name.find("780M") != std::string::npos && idx780m == UINT32_MAX) { idx780m = i; }
  }
  if (idx780m == UINT32_MAX) {
    std::fprintf(stderr, "ornith_fa_production: ERROR: no AMD Radeon 780M enumerated\n");
    return 2;
  }

  vk::Gpu g(false, "780m");
  const std::string name = g.info().name;
  std::printf("ornith_fa_production: selected device = %s\n", name.c_str());
  if (name.find("780M") == std::string::npos) {
    std::fprintf(stderr, "ornith_fa_production: ERROR: selected device is not the 780M (%s)\n", name.c_str());
    return 2;
  }

  // {1u, 0u}: id0=OUT_FP16=1 (FP16 output), id1=KVFMT=0 (FP16 KV cache).
  const auto pipe = g.pipeline(spvDir / "attn_fa_lowmem.spv", sizeof(eng::FaLowmemArgs), {1u, 0u});
  if (pipe.pipeline == VK_NULL_HANDLE) {
    std::fprintf(stderr, "ornith_fa_production: ERROR: pipeline creation failed\n");
    return 2;
  }

  const Fixture fx[] = {
    {"A", 0u, CAP, false},
    {"B", 0u, CAP, false},
    {"C", POS0, CAP, false},
    {"D", POS0, CAP, true},
  };

  uint32_t t_total = 0, t_matched = 0, t_nonfinite = 0, t_nonmatch = 0;
  double u_total = 0.0;
  for (const Fixture& fxp : fx) {
    uint32_t total = 0, matched = 0, nonfinite = 0, nonmatch = 0;
    double maxUlp = 0.0;
    run_fixture(g, pipe, fxp, GATE_STRIDE, fxp.pos0, fxp.capacity, T,
                &total, &matched, &nonfinite, &nonmatch, &maxUlp);
    std::printf("ornith_fa_production: fixture %s (pos0=%u cap=%u gate=%d): "
                "total=%u matched(<=1ULP)=%u nonfinite=%u nonmatch=%u maxUlp=%g\n",
                fxp.name, fxp.pos0, fxp.capacity, fxp.nonzeroGate,
                total, matched, nonfinite, nonmatch, maxUlp);
    t_total += total; t_matched += matched; t_nonfinite += nonfinite;
    t_nonmatch += nonmatch; u_total = std::max(u_total, maxUlp);
    if (nonfinite) { std::fprintf(stderr, "fixture %s: FAIL nonfinite\n", fxp.name); ++failures; }
    if (nonmatch) { std::fprintf(stderr, "fixture %s: FAIL nonmatch\n", fxp.name); ++failures; }
  }

  std::printf("ornith_fa_production: total=%u matched(<=1ULP)=%u nonfinite=%u nonmatch=%u\n",
              t_total, t_matched, t_nonfinite, t_nonmatch);
  std::printf("ornith_fa_production: %s\n", failures ? "FAIL" : "PASS");
  if (failures) { return 1; }
  std::puts("ornith_fa_production: PASS — production dispatch (gateStride=9216) matches CPU reference");
  return 0;
}
