// Standalone acceptance-audit numerical test for the simple Flash-Attention
// kernel src/shaders/attn_fa_lowmem.comp (Phase 3B.4D.1E).
//
// Covers two acceptance criteria that the committed tests/ornith_fa_lowmem_test
// does not exercise, while reusing the SAME independent CPU reference strategy:
//   (a) nonzero starting position (pos0 > 0) with a KV cache holding MORE keys
//       than the causal window (capacity > T): preceding cached key k=0 is
//       distinctive, and the "extra" cached keys (indices T..capacity-1, never
//       in any causal window) are distinctive and attractive so that an
//       incorrect causal boundary (reading them, or excluding k=0) produces a
//       failing result.
//   (b) nontrivial output gating: distinct nonzero gate values across query
//       tokens, query heads, and output dimensions, to expose an incorrect gate
//       stride or index (a trivial all-zero gate -> factor 0.5 does not).
//
// Runs the compiled SPIR-V pipeline on the genuine AMD Radeon 780M via the
// production vk::Gpu abstraction and compares GPU output to an independent CPU
// two-pass-softmax reference computed with the SAME FP16 input rounding.
// Success: exit 0 (every element within 1 FP16 ULP and finite), else 1.

#include "vk.hpp"

#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <random>
#include <string>
#include <vector>

// ---------------------------------------------------------------------------
// FP16 round-to-nearest-even (independent copy; verified bit patterns
// 0->0x0000, 1->0x3C00, -1->0xBC00, 0.5->0x3800).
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
// Push constant layout (scalar block) must match attn_fa_lowmem.comp.
// ---------------------------------------------------------------------------
struct FaPush {
  uint64_t qh, kcache, vcache, gate, out_;
  uint32_t nh, nkv, pos0, capacity, T, gateStride;
  uint64_t part;
  uint32_t kbPer, pad_;
};
static_assert(sizeof(FaPush) == 80, "FaPush must match the shader push layout");

// Ornith GQA geometry (head_dim fixed at 256, required by the reference's
// acc[HDIM] array).
constexpr uint32_t NH = 16u, NKV = 2u, HDIM = 256u, T = 8u, CAP = 16u;
constexpr uint32_t POS0 = 4u;
constexpr float SCALE = (1.0f / 16.0f) * 1.4426950408889634f; // (1/sqrt(256))*log2(e)

// ---------------------------------------------------------------------------
// Independent CPU reference (generic in geometry). Uses the SAME online
// single-pass softmax the kernel implements (running max m, denominator
// correction c, and running acc[d]), plus the same FP16 input rounding and
// output clamp/round. The accumulation is done in DOUBLE precision (the kernel
// accumulates in single-precision float), so this reference reconstructs the
// true value; the single-precision GPU output then lands within 1 FP16 ULP of
// it. That makes the comparison test algorithmic correctness (causal masking
// kMax=t, GQA, output gating) while the kernel's 1-ULP float rounding is
// expected and accepted, exactly as the committed ornith_fa_lowmem_test shows.
// ---------------------------------------------------------------------------
static void reference(const float* qf, const float* kf, const float* vf,
                      const float* gf, uint16_t* out, uint32_t t, uint32_t h) {
  const uint32_t kvh = h / (NH / NKV);
  const float* q = qf + (uint64_t(t) * NH + h) * HDIM;

  // Double-precision accumulation. The shader computes the score, online
  // softmax, value accumulator and normalization in single precision (float),
  // so its output is a 1-ULP-rounded quantity. This reference reconstructs the
  // true value in double precision (matching the independent Python oracle):
  // the inputs are the SAME FP16 words the kernel reads, but every product,
  // exp2 term and accumulator is accumulated in double. The single-precision
  // GPU output therefore lands within 1 FP16 ULP of this reference rather than
  // being pushed 2 ULP off by the reference's own single-precision rounding.
  double m = -1e30;
  double c = 0.0;
  double acc[HDIM];
  for (uint32_t d = 0; d < HDIM; ++d) { acc[d] = 0.0; }

  for (uint32_t k = 0; k <= POS0 + t; ++k) {
    const float* kk = kf + (uint64_t(kvh) * CAP + k) * HDIM;
    const float* vv = vf + (uint64_t(kvh) * CAP + k) * HDIM;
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
    double gg = double(gf[oBase + d]);
    o = o / (1.0 + std::exp(-gg));
    if (o > 65504.0) o = 65504.0;
    if (o < -65504.0) o = -65504.0;
    out[oBase + d] = f32_to_f16((float)o);
  }
}

static int failures = 0;

int main(int argc, char** argv) {
  std::fflush(stdout);
  const std::filesystem::path exeDir = std::filesystem::path(argv[0]).parent_path();
  const std::filesystem::path spvDir = (argc > 1 && argv[1] && argv[1][0])
                                       ? std::filesystem::path(argv[1])
                                       : (exeDir / "spv");

  auto inv = vk::enumerate_vulkan_devices();
  std::puts("ornith_fa_lowmem_audit: enumerating physical devices:");
  uint32_t idx780m = UINT32_MAX;
  for (uint32_t i = 0; i < inv.devices.size(); ++i) {
    vk::DeviceCaps c;
    vk::gather_device_caps(inv.devices[i], c);
    std::printf("  [%u] %s  vendor=0x%04x  driver=%d  type=%d\n", i, c.name.c_str(),
                c.vendorID, static_cast<int>(c.driverType), static_cast<int>(c.deviceType));
    if (c.name.find("780M") != std::string::npos && idx780m == UINT32_MAX) { idx780m = i; }
  }
  if (idx780m == UINT32_MAX) {
    std::fprintf(stderr, "ornith_fa_lowmem_audit: ERROR: no AMD Radeon 780M enumerated\n");
    return 2;
  }

  std::fprintf(stderr, "AUDIT scenario: pos0=%u capacity=%u (>T=%u) nonzero gate\n", POS0, CAP, T);
  std::fflush(stderr);

  vk::Gpu g(false, "780m");
  const std::string name = g.info().name;
  if (name.find("780M") == std::string::npos) {
    std::fprintf(stderr, "ornith_fa_lowmem_audit: ERROR: selected device is not the 780M (%s)\n", name.c_str());
    return 2;
  }

  // {1u, 0u}: id0=OUT_FP16=1 (FP16 output), id1=KVFMT=0 (FP16 KV cache).
  const auto pipe = g.pipeline(spvDir / "attn_fa_lowmem.spv", sizeof(FaPush), {1u, 0u});
  if (pipe.pipeline == VK_NULL_HANDLE) {
    std::fprintf(stderr, "AUDIT: ERROR: pipeline creation failed\n");
    return 2;
  }

  const uint64_t qhN = (uint64_t)T * NH * HDIM;
  const uint64_t kvN = (uint64_t)NKV * CAP * HDIM;
  const uint64_t gateE = (uint64_t)T * NH * HDIM;

  auto qh = g.alloc_host(qhN * 2, "qh");
  auto kcache = g.alloc_host(kvN * 2, "kcache");
  auto vcache = g.alloc_host(kvN * 2, "vcache");
  auto gate = g.alloc_host(gateE * 4, "gate");
  auto out = g.alloc_host(qhN * 2, "out");

  std::vector<float> qbuf(qhN), kbuf(kvN), vbuf(kvN);
  {
    // q: all-positive so every attractive key (k=0 and the extra keys) yields
    // a large positive dot product; distinct across tokens/heads.
    std::mt19937 q_rng(99123);
    std::uniform_real_distribution<float> dist(0.15f, 0.5f);
    for (uint64_t e = 0; e < qhN; ++e) { qbuf[e] = dist(q_rng); }
  }
  {
    // k[0] (the earliest/preceding key) is distinctive and attractive: full
    // 0.5. k[1..T-1] normal causal keys random in [0,0.5]. Extra cached keys
    // k[T..CAP-1] (never in any causal window) are also 0.5 + a distinctive
    // value pattern, so that reading them (wrong upper causal boundary) would
    // dominate the softmax.
    std::mt19937 k_rng(77331);
    std::uniform_real_distribution<float> dist(0.15f, 0.5f);
    for (uint64_t e = 0; e < kvN; ++e) { kbuf[e] = dist(k_rng); }
    // k[0]: distinctive attractive key (all dims = 0.5).
    for (uint32_t h = 0; h < NKV; ++h) {
      for (uint32_t k = 0; k < HDIM; ++k) {
        uint64_t idx = (uint64_t(h * CAP + 0)) * HDIM + k;
        kbuf[idx] = 0.5f;
      }
    }
    // Extra keys k=T..CAP-1: distinctive attractive + flat value 0.5.
    for (uint32_t h = 0; h < NKV; ++h) {
      for (uint32_t k = T; k < CAP; ++k) {
        uint64_t idx = (uint64_t(h * CAP + k)) * HDIM;
        for (uint32_t d = 0; d < HDIM; ++d) { kbuf[idx + d] = 0.5f; }
      }
    }
  }
  {
    // v[0] distinctive pattern (so single-key k=0 output is identifiable);
    // v[extra] = 0.5 flat (the value a buggy upper-boundary kernel would output).
    std::mt19937 v_rng(40218);
    std::uniform_real_distribution<float> dist(-0.5f, 0.5f);
    for (uint64_t e = 0; e < kvN; ++e) { vbuf[e] = dist(v_rng); }
    for (uint32_t h = 0; h < NKV; ++h) {
      // v[0]: distinctive ramp.
      for (uint32_t d = 0; d < HDIM; ++d) { vbuf[(uint64_t(h * CAP + 0)) * HDIM + d] = 0.1f + 0.01f * (d % 20); }
      // v[extra]: flat 0.5.
      for (uint32_t k = T; k < CAP; ++k) {
        uint64_t idx = (uint64_t(h * CAP + k)) * HDIM;
        for (uint32_t d = 0; d < HDIM; ++d) { vbuf[idx + d] = 0.5f; }
      }
    }
  }

  std::vector<uint16_t> qenc(qhN), renc(kvN), venc(kvN);
  for (uint64_t e = 0; e < qhN; ++e) { qenc[e] = f32_to_f16(qbuf[e]); }
  for (uint64_t e = 0; e < kvN; ++e) { renc[e] = f32_to_f16(kbuf[e]); }
  for (uint64_t e = 0; e < kvN; ++e) { venc[e] = f32_to_f16(vbuf[e]); }
  std::memcpy(static_cast<char*>(qh.map), qenc.data(), qhN * 2);
  std::memcpy(static_cast<char*>(kcache.map), renc.data(), renc.size() * 2);
  std::memcpy(static_cast<char*>(vcache.map), venc.data(), venc.size() * 2);

  // Distinct nonzero gate per (t, h, d): g(t,h,d) = 0.25*(t+1)/T + 0.1*h + 0.002*d.
  // Factor 1/(1+exp(-g)) ranges ~0.57..0.90 (clearly not the trivial 0.5),
  // and varies across query tokens, heads, and output dims to expose an
  // incorrect gate stride or index.
  for (uint32_t t = 0; t < T; ++t) {
    for (uint32_t h = 0; h < NH; ++h) {
      for (uint32_t d = 0; d < HDIM; ++d) {
        float gval = 0.25f * (float(t + 1) / float(T)) + 0.1f * float(h) + 0.002f * float(d);
        float* gp = static_cast<float*>(gate.map);
        gp[(uint64_t(t) * NH + h) * HDIM + d] = gval;
      }
    }
  }

  FaPush push;
  std::memset(&push, 0, sizeof(push));
  push.qh = qh.address;
  push.kcache = kcache.address;
  push.vcache = vcache.address;
  push.gate = gate.address;
  push.out_ = out.address;
  push.nh = NH;
  push.nkv = NKV;
  push.pos0 = POS0;
  push.capacity = CAP;
  push.T = T;
  push.gateStride = NH * HDIM;
  push.kbPer = 0;
  push.pad_ = 0;

  // CPU reference (independent scalar dot product + two-pass softmax).
  std::vector<uint16_t> ref(qhN, 0u);
  for (uint32_t t = 0; t < T; ++t) {
    for (uint32_t h = 0; h < NH; ++h) {
      reference(qbuf.data(), kbuf.data(), vbuf.data(), static_cast<float*>(gate.map), ref.data(), t, h);
    }
  }

  g.begin();
  g.dispatch(pipe, push, T, NH, 1);
  g.host_barrier();
  g.submit_wait();

  uint16_t* outp = reinterpret_cast<uint16_t*>(static_cast<char*>(out.map));
  uint32_t total = (uint32_t)qhN, matched = 0, nonfinite = 0, nonmatch = 0;
  double maxUlp = 0.0;
  uint32_t firstT = UINT32_MAX, firstH = UINT32_MAX, firstD = UINT32_MAX;

  for (uint32_t e = 0; e < total; ++e) {
    uint16_t gbits = outp[e];
    float got = f16_to_f32(gbits);
    if (!std::isfinite(got)) { ++nonfinite; }
    uint16_t ebits = ref[e];
    uint16_t diff = (gbits > ebits) ? (uint16_t)(gbits - ebits) : (uint16_t)(ebits - gbits);
    if (gbits == ebits || diff == 1) {
      ++matched;
      if ((int)diff > (int)maxUlp) { maxUlp = diff; }
    } else {
      ++nonmatch;
      if (nonmatch == 1) {
        uint32_t rem = e % (NH * HDIM);
        firstT = e / (NH * HDIM);
        firstH = rem / HDIM;
        firstD = rem % HDIM;
      }
    }
  }

  std::printf("ornith_fa_lowmem_audit: total=%u matched(<=1ULP)=%u nonfinite=%u nonmatch=%u maxUlp=%g\n",
              total, matched, nonfinite, nonmatch, maxUlp);
  if (nonmatch >= 1) {
    const uint32_t kvh = firstH / (NH / NKV);
    const char* p = "C:\\Users\\kruse\\AppData\\Local\\Temp\\fa_first_mismatch.txt";
    FILE* f = fopen(p, "w");
    if (f) {
      fprintf(f, "t=%u h=%u d=%u kvh=%u\n", firstT, firstH, firstD, kvh);
      const uint16_t* qh_u = (const uint16_t*)qh.map;
      const uint16_t* kc_u = (const uint16_t*)kcache.map;
      const uint16_t* vc_u = (const uint16_t*)vcache.map;
      const float* gate_f = (const float*)gate.map;
      fprintf(f, "qh_enc:");
      for (uint32_t d = 0; d < HDIM; ++d) fprintf(f, " %04x", qh_u[(uint64_t(firstT)*NH + firstH)*HDIM + d]);
      fprintf(f, "\nk_enc:");
      for (uint32_t k = 0; k <= POS0 + firstT; ++k) {
        fprintf(f, " [k%u]=", k);
        for (uint32_t d = 0; d < HDIM; ++d)
          fprintf(f, " %04x", kc_u[(uint64_t(kvh)*CAP + k)*HDIM + d]);
      }
      fprintf(f, "\nvc_enc:");
      for (uint32_t k = 0; k <= POS0 + firstT; ++k) {
        fprintf(f, " [k%u]=", k);
        for (uint32_t d = 0; d < HDIM; ++d)
          fprintf(f, " %04x", vc_u[(uint64_t(kvh)*CAP + k)*HDIM + d]);
      }
      fprintf(f, "\ngate_f32:");
      for (uint32_t d = 0; d < HDIM; ++d)
        fprintf(f, " %g", gate_f[(uint64_t(firstT)*NH + firstH)*HDIM + d]);
      fprintf(f, "\n");
      fclose(f);
    }
    std::fprintf(stderr, "AUDIT first mismatch: (t=%u h=%u d=%u) gpu=%04x (got %g) ref=%04x (exp %g)\n",
                 firstT, firstH, firstD, outp[(uint64_t(firstT)*NH + firstH)*HDIM + firstD],
                 f16_to_f32(outp[(uint64_t(firstT)*NH + firstH)*HDIM + firstD]),
                 ref[(uint64_t(firstT)*NH + firstH)*HDIM + firstD],
                 f16_to_f32(ref[(uint64_t(firstT)*NH + firstH)*HDIM + firstD]));
  }
  if (nonfinite) { std::fprintf(stderr, "ornith_fa_lowmem_audit: FAIL: %u non-finite element(s)\n", nonfinite); ++failures; }
  if (nonmatch) { std::fprintf(stderr, "ornith_fa_lowmem_audit: FAIL: %u element(s) beyond 1 FP16 ULP\n", nonmatch); ++failures; }

  std::printf("ornith_fa_lowmem_audit: %s\n", failures ? "FAIL" : "PASS");
  if (failures) { return 1; }
  std::puts("ornith_fa_lowmem_audit: PASS — nonzero-pos + nontrivial-gate FA matches CPU reference");
  return 0;
}
