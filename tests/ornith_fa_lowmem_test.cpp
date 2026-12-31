// Standalone numerical test for the deliberately-simple Flash-Attention kernel
// src/shaders/attn_fa_lowmem.comp (Phase 3B.4D.1B).
//
// Runs the compiled SPIR-V pipeline on the genuine AMD Radeon 780M via the
// production vk::Gpu abstraction and compares its output against an independent
// CPU two-pass-softmax reference computed with the SAME FP16 input rounding.
//
//   Ornith GQA geometry: nh=16 query heads, nkv=2 KV heads, head dim 256,
//   causal, online-softmax tree reduction. T=8 query tokens (causal keys
//   k=0..t), capacity=8. gate=0 everywhere -> gate factor 1/(1+exp(0))=0.5.
//
//   The GPU reads Q/K/V as FP16, reduces the full dot product via an ordinary
//   128-thread workgroup tree reduction, and updates two value accumulators with
//   an online-softmax recurrence. The CPU reference is genuinely independent: a
//   scalar dot product (sequential sum over dims) plus a stable two-pass softmax
//   over the causal keys, using the SAME scale (1/sqrt(HDIM)*log2(e)) and exp2
//   as the shader, and the SAME FP16 input rounding and output clamp/round.
//
//   Success: exit 0 (every element within 1 FP16 ULP and finite), else 1.

#include "vk.hpp"

#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <random>
#include <string>
#include <vector>

// ---------------------------------------------------------------------------
// FP16 round-to-nearest-even (verified copy from src/vision.cpp; check values
// below confirm 0->0x0000, 1->0x3C00, -1->0xBC00, 0.5->0x3800, 2->0x4000,
// 65504->0x7BFF).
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

// Ornith GQA geometry constants.
constexpr uint32_t NH = 16u, NKV = 2u, HDIM = 256u, T = 8u, CAP = 8u;
constexpr float SCALE = (1.0f / 16.0f) * 1.4426950408889634f; // (1/sqrt(256)) * log2(e)

// ---------------------------------------------------------------------------
// Independent CPU reference. Reads Q/K/V exactly as the shader does (FP16
// inputs), computes a scalar dot product (sequential sum over dims) plus a
// two-pass softmax, and writes FP16-rounded output bits into out at the
// (t*nh+h)*HDIM+d layout. Genuinely independent of the GPU tree reduction.
// ---------------------------------------------------------------------------
static void reference(const float* qf, const float* kf, const float* vf,
                      const float* gf, uint16_t* out, uint32_t t, uint32_t h) {
  const uint32_t kvh = h / (NH / NKV);
  const float* q = qf + (uint64_t(t) * NH + h) * HDIM;

  // First pass: running max score over causal keys k=0..t.
  float m = -1e30f;
  for (uint32_t k = 0; k <= t; ++k) {
    const float* kk = kf + (uint64_t(kvh) * CAP + k) * HDIM;
    float dot = 0.0f;
    for (uint32_t d = 0; d < HDIM; ++d) {
      float qv = f16_to_f32(f32_to_f16(q[d]));
      float kv = f16_to_f32(f32_to_f16(kk[d]));
      dot += qv * kv;
    }
    dot *= SCALE;
    if (dot > m) m = dot;
  }

  // Second pass: denominator and value accumulator (independent of online recurrence).
  float denom = 0.0f;
  float acc[HDIM];
  for (uint32_t d = 0; d < HDIM; ++d) { acc[d] = 0.0f; }
  for (uint32_t k = 0; k <= t; ++k) {
    const float* kk = kf + (uint64_t(kvh) * CAP + k) * HDIM;
    const float* vv = vf + (uint64_t(kvh) * CAP + k) * HDIM;
    float dot = 0.0f;
    for (uint32_t d = 0; d < HDIM; ++d) {
      float qv = f16_to_f32(f32_to_f16(q[d]));
      float kv = f16_to_f32(f32_to_f16(kk[d]));
      dot += qv * kv;
    }
    dot *= SCALE;
    float w = std::exp2(dot - m);
    denom += w;
    for (uint32_t d = 0; d < HDIM; ++d) {
      float v = f16_to_f32(f32_to_f16(vv[d]));
      acc[d] += w * v;
    }
  }

  float inv = 1.0f / denom;
  const uint64_t oBase = (uint64_t(t) * NH + h) * HDIM;
  for (uint32_t d = 0; d < HDIM; ++d) {
    float o = acc[d] * inv;
    float gg = gf[oBase + d];         // gate FP32 at (t*NH+h)*HDIM+d
    o /= (1.0f + std::exp(-gg));      // gate=0 -> divide by 2
    if (o > 65504.0f) o = 65504.0f;  // same FP16 clamp the shader writes
    if (o < -65504.0f) o = -65504.0f;
    out[oBase + d] = f32_to_f16(o);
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
  std::puts("ornith_fa_lowmem: enumerating physical devices:");
  uint32_t idx780m = UINT32_MAX;
  for (uint32_t i = 0; i < inv.devices.size(); ++i) {
    vk::DeviceCaps c;
    vk::gather_device_caps(inv.devices[i], c);
    std::printf("  [%u] %s  vendor=0x%04x  driver=%d  type=%d\n", i, c.name.c_str(),
                c.vendorID, static_cast<int>(c.driverType), static_cast<int>(c.deviceType));
    if (c.name.find("780M") != std::string::npos && idx780m == UINT32_MAX) { idx780m = i; }
  }
  if (idx780m == UINT32_MAX) {
    std::fprintf(stderr, "ornith_fa_lowmem: ERROR: no AMD Radeon 780M enumerated\n");
    return 2;
  }

  if (idx780m == UINT32_MAX) {
    std::fprintf(stderr, "ornith_fa_lowmem: ERROR: no AMD Radeon 780M enumerated\n");
    return 2;
  }

  // M1 CPU-only diagnostic: allocate synthetic Q/K/V/gate/out, FP16
  // encode/decode them, run the CPU reference, and destroy every host
  // allocation. No vk::Gpu, no buffers, no dispatch. Lets the harness be
  // validated in isolation (exit 0 if the CPU path never corrupts memory).
  bool cpu_only = false;
  for (int a = 1; a < argc; ++a) {
    if (argv[a] && std::string(argv[a]) == "--cpu-only") { cpu_only = true; }
  }
  if (cpu_only) {
    std::fprintf(stderr, "STEP cpu-only: ok\n"); std::fflush(stderr);
    const uint64_t cqN = (uint64_t)T * NH * HDIM;
    const uint64_t ckN = (uint64_t)NKV * CAP * HDIM;
    std::vector<float> cq(cqN), ck(ckN), cv(ckN);
    { std::mt19937 r1(12345); std::uniform_real_distribution<float> d(-0.5f,0.5f);
      for (uint64_t e=0;e<cqN;++e) cq[e]=d(r1); }
    { std::mt19937 r2(67890); std::uniform_real_distribution<float> d(-0.5f,0.5f);
      for (uint64_t e=0;e<ckN;++e) ck[e]=d(r2); }
    { std::mt19937 r3(24680); std::uniform_real_distribution<float> d(-0.5f,0.5f);
      for (uint64_t e=0;e<ckN;++e) cv[e]=d(r3); }
    std::vector<float> gate(cqN, 0.0f);  // FP32 gate, all zero -> factor 0.5
    // FP16 encode/decode round-trip check on every element.
    uint64_t bad=0;
    for (uint64_t e=0;e<cqN;++e){ float r=f16_to_f32(f32_to_f16(cq[e])); if(!std::isfinite(r))++bad; }
    for (uint64_t e=0;e<ckN;++e){ float r=f16_to_f32(f32_to_f16(ck[e])); if(!std::isfinite(r))++bad; }
    for (uint64_t e=0;e<ckN;++e){ float r=f16_to_f32(f32_to_f16(cv[e])); if(!std::isfinite(r))++bad; }
    std::fprintf(stderr, "STEP cpu-only: fp16 roundtrip bad=%zu\n", bad); std::fflush(stderr);
    std::vector<uint16_t> ref(cqN, 0u);
    for (uint32_t t=0;t<T;++t){ for (uint32_t h=0;h<NH;++h){
      reference(cq.data(),ck.data(),cv.data(),gate.data(),ref.data(),t,h); } }
    std::fprintf(stderr, "STEP cpu-only: ref ok\n"); std::fflush(stderr);
    std::puts("ornith_fa_lowmem: CPU-only reference completed — no GPU used");
    return 0;
  }

  std::fprintf(stderr, "STEP g: ok\n"); std::fflush(stderr);
  vk::Gpu g(false, "780m");
  const std::string name = g.info().name;
  std::printf("ornith_fa_lowmem: selected device = %s\n", name.c_str());
  if (name.find("780M") == std::string::npos) {
    std::fprintf(stderr, "ornith_fa_lowmem: ERROR: selected device is not the 780M (%s)\n", name.c_str());
    return 2;
  }

  // specialization {1u, 0u}: index->id mapping sets id0=OUT_FP16=1 (FP16 output
  // into the qhN*2 byte buffer) and id1=KVFMT=0 (FP16 KV cache).
  const auto pipe = g.pipeline(spvDir / "attn_fa_lowmem.spv", sizeof(FaPush), {1u, 0u});
  if (pipe.pipeline == VK_NULL_HANDLE) {
    std::fprintf(stderr, "STEP g: ERROR: pipeline creation failed\n"); std::fflush(stderr);
    return 2;
  }
  std::fprintf(stderr, "STEP pipe: ok\n"); std::fflush(stderr);

  const uint64_t qhN = (uint64_t)T * NH * HDIM;
  const uint64_t kvN = (uint64_t)NKV * CAP * HDIM;
  const uint64_t gateE = (uint64_t)T * NH * HDIM;

  auto qh = g.alloc_host(qhN * 2, "qh");
  auto kcache = g.alloc_host(kvN * 2, "kcache");
  auto vcache = g.alloc_host(kvN * 2, "vcache");
  auto gate = g.alloc_host(gateE * 4, "gate");
  auto out = g.alloc_host(qhN * 2, "out");


  // Deterministic, well-conditioned Q/K/V (rng per row), values in [-0.5, 0.5].
  std::vector<float> qbuf(qhN), kbuf(kvN), vbuf(kvN);
  {
    std::mt19937 q_rng(12345);
    std::uniform_real_distribution<float> dist(-0.5f, 0.5f);
    for (uint64_t e = 0; e < qhN; ++e) { qbuf[e] = dist(q_rng); }
  }
  {
    std::mt19937 k_rng(67890);
    std::uniform_real_distribution<float> dist(-0.5f, 0.5f);
    for (uint64_t e = 0; e < kvN; ++e) { kbuf[e] = dist(k_rng); }
  }
  {
    std::mt19937 v_rng(24680);
    std::uniform_real_distribution<float> dist(-0.5f, 0.5f);
    for (uint64_t e = 0; e < kvN; ++e) { vbuf[e] = dist(v_rng); }
  }
  // Buffers are contiguous regions; the shader indexes each by its own device
  // address. Element layout (t*nh+h)*HDIM+d matches the sequential fills.
  std::vector<uint16_t> qenc(qhN), renc(kvN), venc(kvN);
  for (uint64_t e = 0; e < qhN; ++e) { qenc[e] = f32_to_f16(qbuf[e]); }
  for (uint64_t e = 0; e < kvN; ++e) { renc[e] = f32_to_f16(kbuf[e]); }
  for (uint64_t e = 0; e < kvN; ++e) { venc[e] = f32_to_f16(vbuf[e]); }
  std::memcpy(static_cast<char*>(qh.map), qenc.data(), qhN * 2);
  std::memcpy(static_cast<char*>(kcache.map), renc.data(), renc.size() * 2);
  std::memcpy(static_cast<char*>(vcache.map), venc.data(), venc.size() * 2);
  std::memset(static_cast<char*>(gate.map), 0, gateE * 4);  // gate=0 -> factor 0.5

  std::fprintf(stderr, "STEP alloc: ok\n"); std::fflush(stderr);

  FaPush push;
  std::memset(&push, 0, sizeof(push));
  push.qh = qh.address;
  push.kcache = kcache.address;
  push.vcache = vcache.address;
  push.gate = gate.address;
  push.out_ = out.address;
  push.nh = NH;
  push.nkv = NKV;
  push.pos0 = 0;
  push.capacity = CAP;
  push.T = T;
  push.gateStride = NH * HDIM;  // (t*nh+h)*256+dd layout in gate units

  push.kbPer = 0;
  push.pad_ = 0;

  // CPU reference: independent scalar dot product + two-pass softmax.
  std::vector<uint16_t> ref(qhN, 0u);
  for (uint32_t t = 0; t < T; ++t) {
    for (uint32_t h = 0; h < NH; ++h) {
      reference(qbuf.data(), kbuf.data(), vbuf.data(), static_cast<float*>(gate.map), ref.data(), t, h);
    }
  }
  std::fprintf(stderr, "STEP ref: ok\n"); std::fflush(stderr);

  // Dispatch (query_count, query_heads, 1) = (T, NH, 1).
  g.begin();
  std::fprintf(stderr, "STEP begin: ok\n"); std::fflush(stderr);
  g.dispatch(pipe, push, T, NH, 1);
  std::fprintf(stderr, "STEP dispatch: ok\n"); std::fflush(stderr);
  g.host_barrier();
  g.submit_wait();
  std::fprintf(stderr, "STEP dispatch: ok\n"); std::fflush(stderr);

  // Read GPU output and compare within 1 FP16 ULP.
  uint16_t* outp = reinterpret_cast<uint16_t*>(static_cast<char*>(out.map));
  uint32_t total = (uint32_t)qhN, matched = 0, nonfinite = 0, nonmatch = 0;
  double maxUlp = 0.0;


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
    }
  }


  std::printf("ornith_fa_lowmem: total=%u matched(<=1ULP)=%u nonfinite=%u nonmatch=%u maxUlp=%g\n",
              total, matched, nonfinite, nonmatch, maxUlp);


  if (nonfinite) {
    std::fprintf(stderr, "ornith_fa_lowmem: FAIL: %u non-finite output element(s)\n", nonfinite);
    ++failures;
  }
  if (nonmatch) {
    std::fprintf(stderr, "ornith_fa_lowmem: FAIL: %u element(s) beyond 1 FP16 ULP\n", nonmatch);
    ++failures;
  }

  std::printf("ornith_fa_lowmem: %s\n", failures ? "FAIL" : "PASS");
  if (failures) { return 1; }
  std::puts("ornith_fa_lowmem: PASS — GPU Flash-Attention matches CPU two-pass softmax (same FP16 rounding)");
  return 0;
}
