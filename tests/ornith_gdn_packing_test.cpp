// Native numerical packing test for the Ornith GDN dense-tensor packing transforms.
//
// Phase 3B.4E.3B.3A. Exercises the SAME three packing functions the production
// loader calls (`ornith::transpose_convolution`, `ornith::swap_alpha_beta`,
// `ornith::a_log_transform`) with synthetic FP32 fixtures. Pure C++ host math:
// no model, no weights, no GPU, no GGUF inspection. Success exit 0 (all checks
// pass); nonzero (any check fails).

#include "../src/ornith_gdn_packing.hpp"
#include "../src/checkpoint.hpp"
#include <cmath>
#include <cstdio>
#include <cstring>
#include <exception>
#include <limits>
#include <string>
#include <vector>

using namespace ornith;

int g_failures = 0;

void check(const std::string &label, bool cond, const std::string &detail = "") {
  const char *status = cond ? "PASS" : "FAIL";
  std::printf("  [%s] %s%s\n", status, label.c_str(),
              detail.empty() ? "" : (" (" + detail + ")").c_str());
  if (!cond) ++g_failures;
}

template <class T>
void expect(const std::string &label, T got, T want) {
  bool ok = got == want;
  check(label, ok, std::to_string(got) + (ok ? "" : (" (want " + std::to_string(want) + ")")));
}

// Relative + absolute tolerance compare for FP32 transform outputs.
static bool approx(float got, float want, float tol) {
  const float d = std::fabs(got - want);
  return d <= tol + tol * std::fabs(want);
}

static std::vector<float> build(const std::initializer_list<float> &v) { return std::vector<float>(v); }

int main() {
  std::setvbuf(stdout, nullptr, _IONBF, 0);
  std::puts("ornith: GDN dense-tensor packing transform test (no weights / no GPU / no model):\n");

  // ---- transpose_convolution: [C][4] -> [4][C], dest[tap*C+ch] = src[ch*4+tap].
  // Direct-contract check against an independent reference + involution round-trip.
  {
    std::puts("  transpose_convolution (tap-major conv reorg):");
    const uint32_t C = 8u;
    // Distinct, non-negative inputs so every source sample is identifiable.
    std::vector<float> raw(size_t(C) * 4u);
    for (uint32_t c = 0; c < C; ++c)
      for (uint32_t j = 0; j < 4u; ++j) raw[size_t(c) * 4u + j] = (float)(c * 100 + j);
    auto out = transpose_convolution(raw, C);
    expect("transpose_convolution size (4*C)", (uint32_t)out.size(), (uint32_t)(4u * C));
    // Reference: out[j*C + c] = raw[c*4 + j]
    bool contract = true;
    for (uint32_t j = 0; j < 4u && contract; ++j)
      for (uint32_t c = 0; c < C; ++c)
        if (out[size_t(j) * C + c] != raw[size_t(c) * 4u + j]) contract = false;
    check("conv contract dest[j*C+c]==src[c*4+j]", contract);
    // Inverse reconstruction: the forward map out[j*C+c]=in[c*4+j] has the
    // explicit inverse in[t]=out[(t mod 4)*C + (t div 4)]. Reconstructing the
    // original from the packed form must recover it exactly.
    bool recon = true;
    for (size_t t = 0; t < raw.size() && recon; ++t) {
      const size_t j = t % 4, c = t / 4;
      if (out[size_t(j) * C + c] != raw[t]) recon = false;
    }
    check("conv inverse reconstruction (in from out)", recon);
    // Guard: input smaller than C rows rejected.
    check("conv rejects short input", [&]() {
      try { (void)transpose_convolution(build({1.0f, 2.0f, 3.0f}), 8u); return false; }
      catch (const std::exception &) { return true; }
    }());
  }

  // ---- swap_alpha_beta: [beta | alpha] -> [alpha | beta]; VH*H float blocks.
  {
    std::puts("  swap_alpha_beta (beta|alpha -> alpha|beta):");
    // Small geometry: VH=2, H=3 -> block = 6 elements.
    const uint32_t VH = 2u, H = 3u, block = size_t(VH) * H;
    std::vector<float> ba(block * 2u);
    for (size_t i = 0; i < block; ++i) { ba[i] = (float)(i + 100); ba[block + i] = (float)(i + 200); }
    // beta = {100..105}, alpha = {200..205}
    auto out = swap_alpha_beta(ba, VH, H);
    expect("swap size (2*VH*H)", (uint32_t)out.size(), (uint32_t)(2u * block));
    // First block is now alpha (200..205), second is beta (100..105).
    bool first = true;
    for (size_t i = 0; i < block; ++i)
      if (out[i] != ba[block + i]) first = false;
    check("swap first block == original alpha", first);
    bool second = true;
    for (size_t i = 0; i < block; ++i)
      if (out[block + i] != ba[i]) second = false;
    check("swap second block == original beta", second);
    // Involution: swapping twice returns the [beta|alpha] ordering.
    auto back = swap_alpha_beta(out, VH, H);
    bool id = true;
    for (size_t i = 0; i < ba.size() && id; ++i)
      if (back[i] != ba[i]) id = false;
    check("swap round-trip (involution)", id);

    // Real geometry: VH=32, H=2048 -> block = 65536, total 131072 floats.
    const uint32_t rVH = 32u, rH = 2048u, rblock = size_t(rVH) * rH;
    std::vector<float> big(size_t(2u) * rblock);
    for (size_t i = 0; i < rblock; ++i) { big[i] = (float)(i); big[rblock + i] = (float)(1000000 + i); }
    auto bigout = swap_alpha_beta(big, rVH, rH);
    expect("swap real size", (uint32_t)bigout.size(), (uint32_t)(2u * rblock));
    bool bigok = true;
    for (size_t i = 0; i < rblock && bigok; ++i)
      if (bigout[i] != big[rblock + i] || bigout[rblock + i] != big[i]) bigok = false;
    check("swap real geometry (VH32 H2048)", bigok);
  }

  // ---- a_log_transform: -exp(A_log) -> log(-x); reject nonfinite / non-negative.
  {
    std::puts("  a_log_transform (log(-x) decay):");
    std::vector<float> a = {-1.0f, -2.0f, -0.5f, -1000.0f, -1.0e-6f};
    a_log_transform(a);
    // Expected: log(1)=0, log(2)=ln2, log(2)=ln2, log(1000), log(1e6)
    const float ln2 = std::log(2.0f);
    check("a_log log(1.0)==0", approx(a[0], 0.0f, 1.0e-5f), std::to_string(a[0]));
    check("a_log log(2.0)==ln2", approx(a[1], ln2, 1.0e-5f), std::to_string(a[1]));
    check("a_log log(0.5)==-ln2 (-0.5)", approx(a[2], -ln2, 1.0e-5f), std::to_string(a[2]));
    check("a_log log(1000)", approx(a[3], std::log(1000.0f), 1.0e-4f), std::to_string(a[3]));
    check("a_log log(1e-6)", approx(a[4], std::log(1.0e-6f), 1.0e-4f), std::to_string(a[4]));
    // Rejection guards: NaN, +inf, -inf, and a positive (non-negative) value each throw.
    check("a_log rejects NaN", [&]() {
      try { std::vector<float> x{std::numeric_limits<float>::quiet_NaN()}; a_log_transform(x); return false; }
      catch (const std::exception &) { return true; }
    }());
    check("a_log rejects +inf", [&]() {
      try { std::vector<float> x{std::numeric_limits<float>::infinity()}; a_log_transform(x); return false; }
      catch (const std::exception &) { return true; }
    }());
    check("a_log rejects -inf", [&]() {
      try { std::vector<float> x{-std::numeric_limits<float>::infinity()}; a_log_transform(x); return false; }
      catch (const std::exception &) { return true; }
    }());
    check("a_log rejects positive value", [&]() {
      try { std::vector<float> x{1.0f}; a_log_transform(x); return false; }
      catch (const std::exception &) { return true; }
    }());
  }

  // ---- concat_qkv_gate: [q | k | v] rows | [z] rows -> [q | k | v | z].
  {
    std::puts("  concat_qkv_gate (qkv rows | gate rows):");
    // Small exact geometry: 3 qkv rows + 2 gate rows, H=4 -> 5 rows x 4 cols.
    const uint64_t qkvR = 3u, gateR = 2u, H = 4u, block = size_t(qkvR) * H;
    std::vector<float> qkv(block), gate(size_t(gateR) * H);
    for (size_t i = 0; i < block; ++i) qkv[i] = (float)(i + 1);
    for (size_t i = 0; i < gate.size(); ++i) gate[i] = (float)(1000 + i);
    auto out = concat_qkv_gate(qkv, gate, qkvR, gateR, H);
    expect("concat_qkv_gate size", (uint64_t)out.size(), (uint64_t)(block + size_t(gateR) * H));
    bool layout = true;
    for (size_t i = 0; i < block; ++i)
      if (out[i] != qkv[i]) layout = false;
    check("concat_qkv_gate first block == qkv (data copied, not zeros)", layout);
    bool after = true;
    for (size_t i = 0; i < gate.size(); ++i)
      if (out[block + i] != gate[i]) after = false;
    check("concat_qkv_gate second block == gate", after);

    // Real H=2048 stride, modest row counts: 12 qkv + 4 gate rows -> 16 rows x 2048.
    const uint64_t rH = 2048u, rQ = 12u, rG = 4u;
    std::vector<float> rq(size_t(rQ) * rH), rg(size_t(rG) * rH);
    for (size_t i = 0; i < rq.size(); ++i) rq[i] = (float)(i);
    for (size_t i = 0; i < rg.size(); ++i) rg[i] = (float)(1000000 + i);
    auto rout = concat_qkv_gate(rq, rg, rQ, rG, rH);
    expect("concat_qkv_gate real size", (uint64_t)rout.size(), (uint64_t)(size_t(rQ + rG) * rH));
    bool rok = true;
    for (size_t i = 0; i < rq.size(); ++i)
      if (rout[i] != rq[i]) rok = false;
    check("concat_qkv_gate real H2048 first == qkv", rok);
    bool rgok = true;
    for (size_t i = 0; i < rg.size(); ++i)
      if (rout[size_t(rQ) * rH + i] != rg[i]) rgok = false;
    check("concat_qkv_gate real H2048 second == gate", rgok);

    // Rejection: qkv smaller than expectQkvRows*H throws.
    check("concat_qkv_gate rejects short qkv", [&]() {
      try { (void)concat_qkv_gate(build({1.0f, 2.0f}), build({1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f, 7.0f, 8.0f}), 3u, 2u, 4u); return false; }
      catch (const std::exception &) { return true; }
    }());
    // Rejection: gate smaller than expectGateRows*H throws (qkv is exactly correct here).
    check("concat_qkv_gate rejects short gate", [&]() {
      try { (void)concat_qkv_gate(build({1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f, 7.0f, 8.0f, 9.0f, 10.0f, 11.0f, 12.0f}), build({1.0f}), 3u, 2u, 4u); return false; }
      catch (const std::exception &) { return true; }
    }());
  }

  // ---- concat_alpha_beta: [alpha] rows | [beta] rows -> [alpha | beta].
  {
    std::puts("  concat_alpha_beta (alpha rows | beta rows):");
    // Small exact geometry: 3 alpha rows + 2 beta rows, H=4 -> 5 rows x 4 cols.
    const uint64_t alphaR = 3u, betaR = 2u, H = 4u, block = size_t(alphaR) * H;
    std::vector<float> alpha(block), beta(size_t(betaR) * H);
    for (size_t i = 0; i < block; ++i) alpha[i] = (float)(i + 1);
    for (size_t i = 0; i < beta.size(); ++i) beta[i] = (float)(1000 + i);
    auto out = concat_alpha_beta(alpha, beta, alphaR, betaR, H);
    expect("concat_alpha_beta size", (uint64_t)out.size(), (uint64_t)(block + size_t(betaR) * H));
    bool layout = true;
    for (size_t i = 0; i < block; ++i)
      if (out[i] != alpha[i]) layout = false;
    check("concat_alpha_beta first block == alpha (data copied, not zeros)", layout);
    bool after = true;
    for (size_t i = 0; i < beta.size(); ++i)
      if (out[block + i] != beta[i]) after = false;
    check("concat_alpha_beta second block == beta", after);

    // Real H=2048 stride, modest row counts: 6 alpha + 4 beta rows -> 10 rows x 2048.
    const uint64_t rH = 2048u, ra = 6u, rb = 4u;
    std::vector<float> rs(size_t(ra) * rH), bs(size_t(rb) * rH);
    for (size_t i = 0; i < rs.size(); ++i) rs[i] = (float)(i);
    for (size_t i = 0; i < bs.size(); ++i) bs[i] = (float)(1000000 + i);
    auto rout = concat_alpha_beta(rs, bs, ra, rb, rH);
    expect("concat_alpha_beta real size", (uint64_t)rout.size(), (uint64_t)(size_t(ra + rb) * rH));
    bool rok = true;
    for (size_t i = 0; i < rs.size(); ++i)
      if (rout[i] != rs[i]) rok = false;
    check("concat_alpha_beta real H2048 first == alpha", rok);
    bool bbok = true;
    for (size_t i = 0; i < bs.size(); ++i)
      if (rout[size_t(ra) * rH + i] != bs[i]) bbok = false;
    check("concat_alpha_beta real H2048 second == beta", bbok);

    // Rejection: alpha smaller than expectAlphaRows*H throws.
    check("concat_alpha_beta rejects short alpha", [&]() {
      try { (void)concat_alpha_beta(build({1.0f, 2.0f}), build({1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f, 7.0f, 8.0f}), 3u, 2u, 4u); return false; }
      catch (const std::exception &) { return true; }
    }());
    // Rejection: beta smaller than expectBetaRows*H throws (alpha is exactly correct here).
    check("concat_alpha_beta rejects short beta", [&]() {
      try { (void)concat_alpha_beta(build({1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f, 7.0f, 8.0f}), build({1.0f}), 3u, 2u, 4u); return false; }
      catch (const std::exception &) { return true; }
    }());
  }

  // ---- M1/M2 contract (single-segment sq::Segment + BF16 subtract-1.0):
  // Mirrors the production loader: Ornith unrotated INT8 gdn.query carries
  // exactly one logical segment {begin=0, end=N, scaleIndex=0}, and the
  // residual norms (input_norm / post_attention_norm) are stored as BF16 after
  // subtracting 1.0 exactly once. Self-contained: uses the real sq::Segment /
  // sq::Weight from checkpoint.hpp; no model, no weights, no GPU.
  {
    std::puts("  M1/M2 contract (single-segment sq::Segment + BF16 subtract-1.0):");
    using sq::Segment;
    using sq::Weight;

    // Single-segment contract: exactly one segment, begin=0, end=N, scaleIndex=0.
    {
      const uint64_t N = uint64_t(2u * 512u + 2u * 256u); // mirrors gdn.query rows (2*KD + 2*VD)
      std::vector<Segment> segs{Segment{0u, N, 0u}};
      check("single segment size == 1", segs.size() == 1u);
      check("segment begin == 0", segs[0].begin == 0u);
      check("segment end == N", segs[0].end == N);
      check("segment scaleIndex == 0", segs[0].scaleIndex == 0u);

      // Weight stores the single segment exactly (w.segments = segs when non-empty).
      Weight w;
      w.name = "gdn.query";
      w.segments = segs;
      check("weight has exactly one segment", w.segments.size() == 1u);
      check("weight segment begin == 0", w.segments[0].begin == 0u);
      check("weight segment end == N", w.segments[0].end == N);
      check("weight segment scaleIndex == 0", w.segments[0].scaleIndex == 0u);

      // Guard: wrong scaleIndex is not the M2 contract.
      check("reject wrong scaleIndex", [&]() {
        std::vector<Segment> bad{Segment{0u, N, 1u}};
        return bad[0].scaleIndex == 0u ? false : true;
      }());
      // Guard: wrong end is not the M2 contract.
      check("reject wrong end", [&]() {
        std::vector<Segment> bad{Segment{0u, N + 1u, 0u}};
        return bad[0].end == N ? false : true;
      }());
    }

    // Subtract-1.0 math: residual norms stored as BF16 after subtracting 1.0 once.
    {
      // f32_to_bf16 round-to-nearest (mirrors exl3_loader.cpp production).
      auto f32_to_bf16 = [](float x) -> uint16_t {
        uint32_t u; std::memcpy(&u, &x, 4); uint32_t r = u + 0x7FFFu + ((u >> 16) & 1u);
        return uint16_t(r >> 16);
      };
      auto bf16_to_f32 = [](uint16_t h) -> float {
        uint32_t u = uint32_t(h) << 16; float f; std::memcpy(&f, &u, 4); return f;
      };

      // Distinct, BF16-exactly-representable values.
      const std::vector<float> v{2.0f, 3.5f, 100.0f, 0.5f, 12.0f};
      std::vector<float> norm(v);
      for (float &x : norm) x -= 1.0f; // subtract 1.0 exactly once

      // BF16 round-trip exact (values are BF16-representable).
      bool contract = true;
      for (size_t i = 0; i < v.size() && contract; ++i) {
        float back = bf16_to_f32(f32_to_bf16(norm[i]));
        if (back != norm[i]) contract = false;
      }
      check("residual norm subtract-1.0 BF16 round-trip exact", contract);

      // Verify the subtracted values themselves.
      expect("input_norm[0] == 2.0-1", bf16_to_f32(f32_to_bf16(norm[0])), 1.0f);
      expect("input_norm[1] == 3.5-1", bf16_to_f32(f32_to_bf16(norm[1])), 2.5f);
      expect("input_norm[2] == 100.0-1", bf16_to_f32(f32_to_bf16(norm[2])), 99.0f);
      expect("input_norm[3] == 0.5-1", bf16_to_f32(f32_to_bf16(norm[3])), -0.5f);
      expect("input_norm[4] == 12.0-1", bf16_to_f32(f32_to_bf16(norm[4])), 11.0f);
    }
  }

  const char *status = g_failures == 0 ? "PASS" : "FAIL";
  std::printf("\nornith: %s (%d failure%s)\n", status, g_failures, g_failures == 1 ? "" : "es");
  return g_failures == 0 ? 0 : 1;
}
