// GDN single-token causal depthwise convolution (gdn_conv.comp) numerical test.
// Phase 3B.4E.2C.1E — Analytical GDN Conv A numerical verification: verifies the
// single-timestep convolution kernel on the genuine AMD Radeon 780M.
//
//   Causal depthwise conv (kernel 4) + SiLU + Q/K L2 norm, one token. One wave32
//   per 128-channel head (64 WGs); each lane owns 4 contiguous channels (vec4)
//   and reduces Q/K L2 norm via subgroupAdd with zero LDS and zero barriers.
//
// Shader contract (src/shaders/gdn_conv.comp, NOT modified):
//   C=8192, qkHeads=16, dk=128, T=1; dispatch gx=64, local_size_x=32.
//   Buffers: x 8192 FP32, w 4*C BF16 words, ring 3*C FP32, y 8192 FP32.
//   Weight decode: single uvec2/tap. w0..w3 each read bf16x4(V2U(p.w + {0,C*2,C*4,C*6}).v[c4])
//   = one uvec2 (8 bytes / 4 BF16 words) at word index c4*4 + {0,C,2C,3C};
//   decode (d0,d1,d2,d3) = low16/high16 of the two uints in the uvec2.
//   u[k] = w0[k]*h0[k] + w1[k]*h1[k] + w2[k]*h2[k] + w3[k]*xc[k]  (k=0..3).
//   ring update: ring[c4]=h1, ring[C4+c4]=h2, ring[2C4+c4]=xc (C4=C/4=2048).
//   o = SiLU(u); norm when head<2*qkHeads: t=sum subgroup(o^2); sc=invqrt(t+eps);
//   head<qkHeads => sc*=invqrt(dk). y[c4]=o.
//
// CPU reference in double precision consumes the SAME BF16 words the kernel
// reads; expected ring_new + y computed BEFORE the GPU dispatch. Acceptance
// abs(actual-expected) <= 2e-5 + 2e-4*abs(expected), zero non-finite, zero
// out-of-tolerance, zero guard corruption. Each run in an independent OS
// process; spirv-val --target-env vulkan1.3 exit 0.

//
// Conv B (additive, this file only): persistent GDN convolution-ring
// continuity across five consecutive single-token GPU dispatches with DISTINCT
// inputs. The ring device address is preserved across dispatches; ring_new
// compared EXACTLY (std::memcmp), y with the standard tolerance. Each dispatch
// consumes a distinct C-sized token from a 5*C input sequence; input and
// weight bit-for-bit preservation are asserted (M2). Same kernel, same ABI,
// same shader — only the test is extended. Conv A preserved.
//
#include "vk.hpp"

#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <random>
#include <string>
#include <vector>

// Real memory-guard convention (same as ornith_gdn_recurrence_test). A guarded
// buffer wraps the payload so the shader still sees only the payload device
// address, with 256-byte sentinel guards on both sides.
namespace guard {
constexpr uint64_t GUARD_BYTES = 256u;
constexpr uint8_t kPrefixSentinel = 0xAAu;
constexpr uint8_t kSuffixSentinel = 0x55u;

struct GuardedBuffer {
  vk::Buffer base;
  uint64_t payloadBytes = 0;
  uint8_t *payload = nullptr;
  uint64_t device = 0;
};

static GuardedBuffer make(vk::Gpu &g, uint64_t payload, const char *what) {
  GuardedBuffer gb{};
  gb.payloadBytes = payload;
  gb.base = g.alloc_host(guard::GUARD_BYTES + payload + guard::GUARD_BYTES, what);
  gb.device = gb.base.address + guard::GUARD_BYTES;
  gb.payload = reinterpret_cast<uint8_t *>(gb.base.map) + guard::GUARD_BYTES;
  std::memset(reinterpret_cast<char *>(gb.payload), 0, payload);
  std::memset(reinterpret_cast<char *>(gb.payload) - guard::GUARD_BYTES,
              guard::kPrefixSentinel, guard::GUARD_BYTES);
  std::memset(reinterpret_cast<char *>(gb.payload) + payload,
              guard::kSuffixSentinel, guard::GUARD_BYTES);
  return gb;
}
}  // namespace guard

static uint64_t verify_guards(const guard::GuardedBuffer &gb, uint32_t &pCorrupt,
                              uint32_t &sCorrupt) {
  pCorrupt = 0; sCorrupt = 0;
  uint64_t checked = 0;
  const char *prefix = reinterpret_cast<char *>(gb.payload) - guard::GUARD_BYTES;
  const char *suffix = reinterpret_cast<char *>(gb.payload) + gb.payloadBytes;
  for (uint64_t i = 0; i < guard::GUARD_BYTES; ++i) {
    if ((uint8_t)prefix[i] != guard::kPrefixSentinel) ++pCorrupt;
    if ((uint8_t)suffix[i] != guard::kSuffixSentinel) ++sCorrupt;
    ++checked; ++checked;
  }
  return checked;
}

// ConvPush ABI — must match src/shaders/gdn_conv.comp push layout exactly.
//   uint64_t x, w, ring, y;  uint C, qkHeads, dk;  float eps.
// sizeof = 48; scalar-block offsets agree (declared in shader order).
struct ConvPush {
  uint64_t x, w, ring, y;   // 4 * 8 = 32
  uint32_t C, qkHeads, dk;  // 3 * 4 = 12
  float eps;                // 4
};
static_assert(sizeof(ConvPush) == 48, "ConvPush ABI must be 48 bytes");
static_assert(offsetof(ConvPush, x) == 0, "x @0");
static_assert(offsetof(ConvPush, w) == 8, "w @8");
static_assert(offsetof(ConvPush, ring) == 16, "ring @16");
static_assert(offsetof(ConvPush, y) == 24, "y @24");
static_assert(offsetof(ConvPush, C) == 32, "C @32");
static_assert(offsetof(ConvPush, qkHeads) == 36, "qkHeads @36");
static_assert(offsetof(ConvPush, dk) == 40, "dk @40");
static_assert(offsetof(ConvPush, eps) == 44, "eps @44");

// ConvBatchPush ABI for the batched shader src/shaders/gdn_conv_b.comp — must
// match its push layout exactly.
//   uint64_t x, w, ring, y, ringOut;  uint C, qkHeads, dk, T, xStride;  float eps.
// sizeof = 64; scalar-block offsets agree (declared in shader order).
struct ConvBatchPush {
  uint64_t x, w, ring, y, ringOut;  // 5 * 8 = 40
  uint32_t C, qkHeads, dk, T, xStride;  // 5 * 4 = 20
  float eps;                           // 4
};
static_assert(sizeof(ConvBatchPush) == 64, "ConvBatchPush ABI must be 64 bytes");
static_assert(offsetof(ConvBatchPush, x) == 0, "x @0");
static_assert(offsetof(ConvBatchPush, w) == 8, "w @8");
static_assert(offsetof(ConvBatchPush, ring) == 16, "ring @16");
static_assert(offsetof(ConvBatchPush, y) == 24, "y @24");
static_assert(offsetof(ConvBatchPush, ringOut) == 32, "ringOut @32");
static_assert(offsetof(ConvBatchPush, C) == 40, "C @40");
static_assert(offsetof(ConvBatchPush, qkHeads) == 44, "qkHeads @44");
static_assert(offsetof(ConvBatchPush, dk) == 48, "dk @48");
static_assert(offsetof(ConvBatchPush, T) == 52, "T @52");
static_assert(offsetof(ConvBatchPush, xStride) == 56, "xStride @56");
static_assert(offsetof(ConvBatchPush, eps) == 60, "eps @60");

// ---------------------------------------------------------------------------
// Geometry (matches the shader contract).
// ---------------------------------------------------------------------------
constexpr uint32_t C = 8192u;        // channels
constexpr uint32_t QK_HEADS = 16u;   // qkHeads
constexpr uint32_t DK = 128u;        // dk
constexpr uint32_t GX = 64u;         // workgroups (gx)
constexpr uint32_t EPS = 0;          // placeholder (eps value below)
constexpr double EPS_D = 1e-6;       // synthetic eps used by the kernel
constexpr uint32_t C4 = C >> 2;      // C/4 = 2048 (shader: p.C >> 2)

// Buffer payload byte sizes.
//   x   : C   FP32                       = C*4
//   w   : 4*C BF16 words                 = 4*C*2
//   ring: 3*C FP32                       = 3*C*4
//   y   : C   FP32                       = C*4
static uint64_t xBytes() { return (uint64_t)C * 4; }
static uint64_t wBytes() { return (uint64_t)4 * C * 2; }
static uint64_t ringBytes() { return (uint64_t)3 * C * 4; }
static uint64_t yBytes() { return (uint64_t)C * 4; }

struct Layout {
  guard::GuardedBuffer x, w, ring, y;
};

static Layout allocate(vk::Gpu &g) {
  Layout l{};
  l.x = guard::make(g, xBytes(), "x");
  l.w = guard::make(g, wBytes(), "w");
  l.ring = guard::make(g, ringBytes(), "ring");
  l.y = guard::make(g, yBytes(), "y");
  return l;
}

// ---------------------------------------------------------------------------
// BF16 decode (matches glslsl bf16x4). A uint16 BF16 mantissa -> FP32.
// uvec2 (8 bytes / 4 BF16 words) decodes to (low16(s.x), high16(s.x),
// low16(s.y), high16(s.y)); the four BF16 words at [b, b+4) are (d0,d1,d2,d3).
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// FP16 round-to-nearest-even (proven utility from ornith_fa_production_test).
// Anchors: 0->0x0000, 1->0x3C00, -1->0xBC00, 0.5->0x3800, 2->0x4000,
// 65504->0x7BFF. Distinct from BF16 (1.0->0x3F80); never reuse the BF16
// decoder for FP16 activations.
// ---------------------------------------------------------------------------
static uint16_t f32_to_f16(float f) {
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
static float f16_to_f32(uint16_t h) {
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

// Sign-aware ULP key for FP16: monotonic across the full range, with +0 and
// -0 mapped to the same key (numerically equivalent). Distance between two
// FP16 words = |key(a) - key(b)|.
static int64_t fp16_key(uint16_t h) {
  uint32_t m = uint32_t(h) & 0x7FFFu;
  if (m == 0) return 0;  // +/- 0
  if (h & 0x8000u) return -(int64_t)(m + 1);
  return (int64_t)m;
}
static uint64_t fp16_ulp_diff(uint16_t a, uint16_t b) {
  int64_t da = fp16_key(a), db = fp16_key(b);
  int64_t d = da - db;
  return (uint64_t)(d < 0 ? -d : d);
}

static float bf16_to_f(uint16_t w) {
  uint32_t bits = (uint32_t)(w & 0xFFFFu) << 16;
  float f;
  std::memcpy(&f, &bits, sizeof(f));
  return f;
}
static void decode_w(const uint16_t *w, uint32_t base, float *out) {
  // base: bf16-word index of the first of the 4 words.
  uint32_t b = base;
  uint32_t u0 = (uint32_t)(w[b] & 0xFFFFu) | ((uint32_t)(w[b + 1u] & 0xFFFFu) << 16);
  uint32_t u1 = (uint32_t)(w[b + 2u] & 0xFFFFu) | ((uint32_t)(w[b + 3u] & 0xFFFFu) << 16);
  out[0] = bf16_to_f((uint16_t)(u0 & 0xFFFFu));
  out[1] = bf16_to_f((uint16_t)((u0 >> 16) & 0xFFFFu));
  out[2] = bf16_to_f((uint16_t)(u1 & 0xFFFFu));
  out[3] = bf16_to_f((uint16_t)((u1 >> 16) & 0xFFFFu));
}

// ---------------------------------------------------------------------------
// CPU reference (double-precision accumulation). Reads the SAME BF16 words the
// kernel reads from the w buffer, plus the immutable initial ring + x. Computes
// the expected updated ring_new and output y BEFORE the GPU dispatch.
//
// Per workgroup head (0..63), lane (0..31): c4 = head*32 + lane.
//   h0=ring_F4[c4], h1=ring_F4[C4+c4], h2=ring_F4[2C4+c4], xc=x_F4[c4]
//   w0..w3 = bf16 decode at words (c4*4 + {0,C,2C,3C})
//   u[k] = w0[k]*h0[k] + w1[k]*h1[k] + w2[k]*h2[k] + w3[k]*xc[k]
//   o = SiLU(u); norm when head<2*QK: t=sum_{32 lanes,4 comps} o^2,
//     sc=invqrt(t+eps); head<QK => sc*=invqrt(DK); o*=sc.
//   ring_new[c4]=h1, ring_new[C4+c4]=h2, ring_new[2C4+c4]=xc ; y_F4[c4]=o.
// ---------------------------------------------------------------------------
struct ConvRef {
  std::vector<float> ring_new;  // expected updated ring (3*C FP32)
  std::vector<float> y;         // expected output (C FP32)
};

static double silu(double x) { return x / (1.0 + std::exp(-x)); }

static void reference_core(const float *x, const uint16_t *w, const float *ring_in,
                           std::vector<float> &ring_out, std::vector<float> &y_out) {
  const uint64_t nRing = ringBytes() / 4;   // 3*C = 24576 vec4 -> FP32 count
  const uint64_t nY = yBytes() / 4;         // C = 8192 vec4 -> FP32 count
  ring_out.assign(nRing, 0.0f);
  y_out.assign(nY, 0.0f);

  const uint64_t C4u = (uint64_t)C4;

  // Workgroup by workgroup: compute all 32 lanes' SiLU o, sum the subgroup dot
  // for the L2 norm, then normalize and finalize.
  for (uint32_t head = 0; head < GX; ++head) {
    // Pre-norm o per lane: o[lane][k]
    double o[32][4];
    double h0[32][4], h1[32][4], h2[32][4], xc[32][4];
    for (uint32_t lane = 0; lane < 32u; ++lane) {
      const uint32_t c4 = head * 32u + lane;
      const uint64_t c4u = (uint64_t)c4;
      // ring vec4 read (F4 buffer): index c4, C4+c4, 2C4+c4
      const float *r0 = ring_in + c4u * 4;
      const float *r1 = ring_in + (C4u + c4u) * 4;
      const float *r2 = ring_in + (2u * C4u + c4u) * 4;
      const float *xcv = x + c4u * 4;
      for (uint32_t k = 0; k < 4u; ++k) {
        h0[lane][k] = double(r0[k]);
        h1[lane][k] = double(r1[k]);
        h2[lane][k] = double(r2[k]);
        xc[lane][k] = double(xcv[k]);
      }
      // w0..w3 bf16 decode at word (c4*4 + {0,C,2C,3C})
      float w0v[4], w1v[4], w2v[4], w3v[4];
      decode_w(w, (uint32_t)(c4u * 4), w0v);
      decode_w(w, (uint32_t)(c4u * 4 + C), w1v);
      decode_w(w, (uint32_t)(c4u * 4 + 2u * C), w2v);
      decode_w(w, (uint32_t)(c4u * 4 + 3u * C), w3v);
      for (uint32_t k = 0; k < 4u; ++k) {
        const double u = w0v[k] * h0[lane][k] + w1v[k] * h1[lane][k]
            + w2v[k] * h2[lane][k] + w3v[k] * xc[lane][k];
        o[lane][k] = silu(u);
      }
    }

    // L2 norm over the 128-channel head (32 lanes x 4 comps).
    double sc = 1.0;
    if ((int)head < 2 * QK_HEADS) {
      double t = 0.0;
      for (uint32_t lane = 0; lane < 32u; ++lane)
        for (uint32_t k = 0; k < 4u; ++k)
          t += o[lane][k] * o[lane][k];
      sc = 1.0 / std::sqrt(t + EPS_D);
      if ((int)head < QK_HEADS) sc *= 1.0 / std::sqrt((double)DK);
    }
    for (uint32_t lane = 0; lane < 32u; ++lane)
      for (uint32_t k = 0; k < 4u; ++k)
        o[lane][k] *= sc;

    // Finalize y + ring update.
    for (uint32_t lane = 0; lane < 32u; ++lane) {
      const uint32_t c4 = head * 32u + lane;
      const uint64_t c4u = (uint64_t)c4;
      float *yv = y_out.data() + c4u * 4;
      for (uint32_t k = 0; k < 4u; ++k) yv[k] = (float)o[lane][k];
      // ring_new: c4 <- h1, C4+c4 <- h2, 2C4+c4 <- xc
      float *r0 = ring_out.data() + c4u * 4;
      float *r1 = ring_out.data() + (C4u + c4u) * 4;
      float *r2 = ring_out.data() + (2u * C4u + c4u) * 4;
      for (uint32_t k = 0; k < 4u; ++k) {
        r0[k] = (float)h1[lane][k];
        r1[k] = (float)h2[lane][k];
        r2[k] = (float)xc[lane][k];
      }
    }
  }
}

static void reference(const Layout &l, ConvRef &ref) {
  const float *x = reinterpret_cast<const float *>(reinterpret_cast<char *>(l.x.payload));
  const uint16_t *w = reinterpret_cast<const uint16_t *>(reinterpret_cast<char *>(l.w.payload));
  const float *ring = reinterpret_cast<const float *>(reinterpret_cast<char *>(l.ring.payload));
  reference_core(x, w, ring, ref.ring_new, ref.y);
}

// ---------------------------------------------------------------------------
// Batched reference (independent sequential oracle for the batched shader).
// The batched shader gdn_conv_b.comp processes T tokens in one dispatch,
// partitioned into [tStart,tEnd) slices across 8 waves, sliding h0/h1/h2 in
// registers so it is exactly equivalent to T consecutive single-token
// reference_core updates carrying the initial ring forward. This oracle
// replicates that: it runs T single-token reference_core calls, each consuming
// xSequence.data()+t*xStride (first C FP32 = the convolution input; the
// remaining xStride-C elements are non-participating padding), with the ring
// carried between consecutive tokens. The final ring after T updates equals
// [x[T-3],x[T-2],x[T-1]] per channel, matching the batched shader's ringOut
// (written by the last wave).
// ---------------------------------------------------------------------------
static void batched_reference(const float *xSequence, const uint16_t *w,
                              const std::vector<float> &ring0,
                              uint32_t T, uint32_t xStride,
                              std::vector<float> &yOut, std::vector<float> &ringOut) {
  const uint64_t nRing = (uint64_t)3 * C;   // 3*C FP32
  const uint64_t nC = (uint64_t)C;
  yOut.resize((uint64_t)T * nC);
  ringOut.assign(nRing, 0.0f);

  std::vector<float> state = ring0;          // ring carries forward
  std::vector<float> yseg(nC);
  std::vector<float> ringseg(nRing);
  for (uint32_t t = 0; t < T; ++t) {
    const float *x = xSequence + (uint64_t)t * xStride;  // first C = convolution input
    reference_core(x, w, state.data(), ringseg, yseg);
    // Copy this token's output segment into the contiguous yOut buffer.
    std::memcpy(yOut.data() + (uint64_t)t * nC, yseg.data(), (std::size_t)nC * sizeof(float));
    state = ringseg;                               // ring carries forward for the next token
  }
  ringOut = state;                                 // final ring = [x[T-3],x[T-2],x[T-1]]
}



// ---------------------------------------------------------------------------
// Fixture: deterministic, numerically well-conditioned signed-uniform inputs.
// x, ring: bounded nonzero FP32. w: BF16 words decoded to bounded weights.
// y cleared (GPU writes it).
// ---------------------------------------------------------------------------
static void fill_fixture(const Layout &l) {
  auto *x = reinterpret_cast<float *>(reinterpret_cast<char *>(l.x.payload));
  auto *ring = reinterpret_cast<float *>(reinterpret_cast<char *>(l.ring.payload));
  auto *w = reinterpret_cast<uint16_t *>(reinterpret_cast<char *>(l.w.payload));
  std::memset(reinterpret_cast<char *>(l.y.payload), 0, (std::size_t)l.y.payloadBytes);

  // Signed-uniform: uint -> int scaled to ~(-1,1).
  auto uni = [](std::mt19937 &r) -> float {
    uint32_t v = r();
    int32_t i = (int32_t)(v << 8);
    return (float)i / 2147483648.0f;
  };
  // Round to BF16 so the decoded value is bit-identical to what the kernel reads.
  // BF16 mantissa = high 16 bits of the FP32 (round toward zero truncation).
  auto round_bf16 = [](float f) -> uint16_t {
    uint32_t bits;
    std::memcpy(&bits, &f, sizeof(f));
    return (uint16_t)((bits >> 16) & 0xFFFFu);
  };

  std::mt19937 rx(0x11111111u), rring(0x22222222u), rw(0x33333333u);
  for (uint64_t i = 0; i < xBytes() / 4; ++i) x[i] = 0.2f * (float)uni(rx);
  for (uint64_t i = 0; i < ringBytes() / 4; ++i) ring[i] = 0.2f * (float)uni(rring);
  // w: 4*C bf16 words. Each decoded group is bounded ~(-1,1) after bf16 rounding.
  for (uint64_t i = 0; i < wBytes() / 2; ++i) {
    float fv = 0.15f * (float)uni(rw);
    w[i] = round_bf16(fv);
  }
}

// ---------------------------------------------------------------------------
// Acceptance: abs(got - expected) <= 2e-5 + 2e-4*abs(expected).
// ---------------------------------------------------------------------------
static bool within_tol(double got, double exp) {
  double tol = 2e-5 + 2e-4 * std::abs(exp);
  return std::abs(got - exp) <= tol;
}

// ---------------------------------------------------------------------------
// Run one dispatch on the genuine 780M, compare ring_new + y against reference.
// ---------------------------------------------------------------------------
struct RunResult {
  uint32_t total;
  uint32_t matched, nonfinite, nonmatch, guardCorrupt;
  double maxErr, maxRingErr, maxYErr;
};

static RunResult run_once(vk::Gpu &g, const vk::Pipeline &convPipe) {
  Layout l = allocate(g);
  fill_fixture(l);

  // CPU reference computed BEFORE the GPU dispatch.
  ConvRef ref;
  reference(l, ref);

  ConvPush p{};
  p.x = l.x.device;
  p.w = l.w.device;
  p.ring = l.ring.device;
  p.y = l.y.device;
  p.C = C;
  p.qkHeads = QK_HEADS;
  p.dk = DK;
  p.eps = (float)EPS_D;

  // Dispatch gdn_conv: gx = 64 workgroups, gy=gz=1. spec {}.
  g.begin();
  g.dispatch(convPipe, p, GX, 1u, 1u);
  g.submit_wait();

  auto *ringp = reinterpret_cast<float *>(reinterpret_cast<char *>(l.ring.payload));
  auto *yp = reinterpret_cast<float *>(reinterpret_cast<char *>(l.y.payload));
  const uint64_t nRing = ringBytes() / 4;
  const uint64_t nY = yBytes() / 4;

  uint32_t guardCorrupt = 0;
  uint64_t gChecked = 0;
  uint32_t pC = 0, sC = 0;
  gChecked += verify_guards(l.ring, pC, sC);  guardCorrupt += pC + sC;
  gChecked += verify_guards(l.x, pC, sC);    guardCorrupt += pC + sC;
  gChecked += verify_guards(l.w, pC, sC);    guardCorrupt += pC + sC;
  gChecked += verify_guards(l.y, pC, sC);    guardCorrupt += pC + sC;

  RunResult r{};
  r.total = (uint32_t)(nRing + nY);
  r.matched = r.nonfinite = r.nonmatch = r.guardCorrupt = 0;
  r.maxErr = r.maxRingErr = r.maxYErr = 0.0;

  // Ring acceptance (M2): exact memory equality (bit-for-bit) against the
  // CPU reference. On exact match all ring values count as matched; otherwise
  // the ring is nonmatching and we compute the worst-case ring error.
  if (0 == std::memcmp(ringp, ref.ring_new.data(),
                       (std::size_t)(nRing * sizeof(float)))) {
    r.matched += (uint32_t)nRing;
  } else {
    r.nonmatch += (uint32_t)nRing;
    for (uint64_t e = 0; e < nRing; ++e) {
      double got = ringp[e];
      if (!std::isfinite(got)) {
        ++r.nonfinite;
      } else {
        double exp = ref.ring_new[e];
        double diff = std::abs(got - exp);
        if (diff > r.maxErr) r.maxErr = diff;
        if (diff > r.maxRingErr) r.maxRingErr = diff;
      }
    }
  }
  for (uint64_t e = 0; e < nY; ++e) {
    double got = yp[e];
    double exp = ref.y[e];
    if (!std::isfinite(got)) {
      ++r.nonfinite;
    } else {
      double diff = std::abs(got - exp);
      if (diff > r.maxErr) r.maxErr = diff;
      if (diff > r.maxYErr) r.maxYErr = diff;
      if (!within_tol(got, exp)) ++r.nonmatch; else ++r.matched;
    }
  }
  r.guardCorrupt = guardCorrupt;

  std::printf("ornith_gdn_conv: ring=%llu y=%llu matched=%u nonfinite=%u "
              "nonmatch=%u guardCorrupt=%u gChecked=%llu maxRingErr=%g maxYErr=%g maxErr=%g\n",
              (unsigned long long)nRing, (unsigned long long)nY, r.matched, r.nonfinite,
              r.nonmatch, guardCorrupt, (unsigned long long)gChecked, r.maxRingErr,
              r.maxYErr, r.maxErr);

  g.free(l.x.base); g.free(l.w.base); g.free(l.ring.base); g.free(l.y.base);
  return r;
}

// ---------------------------------------------------------------------------
// main: enumerate 780M, build gdn_conv pipeline, run, verify, exit 0/1.
// ---------------------------------------------------------------------------


// ---------------------------------------------------------------------------
// Conv B: persistent GDN convolution-ring continuity across five consecutive
// single-token GPU dispatches with DISTINCT inputs. The ring device address is
// allocated ONCE and reused across all five dispatches (the GPU preserves the
// ring allocation); each dispatch's ring_new becomes the input ring of the next
// dispatch.
//
//   Distinct input sequence (M1): 5*C = 40960 FP32, one C-sized token per
//     dispatch; token i is xSequence.data() + i*C, generated with a distinct
//     PRNG seed so the five tokens are numerically distinct.
//   CPU sequence reference (M1): 5 sequential reference_core computations, each
//     consuming the distinct token i and the ring left by the previous one.
//   GPU: five consecutive single-token dispatches (begin/dispatch/submit_wait),
//     each reusing the SAME ring device address and writing to its own y buffer;
//     the i-th distinct token is written to the x payload before dispatch i.
//   Input/weight preservation (M2): after each dispatch x still equals the
//     uploaded token and w the pre-dispatch snapshot, both bit-for-bit.
//   Acceptance: every ring state compared EXACTLY (std::memcmp); every y output
//     compared with the standard tolerance; x/w preserved on all 5 dispatches;
//     zero guard corruption. Numerical comparisons 5*(C + 3*C) = 163840.
// ---------------------------------------------------------------------------
struct SeqRef {
  std::vector<float> ring_new[5];  // ring state after each dispatch (3*C FP32)
  std::vector<float> y[5];         // output after each dispatch (C FP32)
};

// Distinct-token input sequence: 5*C FP32, one C-sized token per dispatch.
// Each token is generated with a distinct PRNG seed so the five inputs are
// numerically distinct (the continuity test exercises a changing input). The
// token for dispatch i is xSequence.data() + i*C.
static std::vector<float> make_x_sequence() {
  std::vector<float> seq((uint64_t)5 * C);
  auto uni = [](std::mt19937 &r) -> float {
    uint32_t v = r();
    int32_t i = (int32_t)(v << 8);
    return (float)i / 2147483648.0f;
  };
  for (int i = 0; i < 5; ++i) {
    std::mt19937 tr((uint32_t)(0x11110000u + (uint32_t)i));
    float *tok = seq.data() + (uint64_t)i * C;
    for (uint64_t j = 0; j < C; ++j) {
      tok[j] = 0.2f * (float)uni(tr);
    }
  }
  return seq;
}

// Distinct deterministic input sequence for the batched shader: T tokens of
// xStride FP32 each. First C FP32 = convolution input (bounded signed-uniform,
// distinct per token via distinct PRNG seed). Remaining xStride-C per row =
// distinctive deterministic padding (non-participating, never read by the
// kernel). For xStride == C (Conv C1) there is no padding; the tokens are the
// same 5*C contiguous sequence as Conv B.
static std::vector<float> make_x_sequence_n(uint32_t T, uint32_t xStride) {
  std::vector<float> seq((uint64_t)T * xStride);
  auto uni = [](std::mt19937 &r) -> float {
    uint32_t v = r();
    int32_t i = (int32_t)(v << 8);
    return (float)i / 2147483648.0f;
  };
  const uint64_t nInput = (uint64_t)C;
  const uint64_t nPad = (uint64_t)xStride - nInput;
  for (uint32_t i = 0; i < T; ++i) {
    float *tok = seq.data() + (uint64_t)i * xStride;
    std::mt19937 tr((uint32_t)(0x11110000u + (uint32_t)i));
    for (uint64_t j = 0; j < nInput; ++j) {
      tok[j] = 0.2f * (float)uni(tr);
    }
    // Distinctive deterministic padding: per-row offset (i+1)*10000 + (j % 1000).
    for (uint64_t j = 0; j < nPad; ++j) {
      tok[nInput + j] = (float)(i + 1) * 10000.0f + (float)(j % 1000u);
    }
  }
  return seq;
}

static void sequence_reference(const float *xSequence, const uint16_t *w,
                               const std::vector<float> &ring0, SeqRef &seq) {
  std::vector<float> state = ring0;
  for (int i = 0; i < 5; ++i) {
    const float *x = xSequence + (uint64_t)(i) * C;
    reference_core(x, w, state.data(), seq.ring_new[i], seq.y[i]);
    state = seq.ring_new[i];   // ring carries forward for the next dispatch
  }
}

// ---------------------------------------------------------------------------
// Run five consecutive single-token dispatches on the genuine 780M, preserving
// the ring allocation across dispatches; compare ring_new EXACTLY (memcmp) and
// y with tolerance.
// ---------------------------------------------------------------------------
struct SeqResult {
  uint32_t total, ringMatch, ringNonmatch, yMatch, yNonfinite, yNonmatch,
           xPreserved, wPreserved, guardCorrupt;
  double maxRingErr, maxYErr;
};

static SeqResult run_sequence(vk::Gpu &g, const vk::Pipeline &convPipe) {
  Layout l = allocate(g);
  guard::GuardedBuffer ys[5];
  for (int i = 0; i < 5; ++i) ys[i] = guard::make(g, yBytes(), "y");

  // Distinct-token input sequence (M1): 5*C FP32, one C-sized token per
  // dispatch; each token generated with a distinct PRNG seed so the five
  // inputs are numerically distinct.
  std::vector<float> xSequence = make_x_sequence();

  fill_fixture(l);

  // Seed the x buffer with token 0 (re-uploaded before dispatch 0).
  std::memcpy(l.x.payload, xSequence.data(), (std::size_t)xBytes());

  // BF16 weight snapshot BEFORE any GPU dispatch (M2): w is a read-only input.
  std::vector<uint16_t> wSnapshot((std::size_t)(wBytes() / 2));
  std::memcpy(wSnapshot.data(), l.w.payload, (std::size_t)wBytes());

  const uint16_t *w = reinterpret_cast<const uint16_t *>(reinterpret_cast<char *>(l.w.payload));
  const float *ring0p = reinterpret_cast<const float *>(reinterpret_cast<char *>(l.ring.payload));
  std::vector<float> ring0(ring0p, ring0p + ringBytes() / 4);
  SeqRef seq;
  sequence_reference(xSequence.data(), w, ring0, seq);

  // Push constants: x, w, ring SHARED across all 5 dispatches; per-dispatch y.
  ConvPush p[5];
  for (int i = 0; i < 5; ++i) {
    p[i] = ConvPush{};
    p[i].x = l.x.device;
    p[i].w = l.w.device;
    p[i].ring = l.ring.device;
    p[i].y = ys[i].device;
    p[i].C = C;
    p[i].qkHeads = QK_HEADS;
    p[i].dk = DK;
    p[i].eps = (float)EPS_D;
  }

  SeqResult r{};
  const uint64_t nRing = ringBytes() / 4;   // 3*C = 24576
  const uint64_t nY = yBytes() / 4;         // C = 8192
  r.total = (uint32_t)(5u * (uint64_t)(C + nRing));   // 5*(C + 3C) = 163840
  r.ringMatch = r.ringNonmatch = r.yMatch = r.yNonfinite = r.yNonmatch = r.guardCorrupt = 0;
  r.xPreserved = r.wPreserved = 0;
  r.maxRingErr = r.maxYErr = 0.0;

  uint32_t guardCorrupt = 0;

  for (int i = 0; i < 5; ++i) {
    // Distinct input: write the i-th token into the x payload before this
    // dispatch. The ring allocation is persistent across dispatches (not
    // re-uploaded); the GPU carries it forward.
    std::memcpy(l.x.payload, xSequence.data() + (uint64_t)i * C, (std::size_t)xBytes());
    g.begin();
    g.dispatch(convPipe, p[i], GX, 1u, 1u);
    g.submit_wait();

    auto *ringp = reinterpret_cast<float *>(reinterpret_cast<char *>(l.ring.payload));
    auto *yp = reinterpret_cast<float *>(reinterpret_cast<char *>(ys[i].payload));

    // Exact ring comparison (bit-for-bit) against the CPU sequence reference.
    if (0 == std::memcmp(ringp, seq.ring_new[i].data(),
                         (std::size_t)(nRing * sizeof(float))))
      ++r.ringMatch; else ++r.ringNonmatch;

    // Input/weight preservation (M2): after each dispatch x must still equal
    // the uploaded token and w the pre-dispatch snapshot, both bit-for-bit.
    if (0 == std::memcmp(l.x.payload, xSequence.data() + (uint64_t)i * C,
                         (std::size_t)xBytes()))
      ++r.xPreserved;
    if (0 == std::memcmp(l.w.payload, wSnapshot.data(), (std::size_t)wBytes()))
      ++r.wPreserved;

    // y output compared with the standard tolerance.
    for (uint64_t e = 0; e < nY; ++e) {
      double got = yp[e];
      double exp = seq.y[i][e];
      if (!std::isfinite(got)) {
        ++r.yNonfinite;
      } else {
        double diff = std::abs(got - exp);
        if (diff > r.maxYErr) r.maxYErr = diff;
        if (!within_tol(got, exp)) ++r.yNonmatch; else ++r.yMatch;
      }
    }

    // Guards: l.x, l.w, l.ring, ys[i].
    uint32_t pC = 0, sC = 0;
    verify_guards(l.ring, pC, sC); guardCorrupt += pC + sC;
    verify_guards(l.x, pC, sC); guardCorrupt += pC + sC;
    verify_guards(l.w, pC, sC); guardCorrupt += pC + sC;
    verify_guards(ys[i], pC, sC); guardCorrupt += pC + sC;
  }

  r.guardCorrupt = guardCorrupt;

  std::printf("ornith_gdn_conv[B]: ring5=%llu y5=%llu ringMatch=%llu ringNonmatch=%llu "
              "yMatch=%llu yNonfinite=%llu yNonmatch=%llu xPreserved=%llu wPreserved=%llu "
              "guardCorrupt=%llu maxRingErr=%g maxYErr=%g\n",
              (unsigned long long)(5u * (unsigned long long)nRing),
              (unsigned long long)(5u * (unsigned long long)nY),
              (unsigned long long)r.ringMatch, (unsigned long long)r.ringNonmatch,
              (unsigned long long)r.yMatch, (unsigned long long)r.yNonfinite,
              (unsigned long long)r.yNonmatch, (unsigned long long)r.xPreserved,
              (unsigned long long)r.wPreserved, (unsigned long long)guardCorrupt,
              r.maxRingErr, r.maxYErr);

  g.free(l.x.base); g.free(l.w.base); g.free(l.ring.base); g.free(l.y.base);
  for (int i = 0; i < 5; ++i) g.free(ys[i].base);
  return r;
}


// ---------------------------------------------------------------------------
// Conv C: batched GDN convolution (src/shaders/gdn_conv_b.comp). One dispatch
// of T tokens; 8 waves partition [tStart,tEnd) slices; ringOut written by the
// last wave. Same kernel contract as Conv A/B, different shader + ABI.
// ---------------------------------------------------------------------------
struct BatchLayout {
  guard::GuardedBuffer x, w, ring, y, ringOut;
};

// Batched buffer payload byte sizes (T tokens, xStride per row).
static uint64_t bxBytes(uint32_t T, uint32_t xStride) { return (uint64_t)T * xStride * 4; }
static uint64_t byBytes(uint32_t T) { return (uint64_t)T * C * 4; }

static BatchLayout allocate_batch(vk::Gpu &g, uint32_t T, uint32_t xStride) {
  BatchLayout l{};
  l.x = guard::make(g, bxBytes(T, xStride), "x");
  l.w = guard::make(g, wBytes(), "w");
  l.ring = guard::make(g, ringBytes(), "ring");
  l.y = guard::make(g, byBytes(T), "y");
  l.ringOut = guard::make(g, ringBytes(), "ringOut");  // separate, valid nonzero device address
  return l;
}

// Fill w + ring with the same random signed-uniform fixtures as Conv B; clear y;
// copy the input sequence into x.
static void fill_batch(const BatchLayout &l, const std::vector<float> &xSequence,
                       uint32_t T, uint32_t xStride) {
  auto *ring = reinterpret_cast<float *>(reinterpret_cast<char *>(l.ring.payload));
  auto *w = reinterpret_cast<uint16_t *>(reinterpret_cast<char *>(l.w.payload));
  std::memset(reinterpret_cast<char *>(l.y.payload), 0, (std::size_t)byBytes(T));

  auto uni = [](std::mt19937 &r) -> float {
    uint32_t v = r();
    int32_t i = (int32_t)(v << 8);
    return (float)i / 2147483648.0f;
  };
  auto round_bf16 = [](float f) -> uint16_t {
    uint32_t bits;
    std::memcpy(&bits, &f, sizeof(f));
    return (uint16_t)((bits >> 16) & 0xFFFFu);
  };
  std::mt19937 rring(0x22222222u), rw(0x33333333u);
  for (uint64_t i = 0; i < ringBytes() / 4; ++i) ring[i] = 0.2f * (float)uni(rring);
  for (uint64_t i = 0; i < wBytes() / 2; ++i) {
    float fv = 0.15f * (float)uni(rw);
    w[i] = round_bf16(fv);
  }
  std::memcpy(l.x.payload, xSequence.data(), (std::size_t)bxBytes(T, xStride));
}

struct BatchResult {
  uint64_t total, out, ring, outMatch, outNonfinite, outNonmatch,
           ringMatch, ringNonmatch, ringCorrupt,
           xPreserved, wPreserved, ringInPreserved, guardCorrupt;
  double maxYErr, maxRingErr, maxErr;
};

static BatchResult run_batched(vk::Gpu &g, const vk::Pipeline &bPipe,
                               uint32_t T, uint32_t xStride,
                               const std::vector<float> &xSequence,
                               const std::vector<float> &ring0) {
  BatchLayout l = allocate_batch(g, T, xStride);
  fill_batch(l, xSequence, T, xStride);

  // Snapshot w + ring BEFORE any GPU dispatch (both are read-only inputs).
  std::vector<uint16_t> wSnapshot((std::size_t)(wBytes() / 2));
  std::memcpy(wSnapshot.data(), l.w.payload, (std::size_t)wBytes());
  const uint64_t nRing = ringBytes() / 4;
  std::vector<float> ringSnapshot(nRing);
  std::memcpy(ringSnapshot.data(), l.ring.payload, (std::size_t)(nRing * sizeof(float)));

  // CPU batched reference (independent sequential oracle) computed BEFORE dispatch.
  std::vector<float> yRef, ringRef;
  batched_reference(xSequence.data(), reinterpret_cast<const uint16_t *>(reinterpret_cast<char *>(l.w.payload)),
                    ring0, T, xStride, yRef, ringRef);

  ConvBatchPush p{};
  p.x = l.x.device;
  p.w = l.w.device;
  p.ring = l.ring.device;
  p.y = l.y.device;
  p.ringOut = l.ringOut.device;
  p.C = C;
  p.qkHeads = QK_HEADS;
  p.dk = DK;
  p.T = T;
  p.xStride = xStride;
  p.eps = (float)EPS_D;

  // Dispatch batched shader: gx = 64 workgroups, spec {}.
  g.begin();
  g.dispatch(bPipe, p, GX, 1u, 1u);
  g.submit_wait();

  auto *yp = reinterpret_cast<float *>(reinterpret_cast<char *>(l.y.payload));
  auto *ringOutp = reinterpret_cast<float *>(reinterpret_cast<char *>(l.ringOut.payload));
  const uint64_t nOut = (uint64_t)T * C;

  uint32_t guardCorrupt = 0;
  uint32_t pC = 0, sC = 0;
  // Guards: x, w, ring, y, ringOut (all five).
  verify_guards(l.x, pC, sC); guardCorrupt += pC + sC;
  verify_guards(l.w, pC, sC); guardCorrupt += pC + sC;
  verify_guards(l.ring, pC, sC); guardCorrupt += pC + sC;
  verify_guards(l.y, pC, sC); guardCorrupt += pC + sC;
  verify_guards(l.ringOut, pC, sC); guardCorrupt += pC + sC;

  BatchResult r{};
  r.total = (uint64_t)(nOut + nRing);
  r.out = r.ring = r.outMatch = r.outNonfinite = r.outNonmatch = 0;
  r.ringMatch = r.ringNonmatch = r.ringCorrupt = 0;
  r.xPreserved = r.wPreserved = r.ringInPreserved = 0;
  r.maxYErr = r.maxRingErr = r.maxErr = 0.0;

  // Input preservation: x still equals the uploaded sequence (bit-for-bit).
  if (0 == std::memcmp(l.x.payload, xSequence.data(), (std::size_t)bxBytes(T, xStride)))
    ++r.xPreserved;
  // Weight preservation: w still equals the pre-dispatch snapshot (bit-for-bit).
  if (0 == std::memcmp(l.w.payload, wSnapshot.data(), (std::size_t)wBytes()))
    ++r.wPreserved;
  // Initial ring preservation: ring still equals the pre-dispatch snapshot.
  if (0 == std::memcmp(l.ring.payload, ringSnapshot.data(), (std::size_t)(nRing * sizeof(float))))
    ++r.ringInPreserved;

  // Output acceptance (tolerance).
  for (uint64_t e = 0; e < nOut; ++e) {
    double got = yp[e];
    double exp = yRef[e];
    if (!std::isfinite(got)) {
      ++r.outNonfinite;
    } else {
      double diff = std::abs(got - exp);
      if (diff > r.maxYErr) r.maxYErr = diff;
      if (diff > r.maxErr) r.maxErr = diff;
      if (!within_tol(got, exp)) ++r.outNonmatch; else ++r.outMatch;
    }
  }

  // RingOut acceptance: bit-for-bit equality against the CPU final ring.
  if (0 == std::memcmp(ringOutp, ringRef.data(), (std::size_t)(nRing * sizeof(float)))) {
    r.ringMatch = (uint64_t)nRing;
  } else {
    r.ringNonmatch = (uint64_t)nRing;
    for (uint64_t e = 0; e < nRing; ++e) {
      double got = ringOutp[e];
      if (!std::isfinite(got)) {
        ++r.ringCorrupt;
      } else {
        double exp = ringRef[e];
        double diff = std::abs(got - exp);
        if (diff > r.maxRingErr) r.maxRingErr = diff;
        if (diff > r.maxErr) r.maxErr = diff;
      }
    }
  }

  r.guardCorrupt = guardCorrupt;

  std::printf("ornith_gdn_conv[C%d]: out=%llu ring=%llu outMatch=%llu outNonfinite=%llu "
              "outNonmatch=%llu ringMatch=%llu ringNonmatch=%llu ringCorrupt=%llu "
              "xPreserved=%llu wPreserved=%llu ringInPreserved=%llu guardCorrupt=%llu "
              "maxYErr=%g maxRingErr=%g maxErr=%g\n",
              T, (unsigned long long)nOut, (unsigned long long)nRing, r.outMatch, r.outNonfinite,
              r.outNonmatch, r.ringMatch, r.ringNonmatch, r.ringCorrupt, r.xPreserved, r.wPreserved,
              r.ringInPreserved, (unsigned long long)guardCorrupt, r.maxYErr, r.maxRingErr, r.maxErr);

  g.free(l.x.base); g.free(l.w.base); g.free(l.ring.base); g.free(l.y.base);
  g.free(l.ringOut.base);
  return r;
}

// ---------------------------------------------------------------------------
// Conv C3 / C4: batched GDN convolution in FP16 (src/shaders/gdn_conv_b.comp
// with IN_FP16/OUT_FP16 specialization). One dispatch of T tokens; ringOut
// written by the last wave either in-place (ringOut==0, C3) or to a separate
// buffer (ringOut!=0, C4). x and y are FP16 (xStride and C FP16 words per
// row); ring stays FP32; weights stay BF16. Dispatch spec {1u,1u}. CPU
// reference consumes the FP16-rounded inputs (decoded to FP32) and rounds the
// expected output to FP16 before the bit-for-bit ring comparison.
// ---------------------------------------------------------------------------
struct Fp16BatchLayout {
  guard::GuardedBuffer x, w, ring, y;
  guard::GuardedBuffer ringOut;   // valid only when haveRingOut
  bool haveRingOut;
};

static uint64_t fp16_bxBytes(uint32_t T, uint32_t xStride) { return (uint64_t)T * xStride * 2; }
static uint64_t fp16_byBytes(uint32_t T) { return (uint64_t)T * C * 2; }

static Fp16BatchLayout fp16_allocate(vk::Gpu &g, uint32_t T, uint32_t xStride, bool haveRingOut) {
  Fp16BatchLayout l{};
  l.haveRingOut = haveRingOut;
  l.x = guard::make(g, fp16_bxBytes(T, xStride), "x");
  l.w = guard::make(g, wBytes(), "w");
  l.ring = guard::make(g, ringBytes(), "ring");
  l.y = guard::make(g, fp16_byBytes(T), "y");
  if (haveRingOut)
    l.ringOut = guard::make(g, ringBytes(), "ringOut");
  return l;
}

// Signed-uniform FP16 generator; deterministic padding = 1.0 (never read by
// the kernel, which only reads the first C FP16 words per row).
static std::vector<uint16_t> make_x_sequence_n_f16(uint32_t T, uint32_t xStride) {
  std::vector<uint16_t> seq((uint64_t)T * xStride);
  auto uni_f16 = [](std::mt19937 &r) -> uint16_t {
    uint32_t v = r();
    int32_t i = (int32_t)(v << 8);
    float f = (float)i / 2147483648.0f;
    return f32_to_f16(f);
  };
  const uint64_t nInput = (uint64_t)C;
  const uint64_t nPad = (uint64_t)xStride - nInput;
  for (uint32_t i = 0; i < T; ++i) {
    uint16_t *tok = seq.data() + (uint64_t)i * xStride;
    std::mt19937 tr((uint32_t)(0x11110000u + (uint32_t)i));
    for (uint64_t j = 0; j < nInput; ++j) tok[j] = uni_f16(tr);
    for (uint64_t j = 0; j < nPad; ++j) tok[nInput + j] = 0x3C00u;  // padding = 1.0
  }
  return seq;
}

static void fp16_fill(Fp16BatchLayout &l, const std::vector<uint16_t> &xSeqF16,
                      uint32_t T, uint32_t xStride) {
  auto *xF16 = reinterpret_cast<uint16_t *>(reinterpret_cast<char *>(l.x.payload));
  auto *ring = reinterpret_cast<float *>(reinterpret_cast<char *>(l.ring.payload));
  auto *w = reinterpret_cast<uint16_t *>(reinterpret_cast<char *>(l.w.payload));
  std::memset(reinterpret_cast<char *>(l.y.payload), 0, (std::size_t)fp16_byBytes(T));

  auto round_bf16 = [](float f) -> uint16_t {
    uint32_t bits;
    std::memcpy(&bits, &f, sizeof(f));
    return (uint16_t)((bits >> 16) & 0xFFFFu);
  };
  auto uni = [](std::mt19937 &r) -> float {
    uint32_t v = r();
    int32_t i = (int32_t)(v << 8);
    return (float)i / 2147483648.0f;
  };
  std::mt19937 rring(0x22222222u), rw(0x33333333u);
  for (uint64_t i = 0; i < ringBytes() / 4; ++i) ring[i] = 0.2f * (float)uni(rring);
  for (uint64_t i = 0; i < wBytes() / 2; ++i) {
    float fv = 0.15f * (float)uni(rw);
    w[i] = round_bf16(fv);
  }
  std::memcpy(l.x.payload, xSeqF16.data(), (std::size_t)fp16_bxBytes(T, xStride));
}

struct Fp16BatchResult {
  uint64_t total, out, ring, outMatch, outNonfinite, outNonmatch,
           ringMatch, ringNonmatch, ringCorrupt,
           xPreserved, wPreserved, ringInPreserved, guardCorrupt;
  double maxYErr, maxRingErr, maxErr;
};

// inPlace==true => ringOut push is 0 (in-place ring update, C3);
// inPlace==false => a separate valid ringOut buffer is allocated (C4). The
// CPU reference decodes the FP16 inputs to FP32, runs the sequential batched
// oracle, and rounds the expected output to FP16 before dispatch.
static Fp16BatchResult run_batched_fp16(vk::Gpu &g, const vk::Pipeline &bPipeFp16,
                                uint32_t T, uint32_t xStride, bool inPlace,
                                const std::vector<float> &ring0) {
  Fp16BatchLayout l = fp16_allocate(g, T, xStride, !inPlace);
  std::vector<uint16_t> xSeqF16 = make_x_sequence_n_f16(T, xStride);
  fp16_fill(l, xSeqF16, T, xStride);

  // Snapshot w + ring BEFORE any GPU dispatch (read-only inputs). ring is
  // preserved bit-for-bit only when ringOut != 0 (separate buffer).
  std::vector<uint16_t> wSnapshot((std::size_t)(wBytes() / 2));
  std::memcpy(wSnapshot.data(), l.w.payload, (std::size_t)wBytes());
  const uint64_t nRing = ringBytes() / 4;
  std::vector<float> ringSnapshot(nRing);
  std::memcpy(ringSnapshot.data(), l.ring.payload, (std::size_t)(nRing * sizeof(float)));

  // CPU reference: decode FP16 inputs to FP32, run sequential oracle, round
  // expected output to FP16 (sign-aware) before dispatch.
  std::vector<float> xF32((uint64_t)T * xStride);
  for (uint64_t e = 0; e < (uint64_t)T * xStride; ++e)
    xF32[e] = f16_to_f32(xSeqF16[e]);
  std::vector<float> yRef, ringRef;
  batched_reference(xF32.data(), reinterpret_cast<const uint16_t *>(reinterpret_cast<char *>(l.w.payload)),
                    ring0, T, xStride, yRef, ringRef);

  ConvBatchPush p{};
  p.x = l.x.device;
  p.w = l.w.device;
  p.ring = l.ring.device;
  p.y = l.y.device;
  p.ringOut = inPlace ? 0u : l.ringOut.device;
  p.C = C;
  p.qkHeads = QK_HEADS;
  p.dk = DK;
  p.T = T;
  p.xStride = xStride;
  p.eps = (float)EPS_D;

  g.begin();
  g.dispatch(bPipeFp16, p, GX, 1u, 1u);
  g.submit_wait();

  auto *yp = reinterpret_cast<uint16_t *>(reinterpret_cast<char *>(l.y.payload));
  const uint64_t nOut = (uint64_t)T * C;

  uint32_t guardCorrupt = 0, pC = 0, sC = 0;
  verify_guards(l.x, pC, sC); guardCorrupt += pC + sC;
  verify_guards(l.w, pC, sC); guardCorrupt += pC + sC;
  verify_guards(l.ring, pC, sC); guardCorrupt += pC + sC;
  verify_guards(l.y, pC, sC); guardCorrupt += pC + sC;
  if (l.haveRingOut) verify_guards(l.ringOut, pC, sC); guardCorrupt += pC + sC;

  Fp16BatchResult r{};
  r.total = (uint64_t)(nOut + nRing);
  r.out = r.ring = r.outMatch = r.outNonfinite = r.outNonmatch = 0;
  r.ringMatch = r.ringNonmatch = r.ringCorrupt = 0;
  r.xPreserved = r.wPreserved = r.ringInPreserved = 0;
  r.maxYErr = r.maxRingErr = r.maxErr = 0.0;

  if (0 == std::memcmp(l.x.payload, xSeqF16.data(), (std::size_t)fp16_bxBytes(T, xStride)))
    ++r.xPreserved;
  if (0 == std::memcmp(l.w.payload, wSnapshot.data(), (std::size_t)wBytes()))
    ++r.wPreserved;
  if (inPlace) {
    // In-place ring update: the ring holds the final ring state (matches ringRef).
  } else if (0 == std::memcmp(l.ring.payload, ringSnapshot.data(), (std::size_t)(nRing * sizeof(float))))
    ++r.ringInPreserved;

  // Output: GPU FP16 vs CPU reference rounded to FP16, within 1 FP16 ULP.
  for (uint64_t e = 0; e < nOut; ++e) {
    uint16_t got = yp[e];
    uint16_t exp = f32_to_f16(yRef[e]);
    if (!isfinite(f16_to_f32(got))) {
      ++r.outNonfinite;
    } else if (fp16_ulp_diff(got, exp) > 1u) {
      ++r.outNonmatch;
    } else {
      ++r.outMatch;
    }
  }

  // Ring: bit-for-bit FP32. ringOut==0 => in-place ring buffer; else ringOut buffer.
  const float *ringFinal = inPlace ? reinterpret_cast<float *>(reinterpret_cast<char *>(l.ring.payload))
                                   : reinterpret_cast<float *>(reinterpret_cast<char *>(l.ringOut.payload));
  if (0 == std::memcmp(ringFinal, ringRef.data(), (std::size_t)(nRing * sizeof(float)))) {
    r.ringMatch = (uint64_t)nRing;
  } else {
    r.ringNonmatch = (uint64_t)nRing;
  }

  r.guardCorrupt = guardCorrupt;
  std::printf("ornith_gdn_conv[C%d fp16]: out=%llu ring=%llu outMatch=%llu outNonfinite=%llu "
              "outNonmatch=%llu ringMatch=%llu ringNonmatch=%llu ringCorrupt=%llu "
              "xPreserved=%llu wPreserved=%llu ringInPreserved=%llu guardCorrupt=%llu\n",
              T, (unsigned long long)nOut, (unsigned long long)nRing, r.outMatch, r.outNonfinite,
              r.outNonmatch, r.ringMatch, r.ringNonmatch, r.ringCorrupt, r.xPreserved, r.wPreserved,
              r.ringInPreserved, (unsigned long long)guardCorrupt);
  g.free(l.x.base); g.free(l.w.base); g.free(l.ring.base); g.free(l.y.base);
  if (l.haveRingOut) g.free(l.ringOut.base);
  return r;
}


int main(int argc, char **argv) {
  const std::filesystem::path exeDir = std::filesystem::path(argv[0]).parent_path();
  const std::filesystem::path spvDir = (argc > 1 && argv[1] && argv[1][0])
                                              ? std::filesystem::path(argv[1])
                                              : (exeDir / "spv");

  auto inv = vk::enumerate_vulkan_devices();
  std::puts("ornith_gdn_conv: enumerating physical devices:");
  uint32_t idx780m = UINT32_MAX;
  for (uint32_t i = 0; i < inv.devices.size(); ++i) {
    vk::DeviceCaps c;
    vk::gather_device_caps(inv.devices[i], c);
    std::printf("  [%u] %s  vendor=0x%04x  driver=%d  type=%d\n", i, c.name.c_str(),
                c.vendorID, static_cast<int>(c.driverType), static_cast<int>(c.deviceType));
    if (c.name.find("780M") != std::string::npos && idx780m == UINT32_MAX) idx780m = i;
  }
  if (idx780m == UINT32_MAX) {
    std::fprintf(stderr, "ornith_gdn_conv: ERROR: no AMD Radeon 780M enumerated\n");
    return 2;
  }

  vk::Gpu g(false, "780m");
  const std::string name = g.info().name;
  std::printf("ornith_gdn_conv: selected device = %s\n", name.c_str());
  if (name.find("780M") == std::string::npos) {
    std::fprintf(stderr, "ornith_gdn_conv: ERROR: selected device is not the 780M\n");
    return 2;
  }

  const std::vector<uint32_t> spec{};   // no specialization for gdn_conv / gdn_conv_b
  const auto convPipe = g.pipeline(spvDir / "gdn_conv.spv", sizeof(ConvPush), spec);
  if (convPipe.pipeline == VK_NULL_HANDLE) {
    std::fprintf(stderr, "ornith_gdn_conv: ERROR: gdn_conv pipeline creation failed\n");
    return 2;
  }
  const auto bPipe = g.pipeline(spvDir / "gdn_conv_b.spv", sizeof(ConvBatchPush), spec);
  if (bPipe.pipeline == VK_NULL_HANDLE) {
    std::fprintf(stderr, "ornith_gdn_conv: ERROR: gdn_conv_b pipeline creation failed\n");
    return 2;
  }
  // FP16 specialization of gdn_conv_b: spec {1u,1u} => IN_FP16/OUT_FP16.
  const std::vector<uint32_t> specFp16{1u, 1u};
  const auto bPipeFp16 = g.pipeline(spvDir / "gdn_conv_b.spv", sizeof(ConvBatchPush), specFp16);
  if (bPipeFp16.pipeline == VK_NULL_HANDLE) {
    std::fprintf(stderr, "ornith_gdn_conv: ERROR: gdn_conv_b fp16 pipeline creation failed\n");
    return 2;
  }

  // Initial ring (random signed-uniform, same fixture as Conv B). Carried
  // forward by the sequential oracle and used as the batched shader's history.
  std::vector<float> ring0;
  {
    std::vector<float> ring((uint64_t)3 * C);
    auto uni = [](std::mt19937 &r) -> float {
      uint32_t v = r();
      int32_t i = (int32_t)(v << 8);
      return (float)i / 2147483648.0f;
    };
    std::mt19937 rring(0x22222222u);
    for (uint64_t i = 0; i < ringBytes() / 4; ++i) ring[i] = 0.2f * (float)uni(rring);
    ring0 = ring;
  }

  // Conv A + Conv B baseline (both must PASS).
  RunResult rA = run_once(g, convPipe);
  SeqResult rB = run_sequence(g, convPipe);
  bool okA = (rA.guardCorrupt == 0) && (rA.nonfinite == 0) && (rA.nonmatch == 0);
  bool okB = (rB.guardCorrupt == 0) && (rB.yNonfinite == 0) && (rB.yNonmatch == 0) &&
             (rB.ringNonmatch == 0) && (rB.xPreserved == 5) && (rB.wPreserved == 5);

  // Conv C1: T=5, xStride=8192=C (5*C contiguous, no padding).
  std::vector<float> xSeqC1 = make_x_sequence_n(5u, 8192u);
  BatchResult rC1 = run_batched(g, bPipe, 5u, 8192u, xSeqC1, ring0);
  bool okC1 = (rC1.guardCorrupt == 0) && (rC1.outNonfinite == 0) && (rC1.outNonmatch == 0) &&
              (rC1.ringNonmatch == 0) && (rC1.xPreserved == 1) && (rC1.wPreserved == 1) &&
              (rC1.ringInPreserved == 1);

  // Conv C2: T=17, xStride=12288 (17 distinct vectors, 4096 padding per row).
  std::vector<float> xSeqC2 = make_x_sequence_n(17u, 12288u);
  BatchResult rC2 = run_batched(g, bPipe, 17u, 12288u, xSeqC2, ring0);
  bool okC2 = (rC2.guardCorrupt == 0) && (rC2.outNonfinite == 0) && (rC2.outNonmatch == 0) &&
              (rC2.ringNonmatch == 0) && (rC2.xPreserved == 1) && (rC2.wPreserved == 1) &&
              (rC2.ringInPreserved == 1);
  // Conv C3: T=5, xStride=8192=C, ringOut=0 (in-place ring update), FP16.
  Fp16BatchResult rC3 = run_batched_fp16(g, bPipeFp16, 5u, 8192u, true, ring0);
  bool okC3 = (rC3.guardCorrupt == 0) && (rC3.outNonfinite == 0) && (rC3.outNonmatch == 0) &&
              (rC3.ringMatch == (uint64_t)3 * C) && (rC3.xPreserved == 1) &&
              (rC3.wPreserved == 1) && (rC3.ringCorrupt == 0);
  // Conv C4: T=17, xStride=12288, ringOut=valid separate buffer, FP16.
  Fp16BatchResult rC4 = run_batched_fp16(g, bPipeFp16, 17u, 12288u, false, ring0);
  bool okC4 = (rC4.guardCorrupt == 0) && (rC4.outNonfinite == 0) && (rC4.outNonmatch == 0) &&
              (rC4.ringMatch == (uint64_t)3 * C) && (rC4.xPreserved == 1) &&
              (rC4.wPreserved == 1) && (rC4.ringInPreserved == 1) && (rC4.ringCorrupt == 0);
  std::printf("ornith_gdn_conv: Conv C3 %s  Conv C4 %s\n",
  okC3 ? "PASS" : "FAIL", okC4 ? "PASS" : "FAIL");

  std::printf("ornith_gdn_conv: Conv A %s  Conv B %s  Conv C1 %s  Conv C2 %s\n",
              okA ? "PASS" : "FAIL", okB ? "PASS" : "FAIL",
              okC1 ? "PASS" : "FAIL", okC2 ? "PASS" : "FAIL");
  std::printf("ornith_gdn_conv: %s\n",
              (okA && okB && okC1 && okC2 && okC3 && okC4) ? "PASS" : "FAIL");
  return (okA && okB && okC1 && okC2 && okC3 && okC4) ? 0 : 1;
}
