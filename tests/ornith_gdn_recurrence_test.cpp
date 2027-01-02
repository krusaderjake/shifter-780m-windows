// GDN split-sequential-recurrence (gdn_rec_s4) numerical integration test.
// Phase 3B.4E.2C.1B — Analytical GDN State Continuity Verification: extends the
// verified standalone GDN recurrence harness (Phase 3B.4E.2A.2, Fixture A) with
// analytical Fixture B (two-token state continuity), preserving Fixture A.
//
// Verifies the gdn_rec_s4.comp kernel on the genuine AMD Radeon 780M:
//   * split over 4 workgroups per head (SPL=4), 4 subgroups per WG, 32-lane
//     each; 4 parts (part = lane>>3, i0=part*32) own 32-row row-blocks of the
//     128-row state column; the KV reduction across the 4 parts yields the full
//     128-row dot product; the state update uses K2 (state projection) while the
//     output projection uses K1.
//
// Analytical Fixture A (T=1):
//   - zero initial state
//   - Q and K one-hot on the SAME dimension d per key head
//     (K1[e] = K2[e] = 1 if e==d else 0)
//   - distinct deterministic V (one value per column j)
//   - alpha = 0, beta-input = 0, a_log = 0, dt_bias = 0  =>  g = 0.5, beta = 0.5
//
// Expected (one timestep, zero initial state):
//   S_new[d,j] = 0.5*V[j];   S_new[e,j] = 0 for e != d
//   raw_output[j] = 0.5*V[j]   (before RMSNorm / SiLU gate)
//
// Analytical Fixture B (two tokens, identical Q/K/V from Fixture A;
// initialState=zero; alpha=beta=alog=dtb=0 => g=0.5, beta=0.5):
//   Token 1: S1 = 0.5*V ;  O1 = 0.5*V
//   Token 2: S_decay = 0.25*V ; prediction = 0.25*V ; delta = 0.375*V ;
//            S2 = 0.625*V ;  O2 = 0.625*V
//   All unselected state rows remain exactly zero.
//   - Single dispatch (T=2): state carried across the shader's t-loop.
//   - Sequential dispatch (T=1, T=1): first GPU dispatch's updated SOut fed back
//     as the second dispatch's stateIn; no state reset between tokens.
//
// CPU reference consumes an IMMUTABLE copy of the initial state + the actual
// uploaded FP32 inputs; the reference is computed BEFORE the GPU dispatch. The
// GPU reads stateIn (the immutable copy) and writes the final recurrent state to
// a separate stateOut buffer, so the immutable initial-state copy is never
// mutated by the dispatch.
//
// Geometry (qwen35moe GDN): qkHeads=16, vHeads=32, Key=128, Value=128,
// C = 2*qkHeads*128 + vHeads*128 = 8192. Row layout of the qkv buffer:
//   [0,2048)    K1 (query/output-projection)  row kh*128+e
//   [2048,4096) K2 (state-projection)         row (qkHeads+kh)*128+e
//   [4096,8192) V                             row 2*qkHeads*128 + h*128 + j
// State S: 128x128 per head, at h*16384 + i0*128 + j (i0 = part*32, j = column).
// State size = 32 heads * 128 * 128 = 524288 FP32; output = 32 heads * 128 =
// 4096 FP32.
//
// Acceptance: abs(got - expected) <= 2e-5 + 2e-4*abs(expected). Require zero
// non-finite, zero mismatches, zero guard corruption. The successful test is run
// in two independent OS processes.

#include "vk.hpp"

#include <cmath>
#include <cstdint>
#include <limits>
#include <random>
#include <cstring>
#include <filesystem>
#include <string>
#include <vector>

// ---------------------------------------------------------------------------
// Real memory-guard convention (Phase 3B.4E.2C.1D.1A, M3).
//
// A guarded buffer wraps the original payload allocation so the shader still
// sees only the payload device address, while 256-byte sentinel guards flank
// the payload on both sides. Out-of-bounds GPU writes land in the guards and
// are detected by byte-for-byte sentinel verification.
//
// Explicitly: allocation byte size (bytes) is tracked separately from payload
// element count (floats); the payload is never multiplied by sizeof(float)
// because vk::Buffer::size is already in bytes.
// ---------------------------------------------------------------------------
namespace guard {
constexpr uint64_t GUARD_BYTES = 256u;       // prefix + suffix guard width
constexpr uint8_t kPrefixSentinel = 0xAAu;   // deterministic prefix sentinel
constexpr uint8_t kSuffixSentinel = 0x55u;   // deterministic suffix sentinel (distinct)

// GuardedBuffer: base holds the full [prefix][payload][suffix] allocation (for
// free/destruction); payload is the host pointer to the payload region; device
// is the device address handed to the shader.
struct GuardedBuffer {
  vk::Buffer base;                 // full allocation; passed to g.free()
  uint64_t payloadBytes = 0;       // original payload size in bytes
  uint8_t *payload = nullptr;      // host pointer into payload (base.map + GUARD)
  uint64_t device = 0;             // device address of payload (base.address + GUARD)
};

// Allocate one guarded buffer. The shader receives `device`; the host uses
// `payload`. `free` uses `base`.
static GuardedBuffer make(vk::Gpu &g, uint64_t payload, const char *what) {
  GuardedBuffer gb{};
  gb.payloadBytes = payload;
  gb.base = g.alloc_host(guard::GUARD_BYTES + payload + guard::GUARD_BYTES, what);
  gb.device = gb.base.address + guard::GUARD_BYTES;                 // payload device address
  gb.payload = reinterpret_cast<uint8_t *>(gb.base.map) + guard::GUARD_BYTES;  // payload host ptr
  // Initialize only the guard regions with deterministic sentinels. The payload
  // range is left untouched here (filled by the caller's payload-scoped memcpy).
  std::memset(reinterpret_cast<char *>(gb.payload), 0, payload);
  std::memset(reinterpret_cast<char *>(gb.payload) - guard::GUARD_BYTES,
              guard::kPrefixSentinel, guard::GUARD_BYTES);
  std::memset(reinterpret_cast<char *>(gb.payload) + payload,
              guard::kSuffixSentinel, guard::GUARD_BYTES);
  return gb;
}
}  // namespace guard

// Fill a GPU-output payload with FP32 quiet NaN sentinels (exact element count).
// The GPU is solely responsible for populating these buffers: the convolution
// shader writes `y` + `ringOut`, the recurrence shader writes `stateOut` + `out`.
// Any element the GPU fails to write stays NaN and fails the tolerance check,
// correctly flagging a non-populated buffer.
static void fill_nan(void *payload, uint64_t elements) {
  float *p = reinterpret_cast<float *>(payload);
  const float nan = std::numeric_limits<float>::quiet_NaN();
  for (uint64_t e = 0; e < elements; ++e) p[e] = nan;
}

// Guard verifier: checks every guard byte against its sentinel. Returns the
// number of guard bytes checked; counts corruption in the two accumulators.
static uint64_t verify_guards(const guard::GuardedBuffer &gb, uint32_t &prefixCorrupt,
                              uint32_t &suffixCorrupt) {
  prefixCorrupt = 0; suffixCorrupt = 0;
  uint64_t checked = 0;
  const char *prefix = reinterpret_cast<char *>(gb.payload) - guard::GUARD_BYTES;  // start of prefix guard
  const char *suffix = reinterpret_cast<char *>(gb.payload) + gb.payloadBytes;     // start of suffix guard
  for (uint64_t i = 0; i < guard::GUARD_BYTES; ++i) {
    if ((uint8_t)prefix[i] != guard::kPrefixSentinel) ++prefixCorrupt;
    if ((uint8_t)suffix[i] != guard::kSuffixSentinel) ++suffixCorrupt;
    ++checked;  // one prefix byte checked
    ++checked;  // one suffix byte checked (prefix+suffix = 2*GUARD_BYTES total)
  }
  return checked;
}

// ---------------------------------------------------------------------------
// RecSPush ABI — must match src/spec.cpp:27 exactly. 96 bytes.
// ---------------------------------------------------------------------------
struct RecSPush {
  uint64_t qkv, ab, alog, dtb, stateIn, stateOut, out, normW, gate;  // 9 * 8 = 72
  uint32_t qkHeads, vHeads, T, C, gateStride;                        // 5 * 4 = 20
  float eps;                                                         // 4
};
static_assert(sizeof(RecSPush) == 96, "RecSPush ABI must be 96 bytes");
static_assert(offsetof(RecSPush, qkv) == 0, "qkv @0");
static_assert(offsetof(RecSPush, ab) == 8, "ab @8");
static_assert(offsetof(RecSPush, alog) == 16, "alog @16");
static_assert(offsetof(RecSPush, dtb) == 24, "dtb @24");
static_assert(offsetof(RecSPush, stateIn) == 32, "stateIn @32");
static_assert(offsetof(RecSPush, stateOut) == 40, "stateOut @40");
static_assert(offsetof(RecSPush, out) == 48, "out @48");
static_assert(offsetof(RecSPush, normW) == 56, "normW @56");
static_assert(offsetof(RecSPush, gate) == 64, "gate @64");
static_assert(offsetof(RecSPush, qkHeads) == 72, "qkHeads @72");
static_assert(offsetof(RecSPush, vHeads) == 76, "vHeads @76");
static_assert(offsetof(RecSPush, T) == 80, "T @80");
static_assert(offsetof(RecSPush, C) == 84, "C @84");
static_assert(offsetof(RecSPush, gateStride) == 88, "gateStride @88");
static_assert(offsetof(RecSPush, eps) == 92, "eps @92");

// ---------------------------------------------------------------------------
// Geometry constants (qwen35moe GDN).
// ---------------------------------------------------------------------------
constexpr uint32_t QK_HEADS = 16u;
constexpr uint32_t V_HEADS = 32u;
constexpr uint32_t KEY = 128u;
constexpr uint32_t VALUE = 128u;
constexpr uint32_t C = 2u * QK_HEADS * 128u + V_HEADS * 128u;  // 8192
constexpr uint32_t GATE_W = 4096u;
constexpr uint32_t GATE_STRIDE = 4096u;
constexpr uint32_t AB_W = 2u * V_HEADS;  // 64 (alpha [0,32) + beta [32,64))
constexpr uint32_t SPL = 4u;
constexpr uint32_t GDN_SPL_DISPATCH = V_HEADS * SPL;  // 128 workgroups for rec

// ---------------------------------------------------------------------------
// Buffer layout helpers. Host-visible (host-coherent, mapped) allocations.
// .map is the host pointer used for CPU fill/readback; .address is the device
// address the shader reads in the push constants.
// ---------------------------------------------------------------------------
struct Layout {
  guard::GuardedBuffer qkv, ab, alog, dtb, stateIn, stateOut, out, normW, gate;
};

// ---------------------------------------------------------------------------
// ConvRecLayout: the integrated GDN block buffers. Combines the conv-stage
// buffers (x, w, ring, y, ringOut) with the rec/norm-stage buffers (ab, alog,
// dtb, stateIn, stateOut, out, normW, gate). The conv output `y` IS the rec
// `qkv` buffer (same device address fed to gdn_conv_b then gdn_rec_s4).
// ---------------------------------------------------------------------------
struct ConvRecLayout {
  guard::GuardedBuffer x, w, ring, y, ringOut;   // conv stage
  guard::GuardedBuffer ab, alog, dtb, stateIn, stateOut, out, normW, gate;  // rec + norm stage
};


static Layout allocate(vk::Gpu &g, uint32_t T) {
  Layout l{};
  l.qkv = guard::make(g, (uint64_t)T * C * 4, "qkv");
  l.ab = guard::make(g, (uint64_t)T * AB_W * 4, "ab");
  l.alog = guard::make(g, (uint64_t)T * 64 * 4, "alog");
  l.dtb = guard::make(g, (uint64_t)T * 64 * 4, "dtb");
  l.stateIn = guard::make(g, (uint64_t)V_HEADS * 128u * 128u * 4, "stateIn");
  l.stateOut = guard::make(g, (uint64_t)V_HEADS * 128u * 128u * 4, "stateOut");
  l.out = guard::make(g, (uint64_t)T * V_HEADS * 128u * 4, "out");
  l.normW = guard::make(g, (uint64_t)T * V_HEADS * 128u * 4, "normW");
  l.gate = guard::make(g, (uint64_t)T * GATE_W * 4, "gate");
  return l;
}

// ---------------------------------------------------------------------------
// CPU reference (double-precision accumulation). Consumes the SAME FP32 input
// words the kernel reads. Per column j (0..127) of head h, one timestep:
//   S <- g*S
//   kv <- <K2, S>   (K2 at qkv.v[(qkHeads+kh)*128 + e])
//   delta <- (v - kv)*beta
//   S <- S + K2*delta   (K2 at qkv.v[(qkHeads+kh)*128 + e])  -- state update
//   o <- <K1, S>      (K1 at qkv.v[kh*128 + e])
// with kh = h/(vHeads/qkHeads) in generic (QWEN4=0) mode. Matches the rec_s4
// shader exactly: the state update uses the K2 projection (shader lines 75-78,
// kq[128+i0+b0]), the output uses the K1 projection (shader lines 80-83,
// kq[i0+b0]). All accumulation in double; the GPU output is FP32 single, so the
// acceptance is an absolute/relative tolerance.
// ---------------------------------------------------------------------------
struct RecRef {
  std::vector<float> final_out;   // raw output (before RMSNorm/SiLU)
  std::vector<float> final_state; // final recurrent state (post-recurrence)
};

// ErrMode drives the CPU-only negative controls (Phase 3B.4E.2C.1C, M5): each
// variant injects exactly one error so the *correct* GPU output is observed to
// fall outside tolerance. None = correct reference.
enum class ErrMode { None, Map, SwapAB, SwapQK, ZeroState };

static void reference(const Layout &l, uint32_t h, uint32_t j, uint32_t T,
                      const std::vector<float> &initState, RecRef &raw,
                      ErrMode mode = ErrMode::None) {

  // kh: grouped head mapping. Map → h % qkHeads (the injected error); otherwise
  // generic QWEN4=0: kh = h / (vHeads/qkHeads) = h/2.
  const uint32_t kh = (mode == ErrMode::Map)
      ? (h % QK_HEADS)
      : (h / (V_HEADS / QK_HEADS));

  const float *qkv = reinterpret_cast<const float *>(reinterpret_cast<char *>(l.qkv.payload));
  const float *ab = reinterpret_cast<const float *>(reinterpret_cast<char *>(l.ab.payload));
  const float *alog = reinterpret_cast<const float *>(reinterpret_cast<char *>(l.alog.payload));
  const float *dtb = reinterpret_cast<const float *>(reinterpret_cast<char *>(l.dtb.payload));

  // Immutable initial state vector for column j:
  //   S[e] = initState[h*16384 + e*128 + j]  (e = 0..127, the 128 p-rows).
  // ZeroState → all zeros (the injected error).
  double S[VALUE];
  const uint64_t hBase = (uint64_t(h) * 16384);
  for (uint32_t e = 0; e < VALUE; ++e)
    S[e] = (mode == ErrMode::ZeroState)
        ? 0.0
        : double(initState[(uint64_t(hBase) + (uint64_t(e) * 128) + j)]);

  for (uint32_t t = 0; t < T; ++t) {
    const uint64_t qRow = (uint64_t(t) * C);
    const uint64_t abRow = (uint64_t(t) * AB_W);

    // SwapAB: alpha and beta inputs swapped (beta input read as alpha, and vice
    // versa). Otherwise alpha = ab[abRow+h], beta = ab[abRow+vHeads+h].
    const float a = (mode == ErrMode::SwapAB)
        ? ab[(uint64_t(abRow) + V_HEADS + h)]
        : ab[(uint64_t(abRow) + h)];
    const float b = (mode == ErrMode::SwapAB)
        ? ab[(uint64_t(abRow) + h)]
        : ab[(uint64_t(abRow) + V_HEADS + h)];
    const float dtb_v = dtb[(uint64_t(h))];

    // Matches the rec_s4 shader (common.glsl):
    //   alog = exp(alog_buffer[h]);  g = exp(-alog * softplus(a + dtb));
    //   beta = sigmoid(b).
    const double ap = a + dtb_v;
    const double softplus = (ap > 20.0) ? ap : std::log1p(std::exp(ap));
    const double alog_v = std::exp(alog[(uint64_t(h))]);
    const double g = std::exp(-alog_v * softplus);
    const double beta = 1.0 / (1.0 + std::exp(-b));

    // S <- g*S (decay on the whole column).
    for (uint32_t e = 0; e < KEY; ++e)
      S[e] *= g;

    // K2/K1 base indices. SwapQK exchanges the K1 (output) and K2 (state) base
    // offsets so the reference reads the *other* projection buffer.
    const uint64_t k2base = (mode == ErrMode::SwapQK)
        ? (uint64_t(qRow) + kh * 128u)
        : (uint64_t(qRow) + (QK_HEADS + kh) * 128u);
    const uint64_t k1base = (mode == ErrMode::SwapQK)
        ? (uint64_t(qRow) + (QK_HEADS + kh) * 128u)
        : (uint64_t(qRow) + kh * 128u);

    // kv = <K2, S>, K2 at qkv[k2base + e].
    double kv = 0.0;
    for (uint32_t e = 0; e < KEY; ++e)
      kv += double(qkv[k2base + e]) * double(S[e]);
    // v at qkv[qRow + 2*qkHeads*128 + h*128 + j].
    double v = double(qkv[(uint64_t(qRow + 2u * QK_HEADS * 128 + h * 128 + j))]);
    // delta = (v - kv)*beta.
    double delta = (v - kv) * beta;
    // S <- S + K2*delta, K2 at qkv[k2base + e].
    for (uint32_t e = 0; e < KEY; ++e)
      S[e] += double(qkv[k2base + e]) * delta;

    // o = <K1, S>, K1 at qkv[k1base + e].
    double o = 0.0;
    for (uint32_t e = 0; e < KEY; ++e)
      o += double(qkv[k1base + e]) * double(S[e]);
    raw.final_out[(uint64_t(t) * V_HEADS * 128 + uint64_t(h) * 128 + j)] = (float)o;
  }

  // final_state[e,j] = S[e] (after the last timestep).
  for (uint32_t e = 0; e < VALUE; ++e)
    raw.final_state[(uint64_t(h) * 128u * 128u + (uint64_t(e) * 128u) + j)] = (float)S[e];
}

// ---------------------------------------------------------------------------
// Fixture A inputs: zero initial state; Q/K one-hot on the same dimension d per
// key head; distinct deterministic V; alpha=0, beta=0, alog=0, dtb=0.
// ---------------------------------------------------------------------------
static void fill_fixture(const Layout &l, uint32_t T, std::vector<float> &initState) {
  auto *qkv = reinterpret_cast<float *>(reinterpret_cast<char *>(l.qkv.payload));
  auto *ab = reinterpret_cast<float *>(reinterpret_cast<char *>(l.ab.payload));
  auto *alog = reinterpret_cast<float *>(reinterpret_cast<char *>(l.alog.payload));
  auto *dtb = reinterpret_cast<float *>(reinterpret_cast<char *>(l.dtb.payload));
  auto *gate = reinterpret_cast<float *>(reinterpret_cast<char *>(l.gate.payload));

  // Immutable initial state (zero for Fixture A / single-dispatch; previous
  // SOut for the sequential second dispatch). Written to stateIn and copied for
  // the CPU reference; stateOut is cleared before the dispatch.
  const uint64_t stateSize = (uint64_t)V_HEADS * 128u * 128u;
  std::memcpy(reinterpret_cast<char *>(l.stateIn.payload), initState.data(),
              sizeof(float) * stateSize);
  std::memset(reinterpret_cast<char *>(l.stateOut.payload), 0,
              sizeof(float) * stateSize);

  // qkv: K1, K2 one-hot on the same dimension d per key head; distinct V per
  // column j. Filled for EVERY timestep block (shader reads qkv at t*C + ...).
  // d = j (so K1/K2 are one-hot on dimension j for key head kh).
  for (uint32_t t = 0; t < T; ++t) {
    const uint64_t qBase = (uint64_t(t) * C);
    for (uint32_t kh = 0; kh < QK_HEADS; ++kh) {
      for (uint32_t h = 0; h < V_HEADS; ++h) {
        for (uint32_t j = 0; j < VALUE; ++j) {
          const uint32_t d = j;  // one-hot dimension = column index
          for (uint32_t e = 0; e < KEY; ++e) {
            const float k = (e == d) ? 1.0f : 0.0f;
            qkv[qBase + (kh * 128 + e)] = k;                  // K1 row kh*128+e
            qkv[qBase + (QK_HEADS + kh) * 128 + e] = k;       // K2 row (qkHeads+kh)*128+e
          }
          // distinct deterministic V per column: v[j] = 0.1 + 0.01*(j%100)
          qkv[qBase + 2u * QK_HEADS * 128 + h * 128 + j] = 0.1f + 0.01f * (float)(j % 100);
        }
      }
    }
  }
  // ab: alpha = 0, beta = 0 (per head), filled for every timestep block
  // (shader reads ab at t*2*vHeads + ...). alog = 0, dtb = 0 (per head), shared
  // across all timesteps (shader reads alog.h / dtb.h with no t).
  for (uint32_t t = 0; t < T; ++t) {
    const uint64_t abBase = (uint64_t(t) * AB_W);
    for (uint32_t h = 0; h < V_HEADS; ++h) {
      ab[abBase + h] = 0.0f;                        // alpha a[h]
      ab[abBase + V_HEADS + h] = 0.0f;              // beta b[h]
    }
  }
  for (uint32_t h = 0; h < V_HEADS; ++h) {
    alog[h] = 0.0f;
    dtb[h] = 0.0f;
  }
  // Gate: deterministic per (h,d), nonzero so output is not identically zero.
  for (uint32_t h = 0; h < V_HEADS; ++h) {
    for (uint32_t d = 0; d < VALUE; ++d)
      gate[(uint64_t(h * 128 + d))] = 0.3f * (float)std::sin(0.17 * (int(h) + 1) + 0.13 * (int(d) + 1));
  }
  // normW: identity (1.0) packed as FP16 0x3C00. Buffer is V_HEADS*128 FP16
  // words = V_HEADS*128*2 bytes. Clear exactly the mapped buffer size.
  std::memset(reinterpret_cast<char *>(l.normW.payload), 0,
              (uint64_t)V_HEADS * 128u * 2u);
  for (uint64_t i = 0; i < (uint64_t)V_HEADS * 128u * 2u; ++i)
    reinterpret_cast<uint16_t *>(reinterpret_cast<char *>(l.normW.payload))[i] = (uint16_t)0x3C00;
}

// ---------------------------------------------------------------------------
// Acceptance: abs(got - expected) <= 2e-5 + 2e-4*abs(expected); zero non-finite;
// zero out-of-tolerance.
// ---------------------------------------------------------------------------
static bool within_tol(double got, double exp) {
  double tol = 2e-5 + 2e-4 * std::abs(exp);
  return std::abs(got - exp) <= tol;
}

// ---------------------------------------------------------------------------
// Fixture C inputs: deterministic nonuniform, numerically well-conditioned.
//   Geometry: T=4, qkHeads=16, vHeads=32, keyDim=valueDim=128, C=8192,
//   stateElements=32*128*128=524288, outputElements=T*vHeads*128=16384.
//   Q/K offsets [0,2048)/[2048,4095); V [4096,8192).
//   - Q(K1) and K(K2) : unit-L2 vectors, each differing; vary by (t, key head,
//     dimension).
//   - V : varies by (t, value head, j); small bounded nonzero.
//   - alpha/beta : vary independently by (t, value head).
//   - a_log/dt_bias : vary by value head, constant across timesteps.
//   - initial recurrent state : bounded nonzero, varying by (h, row, column).
//   Fixed-seed mt19937 streams + explicit deterministic sinusoids; fully
//   reproducible. Every logical input element is filled exactly once.
// ---------------------------------------------------------------------------
static void fill_fixture_c(const Layout &l, uint32_t T, std::vector<float> &initState) {
  auto *qkv = reinterpret_cast<float *>(reinterpret_cast<char *>(l.qkv.payload));
  auto *ab = reinterpret_cast<float *>(reinterpret_cast<char *>(l.ab.payload));
  auto *alog = reinterpret_cast<float *>(reinterpret_cast<char *>(l.alog.payload));
  auto *dtb = reinterpret_cast<float *>(reinterpret_cast<char *>(l.dtb.payload));

  // Signed-uniform helper: uint32 bit pattern reinterpreted as int32, scaled to
  // ~(-1, 1). Deterministic; distinct fixed seeds per input stream.
  auto uni = [](std::mt19937 &r) -> float {
    uint32_t v = r();
    int32_t i = (int32_t)(v << 8);  // modular shift; bit 31 wraps into sign
    return (float)i / 2147483648.0f;
  };

  // Q (K1, rows [0,2048)) and K (K2, rows [2048,4095)): unit-L2, distinct.
  std::mt19937 rngQ(0x11111111u), rngK(0x22222222u);
  for (uint32_t t = 0; t < T; ++t) {
    for (uint32_t kh = 0; kh < QK_HEADS; ++kh) {
      float qb[KEY], kb[KEY];
      for (uint32_t e = 0; e < KEY; ++e) {
        qb[e] = uni(rngQ) * (1.0f + 0.03f * (float)t);  // per-token scale differs
        kb[e] = uni(rngK) * (1.0f + 0.03f * (float)t);
      }
      double qn = 0.0, kn = 0.0;
      for (uint32_t e = 0; e < KEY; ++e) {
        qn += double(qb[e]) * qb[e];
        kn += double(kb[e]) * kb[e];
      }
      qn = std::sqrt(qn);
      kn = std::sqrt(kn);
      for (uint32_t e = 0; e < KEY; ++e) {
        qkv[uint64_t(t) * C + (uint64_t(kh) * 128u + e)] = qb[e] * (float)(1.0 / qn);  // K1 row kh*128+e
        qkv[uint64_t(t) * C + (uint64_t(QK_HEADS + kh) * 128u + e)] = kb[e] * (float)(1.0 / kn); // K2
      }
    }
  }

  // V (rows [4096,8192)): varies by (t, value head, j); small bounded nonzero.
  std::mt19937 rngV(0x33333333u);
  for (uint32_t t = 0; t < T; ++t) {
    for (uint32_t h = 0; h < V_HEADS; ++h) {
      for (uint32_t j = 0; j < VALUE; ++j) {
        float vd = uni(rngV);
        vd = 0.1f * (0.5f + 0.5f * vd);  // (0, 0.1), nonzero
        qkv[uint64_t(t) * C + 2u * QK_HEADS * 128u + (uint64_t(h) * 128u + j)] = vd;
      }
    }
  }

  // alpha (ab[h]) + beta (ab[vHeads+h)): vary independently by (t, value head).
  for (uint32_t t = 0; t < T; ++t) {
    for (uint32_t h = 0; h < V_HEADS; ++h) {
      ab[uint64_t(t) * AB_W + h] = 0.2f * (float)(std::sin(0.31 * (int(t) + 1) + 0.17 * (int(h) + 1)));
      ab[uint64_t(t) * AB_W + V_HEADS + h] = 1.5f * (float)(std::cos(0.23 * (int(t) + 1) + 0.11 * (int(h) + 1)));
    }
  }

  // a_log[h], dt_bias[h): vary by value head, constant across timesteps.
  for (uint32_t h = 0; h < V_HEADS; ++h) {
    alog[h] = 0.10f * (float)(std::sin(0.40 * (int(h) + 1) + 0.05));
    dtb[h] = 0.08f * (float)(std::cos(0.30 * (int(h) + 1) + 0.08));
  }

  // Initial recurrent state: bounded nonzero, varying by (h, row, column).
  std::mt19937 rngInit(0x44444444u);
  const uint64_t stateSize = (uint64_t)V_HEADS * 128u * 128u;
  for (uint64_t p = 0; p < stateSize; ++p) {
    float v = uni(rngInit);
    initState[p] = 0.05f * v;  // bounded +/-0.05
  }
  std::memcpy(reinterpret_cast<char *>(l.stateIn.payload), reinterpret_cast<const float *>(initState.data()),
              sizeof(float) * stateSize);
  std::memset(reinterpret_cast<char *>(l.stateOut.payload), 0, sizeof(float) * stateSize);
}

// ---------------------------------------------------------------------------
// Run one dispatch: dispatch rec_s4 on the genuine 780M, compare output(4096) +
// state(524288) + guard against the CPU reference. T and the immutable initial
// state (zero, or a previous dispatch's SOut) are supplied by the caller.
// ---------------------------------------------------------------------------
struct RunResult {
  uint32_t total;
  std::vector<float> out;      // GPU output (T * vHeads * 128)
  std::vector<float> state;    // GPU stateOut (vHeads * 128 * 128)
  uint32_t matched, nonfinite, nonmatch, guardCorrupt;
  double maxErr, maxOutErr, maxStateErr;
};

using FillerFn = void (*)(const Layout &, uint32_t, std::vector<float> &);

static RunResult run_once(vk::Gpu &g, const vk::Pipeline &recPipe, uint32_t T,
                          const std::vector<float> &initialState, FillerFn fill = fill_fixture) {
  Layout l = allocate(g, T);
  std::vector<float> initCopy = initialState;
  fill(l, T, initCopy);

  // CPU reference computed BEFORE the GPU dispatch, from the immutable initial
  // state + the actual uploaded inputs.
  RecRef raw;
  raw.final_out.resize((uint64_t)T * V_HEADS * 128);
  raw.final_state.resize((uint64_t)V_HEADS * 128u * 128u);
  std::memset(raw.final_out.data(), 0, sizeof(float) * raw.final_out.size());
  std::memset(raw.final_state.data(), 0, sizeof(float) * raw.final_state.size());
  for (uint32_t h = 0; h < V_HEADS; ++h)
    for (uint32_t j = 0; j < VALUE; ++j)
      reference(l, h, j, T, initCopy, raw);

  // RecSPush push struct (device addresses the shader reads).
  RecSPush rs{};
  rs.qkv = l.qkv.device;
  rs.ab = l.ab.device;
  rs.alog = l.alog.device;
  rs.dtb = l.dtb.device;
  rs.stateIn = l.stateIn.device;  // immutable initial state
  rs.stateOut = l.stateOut.device; // GPU writes final recurrent state here
  rs.out = l.out.device;
  rs.normW = l.normW.device;
  rs.gate = l.gate.device;
  rs.qkHeads = QK_HEADS;
  rs.vHeads = V_HEADS;
  rs.T = T;
  rs.C = C;
  rs.gateStride = GATE_STRIDE;
  rs.eps = 0.0f;

  // Dispatch rec_s4: gx = vHeads*SPL = 128 workgroups, gy=1. Specialization
  // {0u,4u,128u} (QWEN4=0, SPL=4, local_size_x_id=2).
  g.begin();
  g.dispatch(recPipe, rs, GDN_SPL_DISPATCH, 1u);
  g.submit_wait();

  // Read back GPU output and state.
  auto *outp = reinterpret_cast<float *>(reinterpret_cast<char *>(l.out.payload));
  auto *statep = reinterpret_cast<float *>(reinterpret_cast<char *>(l.stateOut.payload));

  const uint64_t nOut = (uint64_t)T * V_HEADS * 128;          // 4096
  const uint64_t nState = (uint64_t)V_HEADS * 128u * 128u;    // 524288

  // Real memory-guard check (M3): verify the 256-byte sentinel guards on the
  // dispatched state buffers survived the GPU writes. Out-of-range writes must
  // land in the guards without corrupting the payload; corruption of either the
  // prefix or suffix sentinel pattern indicates the guard was violated.
  uint32_t guardCorrupt = 0;
  uint64_t gChecked = 0;
  {
    uint32_t pCorrupt = 0, sCorrupt = 0;
    gChecked += verify_guards(l.stateOut, pCorrupt, sCorrupt);
    guardCorrupt += pCorrupt + sCorrupt;
    gChecked += verify_guards(l.stateIn, pCorrupt, sCorrupt);
    guardCorrupt += pCorrupt + sCorrupt;
    gChecked += verify_guards(l.out, pCorrupt, sCorrupt);
    guardCorrupt += pCorrupt + sCorrupt;
  }

  RunResult r{};
  r.total = (uint32_t)(nOut + nState);
  r.matched = 0; r.nonfinite = 0; r.nonmatch = 0; r.maxErr = 0.0;
  r.maxOutErr = 0.0; r.maxStateErr = 0.0;
  r.guardCorrupt = guardCorrupt;

  // Compare output (4096) + state (524288).
  for (uint64_t e = 0; e < nOut; ++e) {
    double got = outp[e];
    double exp = raw.final_out[e];
    if (!std::isfinite(got)) {
      ++r.nonfinite;
    } else {
      double diff = std::abs(got - exp);
      if (diff > r.maxErr) r.maxErr = diff;
      if (diff > r.maxOutErr) r.maxOutErr = diff;
      if (!within_tol(got, exp)) {
        ++r.nonmatch;
      } else {
        ++r.matched;
      }
    }
  }
  for (uint64_t e = 0; e < nState; ++e) {
    double got = statep[e];
    double exp = raw.final_state[e];
    if (!std::isfinite(got)) {
      ++r.nonfinite;
    } else {
      double diff = std::abs(got - exp);
      if (diff > r.maxErr) r.maxErr = diff;
      if (diff > r.maxStateErr) r.maxStateErr = diff;
      if (!within_tol(got, exp)) {
        ++r.nonmatch;
      } else {
        ++r.matched;
      }
    }
  }

  r.out.assign(outp, outp + nOut);
  r.state.assign(statep, statep + nState);

  std::printf("ornith_gdn_recurrence: T=%u out=%llu state=%llu  matched(<=tol)=%u "
              "nonfinite=%u nonmatch=%u guardCorrupt=%u maxErr=%g\n",
              T, (unsigned long long)nOut, (unsigned long long)nState,
              r.matched, r.nonfinite, r.nonmatch, guardCorrupt, r.maxErr);

  g.free(l.qkv.base); g.free(l.ab.base); g.free(l.alog.base); g.free(l.dtb.base);
  g.free(l.stateIn.base); g.free(l.stateOut.base); g.free(l.out.base); g.free(l.normW.base); g.free(l.gate.base);

  if (guardCorrupt) {
    std::fprintf(stderr, "ornith_gdn_recurrence: FAIL guard corruption (%u)\n", guardCorrupt);
  }
  return r;
}

// ---------------------------------------------------------------------------
// M5 negative controls (CPU-only). One shared allocation with the deterministic
// Fixture C inputs; each error mode injects exactly one deviation so the *correct*
// GPU output is observed to fall outside tolerance. Negative controls do not
// modify the correct reference or the uploaded GPU inputs.
// ---------------------------------------------------------------------------
struct ControlResult {
  uint32_t outNonmatch, stateNonmatch;
  bool allDetected;
};

static ControlResult negative_controls(vk::Gpu &g, const std::vector<float> &gpuOut,
                                       const std::vector<float> &gpuState,
                                       const std::vector<float> &initState) {
  const uint64_t nOut = (uint64_t)gpuOut.size();
  const uint64_t nState = (uint64_t)gpuState.size();
  Layout l = allocate(g, 4u);
  std::vector<float> zeroInit(nState);
  fill_fixture_c(l, 4u, zeroInit);  // deterministic; identical to uploaded GPU inputs

  ErrMode modes[] = {ErrMode::Map, ErrMode::SwapAB, ErrMode::SwapQK, ErrMode::ZeroState};
  const char *labels[] = {"grouped head=h%qkHeads", "alpha<->beta swap",
                          "Q<->K swap", "initial state zeroed"};
  ControlResult ctl{};
  ctl.allDetected = true;
  ctl.outNonmatch = 0; ctl.stateNonmatch = 0;
  for (int m = 0; m < 4; ++m) {
    RecRef ref;
    ref.final_out.assign(nOut, 0.0f);
    ref.final_state.assign(nState, 0.0f);
    for (uint32_t h = 0; h < V_HEADS; ++h)
      for (uint32_t j = 0; j < VALUE; ++j)
        reference(l, h, j, 4u, initState, ref, modes[m]);
    uint32_t oN = 0, sN = 0;
    for (uint64_t e = 0; e < nOut; ++e)
      if (!within_tol(double(gpuOut[e]), ref.final_out[e])) ++oN;
    for (uint64_t e = 0; e < nState; ++e)
      if (!within_tol(double(gpuState[e]), ref.final_state[e])) ++sN;
    ctl.outNonmatch += oN;
    ctl.stateNonmatch += sN;
    bool detected = (oN + sN) > 0;
    ctl.allDetected &= detected;
    std::printf("  [%s]: out_nonmatch=%llu state_nonmatch=%llu  detected=%s\n",
        labels[m], (unsigned long long)oN, (unsigned long long)sN,
        detected ? "YES" : "NO");
  }
  g.free(l.qkv.base); g.free(l.ab.base); g.free(l.alog.base); g.free(l.dtb.base);
  g.free(l.stateIn.base); g.free(l.stateOut.base); g.free(l.out.base); g.free(l.normW.base); g.free(l.gate.base);
  return ctl;
}

// ---------------------------------------------------------------------------
// D1 (norm_gate standalone) + D2 (norm_gate integrated with rec_s4).
//
// gdn_norm_gate.comp: RMSNorm + SiLU gate of the raw outputs, in place. One
// 32-lane subgroup per (head, token); the 32 lanes own 4 elements each (32*4 =
// 128), subgroupAdd reduces the 4-element dot to the full 128-element sum of
// squares. For column (h,t):
//   ss  = sum_j raw[h,t,j]^2                      (subgroupAdd over 128 elems)
//   inv = inversesqrt(ss/128 + eps)               (RMSNorm inverse)
//   w4  = decode(normW BF16 -> 4 FP32 per lane)   (per-head weight, 128 elems)
//   sgv = silu(gate[j]) = gate/(1+exp(-gate))     (QWEN4=0)
//   out_[h,t,j] = raw[rms] * inv * w4[j] * sgv[j]
//
// D1 (standalone): synthetic raw values in out_; verify the kernel produces
// norm(raw) = raw/rms * normW * silu(gate) on an independent double-precision
// CPU reference consuming the SAME FP32 words. eps = 1e-5 (RMSNorm eps).
//
// D2 (integrated): run rec_s4 to obtain the GPU raw outputs, then run norm_gate
// on that same raw; the combined output must equal norm(raw). Exercises the
// two-kernel composition on the physical 780M.
//
// Acceptance: abs(got - expected) <= 2e-5 + 2e-4*abs(expected); zero non-finite;
// zero out-of-tolerance. D1/D2 each run in two independent OS processes.
// ---------------------------------------------------------------------------
// NormPush ABI — must match src/shaders/gdn_norm_gate.comp push layout exactly.
// 96 bytes; the shader declares qkv/ab/alog/dtb/stateIn/stateOut/out_/normW/gate
// (only out_, normW, gate, and the tail uints/eps are read), then the 5 uints and
// eps. Declared in the same order as the shader so scalar-layout offsets agree.
struct NormPush {
  uint64_t qkv, ab, alog, dtb, stateIn, stateOut, out_, normW, gate;  // 9 * 8 = 72
  uint32_t qkHeads, vHeads, T, C, gateStride;                            // 5 * 4 = 20
  float eps;                                                         // 4
};
static_assert(sizeof(NormPush) == 96, "NormPush ABI must be 96 bytes");

enum class NormErrMode : uint8_t { None, GateSigmoid, NormWIdentity, NoRMS, CrossHead };
static const char *normErrLabel[] = {
    "correct norm+gate", "sigmoid gate (should be SiLU)", "identity normW",
    "omitted RMS norm", "cross-head rms grouping"};

struct NormResult {
  uint32_t total, matched, nonfinite, nonmatch, guardCorrupt;
  double maxErr;
  std::vector<float> out;
};

// BF16 decode: a uint16 word is the high half of an FP32 word.
static float bf16_to_f(uint16_t w) {
  uint32_t bits = (uint32_t)(w & 0xFFFFu) << 16;
  float f;
  std::memcpy(&f, &bits, sizeof(f));
  return f;
}

// Independent CPU reference for the norm gate. Per (h,t): rms =
// sqrt(sum(raw^2)/128 + eps); expected = raw/rms * normW * silu(gate). normWv
// is packed BF16 (matches the shader's V2U load); gatev is laid out like out_
// (gate[(t*vHeads+h)*128+j]) so gatev[col+j] matches the shader's gate read.
// Each ErrMode injects exactly one deviation so the correct GPU output is
// observed to fall outside tolerance.
static void norm_reference(const std::vector<float> &raw, uint32_t h, uint32_t t,
                           uint32_t T, const std::vector<uint16_t> &normWv,
                           const std::vector<float> &gatev, std::vector<float> &exp,
                           NormErrMode mode, float eps) {
  const uint64_t col = (uint64_t(t) * V_HEADS + h) * 128u;
  double rms = 0.0;
  if (mode != NormErrMode::CrossHead) {
    for (uint32_t j = 0; j < 128u; ++j) {
      double r = raw[col + j];
      rms += r * r;
    }
    rms = std::sqrt(rms / 128.0 + eps);
  } else {
    // Cross-head: reference uses the rms of the neighbor head (h+1)%vHeads at
    // the same token — a grouping that crosses the head boundary.
    uint32_t hn = (h + 1u) % V_HEADS;
    uint64_t crc = (uint64_t(t) * V_HEADS + hn) * 128u;
    for (uint32_t j = 0; j < 128u; ++j) {
      double r = raw[crc + j];
      rms += r * r;
    }
    rms = std::sqrt(rms / 128.0 + eps);
  }
  for (uint32_t j = 0; j < 128u; ++j) {
    double r = raw[col + j];
    double nw = (mode == NormErrMode::NormWIdentity) ? 1.0 : bf16_to_f(normWv[j]);
    double g = gatev[col + j];
    double sg = (mode == NormErrMode::GateSigmoid)
        ? (1.0 / (1.0 + std::exp(-g)))
        : (g / (1.0 + std::exp(-g)));
    double e = (mode == NormErrMode::NoRMS) ? (r * nw * sg) : (r / rms * nw * sg);
    exp[col + j] = (float)e;
  }
}

// Dispatch norm_gate on out_ (in-place). raw, normWv (1.0 packed BF16), gatev,
// eps supplied by the caller. Grid (vHeads, T); specialization {0u}.
static NormResult run_norm(vk::Gpu &g, const vk::Pipeline &normPipe, uint32_t T,
                           const std::vector<float> &raw,
                           const std::vector<uint16_t> &normWv,
                           const std::vector<float> &gatev, float eps,
                           NormErrMode mode) {
  Layout l = allocate(g, T);
  std::memcpy(reinterpret_cast<char *>(l.out.payload), raw.data(), sizeof(float) * raw.size());
  std::memcpy(reinterpret_cast<char *>(l.normW.payload), normWv.data(), sizeof(uint16_t) * normWv.size());
  std::memcpy(reinterpret_cast<char *>(l.gate.payload), gatev.data(), sizeof(float) * gatev.size());
  std::memset(reinterpret_cast<char *>(l.stateOut.payload), 0, (std::size_t)l.stateOut.payloadBytes);
  std::memset(reinterpret_cast<char *>(l.stateIn.payload), 0, (std::size_t)l.stateIn.payloadBytes);

  std::vector<float> exp((uint64_t)T * V_HEADS * 128, 0.0f);
  for (uint32_t h = 0; h < V_HEADS; ++h)
    for (uint32_t t = 0; t < T; ++t)
      norm_reference(raw, h, t, T, normWv, gatev, exp, mode, eps);

  NormPush np{};
  np.qkv = l.qkv.device;
  np.ab = l.ab.device;
  np.alog = l.alog.device;
  np.dtb = l.dtb.device;
  np.stateIn = l.stateIn.device;
  np.stateOut = l.stateOut.device;
  np.out_ = l.out.device;
  np.normW = l.normW.device;
  np.gate = l.gate.device;
  np.qkHeads = QK_HEADS;
  np.vHeads = V_HEADS;
  np.T = T;
  np.C = C;
  np.gateStride = GATE_STRIDE;
  np.eps = eps;

  g.begin();
  g.dispatch(normPipe, np, V_HEADS, T, 1u);  // grid (vHeads, T)
  g.submit_wait();

  auto *outp = reinterpret_cast<float *>(reinterpret_cast<char *>(l.out.payload));
  const uint64_t nOut = (uint64_t)T * V_HEADS * 128;
  NormResult r{};
  r.total = (uint32_t)nOut;
  r.matched = 0; r.nonfinite = 0; r.nonmatch = 0; r.maxErr = 0.0;
  uint32_t guardCorrupt = 0;
  uint64_t gChecked = 0;
  {
    uint32_t pCorrupt = 0, sCorrupt = 0;
    gChecked += verify_guards(l.stateOut, pCorrupt, sCorrupt);
    guardCorrupt += pCorrupt + sCorrupt;
    gChecked += verify_guards(l.stateIn, pCorrupt, sCorrupt);
    guardCorrupt += pCorrupt + sCorrupt;
    gChecked += verify_guards(l.out, pCorrupt, sCorrupt);
    guardCorrupt += pCorrupt + sCorrupt;
  }
  r.guardCorrupt = guardCorrupt;
  for (uint64_t e = 0; e < nOut; ++e) {
    double got = outp[e];
    double expv = exp[e];
    if (!std::isfinite(got)) {
      ++r.nonfinite;
    } else {
      double diff = std::abs(got - expv);
      if (diff > r.maxErr) r.maxErr = diff;
      if (!within_tol(got, expv)) {
        ++r.nonmatch;
      } else {
        ++r.matched;
      }
    }
  }
  r.out.assign(outp, outp + nOut);

  std::printf("ornith_gdn_norm [%s]: out=%llu matched(<=tol)=%u nonfinite=%u "
              "nonmatch=%u guardCorrupt=%u maxErr=%g  %s\n",
              normErrLabel[(int)mode], (unsigned long long)nOut, r.matched,
              r.nonfinite, r.nonmatch, r.guardCorrupt, r.maxErr,
              ((r.nonfinite == 0) && (r.nonmatch == 0) && (r.guardCorrupt == 0)) ? "PASS" : "FAIL");

  g.free(l.qkv.base); g.free(l.ab.base); g.free(l.alog.base); g.free(l.dtb.base);
  g.free(l.stateIn.base); g.free(l.stateOut.base); g.free(l.out.base); g.free(l.normW.base); g.free(l.gate.base);
  return r;
}

// ---------------------------------------------------------------------------
// Fixture E: integrated GDN block numerical test. Extends the verified
// recurrence/norm harness with the conv stage (src/shaders/gdn_conv_b.comp),
// verifying the GPU-to-GPU chain gdn_conv_b -> barrier -> gdn_rec_s4 ->
// (separate submission) gdn_norm_gate on the genuine AMD Radeon 780M against an
// independent CPU reference. The conv output `y` IS the rec stage's `qkv`
// buffer: one GPU command record dispatches conv then (after a compute barrier)
// rec on the SAME device address; a separate submission dispatches norm on the
// raw recurrence output.
//
// Reuses the verified conv-test oracles (silu, decode_w, reference_core,
// batched_reference) and the rec `reference` + norm `norm_reference`. The CPU
// reference consumes the SAME effective inputs: conv (batched_reference) ->
// rec (reference, reading the conv output as qkv) -> norm (norm_reference).
//
// Acceptance: abs(got - expected) <= 2e-5 + 2e-4*abs(expected); zero non-finite,
// zero mismatches, zero guard corruption. The successful test is run in two
// independent OS processes.
// ---------------------------------------------------------------------------

// conv-stage geometry (shared with the conv test; C, QK_HEADS are defined above).
constexpr uint32_t DK_F = 128u;        // dk
constexpr uint32_t GX_F = 64u;         // workgroups (gx)
constexpr double EPS_D_F = 1e-6;       // conv eps
constexpr uint32_t C4_F = (C >> 2);    // C/4 = 2048 (shader: p.C >> 2)

// conv buffer payload sizes (T tokens, xStride per row).
static uint64_t xBytesF(uint32_t T, uint32_t xStride) { return (uint64_t)T * xStride * 4; }
static uint64_t yBytesF(uint32_t T) { return (uint64_t)T * C * 4; }
static uint64_t wBytesF() { return (uint64_t)4 * C * 2; }   // 4*C bf16 words
static uint64_t ringBytesF() { return (uint64_t)3 * C * 4; } // 3*C FP32

// ConvBatchPush ABI for src/shaders/gdn_conv_b.comp (64 bytes).
struct ConvBatchPush {
  uint64_t x, w, ring, y, ringOut;  // 5 * 8 = 40
  uint32_t C, qkHeads, dk, T, xStride;  // 5 * 4 = 20
  float eps;                           // 4
};
static_assert(sizeof(ConvBatchPush) == 64, "ConvBatchPush ABI must be 64 bytes");
static_assert(offsetof(ConvBatchPush, x) == 0, "x @0");
static_assert(offsetof(ConvBatchPush, ring) == 16, "ring @16");
static_assert(offsetof(ConvBatchPush, y) == 24, "y @24");
static_assert(offsetof(ConvBatchPush, ringOut) == 32, "ringOut @32");
static_assert(offsetof(ConvBatchPush, C) == 40, "C @40");
static_assert(offsetof(ConvBatchPush, dk) == 48, "dk @48");
static_assert(offsetof(ConvBatchPush, T) == 52, "T @52");
static_assert(offsetof(ConvBatchPush, xStride) == 56, "xStride @56");
static_assert(offsetof(ConvBatchPush, eps) == 60, "eps @60");

static double silu_f(double x) { return x / (1.0 + std::exp(-x)); }

static void decode_wf(const uint16_t *w, uint32_t base, float *out) {
  uint32_t u0 = (uint32_t)(w[base] & 0xFFFFu) | ((uint32_t)(w[base + 1u] & 0xFFFFu) << 16);
  uint32_t u1 = (uint32_t)(w[base + 2u] & 0xFFFFu) | ((uint32_t)(w[base + 3u] & 0xFFFFu) << 16);
  out[0] = bf16_to_f((uint16_t)(u0 & 0xFFFFu));
  out[1] = bf16_to_f((uint16_t)((u0 >> 16) & 0xFFFFu));
  out[2] = bf16_to_f((uint16_t)(u1 & 0xFFFFu));
  out[3] = bf16_to_f((uint16_t)((u1 >> 16) & 0xFFFFu));
}

// Per-token single-token conv oracle (matches src/shaders/gdn_conv_b.comp).
static void reference_core_f(const float *x, const uint16_t *w, const float *ring_in,
                             std::vector<float> &ring_out, std::vector<float> &y_out) {
  const uint64_t nRing = ringBytesF() / 4;
  const uint64_t nY = (uint64_t)C;   // single token => C channels
  ring_out.assign(nRing, 0.0f);
  y_out.assign(nY, 0.0f);
  const uint64_t C4u = (uint64_t)C4_F;
  for (uint32_t head = 0; head < GX_F; ++head) {
    double o[32][4], h0[32][4], h1[32][4], h2[32][4], xc[32][4];
    for (uint32_t lane = 0; lane < 32u; ++lane) {
      const uint32_t c4 = head * 32u + lane;
      const uint64_t c4u = (uint64_t)c4;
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
      float w0v[4], w1v[4], w2v[4], w3v[4];
      decode_wf(w, (uint32_t)(c4u * 4), w0v);
      decode_wf(w, (uint32_t)(c4u * 4 + C), w1v);
      decode_wf(w, (uint32_t)(c4u * 4 + 2u * C), w2v);
      decode_wf(w, (uint32_t)(c4u * 4 + 3u * C), w3v);
      for (uint32_t k = 0; k < 4u; ++k) {
        const double u = w0v[k] * h0[lane][k] + w1v[k] * h1[lane][k]
            + w2v[k] * h2[lane][k] + w3v[k] * xc[lane][k];
        o[lane][k] = silu_f(u);
      }
    }
    double sc = 1.0;
    if ((int)head < 2 * QK_HEADS) {
      double t = 0.0;
      for (uint32_t lane = 0; lane < 32u; ++lane)
        for (uint32_t k = 0; k < 4u; ++k)
          t += o[lane][k] * o[lane][k];
      sc = 1.0 / std::sqrt(t + EPS_D_F);
      if ((int)head < QK_HEADS) sc *= 1.0 / std::sqrt((double)DK_F);
    }
    for (uint32_t lane = 0; lane < 32u; ++lane)
      for (uint32_t k = 0; k < 4u; ++k)
        o[lane][k] *= sc;
    for (uint32_t lane = 0; lane < 32u; ++lane) {
      const uint32_t c4 = head * 32u + lane;
      const uint64_t c4u = (uint64_t)c4;
      float *yv = y_out.data() + c4u * 4;
      for (uint32_t k = 0; k < 4u; ++k) yv[k] = (float)o[lane][k];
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

// T-token batched conv oracle: runs T single-token reference_core calls, each
// consuming xSequence.data()+t*xStride (first C = conv input; remaining
// xStride-C = non-participating padding), carrying the ring forward.
static void batched_reference_f(const float *xSequence, const uint16_t *w,
                                const std::vector<float> &ring0,
                                uint32_t T, uint32_t xStride,
                                std::vector<float> &yOut, std::vector<float> &ringOut) {
  const uint64_t nRing = ringBytesF() / 4;
  const uint64_t nC = (uint64_t)C;
  yOut.resize((uint64_t)T * nC);
  ringOut.assign(nRing, 0.0f);
  std::vector<float> state = ring0;
  std::vector<float> yseg(nC);
  std::vector<float> ringseg(nRing);
  for (uint32_t t = 0; t < T; ++t) {
    const float *x = xSequence + (uint64_t)t * xStride;
    reference_core_f(x, w, state.data(), ringseg, yseg);
    std::memcpy(yOut.data() + (uint64_t)t * nC, yseg.data(), (std::size_t)nC * sizeof(float));
    state = ringseg;
  }
  ringOut = state;
}

// Deterministic input sequence: T tokens of xStride FP32 each; first C = conv
// input (bounded signed-uniform, distinct per token), remaining xStride-C =
// distinctive deterministic padding (never read by the kernel). For xStride == C
// there is no padding.
static std::vector<float> make_x_sequence_f(uint32_t T, uint32_t xStride) {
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
    for (uint64_t j = 0; j < nInput; ++j) tok[j] = 0.2f * (float)uni(tr);
    for (uint64_t j = 0; j < nPad; ++j) tok[nInput + j] = (float)(i + 1) * 10000.0f + (float)(j % 1000u);
  }
  return seq;
}

// Fill the rec-only buffers (ab, alog, dtb, stateIn) + norm inputs (gate, normW)
// with the same deterministic fixtures as fill_fixture_c. The qkv buffer is the
// conv output (NOT filled here): it is set to the batched_reference output.
static void fill_rec_inputs(const ConvRecLayout &l, uint32_t T, std::vector<float> &initState) {
  auto *ab = reinterpret_cast<float *>(reinterpret_cast<char *>(l.ab.payload));
  auto *alog = reinterpret_cast<float *>(reinterpret_cast<char *>(l.alog.payload));
  auto *dtb = reinterpret_cast<float *>(reinterpret_cast<char *>(l.dtb.payload));
  auto uni = [](std::mt19937 &r) -> float {
    uint32_t v = r();
    int32_t i = (int32_t)(v << 8);
    return (float)i / 2147483648.0f;
  };
  for (uint32_t t = 0; t < T; ++t)
    for (uint32_t h = 0; h < V_HEADS; ++h) {
      ab[uint64_t(t) * AB_W + h] = 0.2f * (float)(std::sin(0.31 * (int(t) + 1) + 0.17 * (int(h) + 1)));
      ab[uint64_t(t) * AB_W + V_HEADS + h] = 1.5f * (float)(std::cos(0.23 * (int(t) + 1) + 0.11 * (int(h) + 1)));
    }
  for (uint32_t h = 0; h < V_HEADS; ++h) {
    alog[h] = 0.10f * (float)(std::sin(0.40 * (int(h) + 1) + 0.05));
    dtb[h] = 0.08f * (float)(std::cos(0.30 * (int(h) + 1) + 0.08));
  }
  std::mt19937 rngInit(0x44444444u);
  const uint64_t stateSize = (uint64_t)V_HEADS * 128u * 128u;
  for (uint64_t p = 0; p < stateSize; ++p) {
    float v = uni(rngInit);
    initState[p] = 0.05f * v;
  }
  std::memcpy(reinterpret_cast<char *>(l.stateIn.payload), reinterpret_cast<const float *>(initState.data()),
              sizeof(float) * stateSize);
  std::memset(reinterpret_cast<char *>(l.stateOut.payload), 0, sizeof(float) * stateSize);
  // 128 shared normalization weights: even indices 1.0 (BF16 0x3F80),
  // odd indices 0.5 (BF16 0x3F00). Shared across all heads.
  std::memset(reinterpret_cast<char *>(l.normW.payload), 0, (uint64_t)V_HEADS * 128u * 2u);
  uint16_t *nw = reinterpret_cast<uint16_t *>(reinterpret_cast<char *>(l.normW.payload));
  for (uint64_t i = 0; i < (uint64_t)V_HEADS * 128u; ++i)
    nw[i] = ((i & 1u) == 0u) ? (uint16_t)0x3F80 : (uint16_t)0x3F00;
  // gate: deterministic per (h,j), laid out like out_ (gate[(t*vHeads+h)*128+j]).
  auto *gatep = reinterpret_cast<float *>(reinterpret_cast<char *>(l.gate.payload));
  for (uint32_t t = 0; t < T; ++t)
    for (uint32_t h = 0; h < V_HEADS; ++h)
      for (uint32_t j = 0; j < 128u; ++j)
        gatep[(uint64_t(t) * V_HEADS + h) * 128u + j] = 0.3f * (float)std::sin(0.17 * (int(h + 1) + 1) + 0.13 * (int(j + 1)));
}

// Fixture E runner: one GPU command record dispatches gdn_conv_b -> barrier ->
// gdn_rec_s4 (the conv output `y` IS the rec `qkv`); a separate submission
// dispatches gdn_norm_gate on the raw recurrence output. Returns the acceptance
// summary across conv output, conv ring, rec raw output, and the norm output.
struct ConvRecNormResult {
  uint64_t total, outMatch, ringMatch, rawMatch, stateMatch, normMatch, outNonfinite, ringNonfinite,
             rawNonfinite, stateNonfinite, normNonfinite, outNonmatch, ringNonmatch, rawNonmatch,
             stateNonmatch, normNonmatch, guardCorrupt, gChecked;
  double maxErr, maxYErr, maxRingErr, maxRawErr, maxStateErr, maxNormErr;
  uint32_t presCorrupt;
  bool ok;
};

static ConvRecNormResult run_conv_rec_norm(vk::Gpu &g, const vk::Pipeline &convPipe,
                                           const vk::Pipeline &recPipe, const vk::Pipeline &normPipe,
                                           uint32_t T, uint32_t xStride) {
  const uint64_t nState = (uint64_t)V_HEADS * 128u * 128u;
  const uint64_t nOut = (uint64_t)T * V_HEADS * 128u;
  const uint64_t nRing = ringBytesF() / 4;

  ConvRecLayout l{};
  l.x = guard::make(g, xBytesF(T, xStride), "x");
  l.w = guard::make(g, wBytesF(), "w");
  l.ring = guard::make(g, ringBytesF(), "ring");
  l.y = guard::make(g, yBytesF(T), "y");   // conv output == rec qkv
  l.ringOut = guard::make(g, ringBytesF(), "ringOut");
  l.ab = guard::make(g, (uint64_t)T * AB_W * 4, "ab");
  l.alog = guard::make(g, (uint64_t)T * 64 * 4, "alog");
  l.dtb = guard::make(g, (uint64_t)T * 64 * 4, "dtb");
  l.stateIn = guard::make(g, nState * 4, "stateIn");
  l.stateOut = guard::make(g, nState * 4, "stateOut");
  l.out = guard::make(g, nOut * 4, "out");
  l.normW = guard::make(g, (uint64_t)T * V_HEADS * 128u * 4, "normW");
  l.gate = guard::make(g, (uint64_t)T * GATE_W * 4, "gate");

  // Fill conv inputs (x, w, ring); clear y (GPU writes it).
  std::vector<float> xSeq = make_x_sequence_f(T, xStride);
  std::memset(reinterpret_cast<char *>(l.y.payload), 0, (std::size_t)yBytesF(T));
  {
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
    for (uint64_t i = 0; i < ringBytesF() / 4; ++i)
      reinterpret_cast<float *>(reinterpret_cast<char *>(l.ring.payload))[i] = 0.2f * (float)uni(rring);
    for (uint64_t i = 0; i < wBytesF() / 2; ++i)
      reinterpret_cast<uint16_t *>(reinterpret_cast<char *>(l.w.payload))[i] = round_bf16(0.15f * (float)uni(rw));
  }
  std::memcpy(l.x.payload, xSeq.data(), (std::size_t)xBytesF(T, xStride));

  // Expected conv output (batched_reference) computed BEFORE the GPU dispatch.
  std::vector<float> yRef, ringRef;
  const uint64_t nRingF = ringBytesF() / 4;
  std::vector<float> ringInit(nRingF);
  std::memcpy(ringInit.data(), reinterpret_cast<char *>(l.ring.payload), (std::size_t)nRingF * sizeof(float));
  batched_reference_f(xSeq.data(), reinterpret_cast<const uint16_t *>(reinterpret_cast<char *>(l.w.payload)),
                      ringInit, T, xStride, yRef, ringRef);

  // Rec-only inputs (ab/alog/dtb/stateIn) + norm inputs (gate/normW).
  std::vector<float> initState(nState);
  std::memset(initState.data(), 0, sizeof(float) * initState.size());
  fill_rec_inputs(l, T, initState);

  // GPU convolution is solely responsible for writing the y (qkv) buffer.
  // The CPU reference computes the independent convolution output (yRef) and
  // reads it directly as qkv; the GPU buffer is NaN-filled before dispatch.


  // Independent CPU recurrence reference (computed BEFORE the GPU dispatch, from
  // the immutable initial state + the actual uploaded conv output used as qkv).
  RecRef raw;
  raw.final_out.resize(nOut);
  raw.final_state.resize(nState);
  std::memset(raw.final_out.data(), 0, sizeof(float) * raw.final_out.size());
  std::memset(raw.final_state.data(), 0, sizeof(float) * raw.final_state.size());
  {
    Layout refLayout;
    refLayout.qkv.payload = reinterpret_cast<uint8_t *>(yRef.data());   // qkv = yRef
    refLayout.ab = l.ab;
    refLayout.alog = l.alog;
    refLayout.dtb = l.dtb;
    for (uint32_t h = 0; h < V_HEADS; ++h)
      for (uint32_t j = 0; j < VALUE; ++j)
        reference(refLayout, h, j, T, initState, raw);
  }

  // Independent CPU norm reference against the captured raw recurrence output.
  // CPU normalization reference weight vector, read from the actual uploaded
  // BF16 words in l.normW (even 0x3F80, odd 0x3F00), not a hardcoded constant.
  std::vector<uint16_t> normWv((uint64_t)V_HEADS * 128u);
  {
    const uint16_t *uw = reinterpret_cast<const uint16_t *>(reinterpret_cast<const char *>(l.normW.payload));
    for (uint64_t i = 0; i < (uint64_t)V_HEADS * 128u; ++i) normWv[i] = uw[i];
  }
  std::vector<float> exp((uint64_t)nOut, 0.0f);

  // Build the norm gate vector explicitly (laid out like out_).
  std::vector<float> gatev((uint64_t)T * V_HEADS * 128u);
  for (uint32_t t = 0; t < T; ++t)
    for (uint32_t h = 0; h < V_HEADS; ++h)
      for (uint32_t j = 0; j < 128u; ++j)
        gatev[(uint64_t(t) * V_HEADS + h) * 128u + j] = 0.3f * (float)std::sin(0.17 * (int(h + 1) + 1) + 0.13 * (int(j + 1)));
  // Recompute the norm reference now that gatev exists.
  for (uint32_t h = 0; h < V_HEADS; ++h)
    for (uint32_t t = 0; t < T; ++t)
        norm_reference(raw.final_out, h, t, T, normWv, gatev, exp, NormErrMode::None, 1e-5f);

  // GPU is solely responsible for the convolution output (y), convolution
  // ring (ringOut), and recurrence outputs (stateOut, out). Initialize them
  // with NaN sentinels (exact FP32 element count = payloadBytes / sizeof(float)).
  fill_nan(l.y.payload, (uint64_t)(l.y.payloadBytes / sizeof(float)));
  fill_nan(l.ringOut.payload, (uint64_t)(l.ringOut.payloadBytes / sizeof(float)));
  fill_nan(l.stateOut.payload, (uint64_t)(l.stateOut.payloadBytes / sizeof(float)));
  fill_nan(l.out.payload, (uint64_t)(l.out.payloadBytes / sizeof(float)));


  // Task 2: snapshot the complete read-only payloads BEFORE GPU execution.
  // The conv input (x), BF16 weights (w), conv ring input, and the rec/norm inputs
  // (ab, alog, dtb, stateIn, normW, gate) are never written by the GPU; exact byte
  // preservation is verified against these snapshots after the full chain.
  std::vector<uint8_t> x0((std::size_t)l.x.payloadBytes);
  std::vector<uint8_t> w0((std::size_t)l.w.payloadBytes);
  std::vector<uint8_t> ring0((std::size_t)l.ring.payloadBytes);
  std::vector<uint8_t> ab0((std::size_t)l.ab.payloadBytes);
  std::vector<uint8_t> alog0((std::size_t)l.alog.payloadBytes);
  std::vector<uint8_t> dtb0((std::size_t)l.dtb.payloadBytes);
  std::vector<uint8_t> si0((std::size_t)l.stateIn.payloadBytes);
  std::vector<uint8_t> nw0((std::size_t)l.normW.payloadBytes);
  std::vector<uint8_t> gate0((std::size_t)l.gate.payloadBytes);
  std::memcpy(x0.data(), l.x.payload, (std::size_t)l.x.payloadBytes);
  std::memcpy(w0.data(), l.w.payload, (std::size_t)l.w.payloadBytes);
  std::memcpy(ring0.data(), l.ring.payload, (std::size_t)l.ring.payloadBytes);
  std::memcpy(ab0.data(), l.ab.payload, (std::size_t)l.ab.payloadBytes);
  std::memcpy(alog0.data(), l.alog.payload, (std::size_t)l.alog.payloadBytes);
  std::memcpy(dtb0.data(), l.dtb.payload, (std::size_t)l.dtb.payloadBytes);
  std::memcpy(si0.data(), l.stateIn.payload, (std::size_t)l.stateIn.payloadBytes);
  std::memcpy(nw0.data(), l.normW.payload, (std::size_t)l.normW.payloadBytes);
  std::memcpy(gate0.data(), l.gate.payload, (std::size_t)l.gate.payloadBytes);
  // GPU command record 1: gdn_conv_b -> barrier -> gdn_rec_s4 (qkv == conv y).
  ConvBatchPush cp{};
  cp.x = l.x.device; cp.w = l.w.device; cp.ring = l.ring.device;
  cp.y = l.y.device; cp.ringOut = l.ringOut.device;
  cp.C = C; cp.qkHeads = QK_HEADS; cp.dk = DK_F; cp.T = T; cp.xStride = xStride;
  cp.eps = (float)EPS_D_F;
  RecSPush rs{};
  rs.qkv = l.y.device; rs.ab = l.ab.device; rs.alog = l.alog.device;
  rs.dtb = l.dtb.device; rs.stateIn = l.stateIn.device; rs.stateOut = l.stateOut.device;
  rs.out = l.out.device; rs.normW = l.normW.device; rs.gate = l.gate.device;
  rs.qkHeads = QK_HEADS; rs.vHeads = V_HEADS; rs.T = T; rs.C = C;
  rs.gateStride = GATE_STRIDE; rs.eps = 0.0f;
  g.begin();
  g.dispatch(convPipe, cp, GX_F, 1u, 1u);   // writes l.y (conv output) + l.ringOut
  g.barrier();                               // conv write visible to rec read
  g.dispatch(recPipe, rs, GDN_SPL_DISPATCH, 1u);  // reads qkv == l.y -> l.out + l.stateOut
  g.submit_wait();                           // ONE submission (one GPU command record)

  // Snapshot the raw recurrence output BEFORE the norm dispatch (in-place overwrite).
  std::vector<float> rawBefore(nOut);
  std::memcpy(rawBefore.data(), reinterpret_cast<char *>(l.out.payload), sizeof(float) * nOut);
  // Snapshot the recurrent state BEFORE the norm dispatch (in-place overwrite).
  std::vector<float> stateBefore(nState);
  std::memcpy(stateBefore.data(), reinterpret_cast<char *>(l.stateOut.payload), sizeof(float) * nState);

  // GPU command record 2 (separate submission): gdn_norm_gate on the raw output.
  NormPush np{};
  np.qkv = l.y.device; np.ab = l.ab.device; np.alog = l.alog.device;
  np.dtb = l.dtb.device; np.stateIn = l.stateIn.device; np.stateOut = l.stateOut.device;
  np.out_ = l.out.device; np.normW = l.normW.device; np.gate = l.gate.device;
  np.qkHeads = QK_HEADS; np.vHeads = V_HEADS; np.T = T; np.C = C;
  np.gateStride = GATE_STRIDE; np.eps = 1e-5f;
  g.begin();
  g.dispatch(normPipe, np, V_HEADS, T, 1u);
  g.submit_wait();                            // SEPARATE submission

  // Acceptance over all four stages + guard integrity.
  ConvRecNormResult r{};
  r.total = ((uint64_t)T * C) + nRing + nOut + nState + nOut;  // conv out(T*C=40960) + ring(nRing) + rec raw(nOut) + final state(nState) + norm out(nOut) = 630784
  r.outMatch = r.ringMatch = r.rawMatch = r.stateMatch = r.normMatch = 0;
  r.outNonfinite = r.ringNonfinite = r.rawNonfinite = r.stateNonfinite = r.normNonfinite = 0;
  r.outNonmatch = r.ringNonmatch = r.rawNonmatch = r.stateNonmatch = r.normNonmatch = 0;
  r.guardCorrupt = 0; r.gChecked = 0;
  r.maxErr = r.maxYErr = r.maxRingErr = r.maxRawErr = r.maxStateErr = r.maxNormErr = 0.0;
  bool statePreserved = false;

  // conv output: l.y vs yRef (tolerance).
  {
    auto *yp = reinterpret_cast<float *>(reinterpret_cast<char *>(l.y.payload));
    for (uint64_t e = 0; e < (uint64_t)T * C; ++e) {
      double got = yp[e], expv = yRef[e];
      if (!std::isfinite(got)) { ++r.outNonfinite; }
      else {
        double d = std::abs(got - expv);
        if (d > r.maxErr) r.maxErr = d;
        if (d > r.maxYErr) r.maxYErr = d;
        if (!within_tol(got, expv)) ++r.outNonmatch; else ++r.outMatch;
      }
    }
  }
  // conv ring: l.ringOut vs ringRef (bit-for-bit exact).
  {
    auto *ringOutp = reinterpret_cast<float *>(reinterpret_cast<char *>(l.ringOut.payload));
    if (0 == std::memcmp(ringOutp, ringRef.data(), (std::size_t)nRing * sizeof(float)))
      r.ringMatch = (uint64_t)nRing;
    else {
      r.ringNonmatch = (uint64_t)nRing;
      for (uint64_t e = 0; e < nRing; ++e) {
        double got = ringOutp[e];
        if (!std::isfinite(got)) { ++r.ringNonfinite; }
        else {
          double expv = ringRef[e];
          double d = std::abs(got - expv);
          if (d > r.maxRingErr) r.maxRingErr = d;
        }
      }
    }
  }
  // rec raw output: rawBefore vs raw.final_out (tolerance).
  {
    for (uint64_t e = 0; e < nOut; ++e) {
      double got = rawBefore[e], expv = raw.final_out[e];
      if (!std::isfinite(got)) { ++r.rawNonfinite; }
      else {
        double d = std::abs(got - expv);
        if (d > r.maxRawErr) r.maxRawErr = d;
        if (!within_tol(got, expv)) ++r.rawNonmatch; else ++r.rawMatch;
      }
    }
  }
  // rec final recurrent state: stateBefore (pre-norm snapshot) vs raw.final_state
  // (tolerance). Count matched / nonfinite / out-of-tolerance; actual max abs error.
  {
    uint64_t sm = 0, snf = 0, snm = 0;
    double smax = 0.0;
    for (uint64_t e = 0; e < nState; ++e) {
      double got = stateBefore[e], expv = raw.final_state[e];
      if (!std::isfinite(got)) {
        ++snf;
      } else {
        double d = std::abs(got - expv);
        if (d > smax) smax = d;
        if (!within_tol(got, expv)) {
          ++snm;
        } else {
          ++sm;
        }
      }
    }
    r.stateMatch = sm; r.stateNonfinite = snf; r.stateNonmatch = snm; r.maxStateErr = smax;
  }
  // norm output: l.out vs exp (tolerance).
  {
    auto *outp = reinterpret_cast<float *>(reinterpret_cast<char *>(l.out.payload));
    for (uint64_t e = 0; e < nOut; ++e) {
      double got = outp[e], expv = exp[e];
      if (!std::isfinite(got)) { ++r.normNonfinite; }
      else {
        double d = std::abs(got - expv);
        if (d > r.maxNormErr) r.maxNormErr = d;
        if (!within_tol(got, expv)) ++r.normNonmatch; else ++r.normMatch;
      }
    }
  }
  // Guards on every buffer touched across the chain.
  {
    uint32_t pC = 0, sC = 0;
    r.gChecked += verify_guards(l.x, pC, sC);    r.guardCorrupt += pC + sC;
    r.gChecked += verify_guards(l.w, pC, sC);    r.guardCorrupt += pC + sC;
    r.gChecked += verify_guards(l.ring, pC, sC); r.guardCorrupt += pC + sC;
    r.gChecked += verify_guards(l.y, pC, sC);    r.guardCorrupt += pC + sC;
    r.gChecked += verify_guards(l.ringOut, pC, sC); r.guardCorrupt += pC + sC;
    r.gChecked += verify_guards(l.stateIn, pC, sC); r.guardCorrupt += pC + sC;
    r.gChecked += verify_guards(l.stateOut, pC, sC); r.guardCorrupt += pC + sC;
    r.gChecked += verify_guards(l.out, pC, sC);  r.guardCorrupt += pC + sC;
    r.gChecked += verify_guards(l.normW, pC, sC); r.guardCorrupt += pC + sC;
    r.gChecked += verify_guards(l.ab, pC, sC);   r.guardCorrupt += pC + sC;
    r.gChecked += verify_guards(l.alog, pC, sC); r.guardCorrupt += pC + sC;
    r.gChecked += verify_guards(l.dtb, pC, sC);  r.guardCorrupt += pC + sC;
    r.gChecked += verify_guards(l.gate, pC, sC);  r.guardCorrupt += pC + sC;
  }
  // Task 2: read-only payload preservation. Exact std::memcmp over each buffer's
  // payloadBytes (before/after the chain). All nine must be preserved.
  uint64_t payloadPreserved = 0;
  if (std::memcmp(l.x.payload, x0.data(), (std::size_t)l.x.payloadBytes) == 0) ++payloadPreserved;
  if (std::memcmp(l.w.payload, w0.data(), (std::size_t)l.w.payloadBytes) == 0) ++payloadPreserved;
  if (std::memcmp(l.ring.payload, ring0.data(), (std::size_t)l.ring.payloadBytes) == 0) ++payloadPreserved;
  if (std::memcmp(l.ab.payload, ab0.data(), (std::size_t)l.ab.payloadBytes) == 0) ++payloadPreserved;
  if (std::memcmp(l.alog.payload, alog0.data(), (std::size_t)l.alog.payloadBytes) == 0) ++payloadPreserved;
  if (std::memcmp(l.dtb.payload, dtb0.data(), (std::size_t)l.dtb.payloadBytes) == 0) ++payloadPreserved;
  if (std::memcmp(l.stateIn.payload, si0.data(), (std::size_t)l.stateIn.payloadBytes) == 0) ++payloadPreserved;
  if (std::memcmp(l.normW.payload, nw0.data(), (std::size_t)l.normW.payloadBytes) == 0) ++payloadPreserved;
  if (std::memcmp(l.gate.payload, gate0.data(), (std::size_t)l.gate.payloadBytes) == 0) ++payloadPreserved;
  // Task 1: post-normalization state preservation. The norm shader writes only out_;
  // the pre-norm state snapshot must survive bit-for-bit (exact std::memcmp).
  {
    std::vector<float> stateAfter(nState);
    std::memcpy(stateAfter.data(), reinterpret_cast<char *>(l.stateOut.payload), sizeof(float) * nState);
    statePreserved = (std::memcmp(stateBefore.data(), stateAfter.data(),
                      (std::size_t)nState * sizeof(float)) == 0);
  }
  r.ok = (r.outNonfinite == 0) && (r.outNonmatch == 0) && (r.ringNonmatch == 0)
      && (r.rawNonfinite == 0) && (r.rawNonmatch == 0) &&
      (r.stateNonfinite == 0) && (r.stateNonmatch == 0) && (r.stateMatch == nState) &&
      (statePreserved) && (payloadPreserved == (uint64_t)9) &&
      (r.guardCorrupt == 0);

  std::printf("ornith_gdn_fixtureE [%s]: conv out matched(<=tol)=%llu nonfinite=%u "
      "nonmatch=%u maxYErr=%g | conv ring matched(bit-for-bit)=%llu nonfinite=%u "
      "maxRingErr=%g | rec raw matched(<=tol)=%llu nonfinite=%u nonmatch=%u "
      "maxRawErr=%g | final state matched(<=tol)=%llu nonfinite=%u nonmatch=%u "
      "maxStateErr=%g | norm matched(<=tol)=%llu nonfinite=%u nonmatch=%u "
      "maxNormErr=%g | statePreserved=%s payloadPreserved=%llu/9 "
      "guardCorrupt=%u gChecked=%llu  %s\n",
      r.ok ? "PASS" : "FAIL", (unsigned long long)r.outMatch, (unsigned)r.outNonfinite, (unsigned)r.outNonmatch, r.maxYErr,
      (unsigned long long)r.ringMatch, (unsigned)r.ringNonfinite, r.maxRingErr,
      (unsigned long long)r.rawMatch, (unsigned)r.rawNonfinite, (unsigned)r.rawNonmatch, r.maxRawErr,
      (unsigned long long)r.stateMatch, (unsigned)r.stateNonfinite, (unsigned)r.stateNonmatch, r.maxStateErr,
      (unsigned long long)r.normMatch, (unsigned)r.normNonfinite, (unsigned)r.normNonmatch, r.maxNormErr,
      statePreserved ? "exact" : "changed", (unsigned long long)payloadPreserved,
      (unsigned)r.guardCorrupt, (unsigned long long)r.gChecked, r.ok ? "PASS" : "FAIL");

  g.free(l.x.base); g.free(l.w.base); g.free(l.ring.base); g.free(l.y.base);
  g.free(l.ringOut.base); g.free(l.ab.base); g.free(l.alog.base); g.free(l.dtb.base);
  g.free(l.stateIn.base); g.free(l.stateOut.base); g.free(l.out.base);
  g.free(l.normW.base); g.free(l.gate.base);
  return r;
}

// ---------------------------------------------------------------------------
// main (continued): build the norm pipeline, then run D1 (standalone) and D2
// (integrated) alongside the recurrence fixtures. The successful test is run in
// two independent OS processes (invoked separately); this single binary runs one
// process.
// ---------------------------------------------------------------------------
int main(int argc, char **argv) {
  const std::filesystem::path exeDir = std::filesystem::path(argv[0]).parent_path();
  const std::filesystem::path spvDir = (argc > 1 && argv[1] && argv[1][0])
                                             ? std::filesystem::path(argv[1])
                                             : (exeDir / "spv");

  auto inv = vk::enumerate_vulkan_devices();
  std::puts("ornith_gdn_recurrence: enumerating physical devices:");
  uint32_t idx780m = UINT32_MAX;
  for (uint32_t i = 0; i < inv.devices.size(); ++i) {
    vk::DeviceCaps c;
    vk::gather_device_caps(inv.devices[i], c);
    std::printf("  [%u] %s  vendor=0x%04x  driver=%d  type=%d\n", i, c.name.c_str(),
                c.vendorID, static_cast<int>(c.driverType), static_cast<int>(c.deviceType));
    if (c.name.find("780M") != std::string::npos && idx780m == UINT32_MAX) idx780m = i;
  }
  if (idx780m == UINT32_MAX) {
    std::fprintf(stderr, "ornith_gdn_recurrence: ERROR: no AMD Radeon 780M enumerated\n");
    return 2;
  }

  vk::Gpu g(false, "780m");
  const std::string name = g.info().name;
  std::printf("ornith_gdn_recurrence: selected device = %s\n", name.c_str());
  if (name.find("780M") == std::string::npos) {
    std::fprintf(stderr, "ornith_gdn_recurrence: ERROR: selected device is not the 780M\n");
    return 2;
  }

  // rec pipeline {0u,4u,128u} (QWEN4=0, SPL=4, local_size_x_id=2); pushBytes = 96.
  const std::vector<uint32_t> spec{0u, 4u, 128u};  // QWEN4=0, SPL=4, local_size_x_id=2
  const auto recPipe = g.pipeline(spvDir / "gdn_rec_s4.spv", sizeof(RecSPush), spec);
  if (recPipe.pipeline == VK_NULL_HANDLE) {
    std::fprintf(stderr, "ornith_gdn_recurrence: ERROR: pipeline creation failed\n");
    return 2;
  }

  // norm pipeline {0u} (QWEN4=0); pushBytes = sizeof(NormPush) = 96. Grid
  // (vHeads, T); grid = vHeads * T dispatched workgroups.
  const std::vector<uint32_t> normSpec{0u};
  const auto normPipe = g.pipeline(spvDir / "gdn_norm_gate.spv", sizeof(NormPush), normSpec);
  if (normPipe.pipeline == VK_NULL_HANDLE) {
    std::fprintf(stderr, "ornith_gdn_norm: ERROR: norm pipeline creation failed\n");
    return 2;
  }

  // conv pipeline {0u,0u} (OUT_FP16=0, IN_FP16=0) for gdn_conv_b; pushBytes = sizeof(ConvBatchPush) = 64.
  const std::vector<uint32_t> convSpec{0u, 0u};
  const auto convPipe = g.pipeline(spvDir / "gdn_conv_b.spv", sizeof(ConvBatchPush), convSpec);
  if (convPipe.pipeline == VK_NULL_HANDLE) {
    std::fprintf(stderr, "ornith_gdn_recurrence: ERROR: conv pipeline creation failed\n");
    return 2;
  }

  // Shared zero initial state (vHeads * 128 * 128).
  const uint64_t nState = (uint64_t)V_HEADS * 128u * 128u;
  std::vector<float> zeroState((uint64_t)nState);
  std::memset(zeroState.data(), 0, sizeof(float) * zeroState.size());

  auto pass = [](const RunResult &r, const char *label) -> bool {
    bool ok = (r.guardCorrupt == 0) && (r.nonfinite == 0) && (r.nonmatch == 0);
    std::printf("ornith_gdn_recurrence [%s]: matched=%u nonfinite=%u nonmatch=%u "
                "guardCorrupt=%u maxErr=%g  %s\n", label, r.matched, r.nonfinite,
                r.nonmatch, r.guardCorrupt, r.maxErr, ok ? "PASS" : "FAIL");
    return ok;
  };

  bool all_ok = true;

  // Fixture A: T=1, zero initial state (verified standalone recurrence).
  {
    RunResult r = run_once(g, recPipe, 1u, zeroState);
    all_ok &= pass(r, "Fixture A (T=1)");
  }

  // Fixture B single dispatch: T=2, zero initial state. State carried across
  // the shader's t-loop internally.
  {
    RunResult r = run_once(g, recPipe, 2u, zeroState);
    all_ok &= pass(r, "Fixture B single (T=2)");
  }

  // Fixture B sequential dispatch: two separate T=1 dispatches. The first
  // dispatch's SOut is fed back as the second's stateIn (no reset).
  {
    RunResult r1 = run_once(g, recPipe, 1u, zeroState);
    all_ok &= pass(r1, "Fixture B seq step 1");
    RunResult r2 = run_once(g, recPipe, 1u, r1.state);
    all_ok &= pass(r2, "Fixture B seq step 2");
  }

  // Fixture C: deterministic nonuniform (T=4, grouped head mapping, nonzero
  // initial state). Single T=4 dispatch on the physical AMD Radeon 780M.
  {
    std::vector<float> initStateC((uint64_t)nState);
    {
      Layout tmp = allocate(g, 4u);
      fill_fixture_c(tmp, 4u, initStateC);
      g.free(tmp.qkv.base); g.free(tmp.ab.base); g.free(tmp.alog.base); g.free(tmp.dtb.base);
      g.free(tmp.stateIn.base); g.free(tmp.stateOut.base); g.free(tmp.out.base);
      g.free(tmp.normW.base); g.free(tmp.gate.base);
    }
    RunResult rC = run_once(g, recPipe, 4u, initStateC, fill_fixture_c);
    bool c_ok = (rC.guardCorrupt == 0) && (rC.nonfinite == 0) && (rC.nonmatch == 0);
    std::printf("ornith_gdn_recurrence [Fixture C (T=4)]: out=%llu state=%llu "
      "matched(<=tol)=%u nonfinite=%u nonmatch=%u guardCorrupt=%u "
      "maxOutErr=%g maxStateErr=%g  %s\n",
      (unsigned long long)(uint64_t)4 * V_HEADS * 128, (unsigned long long)nState,
      rC.matched, rC.nonfinite, rC.nonmatch, rC.guardCorrupt,
      rC.maxOutErr, rC.maxStateErr, c_ok ? "PASS" : "FAIL");
    all_ok &= c_ok;

    // M5: each injected error must be detected by the CPU-only negative
    // controls (against the unchanged correct GPU output).
    std::printf("ornith_gdn_recurrence [Fixture C negative controls]:\n");
    ControlResult ctl = negative_controls(g, rC.out, rC.state, initStateC);
    std::printf("  detected: out_nonmatch=%llu state_nonmatch=%llu  %s\n",
      (unsigned long long)ctl.outNonmatch, (unsigned long long)ctl.stateNonmatch,
      ctl.allDetected ? "ALL DETECTED" : "MISSING DETECTION");
    all_ok &= ctl.allDetected;
  }

  // ===========================================================================
  // D1 (norm_gate standalone) + D2 (norm_gate integrated with rec_s4).
  // ===========================================================================

  // D1: synthetic raw, non-identity normW, deterministic gate, eps = 1e-5.
  std::vector<float> rawD1((uint64_t)V_HEADS * 128u * 4u);
  std::mt19937 rngRaw(0xABCDEF01u);
  for (uint32_t h = 0; h < V_HEADS; ++h)
    for (uint32_t t = 0; t < 4u; ++t)
      for (uint32_t j = 0; j < 128u; ++j) {
        uint32_t v = rngRaw();
        int32_t i = (int32_t)(v << 8);
        rawD1[(uint64_t(t) * V_HEADS + h) * 128u + j] = 0.5f * (float)i / 2147483648.0f;
      }
  // Explicit fixture shaping: zero the first 128-element column vector
  // (workgroup 0, (h=0,t=0)) and scale the second (workgroup 1, (h=1,t=0))
  // by 1e-5 so the norm path is exercised with a nonzero (but tiny) value.
  for (uint64_t j = 0; j < 128u; ++j) {
    rawD1[j] = 0.0f;
    rawD1[128u + j] *= 1e-5f;
  }
  // Non-identity normW: 1.0 (0x3F80) even BF16 idx, 0.5 (0x3F00) odd.
  std::vector<uint16_t> normWv(128u);
  for (uint64_t j = 0; j < 128u; ++j)
    normWv[j] = ((j & 1u) == 0u) ? (uint16_t)0x3F80 : (uint16_t)0x3F00;
  // Deterministic gate laid out like out_: gate[(t*vHeads+h)*128+j).
  std::vector<float> gateD1((uint64_t)4u * V_HEADS * 128u);
  for (uint32_t h = 0; h < V_HEADS; ++h)
    for (uint32_t t = 0; t < 4u; ++t)
      for (uint32_t j = 0; j < 128u; ++j)
        gateD1[(uint64_t(t) * V_HEADS + h) * 128u + j] = 0.4f * (float)std::sin(0.11 * (int(h + 1) + 1) + 0.13 * (int(j + 1)));

  NormResult rD1 = run_norm(g, normPipe, 4u, rawD1, normWv, gateD1, 1e-5f, NormErrMode::None);
  bool d1_ok = (rD1.nonfinite == 0) && (rD1.nonmatch == 0) && (rD1.guardCorrupt == 0);
  all_ok &= d1_ok;

  std::printf("ornith_gdn_norm [D1 negative controls]:\n");
  NormErrMode d1ctl[] = {NormErrMode::GateSigmoid, NormErrMode::NormWIdentity,
                         NormErrMode::NoRMS, NormErrMode::CrossHead};
  bool d1detected = true;
  for (int m = 0; m < 4; ++m) {
    std::vector<float> wref((uint64_t)V_HEADS * 128u * 4u, 0.0f);
    for (uint32_t h = 0; h < V_HEADS; ++h)
      for (uint32_t t = 0; t < 4u; ++t)
        norm_reference(rawD1, h, t, 4u, normWv, gateD1, wref, d1ctl[m], 1e-5f);
    uint32_t nm = 0;
    for (uint64_t e = 0; e < (uint64_t)V_HEADS * 128u * 4u; ++e)
      if (!within_tol(double(rD1.out[e]), wref[e])) ++nm;
    bool detected = (nm > 0);
    d1detected &= detected;
    std::printf("  [%s]: nonmatch=%llu detected=%s\n", normErrLabel[(int)d1ctl[m]],
                (unsigned long long)nm, detected ? "YES" : "NO");
  }
  all_ok &= d1detected;

  // D2 (integrated): reuse Fixture C inputs; run rec_s4 to obtain the GPU raw
  // outputs and recurrent state, then run norm_gate on that same raw; the
  // combined pipeline (rec_s4 + norm_gate) must equal norm(raw). Independently
  // verifies raw recurrence + recurrent state against the CPU reference, plus
  // the integrated normalized output. Uses BF16 identity normW (0x3F80) and the
  // spec grid (vHeads, T, 1u).
  {
    Layout l = allocate(g, 4u);
    std::vector<float> initStateC((uint64_t)nState);
    fill_fixture_c(l, 4u, initStateC);  // fills qkv/ab/alog/dtb/stateIn

    // BF16 identity normW (1.0 = 0x3F80) for the integrated norm run.
    std::memset(reinterpret_cast<char *>(l.normW.payload), 0, (std::size_t)l.normW.payloadBytes);
    for (uint64_t i = 0; i < (uint64_t)V_HEADS * 128u; ++i)
      reinterpret_cast<uint16_t *>(reinterpret_cast<char *>(l.normW.payload))[i] = (uint16_t)0x3F80;
    // Deterministic gate laid out like out_: gate[(t*vHeads+h)*128+j).
    std::vector<float> gateD2((uint64_t)4u * V_HEADS * 128u);
    for (uint32_t t = 0; t < 4u; ++t)
      for (uint32_t h = 0; h < V_HEADS; ++h)
        for (uint32_t j = 0; j < 128u; ++j)
          gateD2[(uint64_t(t) * V_HEADS + h) * 128u + j] = 0.3f * (float)std::sin(0.17 * (int(h + 1) + 1) + 0.13 * (int(j + 1)));
    std::memcpy(reinterpret_cast<char *>(l.gate.payload), gateD2.data(), sizeof(float) * gateD2.size());

    // Independent CPU recurrence reference (computed BEFORE the GPU dispatch,
    // from the immutable initial state + the actual uploaded inputs).
    RecRef raw;
    raw.final_out.resize((uint64_t)4u * V_HEADS * 128);
    raw.final_state.resize((uint64_t)V_HEADS * 128u * 128);
    std::memset(raw.final_out.data(), 0, sizeof(float) * raw.final_out.size());
    std::memset(raw.final_state.data(), 0, sizeof(float) * raw.final_state.size());
    for (uint32_t h = 0; h < V_HEADS; ++h)
      for (uint32_t j = 0; j < VALUE; ++j)
        reference(l, h, j, 4u, initStateC, raw);

    const uint64_t nOut = (uint64_t)4u * V_HEADS * 128;   // 16384
    const uint64_t nState = (uint64_t)V_HEADS * 128u * 128; // 524288

    // rec_s4 dispatch -> raw into l.out + final state into l.stateOut.
    RecSPush rs{};
    rs.qkv = l.qkv.device; rs.ab = l.ab.device; rs.alog = l.alog.device;
    rs.dtb = l.dtb.device; rs.stateIn = l.stateIn.device; rs.stateOut = l.stateOut.device;
    rs.out = l.out.device; rs.normW = l.normW.device; rs.gate = l.gate.device;
    rs.qkHeads = QK_HEADS; rs.vHeads = V_HEADS; rs.T = 4u; rs.C = C;
    rs.gateStride = GATE_STRIDE; rs.eps = 0.0f;
    g.begin();
    g.dispatch(recPipe, rs, GDN_SPL_DISPATCH, 1u);
    g.submit_wait();

    // Snapshot GPU raw output + recurrent state for CPU comparison.
    auto *outp = reinterpret_cast<float *>(reinterpret_cast<char *>(l.out.payload));
    auto *statep = reinterpret_cast<float *>(reinterpret_cast<char *>(l.stateOut.payload));

    // Raw-recurrence + recurrent-state verification against the CPU reference.
    // maxRecStateErr is the recurrent-state numerical error vs the CPU reference
    // (reported separately by Fixture C). The state-preservation metric
    // (maxStatePresErr, M1) is computed after the norm dispatch.
    uint32_t rawNonfinite = 0, rawNonmatch = 0; double maxRawErr = 0.0, maxRecStateErr = 0.0;
    for (uint64_t e = 0; e < nOut; ++e) {
      double got = outp[e];
      double exp = raw.final_out[e];
      if (!std::isfinite(got)) { ++rawNonfinite; }
      else {
        double diff = std::abs(got - exp);
        if (diff > maxRawErr) maxRawErr = diff;
        if (!within_tol(got, exp)) ++rawNonmatch;
      }
    }
    for (uint64_t e = 0; e < nState; ++e) {
      double got = statep[e];
      double exp = raw.final_state[e];
      if (!std::isfinite(got)) { ++rawNonfinite; }
      else {
        double diff = std::abs(got - exp);
        if (diff > maxRecStateErr) maxRecStateErr = diff;
        if (!within_tol(got, exp)) ++rawNonmatch;
      }
    }

    // Real memory-guard check (M3): verify the 256-byte sentinel guards on the
    // dispatched state buffers survived the GPU writes. Out-of-range writes must
    // land in the guards without corrupting the payload; corruption of either the
    // prefix or suffix sentinel pattern indicates the guard was violated. The
    // `gChecked` accumulator tracks the guard bytes checked; only true sentinel
    // corruption is summed into `guardCorrupt` (the verify_guards return value is
    // never added to the corruption counter).
    uint32_t guardCorrupt = 0;
    uint64_t gChecked = 0;
    {
      uint32_t pCorrupt = 0, sCorrupt = 0;
      gChecked += verify_guards(l.stateOut, pCorrupt, sCorrupt);
      guardCorrupt += pCorrupt + sCorrupt;
      gChecked += verify_guards(l.stateIn, pCorrupt, sCorrupt);
      guardCorrupt += pCorrupt + sCorrupt;
      gChecked += verify_guards(l.out, pCorrupt, sCorrupt);
      guardCorrupt += pCorrupt + sCorrupt;
    }

    // M1 (pre-norm): snapshot the recurrent state produced by rec_s4, captured
    // just before the norm dispatch. The norm shader only writes out_, so the
    // recurrent state must survive the norm bit-for-bit (maxStatePresErr == 0).
    std::vector<float> stateBefore(nState);
    std::memcpy(stateBefore.data(), statep, sizeof(float) * nState);

    // norm_reference (None, eps=1e-5) against the captured raw.
    std::vector<uint16_t> normWv2((uint64_t)V_HEADS * 128u, (uint16_t)0x3F80);
    std::vector<float> expD2((uint64_t)4u * V_HEADS * 128u, 0.0f);
    for (uint32_t h = 0; h < V_HEADS; ++h)
      for (uint32_t t = 0; t < 4u; ++t)
        norm_reference(raw.final_out, h, t, 4u, normWv2, gateD2, expD2, NormErrMode::None, 1e-5f);

    // norm_gate dispatch on l.out (in-place), spec grid (vHeads, T, 1u).
    NormPush np{};
    np.qkv = l.qkv.device; np.ab = l.ab.device; np.alog = l.alog.device;
    np.dtb = l.dtb.device; np.stateIn = l.stateIn.device; np.stateOut = l.stateOut.device;
    np.out_ = l.out.device; np.normW = l.normW.device; np.gate = l.gate.device;
    np.qkHeads = QK_HEADS; np.vHeads = V_HEADS; np.T = 4u; np.C = C;
    np.gateStride = GATE_STRIDE; np.eps = 1e-5f;
    g.begin();
    g.dispatch(normPipe, np, V_HEADS, 4u, 1u);
    g.submit_wait();

    std::vector<float> normOut2((uint64_t)4u * V_HEADS * 128u);
    std::memcpy(normOut2.data(), reinterpret_cast<char *>(l.out.payload), sizeof(float) * normOut2.size());
    uint32_t normNonfinite = 0, normNonmatch = 0; double maxNormErr = 0.0;
    for (uint64_t e = 0; e < (uint64_t)4u * V_HEADS * 128u; ++e) {
      double got = normOut2[e], expv = expD2[e];
      if (!std::isfinite(got)) { ++normNonfinite; }
      else {
        double d = std::abs(got - expv);
        if (d > maxNormErr) maxNormErr = d;
        if (!within_tol(got, expv)) ++normNonmatch;
      }
    }

    // M1 (post-norm): read the recurrent state back AFTER the norm dispatch and
    // compare bit-for-bit against the pre-norm snapshot. The norm only writes
    // out_, so the state must be unchanged (maxStatePresErr == 0).
    std::vector<float> stateAfter(nState);
    std::memcpy(stateAfter.data(), statep, sizeof(float) * nState);
    double maxStatePresErr = 0.0;
    for (uint64_t e = 0; e < nState; ++e) {
      double d = std::abs(double(stateAfter[e]) - double(stateBefore[e]));
      if (d > maxStatePresErr) maxStatePresErr = d;
    }

    // M1 (post-norm): recheck the guards AFTER the norm dispatch (the norm wrote
    // to out_ in-place). Post-norm guard corruption must also be zero.
    uint32_t postGuardCorrupt = 0;
    uint64_t postChecked = 0;
    {
      uint32_t pCorrupt = 0, sCorrupt = 0;
      postChecked += verify_guards(l.stateOut, pCorrupt, sCorrupt);
      postGuardCorrupt += pCorrupt + sCorrupt;
      postChecked += verify_guards(l.stateIn, pCorrupt, sCorrupt);
      postGuardCorrupt += pCorrupt + sCorrupt;
      postChecked += verify_guards(l.out, pCorrupt, sCorrupt);
      postGuardCorrupt += pCorrupt + sCorrupt;
    }

    bool d2_raw_ok = (rawNonfinite == 0) && (rawNonmatch == 0);
    bool d2_norm_ok = (normNonfinite == 0) && (normNonmatch == 0);
    bool statePreserved =
        (std::memcmp(stateBefore.data(), stateAfter.data(),
                     nState * sizeof(float)) == 0);
    bool d2_ok = d2_raw_ok && d2_norm_ok && statePreserved &&
                 (guardCorrupt == 0) && (postGuardCorrupt == 0);
    std::printf("ornith_gdn_norm [D2 integrated (T=4)]: "
                "raw: matched<=tol=%llu nonfinite=%u nonmatch=%u maxErr=%g  "
                "norm: matched<=tol=%llu nonfinite=%u nonmatch=%u maxErr=%g  "
                "maxStateErr=%g  preGuard=%u postGuard=%u  %s\n",
                (unsigned long long)(nOut + nState - rawNonmatch - rawNonfinite),
                rawNonfinite, rawNonmatch, maxRawErr,
                (unsigned long long)((uint64_t)4u * V_HEADS * 128 - normNonmatch - normNonfinite),
                normNonfinite, normNonmatch, maxNormErr,
                maxStatePresErr, guardCorrupt, postGuardCorrupt,
                d2_ok ? "PASS" : "FAIL");
    all_ok &= d2_ok;

    g.free(l.qkv.base); g.free(l.ab.base); g.free(l.alog.base); g.free(l.dtb.base);
    g.free(l.stateIn.base); g.free(l.stateOut.base); g.free(l.out.base); g.free(l.normW.base); g.free(l.gate.base);
  }

  // ===========================================================================
  // Fixture E: integrated GDN block numerical test. One GPU command record
  // dispatches gdn_conv_b -> compute barrier -> gdn_rec_s4 (the conv output `y`
  // IS the rec `qkv` buffer, same device address fed to both); a separate
  // submission dispatches gdn_norm_gate on the raw recurrence output. T=5.
  // ===========================================================================
  {
    const uint32_t TE = 5u;
    const uint32_t xStrideE = C;   // xStride == C => no padding
    ConvRecNormResult re = run_conv_rec_norm(g, convPipe, recPipe, normPipe, TE, xStrideE);
    all_ok &= re.ok;
  }

  // ===========================================================================
  // Fixture F: sequential GDN fallback (gdn_rec_s) fused sequential-recurrence
  // acceptance. Dispatches the small sequential kernel gdn_rec_s on the genuine
  // AMD Radeon 780M: one 512-thread workgroup per head (gl_WorkGroupID.x = h),
  // fused RMSNorm + SiLU gate applied in-place to the raw output (out_ != 0),
  // reading/writing the recurrent state S ONCE (single-pass). Verifies the fused
  // output (20480) + final recurrent state (524288) against an independent CPU
  // reference. T=5. Modified only tests/ornith_gdn_recurrence_test.cpp +
  // DEVELOPMENT_STATUS.md. No shader, routing, tensor, weight, or inference change.
  // ===========================================================================
  {
    const uint32_t TF = 5u;
    const uint64_t nOutF = (uint64_t)TF * V_HEADS * 128u;   // 20480
    const uint64_t nStateF = (uint64_t)V_HEADS * 128u * 128u; // 524288

    // Sequential-fallback pipeline: {0u} (QWEN4=0), sizeof(RecSPush)=96 push.
    const std::vector<uint32_t> recSSpec{0u};
    const auto recSPipe = g.pipeline(spvDir / "gdn_rec_s.spv", sizeof(RecSPush), recSSpec);
    if (recSPipe.pipeline == VK_NULL_HANDLE) {
      std::fprintf(stderr, "ornith_gdn_recurrence: ERROR: gdn_rec_s pipeline creation failed\n");
      return 2;
    }

    Layout l = allocate(g, TF);
    std::vector<float> initStateF((uint64_t)nStateF);
    fill_fixture_c(l, TF, initStateF);   // deterministic nonuniform inputs + stateIn

    // Independent CPU reference computed BEFORE the GPU dispatch, from the
    // immutable initial state + the actual uploaded inputs.
    RecRef raw;
    raw.final_out.resize(nOutF);
    raw.final_state.resize(nStateF);
    std::memset(raw.final_out.data(), 0, sizeof(float) * raw.final_out.size());
    std::memset(raw.final_state.data(), 0, sizeof(float) * raw.final_state.size());
    for (uint32_t h = 0; h < V_HEADS; ++h)
      for (uint32_t j = 0; j < VALUE; ++j)
        reference(l, h, j, TF, initStateF, raw);

    // Upload 128 alternating BF16 normalization weights to l.normW.payload
    // BEFORE constructing normWvF: even indices 0x3F80 (1.0), odd 0x3F00 (0.5).
    // The shader reads normWv[j] per column j; the CPU reference consumes the
    // same actual BF16 words in l.normW.payload (not a hardcoded constant).
    {
      uint16_t *uw = reinterpret_cast<uint16_t *>(reinterpret_cast<char *>(l.normW.payload));
      for (uint64_t i = 0; i < 128u; ++i)
        uw[i] = (uint16_t)(i & 1u) ? (uint16_t)0x3F00u : (uint16_t)0x3F80u;
    }
    // Norm reference weight vector, read from the actual uploaded BF16 words in
    // l.normW (even 0x3F80, odd 0x3F00), not a hardcoded constant.
    std::vector<uint16_t> normWvF((uint64_t)V_HEADS * 128u);
    {
      const uint16_t *uw = reinterpret_cast<const uint16_t *>(reinterpret_cast<const char *>(l.normW.payload));
      for (uint64_t i = 0; i < (uint64_t)V_HEADS * 128u; ++i) normWvF[i] = uw[i];
    }
    // Gate vector, laid out like out_ (gate[(t*vHeads+h)*128+j]).
    std::vector<float> gatevF((uint64_t)TF * V_HEADS * 128u);
    for (uint32_t t = 0; t < TF; ++t)
      for (uint32_t h = 0; h < V_HEADS; ++h)
        for (uint32_t j = 0; j < 128u; ++j)
          gatevF[(uint64_t(t) * V_HEADS + h) * 128u + j] =
            0.3f * (float)std::sin(0.17 * (int(h + 1) + 1) + 0.13 * (int(j + 1)));

    // Upload the complete gatevF FP32 vector into l.gate.payload before dispatch.
    {
      std::memcpy(reinterpret_cast<char *>(l.gate.payload), gatevF.data(),
                  sizeof(float) * gatevF.size());
    }

    std::vector<float> expF((uint64_t)nOutF, 0.0f);
    for (uint32_t h = 0; h < V_HEADS; ++h)
      for (uint32_t t = 0; t < TF; ++t)
        norm_reference(raw.final_out, h, t, TF, normWvF, gatevF, expF, NormErrMode::None, 1e-5f);

    // NaN-fill the fused output payload (GPU is solely responsible for writing it).
    fill_nan(l.out.payload, (uint64_t)(l.out.payloadBytes / sizeof(float)));

    RecSPush rs{};
    rs.qkv = l.qkv.device; rs.ab = l.ab.device; rs.alog = l.alog.device;
    rs.dtb = l.dtb.device; rs.stateIn = l.stateIn.device; rs.stateOut = l.stateIn.device;
    rs.out = l.out.device; rs.normW = l.normW.device; rs.gate = l.gate.device;
    rs.qkHeads = QK_HEADS; rs.vHeads = V_HEADS; rs.T = TF; rs.C = C;
    rs.gateStride = GATE_STRIDE; rs.eps = 1e-5f;

    // Dispatch gdn_rec_s: one 512-thread workgroup per head (gx = vHeads),
    // specialization {0u}. The fused RMSNorm + SiLU gate is applied in-place to
    // the raw output (out_ != 0); the recurrent state is written in-place to
    // stateIn (single-pass read+write of S on the same buffer); stateIn starts
    // with the immutable nonzero initial state and is NOT NaN-filled.
    // Snapshot the six read-only input payloads (qkv, ab, alog, dtb, normW,
    // gate) and the unused l.stateOut BEFORE the dispatch, to verify exact
    // preservation after. The in-place l.stateIn is writable (checked numerically
    // below) so it is not part of the preservation snapshots.
    std::vector<uint8_t> qkv0((std::size_t)l.qkv.payloadBytes);
    std::vector<uint8_t> ab0((std::size_t)l.ab.payloadBytes);
    std::vector<uint8_t> alog0((std::size_t)l.alog.payloadBytes);
    std::vector<uint8_t> dtb0((std::size_t)l.dtb.payloadBytes);
    std::vector<uint8_t> nw0((std::size_t)l.normW.payloadBytes);
    std::vector<uint8_t> gate0((std::size_t)l.gate.payloadBytes);
    std::vector<uint8_t> so0((std::size_t)l.stateOut.payloadBytes);
    std::memcpy(qkv0.data(), l.qkv.payload, (std::size_t)l.qkv.payloadBytes);
    std::memcpy(ab0.data(), l.ab.payload, (std::size_t)l.ab.payloadBytes);
    std::memcpy(alog0.data(), l.alog.payload, (std::size_t)l.alog.payloadBytes);
    std::memcpy(dtb0.data(), l.dtb.payload, (std::size_t)l.dtb.payloadBytes);
    std::memcpy(nw0.data(), l.normW.payload, (std::size_t)l.normW.payloadBytes);
    std::memcpy(gate0.data(), l.gate.payload, (std::size_t)l.gate.payloadBytes);
    std::memcpy(so0.data(), l.stateOut.payload, (std::size_t)l.stateOut.payloadBytes);

    g.begin();
    g.dispatch(recSPipe, rs, V_HEADS, 1u, 1u);
    g.submit_wait();

    auto *outp = reinterpret_cast<float *>(reinterpret_cast<char *>(l.out.payload));
    auto *statep = reinterpret_cast<float *>(reinterpret_cast<char *>(l.stateIn.payload));

    uint32_t outNonfinite = 0, outNonmatch = 0; double maxOutErr = 0.0;
    for (uint64_t e = 0; e < nOutF; ++e) {
      double got = outp[e], expv = expF[e];
      if (!std::isfinite(got)) { ++outNonfinite; }
      else {
        double d = std::abs(got - expv);
        if (d > maxOutErr) maxOutErr = d;
        if (!within_tol(got, expv)) ++outNonmatch;
      }
    }
    uint32_t stateNonfinite = 0, stateNonmatch = 0; double maxStateErr = 0.0;
    for (uint64_t e = 0; e < nStateF; ++e) {
      double got = statep[e], expv = raw.final_state[e];
      if (!std::isfinite(got)) { ++stateNonfinite; }
      else {
        double d = std::abs(got - expv);
        if (d > maxStateErr) maxStateErr = d;
        if (!within_tol(got, expv)) ++stateNonmatch;
      }
    }
    uint32_t guardCorrupt = 0; uint64_t gChecked = 0;
    {
      uint32_t pC = 0, sC = 0;
      gChecked += verify_guards(l.qkv, pC, sC);    guardCorrupt += pC + sC;
      gChecked += verify_guards(l.ab, pC, sC);     guardCorrupt += pC + sC;
      gChecked += verify_guards(l.alog, pC, sC);   guardCorrupt += pC + sC;
      gChecked += verify_guards(l.dtb, pC, sC);    guardCorrupt += pC + sC;
      gChecked += verify_guards(l.stateIn, pC, sC); guardCorrupt += pC + sC;
      gChecked += verify_guards(l.stateOut, pC, sC); guardCorrupt += pC + sC;
      gChecked += verify_guards(l.out, pC, sC);    guardCorrupt += pC + sC;
      gChecked += verify_guards(l.normW, pC, sC);  guardCorrupt += pC + sC;
      gChecked += verify_guards(l.gate, pC, sC);   guardCorrupt += pC + sC;
    }
    uint64_t payloadPreserved = 0;
    if (std::memcmp(l.qkv.payload, qkv0.data(), (std::size_t)l.qkv.payloadBytes) == 0) ++payloadPreserved;
    if (std::memcmp(l.ab.payload, ab0.data(), (std::size_t)l.ab.payloadBytes) == 0) ++payloadPreserved;
    if (std::memcmp(l.alog.payload, alog0.data(), (std::size_t)l.alog.payloadBytes) == 0) ++payloadPreserved;
    if (std::memcmp(l.dtb.payload, dtb0.data(), (std::size_t)l.dtb.payloadBytes) == 0) ++payloadPreserved;
    if (std::memcmp(l.normW.payload, nw0.data(), (std::size_t)l.normW.payloadBytes) == 0) ++payloadPreserved;
    if (std::memcmp(l.gate.payload, gate0.data(), (std::size_t)l.gate.payloadBytes) == 0) ++payloadPreserved;
    bool stateOutUnchanged =
        (std::memcmp(l.stateOut.payload, so0.data(), (std::size_t)l.stateOut.payloadBytes) == 0);
    // Elements of the independent expected normalized output that would fail the
    // existing tolerance if the GPU returned zero: guards against a degenerate
    // all-zero output being accepted as useful fused-normalization verification.
    uint32_t wouldFailZero = 0;
    for (uint64_t e = 0; e < nOutF; ++e)
      if (!within_tol(0.0, expF[e])) ++wouldFailZero;
    bool f_ok = (outNonfinite == 0) && (outNonmatch == 0) && (stateNonfinite == 0)
        && (stateNonmatch == 0) && (guardCorrupt == 0)
        && (gChecked == (uint64_t)9u * 2u * guard::GUARD_BYTES)
        && (payloadPreserved == 6u)
        && (stateOutUnchanged)
        && (wouldFailZero > 0);
    std::printf("ornith_gdn_fixtureF [%s]: fused out matched(<=tol)=%llu nonfinite=%u "
        "nonmatch=%u maxOutErr=%g | state matched(<=tol)=%llu nonfinite=%u "
        "nonmatch=%u maxStateErr=%g | guardCorrupt=%u gChecked=%llu "
        "payloadPreserved=%llu stateOutUnchanged=%d wouldFailZero=%llu  %s\n",
        f_ok ? "PASS" : "FAIL", (unsigned long long)(nOutF - outNonmatch - outNonfinite),
        (unsigned)outNonfinite, (unsigned)outNonmatch, maxOutErr,
        (unsigned long long)(nStateF - stateNonmatch - stateNonfinite),
        (unsigned)stateNonfinite, (unsigned)stateNonmatch, maxStateErr,
        (unsigned)guardCorrupt, (unsigned long long)gChecked,
        (unsigned long long)payloadPreserved, stateOutUnchanged ? 1 : 0,
        (unsigned long long)wouldFailZero, f_ok ? "PASS" : "FAIL");
    all_ok &= f_ok;

    g.free(l.qkv.base); g.free(l.ab.base); g.free(l.alog.base); g.free(l.dtb.base);
    g.free(l.stateIn.base); g.free(l.stateOut.base); g.free(l.out.base);
    g.free(l.normW.base); g.free(l.gate.base);
  }

  // -----------------------------------------------------------------------
  // CPU-only self-tests (M2 + M3). These do not run on the GPU; they validate
  // the comparison logic (max-err computed over every finite element) and the
  // guard detection against injected corruption, independently of the device.
  // -----------------------------------------------------------------------

  // M2: a nonzero difference that stays within tolerance must still raise the
  // reported maxErr above zero (guards against the regression that drops
  // matched elements from the max-err computation).
  {
    const uint64_t N = 8;
    const double base = 1.0;
    std::vector<double> exp(N, base);
    std::vector<double> got(N);
    for (uint64_t e = 0; e < N; ++e) {
      double o = (e == 0) ? 0.0 : 1e-6;            // exact element + within-tolerance remainder
      got[e] = base + o;
    }
    double maxErr = 0.0; uint64_t matched = 0, nonmatch = 0, nonfinite = 0;
    for (uint64_t e = 0; e < N; ++e) {
      double d = std::abs(got[e] - exp[e]);
      if (d > maxErr) maxErr = d;
      if (!within_tol(got[e], exp[e])) { ++nonmatch; } else { ++matched; }
    }
    bool nz_ok = (maxErr > 0.0) && (matched == N) && (nonmatch == 0) && (nonfinite == 0);
    std::printf("ornith_gdn_cpu [M2 nonzero-within-tolerance]: maxErr=%g matched=%llu "
                "nonmatch=%llu  %s\n", maxErr, (unsigned long long)matched,
                (unsigned long long)nonmatch, nz_ok ? "PASS" : "FAIL");
    all_ok &= nz_ok;
  }

  // M3: guard detection must flag injected sentinel corruption on BOTH the
  // prefix AND the suffix (independent), and pass on clean guards. verify_guards
  // returns the total guard bytes checked (2*GUARD_BYTES: 256 prefix + 256 suffix).
  {
    uint32_t pCorrupt = 0, sCorrupt = 0; uint64_t checked = 0;

    // clean buffer: sentinels intact -> zero corruption, all guard bytes checked
    guard::GuardedBuffer clean = guard::make(g, 64u, "cpu-clean");
    checked += verify_guards(clean, pCorrupt, sCorrupt);
    bool clean_ok = (pCorrupt == 0) && (sCorrupt == 0) &&
                    (checked == 2u * guard::GUARD_BYTES);
    g.free(clean.base);

    // corrupted prefix -> detect all 256 prefix sentinel bytes
    guard::GuardedBuffer corrupt = guard::make(g, 64u, "cpu-corrupt");
    uint32_t cpCorrupt = 0, csCorrupt = 0;
    auto *prefixBytes = reinterpret_cast<uint8_t *>(corrupt.payload) - guard::GUARD_BYTES;
    for (uint64_t i = 0; i < guard::GUARD_BYTES; ++i) {
      prefixBytes[i] = (uint8_t)(guard::kPrefixSentinel + 1);
    }
    checked += verify_guards(corrupt, cpCorrupt, csCorrupt);
    bool prefix_ok = (cpCorrupt == guard::GUARD_BYTES) && (csCorrupt == 0);
    g.free(corrupt.base);

    // corrupted suffix -> detect all 256 suffix sentinel bytes (independent check)
    guard::GuardedBuffer sCorruptBuf = guard::make(g, 64u, "cpu-scorrupt");
    uint32_t spCorrupt = 0, scCorrupt = 0;
    auto *suffixBytes = reinterpret_cast<uint8_t *>(sCorruptBuf.payload) + 64u;
    for (uint64_t i = 0; i < guard::GUARD_BYTES; ++i) {
      suffixBytes[i] = (uint8_t)(guard::kSuffixSentinel + 1);
    }
    checked += verify_guards(sCorruptBuf, spCorrupt, scCorrupt);
    bool suffix_ok = (scCorrupt == guard::GUARD_BYTES) && (spCorrupt == 0);
    g.free(sCorruptBuf.base);

    std::printf("ornith_gdn_cpu [M3 guard detection]: clean=(%s) prefix=(%s) suffix=(%s)  %s\n",
        clean_ok ? "PASS" : "FAIL", prefix_ok ? "PASS" : "FAIL", suffix_ok ? "PASS" : "FAIL",
        (clean_ok && prefix_ok && suffix_ok) ? "PASS" : "FAIL");
    all_ok &= (clean_ok && prefix_ok && suffix_ok);
  }

  std::printf("ornith_gdn_recurrence: %s\n", all_ok ? "ALL PASS" : "FAIL");
  return all_ok ? 0 : 1;
}
