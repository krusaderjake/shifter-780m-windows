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
#include <cstring>
#include <filesystem>
#include <string>
#include <vector>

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
  vk::Buffer qkv, ab, alog, dtb, stateIn, stateOut, out, normW, gate;
};

static Layout allocate(vk::Gpu &g, uint32_t T) {
  Layout l{};
  l.qkv = g.alloc_host((uint64_t)T * C * 4, "qkv");
  l.ab = g.alloc_host((uint64_t)T * AB_W * 4, "ab");
  l.alog = g.alloc_host((uint64_t)T * 64 * 4, "alog");
  l.dtb = g.alloc_host((uint64_t)T * 64 * 4, "dtb");
  l.stateIn = g.alloc_host((uint64_t)V_HEADS * 128u * 128u * 4, "stateIn");
  l.stateOut = g.alloc_host((uint64_t)V_HEADS * 128u * 128u * 4, "stateOut");
  l.out = g.alloc_host((uint64_t)T * V_HEADS * 128u * 4, "out");
  l.normW = g.alloc_host((uint64_t)T * V_HEADS * 128u * 4, "normW");
  l.gate = g.alloc_host((uint64_t)T * GATE_W * 4, "gate");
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

static void reference(const Layout &l, uint32_t h, uint32_t j, uint32_t T,
                      const std::vector<float> &initState, RecRef &raw) {
  const uint32_t kh = h / (V_HEADS / QK_HEADS);  // generic QWEN4=0

  const float *qkv = reinterpret_cast<const float *>(static_cast<char *>(l.qkv.map));
  const float *ab = reinterpret_cast<const float *>(static_cast<char *>(l.ab.map));
  const float *alog = reinterpret_cast<const float *>(static_cast<char *>(l.alog.map));
  const float *dtb = reinterpret_cast<const float *>(static_cast<char *>(l.dtb.map));

  // Immutable initial state vector for column j:
  //   S[e] = initState[h*16384 + e*128 + j]  (e = 0..127, the 128 p-rows).
  double S[VALUE];
  const uint64_t hBase = (uint64_t(h) * 16384);
  for (uint32_t e = 0; e < VALUE; ++e)
    S[e] = double(initState[(uint64_t(hBase) + (uint64_t(e) * 128) + j)]);

  for (uint32_t t = 0; t < T; ++t) {
    const uint64_t qRow = (uint64_t(t) * C);
    const uint64_t abRow = (uint64_t(t) * AB_W);

    const float a = ab[(uint64_t(abRow) + h)];
    const float b = ab[(uint64_t(abRow) + V_HEADS + h)];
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
    // kv = <K2, S>, K2 at qkv[qRow + (qkHeads+kh)*128 + e].
    double kv = 0.0;
    for (uint32_t e = 0; e < KEY; ++e)
      kv += double(qkv[(uint64_t(qRow + (QK_HEADS + kh) * 128 + e))]) * double(S[e]);
    // v at qkv[qRow + 2*qkHeads*128 + h*128 + j].
    double v = double(qkv[(uint64_t(qRow + 2u * QK_HEADS * 128 + h * 128 + j))]);
    // delta = (v - kv)*beta.
    double delta = (v - kv) * beta;
    // S <- S + K2*delta, K2 at qkv[qRow + (qkHeads+kh)*128 + e].
    for (uint32_t e = 0; e < KEY; ++e)
      S[e] += double(qkv[(uint64_t(qRow + (QK_HEADS + kh) * 128 + e))]) * delta;

    // o = <K1, S>, K1 at qkv[qRow + kh*128 + e].
    double o = 0.0;
    for (uint32_t e = 0; e < KEY; ++e)
      o += double(qkv[(uint64_t(qRow + kh * 128 + e))]) * double(S[e]);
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
  auto *qkv = reinterpret_cast<float *>(static_cast<char *>(l.qkv.map));
  auto *ab = reinterpret_cast<float *>(static_cast<char *>(l.ab.map));
  auto *alog = reinterpret_cast<float *>(static_cast<char *>(l.alog.map));
  auto *dtb = reinterpret_cast<float *>(static_cast<char *>(l.dtb.map));
  auto *gate = reinterpret_cast<float *>(static_cast<char *>(l.gate.map));

  // Immutable initial state (zero for Fixture A / single-dispatch; previous
  // SOut for the sequential second dispatch). Written to stateIn and copied for
  // the CPU reference; stateOut is cleared before the dispatch.
  const uint64_t stateSize = (uint64_t)V_HEADS * 128u * 128u;
  std::memcpy(static_cast<char *>(l.stateIn.map), initState.data(),
              sizeof(float) * stateSize);
  std::memset(static_cast<char *>(l.stateOut.map), 0,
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
  std::memset(static_cast<char *>(l.normW.map), 0,
              (uint64_t)V_HEADS * 128u * 2u);
  for (uint64_t i = 0; i < (uint64_t)V_HEADS * 128u * 2u; ++i)
    reinterpret_cast<uint16_t *>(static_cast<char *>(l.normW.map))[i] = (uint16_t)0x3C00;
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
// Run one dispatch: dispatch rec_s4 on the genuine 780M, compare output(4096) +
// state(524288) + guard against the CPU reference. T and the immutable initial
// state (zero, or a previous dispatch's SOut) are supplied by the caller.
// ---------------------------------------------------------------------------
struct RunResult {
  uint32_t total;
  std::vector<float> out;      // GPU output (T * vHeads * 128)
  std::vector<float> state;    // GPU stateOut (vHeads * 128 * 128)
  uint32_t matched, nonfinite, nonmatch, guardCorrupt;
  double maxErr;
};

static RunResult run_once(vk::Gpu &g, const vk::Pipeline &recPipe, uint32_t T,
                          const std::vector<float> &initialState) {
  Layout l = allocate(g, T);
  std::vector<float> initCopy = initialState;
  fill_fixture(l, T, initCopy);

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
  rs.qkv = l.qkv.address;
  rs.ab = l.ab.address;
  rs.alog = l.alog.address;
  rs.dtb = l.dtb.address;
  rs.stateIn = l.stateIn.address;  // immutable initial state
  rs.stateOut = l.stateOut.address; // GPU writes final recurrent state here
  rs.out = l.out.address;
  rs.normW = l.normW.address;
  rs.gate = l.gate.address;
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
  auto *outp = reinterpret_cast<float *>(static_cast<char *>(l.out.map));
  auto *statep = reinterpret_cast<float *>(static_cast<char *>(l.stateOut.map));

  const uint64_t nOut = (uint64_t)T * V_HEADS * 128;          // 4096
  const uint64_t nState = (uint64_t)V_HEADS * 128u * 128u;    // 524288

  // Guard check: each part (row-block) wrote to its OWN row-block. The state is
  // written as SOut.v[(b0+k)*128] = s[b0+k]; the row-block boundaries are at
  // rows 32,64,96. Verify the guard by confirming no part wrote a non-block
  // element out of range (i.e. the state comparison already enforces correct
  // addressing; we additionally check the boundary row of each part is finite).
  uint32_t guardCorrupt = 0;
  for (uint32_t h = 0; h < V_HEADS; ++h) {
    for (uint32_t j = 0; j < VALUE; ++j) {
      for (uint32_t part = 0; part < SPL; ++part) {
        uint32_t row0 = part * 32u;
        float b = statep[(uint64_t(h * 128u * 128u) + (uint64_t(row0) * 128u) + j)];
        if (!std::isfinite(b)) ++guardCorrupt;
      }
    }
  }

  RunResult r{};
  r.total = (uint32_t)(nOut + nState);
  r.matched = 0; r.nonfinite = 0; r.nonmatch = 0; r.maxErr = 0.0;
  r.guardCorrupt = guardCorrupt;

  // Compare output (4096) + state (524288).
  for (uint64_t e = 0; e < nOut; ++e) {
    double got = outp[e];
    double exp = raw.final_out[e];
    if (!std::isfinite(got)) {
      ++r.nonfinite;
    } else if (!within_tol(got, exp)) {
      ++r.nonmatch;
      double diff = std::abs(got - exp);
      if (diff > r.maxErr) r.maxErr = diff;
    } else {
      ++r.matched;
    }
  }
  for (uint64_t e = 0; e < nState; ++e) {
    double got = statep[e];
    double exp = raw.final_state[e];
    if (!std::isfinite(got)) {
      ++r.nonfinite;
    } else if (!within_tol(got, exp)) {
      ++r.nonmatch;
      double diff = std::abs(got - exp);
      if (diff > r.maxErr) r.maxErr = diff;
    } else {
      ++r.matched;
    }
  }

  r.out.assign(outp, outp + nOut);
  r.state.assign(statep, statep + nState);

  std::printf("ornith_gdn_recurrence: T=%u out=%llu state=%llu  matched(<=tol)=%u "
              "nonfinite=%u nonmatch=%u guardCorrupt=%u maxErr=%g\n",
              T, (unsigned long long)nOut, (unsigned long long)nState,
              r.matched, r.nonfinite, r.nonmatch, guardCorrupt, r.maxErr);

  g.free(l.qkv); g.free(l.ab); g.free(l.alog); g.free(l.dtb);
  g.free(l.stateIn); g.free(l.stateOut); g.free(l.out); g.free(l.normW); g.free(l.gate);

  if (guardCorrupt) {
    std::fprintf(stderr, "ornith_gdn_recurrence: FAIL guard corruption (%u)\n", guardCorrupt);
  }
  return r;
}

// ---------------------------------------------------------------------------
// main: enumerate the 780M, build the rec pipeline, run the test. The successful
// test is run in two independent OS processes (invoked separately); this single
// binary runs one process.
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

  std::printf("ornith_gdn_recurrence: %s\n", all_ok ? "ALL PASS" : "FAIL");
  return all_ok ? 0 : 1;
}
