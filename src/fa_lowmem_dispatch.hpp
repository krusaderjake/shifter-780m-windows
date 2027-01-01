#pragma once
// Shared low-memory dense Flash-Attention dispatch helper (Phase 3B.4D.2B).
//
// Extracts the production `attn_fa_lowmem` dispatch contract (src/qwen4.cpp,
// `qwen4_record_qsa_layer`) into a reusable `eng::record_fa_lowmem` helper so
// the production path and a standalone numerical-verification test exercise the
// EXACT same dispatch: the 80-byte `FaPush` ABI, specialization {1u,0u}, GQA
// NH=16/NKV=2, and the causal window `k = 0 .. (pos0 + t)`.
//
// The push-constant ABI is pinned by compile-time `sizeof` and `offsetof`
// assertions; the helper records `dispatch + compute barrier` exactly as the
// production caller does, so a test that calls `begin()` + `record_fa_lowmem`
// + `submit_wait()` verifies the same GPU dispatch the production engine issues.
//
// Layout mirrors the shader push block (src/shaders/attn_fa_lowmem.comp) and
// the production FaPush (src/qwen4.cpp:63):
//   { qh, kcache, vcache, gate, out : uint64_t }
//   { nh, nkv, pos0, capacity, T, gateStride : uint32_t }
//   { part : uint64_t } { kbPer, pad : uint32_t }
#include "vk.hpp"

#include <cstddef>
#include <cstdint>

namespace eng {

// 80-byte push-constant ABI, identical to the production FaPush. Field order,
// types, and offsets must match attn_fa_lowmem.comp exactly.
struct FaLowmemArgs {
  uint64_t qh, kcache, vcache, gate, out;
  uint32_t nh, nkv, pos0, capacity, T, gateStride;
  uint64_t part;
  uint32_t kbPer, pad;
};

// ABI pin: 80 bytes total, each field at the offset the shader reads.
static_assert(sizeof(FaLowmemArgs) == 80,
              "FaLowmemArgs must match the attn_fa_lowmem push layout (80 bytes)");
static_assert(offsetof(FaLowmemArgs, qh) == 0, "qh @ 0");
static_assert(offsetof(FaLowmemArgs, kcache) == 8, "kcache @ 8");
static_assert(offsetof(FaLowmemArgs, vcache) == 16, "vcache @ 16");
static_assert(offsetof(FaLowmemArgs, gate) == 24, "gate @ 24");
static_assert(offsetof(FaLowmemArgs, out) == 32, "out @ 32");
static_assert(offsetof(FaLowmemArgs, nh) == 40, "nh @ 40");
static_assert(offsetof(FaLowmemArgs, nkv) == 44, "nkv @ 44");
static_assert(offsetof(FaLowmemArgs, pos0) == 48, "pos0 @ 48");
static_assert(offsetof(FaLowmemArgs, capacity) == 52, "capacity @ 52");
static_assert(offsetof(FaLowmemArgs, T) == 56, "T @ 56");
static_assert(offsetof(FaLowmemArgs, gateStride) == 60, "gateStride @ 60");
static_assert(offsetof(FaLowmemArgs, part) == 64, "part @ 64");
static_assert(offsetof(FaLowmemArgs, kbPer) == 72, "kbPer @ 72");
static_assert(offsetof(FaLowmemArgs, pad) == 76, "pad @ 76");

// Dispatch the low-memory dense FA kernel. Records ONE dispatch (denseT query
// tokens x NH query heads, 1) followed by a compute barrier, exactly as the
// production caller (qwen4.cpp: FaPush fa{...}; gpu_.dispatch(pipe_[...], fa,
// denseT, c.heads); gpu_.barrier();). The pipeline is created with the
// specialization {1u, 0u} (OUT_FP16=1, KVFMT=0) by the caller; the dispatch
// template asserts sizeof(FaLowmemArgs) == push bytes.
inline void record_fa_lowmem(vk::Gpu& g, const vk::Pipeline& p, const FaLowmemArgs& a) {
  g.dispatch(p, a, a.T, a.nh, 1u);
  g.barrier();
}

}  // namespace eng
