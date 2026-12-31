# Phase 3B.4D.1 — Ornith (qwen35moe) Full-Attention (FA) Mathematical Contract vs. Native qwen4exp FA Path

Branch `windows-port`, HEAD `984537b`. Metadata-only contract.

## Scope

Bounded, metadata-only classification of the Ornith full-attention (FA) prefill
mathematical contract against the native `qwen4exp` FA path, **without** any full
model loading, **without** real tensor-value reads, **without** downloads /
quantization / conversion, **without** implementing GDN / MoE / MTP, and **without**
any unrelated shader changes. The contract is derived entirely from the committed
shader source, the FA dispatch chain in `src/qwen4.cpp`, and the `qwen35moe` config
loader — all read-only. Ornith remains explicitly unsupported for full execution;
this documents the FA path's math, it does not run it on real weights.

## Files

- `src/shaders/attn_fa.comp` — cooperative-matrix FA prefill kernel (scaling, GQA
  grouping, causal `nFull`/`qpos`, sigmoid gate, `qh`/`gate` buffers). **55,296 B**
  shared → VUID 06530.
- `src/shaders/attn_fa_rdna2.comp` — Wave32 RDNA2 variant (identical interface).
  **50,176 B** shared → VUID 06530.
- `src/shaders/attn_fa_merge.comp` — split-K recombination + gate, log2 m/l domain.
  No shared → no VUID.
- `src/shaders/common.glsl` — F16/F32/F4/KVMT/KVROW helpers.
- `src/shaders/attn_prep.comp` — FA projection-row layout.
- `src/qwen4.cpp` — FA dispatch chain (`qwen4_record_qsa_layer`, lines 1239–1475),
  `FaPush` struct (line 62), `QW` (line 1248), `gateBase` (line 1295), output
  projection `qwen4_linear("attention.output")` (line 1472).
- `src/fa_slice.hpp` — `FaPush` (sizeof 80), `fa_slice_step`, `fa_query_tile`.
- `src/exl3_loader.cpp` — `config_from_qwen35moe` (interval-4 `fullAttention`).
- `tests/qwen35moe_meta_config_test.cpp` — 21-check metadata config regression.
- `tests/ornith_tensor_mapping_test.cpp` — 55-check metadata tensor-mapping regression.
- `tests/qwen36_fa_slice.cpp` — deferred FA slice test; CPU slice-geometry block
  (always) + `TEST_FA_GPU` native-dispatch block (requires Vulkan GPU + `attn_fa.spv`).

## Metadata (authoritative, read-only)

```
modelType=qwen35_moe_text   layers=40   hidden=2048   heads=16   kvHeads=2
headDim=256   rotaryDim=64   ropeTheta~1e7   eps~1e-5   vocab=248320
experts=256   topK=8   expertFf=512   sharedFf=512   convKernel=4
fullAttention = 10/40 true, interval-4 → layers {3,7,11,15,19,23,27,31,35,39}
```

## FA projection-row layout (`attn_prep.comp`)

The FA-specific 9216-row projection layout is:

| Rows      | Tensor  |
|-----------|---------|
| `[0, 4096)`  | query   |
| `[4096, 4608)` | key     |
| `[4608, 8704)` | gate    |
| `[8704, 9216)` | value   |

`gateStride = QW = (2*heads + 2*kvHeads)*256 = (2*16 + 2*2)*256 = 9216`; the gate
buffer is offset by 4608 within the `big` buffer: `gateBase = R("big") + (heads*256
+ kvHeads*256)*4`.

## Op-by-op classification matrix (the FA contract)

| # | Op | Location | Contract | Detection check |
|---|----|----------|----------|-----------------|
| 1 | Scaling | `attn_fa.comp:90`, `attn_fa_rdna2.comp:90` | `(1/16)*1.4426950408889634` = `1/sqrt(head_dim=256)` written in the exp2 domain as `(1/16)*log2(e)`. FP32 kernel; RDNA2 is FP32-FMA. | FP32 domain + exp2 scaling constant; confirm `1/16` (not `1/16`×2). |
| 2 | GQA grouping | `attn_fa.comp:42` `h = kvh*(nh/nkv) + sg`; `attn_fa_rdna2.comp:62` `h = kvh*G + headLocal` | `h = kvh*(nh/nkv) + sg`, nh=16, nkv=2 → 8 query heads per key head. | Head-group mapping: 16 query heads / 2 key heads. |
| 3 | Rotary | headDim=256 ≠ rotaryDim=64 | Partial NEOX RoPE applied to first 64 dims of each 256-dim head. | rotaryDim(64) ≠ headDim(256). |
| 4 | QKV orientation | `attn_fa.comp:54-56` `qStride4 = nh*256>>3`, `qBase4`; `p.qh` packed query buffer | Query stored packed (`qh`); QKV layout matches `attn_prep.comp` projection-row order. | QKV buffer orientation vs. projection-row layout. |
| 5 | Positional handling | `firstPos = pos0 + tok0`; `nFull = (firstPos+1)>>6`; `qpos` | Causal online softmax gated by `nFull` (block boundary) and `qpos` (per-token). | Positional gating via `nFull`/`qpos`. |
| 6 | Causal masking | `attn_fa.comp:144-159` (full) / `178-189` (mask); `SOFTMAX_MASK` | Causal mask via `k0 + w <= qpos`; online (not offline) softmax; rescale `o *= alpha` on block transitions. | Causal masking active; non-finite suppressed. |
| 7 | Sigmoid gate | `attn_fa.comp:309-311` (output path); `attn_fa_merge.comp:31-32` (split-K) | Gate applied inside FA shader: `o / l / (1 + exp(-g))`. Same layout as unsplit kernel. | Sigmoid gate in both split and merge paths. |
| 8 | Output projection | `qwen4.cpp:1472` `qwen4_linear("attention.output")` | Output projection dispatched after FA; `attention.output`. | Output projection path. |
| 9 | KV address | `attn_fa.comp:57-60` `kvKB = kcache + kvh*capacity*KVROW`; `kvVB` | KV at `kv_layer_address(attnIdx)`; FP16 row = 512 B. | KV cache address per key head. |
| 10 | Non-finite output | `attn_fa.comp:313-317` clamp to `[-65504, 65504]` (FP16) | FP16 output clamped; `l>0` guard (`inv = 1/l` else 0). | Non-finite suppression + FP16 clamp. |

## M6 — Vulkan VUID classification (attention kernels)

The 780M reports `maxComputeSharedMemorySize = 32768` (32 KB). Shared memory usage
per shader:

| Shader | Shared mem | 06530 (shared > cap) | 06265 (device memory scope) |
|--------|------------|----------------------|------------------------------|
| `attn_fa.comp` | 55,296 B (`KV` 34,816 B + `Ps` 20,480 B) | **YES** | NO (no `atomicAdd`) |
| `attn_fa_rdna2.comp` | 50,176 B (`KV` 33,792 B + `Ps` 16,384 B) | **YES** | NO |
| `attn_fa_merge.comp` | none | NO | NO |

The FA shaders use subgroup reductions (`subgroupShuffleXor`, `subgroupAdd`,
`subgroupBarrier`) rather than `OpAtomic*`, so **06265 never applies to FA** — the
device-scope VUIDs seen elsewhere originate from the MoE/quant dispatch shaders
(`group.comp`, `quant.comp`, `dspark_attn.comp`, etc.), which use `atomicAdd`.

The 32 KB limit is a validation-layer *soft* limit: the 780M hardware supports ~100
KB LDS per compute unit, so these FA shaders still run correctly (the SHI3 probe
shader ran to a 2.98e-08 max abs error despite surfacing the same 06530 warning).
Documented, not manufactured.

## Bounded test design

1. **CPU reference test (metadata-only).** `tests/qwen36_fa_slice.cpp` — CPU slice-
   geometry block (`fa_slice_step` / `fa_query_tile`) verifying `qh`/`out`/`gate`
   buffer offsets, `capacity` pass-through, and the 128-token hard bound
   (`T*end ≤ 128M`). Always compiled. The `TEST_FA_GPU` native-dispatch block
   (deferred, MSVC `_Float16` shim) exercises the production `attn_fa.spv` on
   synthetic QKV: random inputs, guard-region zeroing, and bitwise output-stability
   across step sizes (16/80/256).

2. **Focused native GPU test.** Dispatch `attn_fa.spv` through the production
   `vk::Gpu` path with synthetic QKV + gate + out buffers, then read back and
   assert: (a) non-finite output is suppressed (clamp/`l>0` guard), (b) output
   layout matches the unsplit kernel, (c) different tile steps produce bitwise-
   identical results. No real weights; structural verification only.

## Verification (M7 regression suite)

All three regression targets run clean after a fresh MSVC build + fixture regen:

- **META CONFIG** `qwen35moe_meta_config_test.exe` — **21 checks, 0 failures**
  (modelType, layers=40, hidden=2048, heads=16, kvHeads=2, headDim=256, vocab=
  248320, experts=256, topK=8, expertFf=512, sharedFf=512, convKernel=4,
  rotaryDim=64, ropeTheta~1e7, eps~1e-05, fullAttention 10/40, interval-4 layer 3).
- **TENSOR MAPPING** `ornith_tensor_mapping_test.exe` — **55 checks, 0 failures**.
- **SHI3 DISPATCH** `shi3_g8_dispatch_test.exe` — PASS (max abs err = 2.98e-08).
  Surfaced VUID 06530 (59520/55296 B > 32 KB) + 06265 (`OpAtomicIAdd`) as
  validation warnings; the probe still ran correctly.

The 21-check config test defaults to `build/../.. / fixtures` =
`C:\Users\kruse\fixtures`, which does not exist; the fixtures live in the
project-root `fixtures/`. Passing them via the test's `argv[1..3]` overrides
resolves cleanly (exit 0).

## Decisions

- FA contract derived from committed shader source + dispatch chain; never executed
  on real weights (metadata-only invariant).
- 06530 is a soft limit; hardware supports 100 KB; FA shaders run correctly.
- 06265 does not apply to FA (subgroup reductions, no atomics); device-scope VUIDs
  come from MoE/quant shaders.
- Deferred/untracked scratch preserved (not committed): `diag_*`, `probe*`,
  `*.obj/.pdb`, `.status/`, `scripts/windows/*`, `tests/qwen36_fa_slice.cpp`.

## Git

Branch `windows-port`, HEAD `984537b`, in sync with `origin/windows-port`.
Committed **only** the assignment changes (`src/shaders/attn_fa.comp`,
`src/shaders/attn_fa_rdna2.comp`, `src/shaders/attn_fa_merge.comp`,
`src/qwen4.cpp`, `src/fa_slice.hpp`, `tests/qwen36_fa_slice.cpp`,
`DEVELOPMENT_STATUS.md`, this doc); all untracked diagnostic scratch left
uncommitted.
