# Phase 3B.4C — Ornith (qwen35moe) Tensor-Descriptor → Native Shifter Tensor-Contract Mapping

Branch `windows-port`, HEAD `3a196ff`. Metadata-only contract.

## Scope
Metadata-only: given a GGUF tensor *descriptor* (name, shape, ggml type id) derive
the native Shifter expert tensor-contract it maps to and the stacked-expert layout
math. **NO** weight/tensor-value reads, **NO** model loading, **NO** quantization,
**NO** shader/production routing changes. Ornith remains explicitly unsupported for
full execution; this never invokes any qwen4 execution path.

## Native expert contract (authoritative, from `src/qwen4.cpp:286` + `T4(L):119`)
```
text.layers.{L}.moe.experts.0.{gate,up,down}
```
The native expert slot is `0` (the stacked slot); all 256 stacked experts share it
and are resolved by the stacked layout math at runtime.

## Ornith expert tensor descriptor (recorded from both shards, read-only; roadmap §8)
```
blk.N.ffn_{down,gate,up}_exps.weight   BF16, shape (512, 2048, 256), ggml type 30
```
`256` is the stacked expert count and is the **TRAILING** dim (not the leading dim).
`2048` = `embedding_length` (ff_in), `512` = `expert_feed_forward_length` (ff_out).

## Files
- `src/ornith_tensor_mapping.hpp` — `TensorDescriptor`, `NativeContract`,
  `StackedLayout`, `map_expert`.
- `src/ornith_tensor_mapping.cpp` — `map_expert` implementation (name parse, expert
  dim detection, stacked layout math, guards).
- `tests/ornith_tensor_mapping_test.cpp` — validated metadata-only test (exit 0).
- `CMakeLists.txt` — `ornith_tensor_mapping_test` target (self-contained: compiles
  the mapping `.cpp`; links no engine/Vulkan).

## Mapping contract (`map_expert`)
1. Parse `blk.N` → `layer` (N). Parse the identifier between `ffn_` and `_exps` →
   projection (`gate`|`up`|`down`).
2. Guard: descriptor must be a 3-dim stacked expert tensor whose expert-count dim is
   present; reject non-3-dim, unknown/quantized ggml types, non-qwen35moe names.
3. Identify the stacked-expert dim (the shape element equal to the qwen35moe expert
   count, 256 — here the trailing 256). `per_expert = (all dims) / experts`.
4. `bytes_per_elem` from ggml type (30 → 2 for bf16).

## Stacked layout math
Expert `e` occupies flat elements `[e*per, (e+1)*per)` and the matching byte range,
where `per = 1,048,576` (= 512×2048) for the recorded descriptor:
- `total_elements` = 256 × 1,048,576 = **268,435,456**
- `payload_bytes` (bf16×2) = **536,870,912**
- `slice_bytes(0)` = (0, 2,097,152); `slice_bytes(255)` = (534,773,760, 536,870,912)
- Consecutive expert byte slices are adjacent (non-overlapping).

## Test results (`ornith_tensor_mapping_test.exe`, exit 0)
All checks PASS: native path derivation for down/gate/up across layers; stacked
layout math (experts=256 trailing, per_expert, total, payload, slices, adjacency);
guards reject unknown ggml type, 2-dim shape, non-qwen35moe name, invalid projection.

## Decisions
- Stacked-expert dim derived robustly as `(all dims)/experts`, so the slice math is
  independent of which dim carries the expert count (recorded descriptor has it
  trailing).
- Test is self-contained: constructs `TensorDescriptor`s from name+shape+type only;
  opens no file for weight/tensor-value inspection.

## Guard / safety
- Metadata-only invariant enforced by construction (no value reads, no model load,
  no production routing).
- `std::exception` caught during name parse (`try/catch` on `std::stoul`).
- Windows build via MSVC dev shell (`vcvars64.bat amd64`); batch records exit code
  (`run_mapping_test.bat`) and `e.what()` is surfaced through `check()` detail.

## Known limitations
- Ornith stays unsupported for full execution; this maps metadata only. No weights
  are verified against device — the descriptor/shape is recorded metadata, not a
  live read.
- Deferred/untracked scratch preserved (not committed): `diag_*`, `probe*`,
  `*.obj/.pdb`, `.status/`, `scripts/windows/*`, `tests/qwen36_fa_slice.cpp`.
