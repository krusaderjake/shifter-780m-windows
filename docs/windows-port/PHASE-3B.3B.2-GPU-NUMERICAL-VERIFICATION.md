# Phase 3B.3B.2 — Genuine SHI3-G8 Vulkan GPU Numerical Verification (AMD Radeon 780M)

- **Scope:** bounded — recover the uncommitted SHI3-G8 GPU implementation, correct its
  byte-offset arithmetic against the authoritative upstream Shifter Quant contract, and
  verify the genuine GPU-decoded mat-vec against the committed synthetic fixture
  (`fixtures\gpu_shi3_g8_verification.json`) on the **genuine AMD Radeon 780M**. Rebuild
  only the SHI3 shader (`src\shaders\shi3_g8.comp`) + GPU smoke test. **No** full-model
  reads, **no** quantization, **no** production codec changes, **no** permutation
  experiments.
- **Recovered implementation (uncommitted, now committed):** `src\shaders\shi3_g8.comp`
  (compute shader) + `tests\gpu_shi3_smoke_test.cpp` (production `vk::Gpu` end-to-end
  test, CMake target `gpu_shi3_smoke_test` in `CMakeLists.txt`).
- **M2 (corrected decoder):** the recovered shader had two byte-offset bugs vs the
  authoritative algorithm; both corrected:
  1. **Shader row-major block offset.** Recovered `uint block = b * 14u;` reads row 0's
     bytes for every row (block offset is row-dependent: `block = (i // 32) * 14` with
     `i = row*columns + col`). Fixed to `uint block = (row * p.blocks + b) * 14u;`
     (`p.blocks` = 16 blocks per row).
  2. **Dispatch workgroup count.** Recovered `gx = (rows + 31) / 32 = 1` dispatched only
     row 0. Fixed to `gx = rows` (one workgroup per matrix row).
  The `signed3` extraction (byte-vs-bit offset units, signed 3-bit extension, cross-byte
  fields, group correction `within//8`, `raw = 8*q + r`) and BF16 scale decode
  (`bf16_at`) already matched the authoritative algorithm and are unchanged.
- **M3 (genuine GPU verification):** rebuilt `shi3_g8.spv` via genuine `glslc
  --target-env=vulkan1.3`; validated with genuine `spirv-val --target-env vulkan1.3`
  (exit 0); ran `gpu_shi3_smoke_test.exe` on the AMD Radeon 780M (vendor `0x1002`,
  integrated). Decodes the **genuine** packed SHI3 bytes (no predecoded weights).
- **M3 (result):** `8 values compared`; **max abs err = 2.98e-08**, **max rel err =
  2.61e-08** (tolerance 1e-4, not relaxed); **0 non-finite**; **PASS**, **exit 0**.
  Repeatability: 3 separate process invocations, all exit 0 / MATCH. (The
  `vkDestroyDevice` leaked-objects message is a pre-existing `vk::Gpu` cleanup note, not a
  numerical or dispatch issue.)
- **M4 (checkpoint):** commit only the assignment files (`shi3_g8.comp`,
  `gpu_shi3_smoke_test.cpp`, `CMakeLists.txt`, this doc + the `DEVELOPMENT_STATUS.md`
  entry); the deferred `tests\qwen36_fa_slice.cpp`, the `.status\` probes, and the
  `*.obj`/`*.pdb`/`_gguf_inspect.py` artifacts are left uncommitted. Normal push to
  `origin/windows-port`; verify sync.
