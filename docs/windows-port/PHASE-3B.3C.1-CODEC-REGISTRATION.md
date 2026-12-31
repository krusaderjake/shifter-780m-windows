# Phase 3B.3C.1 — Register a genuine SHI3-G8 codec as a native `sq::Codec` (correct storage accounting)

- **Scope:** bounded — register the genuine SHI3-G8 codec
  (`shi3-g8-a3s0-d0-s-raw-v1`) as a native `sq::Codec::SHI3G8` with correct storage
  accounting (`codec_bits`, `row_bytes`, descriptor round-trip), verified by a
  self-contained synthetic codec-storage test. **No** full-model reads, **no** GPU
  dispatch, **no** shader rebuild, **no** quantization of real weights. The production
  `row_bytes(SHI3G8)` in `codec.cpp` is unchanged by design — only the new test exercises
  it; the codec foundation lives in `src/codec.cpp` (no `Checkpoint` dependency).
- **New files (uncommitted, now committed):**
  - `src/codec.cpp` — self-contained translation unit for the four standalone codec
    functions (`codec_bits`, `row_bytes`, `codec_from_descriptor`, `codec_descriptor`)
    declared in `checkpoint.hpp`. No dependency on the `Checkpoint` class, so a
    codec-contract test can link `codec.cpp` alone.
  - `tests/shi3_g8_codec_test.cpp` — the synthetic codec-storage test (CMake target
    `shi3_g8_codec_test` in `CMakeLists.txt`). Synthetic data only: exercises the
    `sq::Codec` storage contract directly.
- **Modified files:** `src/checkpoint.hpp` (new `Codec::SHI3G8` enum + layout
  validation), `src/checkpoint.cpp` (`parse_map` SHI3 layout validation),
  `CMakeLists.txt` (`shi3_g8_codec_test` target + warning flags).
- **M2 (codec foundation):**
  - `codec_bits` — `SHI3G8 = 3` (coarse base-bit count; exact allocation is via
    `row_bytes`, decoupled from the base-bit count).
  - `row_bytes` — `SHI3G8 = k / 32 * 14` (14 bytes / 32-weight block = 3.5 bits/
    weight). The scale is stored separately and is **not** part of `row_bytes`.
  - `codec_from_descriptor("shi3-g8-a3s0-d0-s-raw-v1")` → `Codec::SHI3G8`;
    `codec_descriptor(SHI3G8)` → `"shi3-g8-a3s0-d0-s-raw-v1"` (canonical round-trip).
  - Existing codecs unchanged: `codec_bits(SQ4)=4`, `SQ5=5`, `SQ6=6`, `I8=8`,
    `SHI4P=4`; `row_bytes(SQ4,32)=17`, `SQ5=21`, `SQ6=25` (the base formula
    `k/32*(4*b+1)`); `row_bytes(SHI4P,512)=256`; `BF16=1024`, `F32=2048` (512).
- **M3 (test → PASS, exit 0):** `shi3_g8_codec_test.exe` — **all 62 checks PASS**,
  exit 0. Highlights:
  - `codec_descriptor(SHI3G8) = shi3-g8-a3s0-d0-s-raw-v1`;
    `row_bytes(SHI3G8,32) = 14`; density **3.5 bits/weight** at 32/64/512/4096.
  - 8×512 core packed payload = **1792** bytes (8 rows × 224); scale stored
    separately (`scale_out` 1024, `scale_in` 8192); total = core(1792) + scale_out(1024)
    + scale_in(8192).
  - Block-alignment rejection (`k % 32 == 0`); non-aligned dims rejected before use.
- **M3.5 (crash fix — the decisive assignment):** the previous M3.5 check
  (`tests/shi3_g8_codec_test.cpp`) crashed the build at `0xC0000409`
  (`STATUS_STACK_BUFFER_OVERRUN` / fail-fast) because its final assertion called
  `codec_from_descriptor("q3")` — an unsupported descriptor → `throw Error` —
  **without** a `try`/`catch`. The uncaught C++ exception hit `std::terminate` and the
  process died hard (the debug log stopping exactly at the prior check confirmed this;
  it was an uncaught exception, **not** a stack overflow). Two fixes:
  1. `q3` (and `iq3`, `gguf-q3`) wrapped in `try`/`catch`, verifying it is **rejected**
     (an `Error` is thrown — SHI3 must not be confused with conventional GGUF Q3/IQ3).
  2. `"shi4-g8-planar-v1"` removed from the `bad[]` unsupported set: it is a **valid**
     SHI4P descriptor (returns `Codec::SHI4P`, does not throw), so asserting it throws
     was wrong.
- **M3.6 (corrected pre-existing expectations):** the previous test asserted
  `row_bytes(SQ4,32)=13`, `SQ5=17`, `SQ6=21` — wrong. The base formula
  `k/32*(4*b+1)` yields **17/21/25**; corrected to match the formula output.
- **M3.7 (self-consistency):** core 1792 + scale_out 1024 + scale_in 8192, made the
  test internally consistent (was previously mismatched).
- **M4 (temporary debug harness cleaned up):** `tests/shi3_g8_debug_run.cpp` + the
  `shi3_g8_debug_run` CMake target served their purpose (isolated the crash and pinned
  the root cause above) and are **removed** — the `.cpp` file is deleted and the CMake
  target is deleted from `CMakeLists.txt`. Cleanup of the debug harness belongs to this
  assignment commit; the `.status\` probe artifacts remain uncommitted.
- **M5 (checkpoint):** commit **only** the assignment files — `src/codec.cpp` (new),
  `src/checkpoint.hpp`/`src/checkpoint.cpp` (modified), `tests/shi3_g8_codec_test.cpp`
  (new), `CMakeLists.txt` (modified), this doc + the `DEVELOPMENT_STATUS.md` entry;
  the deferred `tests\qwen36_fa_slice.cpp`, the `.status\` probes, and the
  `*.obj`/`*.pdb`/`_gguf_inspect.py` artifacts are left uncommitted. Normal push to
  `origin/windows-port`; verify sync.
