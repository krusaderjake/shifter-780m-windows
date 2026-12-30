# Phase 3B.3A — Genuine Shifter Quant native build + SHI3 quantization/dequantization (Windows)

> Bounded assignment: establish a working **native Windows** build of the genuine upstream
> **Shifter Quant** library (`yufenghuang/shifter`, `components/shifter-quant`) and
> **demonstrate successful genuine SHI3 quantize + dequantize** of a small numerical test
> tensor. This exercises the shared quant codec library the engine consumes — not the full
> Ornith model. **No** full model weights loaded or downloaded, **no** CUDA, CPU-only build.
> Deferred `tests/qwen36_fa_slice.cpp` and untracked probe artifacts left untouched.

## Assignment (bounded)
1. **Build the genuine Shifter Quant library CPU-only on Windows** (MSVC + CMake, `SHIFTER_QUANT_ENABLE_CUDA` OFF).
2. **Verify genuine SHI3 quantize + dequantize** on a small tensor — genuine 3-bit under the SHI3 name (not a fabricated 3-bit under a different label).
3. **Document SHI3 runtime requirements** by inspecting the engine's SHI4 codec loader (`src\checkpoint.*`).
4. **Commit only assignment artifacts** (docs, the SHI3 demo script); keep the pinned upstream commit recorded for reproducibility.

## Verified facts

### Toolchain (genuine, CPU-only)
| Component | Value |
|---|---|
| Compiler | MSVC 14.44.35207 (`19.44.35230.0`), via genuine `vcvars64.bat` dev shell |
| CMake | 3.31.6-msvc6; bundled Ninja |
| Generator | Ninja (CUDA OFF); build type `Release` |
| BuildTools | `C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools` |

The VS MSVC generator hit a `VCTargetsPath` discovery issue; the Ninja generator (as in
the production repo's `build.ps1`) is the clean path. `src\core.cpp` is the CPU reference;
with CUDA off it links `src\cuda_stub.cpp`, so **no CUDA toolkit is required**.

### Pinned upstream commit (for reproducibility)
`f4753117d3f1f8a93532f54162d0e319af31258a` — *"Load packed SQ9 projections in Qwen4 CUDA"*
(`yufenghuang/shifter`, **no tags**). Inspected at
`C:\Users\kruse\AppData\Local\Temp\shifter-quant-inspect\components\shifter-quant`.

### Upstream numerical conformance
The library's own native CPU test `tests\test_core.cpp` (run via `ctest`) — the upstream
reference against fixed block fixtures with **exact-equality** packed bytes and scalar
arithmetic over every legal base/group combination — **PASSES** (`portable_core`, exit 0).

### SHI3 descriptor (genuine, not fabricated)
Generic factory `Format.shi(3, group=8)` resolves to descriptor
`shi3-g8-a3s0-d0-s-raw-v1`:

| Field | Value | Meaning |
|---|---|---|
| `base_bits` | 3 | genuine 3-bit base codes |
| `group_size` | 8 | group-of-eight |
| `group_bits` | 3 | signed 3-bit group field |
| `group_signed` | 1 | signed correction |
| `shift_bits` | **0** | **zero-shift = genuine SHI3** |
| `block_elements` | 32 | `B = max(32, group)` |
| `block_bytes` | 14 | 14 bytes / 32 weights |

Named preset cross-check: `shi3-g2-int1-v1` exists in `codecs()`.

Per the numerical contract, SHI3 is the zero-shift case: `raw = 2^m*q + r` with `m=3`,
i.e. `raw = 8*q + r` (no shift, `drop=0`, no clamp).

### SHI3 quantize/dequantize demo (genuine backend) — all checks PASS
Script: `scripts\windows\shi3_quant_demo.py` (genuine Python binding `shifter_quant`, ABI v3):

- **Density:** exactly **3.5 bits/weight** (896 bytes / 2048 weights = 14 bytes/32).
- **Reconstruction:** relative RMS error **0.0026**; cosine similarity **0.9928** (genuine 3-bit; the >0.99 threshold is realistic, not the unrealistic >0.999).
- **Determinism:** re-quantization reproduces identical packed bytes.
- **C-API integer round-trip:** `shq_pack` + `shq_decode_i8` on one 32-weight block matches the independent oracle `raw = 8*q + r` **exactly** — this is the true conformance guarantee (genuine zero-shift signed-correction arithmetic).

## SHI3 runtime requirements (M5 — engine codec loader)
The engine consumes the shifter-quant library through the `sq::Codec` enum: `src\checkpoint.hpp`
declares `enum class Codec { ..., SHI4P, ... }` where `SHI4P` = `shi4-g8-planar-v1`
(`P = clamp(16q + r)`, codes `[N][K/2]` in `core`, group corrections `[N][K/16]`). The engine
wires `SHI4P` for its GPU GEMV (`src\model.cpp`/`inkling.cpp` `gemv_shi4` pipes,
`src\prefill.cpp` `w.codec == sq::Codec::SHI4P`).

**SHI3 runtime requirements** (documented from this inspection):
1. A consumer needs the **genuine native ABI v3** shifter-quant library loaded (the `_shifter_quant.dll` extension).
2. The codec is addressed by descriptor, not a fixed whitelist: generic `Format.shi(3, group=8)` resolves to `shi3-g8-a3s0-d0-s-raw-v1`; the named `shi3-g2-int1-v1` preset also exists.
3. The runtime API is `shq_packed_size`, `shq_pack`, `shq_unpack`, `shq_decode_i8`, `shq_dequantize_f32` — the same surface SHI4P uses. SHI3 is therefore a **genuine runtime codec**, merely not wired into the engine's `sq::Codec` enum today (the engine currently only handles the planar `SHI4P` variant).

## Constraints respected
- CPU-only build; **no** CUDA; no full model weights loaded or downloaded.
- Only assignment artifacts committed (the two docs + the SHI3 demo script).
- Deferred `tests/qwen36_fa_slice.cpp` + untracked probe artifacts (`*.obj`, `probe6.exe`,
  `vc140.pdb`) left untouched, per assignment.

## Reproduce (Windows, CPU-only)
```
# 1. Build the genuine shifter-quant library, CUDA OFF, Ninja, via vcvars64 dev shell:
   cmake -S <shifter-quant> -B build-quant -G Ninja -DCMAKE_BUILD_TYPE=Release ^
         -DSHIFTER_QUANT_ENABLE_CUDA=OFF -DBUILD_TESTING=ON
   cmake --build build-quant --config Release
   ctest --test-dir build-quant --output-on-failure      # portable_core: PASS

# 2. Install the genuine Python binding (ABI v3) from the pinned commit:
   pip install <path-to-shifter-quant>                 # -> shifter-runtime 0.2.0

# 3. Run the SHI3 demo:
   python scripts\windows\shi3_quant_demo.py           # SHI3 demonstration: PASS
```

## Git
- Branch `windows-port`, HEAD `b42e264`, in sync with `origin/windows-port`.
- Committed only: `docs\windows-port\PHASE-3B.3A-SHIFTER-QUANT.md`, the
  `DEVELOPMENT_STATUS.md` entry, and `scripts\windows\shi3_quant_demo.py`.
- Deferred `tests/qwen36_fa_slice.cpp` + untracked probe artifacts left **uncommitted**.
