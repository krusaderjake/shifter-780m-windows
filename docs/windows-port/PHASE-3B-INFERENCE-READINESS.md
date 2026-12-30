# Phase 3B.1A — Inference Readiness Assessment (Windows Port)

> Active checkpoint. This is a **bounded read-only assessment**: it establishes which model
> architectures, formats, and quantizations the engine supports, whether the Windows port is
> ready for inference, and recommends a first inference candidate. It **does not** download
> models, run inference, repair tests, edit production C++, or change system config.

## Assignment (bounded)
1. **A** — Document which model architectures the engine supports (documented upstream vs.
   source-demonstrated vs. experimental/unsupported).
2. **B** — Document which GGUF formats and quantizations (codecs) the engine supports.
3. **C** — Assess Windows inference readiness from source inspection (portability of the
   model-load + GPU-dispatch path).
4. **D** — Identify local model candidates on `kruserver` (bounded search, no weight loading).
5. **E** — Recommend the first inference candidate with an exact proposed invocation.
6. **F** — Classify inference-critical tests; assess the deferred `tests/qwen36_fa_slice.cpp`
   `_Float16` work.
7. **G** — Document limitations + next phase.

## Verified environment (kruserver) — reused from Phase 3A
- AMD Radeon 780M Graphics, driver `26.12.1 (LLPC)`, Vulkan 1.4.367, vendor `0x1002`,
  device `0x1900`, integrated.
- Visual Studio Build Tools 2022 17.14.47; MSVC 14.44.35207; Windows SDK/UCRT 10.0.26100.0.
- Genuine loader `C:\Windows\System32\vulkan-1.dll` (265 exports). Genuine LunarG SDK
  `C:\VulkanSDK\1.4.370.0`; `VULKAN_SDK` set; `<SDK>\Bin` on PATH.
- **Native engine built and verified (Phase 3A):** `build\engine.exe` (1,499,648 bytes, x64,
  Release) links against the genuine `vulkan::vulkan` loader; runs `usage: engine --model
  M.gguf --ids a,b,c [--gen N]` → return 1. All 122 `*.comp` shaders compiled + `vulkan1.3`
  validated (122/122). GPU compute smoke test PASS.
- **Hardware (this session):** 24,991 MB RAM (TianBei "MACO" / MacBook-style chassis, x64);
  C: ~473 GB free, D: ~440 GB free.

## Git state
- Branch `windows-port`, HEAD `fc0db17` (Phase 3A.4), up to date with `origin/windows-port`.
- Working tree carries the deferred `tests/qwen36_fa_slice.cpp` `_Float16` work (modified,
  uncommitted) and untracked probe artifacts (`conpty.obj`, `min_test.obj`, `probe*.obj`,
  `probe6.exe`, `vc140.pdb`, `trivial.obj`). **Left untouched** per assignment.

---

## A. Supported model architectures

Three architectures are supported. Distinguished here as **documented** (README/model card) vs.
**source-demonstrated** (actual recognition + dispatch code in the repo).

| Arch | `modelType` | Recognized profile / fmt | Source-demonstrated | Notes |
|---|---|---|---|---|
| **Qwen4-35B-A3B** (`qwen4exp`) | `qwen4_moe_text` | `qwen4-mapped-sq` / `ggml-qwen4-mapped-0.1` (Shifter model-map GGUF); or a whole llama.cpp GGUF with `general.architecture == "qwen4exp"` | `src\model.cpp` `isQwen4_` (line 67); `src\qwen4.cpp`; ple.hpp/ple-hash; exl3_loader.cpp lines 1460–2073 | Text + vision (mmproj) + SSD engram (PLE) + MTP + QSA (LoRA) + speculative decode |
| **Inkling-2-Mini** (`inkling2_loop_text`) | `inkling2_loop_text` | `inkling2-mapped-sq` / `ggml-inkling2-mapped-0.1` | `src\model.cpp` `isInkling_` (line 66); `src\inkling.cpp` (lines 1, 66, 72, 295) | Loop MoE + **DSpark** drafter (NOT MTP); ~16.7 GiB, smallest supported |
| **Qwen3.6-35B-A3B** (`qwen35`) | `qwen35` | `qwen35-mapped-sq` / `ggml-qwen35-mapped-0.1` | `src\checkpoint.cpp` line 143/160, `src\checkpoint.hpp` line 1 | Dense-residual coding baseline; SQ4 + MTP |

**How recognition works (source-demonstrated):** `src\checkpoint.cpp` parses the GGUF's
`shifter.schema` profile and `format` fields (`parse_codec`/`parse_fmt`), and
`src\model.cpp` maps `config.modelType` → `isInkling_`/`isQwen4_` gates; dispatch then routes to
`inkling.cpp` or `qwen4.cpp`. A whole llama.cpp GGUF is recognized when `general.architecture`
is set and no `shifter.schema` is present (`checkpoint.hpp` line 85; `exl3_loader.cpp` line
1460). Anything outside these three `modelType` values is not supported — the Qwen4 path
explicitly throws `GGUF architecture "…" is not supported (qwen4exp only)` (`exl3_loader.cpp`
line 2033).

**Unverified by this assessment:** actual decode dispatch on the 780M and end-to-end token
generation (that is Phase 4). The above is recognition + dispatch wiring, which is what the
source proves.

---

## B. Supported formats / quantizations (codecs)

The codec enum in `src\checkpoint.hpp` and the `codec_bits`/`row_bytes` arithmetic in
`src\checkpoint.cpp` enumerate the supported per-tensor weight packings.

| Codec | Bits | Recognized by | Comments |
|---|---|---|---|
| `SHI4P` (SHI4) | 4 | `codec_bits` returns 4; `src\model.cpp` `shi4_*` dispatch | RDNA3-native integer packing; engine's signature format |
| `SQ4` | 4 | `row_bytes` `k/32*(4*b+1)` | Shifter scalar quant |
| `SQ5` | 5 | same formula | Shifter scalar quant |
| `SQ6` | 6 | same formula | SHI4 checkpoints use `SQ6` head |
| `I8` (int8-channel) | 8 | `row_bytes` returns `k`; llama.cpp `Q8_0` | Matches `dspark-...-Q8_0.gguf` in the local cache |
| `BF16` | 2 | `row_bytes` returns `k*2` | Baseline fp |
| `F32` | 4 | `row_bytes` returns `k*4` | Baseline fp |
| `EXL3` | — | `src\exl3_loader.cpp` | exllav3 trellis quant; native `mul1` trellis engine |
| `GGML` (general) | varies | `checkpoint.hpp` line 104 | llama.cpp quants: `Q4_0…Q8_0`, `Q2_K…Q6_K`, `IQ1_S…IQ4_XS`, `IQ4_NL`, `MXFP4`, `F16`; Unsloth `UD-*` |

**Documented quantization surface (README):** SHI4, SQ4, EXL3, and the full llama.cpp GGUF
quants. **Source-demonstrated:** the codec enum + `row_bytes` arithmetic prove the packing
math for SHI4/SQ4/SQ5/SQ6/I8/BF16/F32; `exl3_loader.cpp` proves EXL3; `checkpoint.hpp` line 104
+ `exl3_loader.cpp` qwen4exp path proves the general GGUF case.

**F16 note:** the local cache holds `mmproj-Inkling-2-Mini-F16.gguf`. F16 is a valid GGML
weight type (used by the vision `mmproj` projector), consistent with the README's
`mmproj-F16.gguf` companion files. It is a projection-head model, not a text-inference model.

---

## C. Windows inference readiness (source inspection)

The model-load + GPU-dispatch path is the same code that Phase 3A already built, compiled, and
validated on the 780M. The remaining unverified step is loading real weights and dispatching
decode on-device (Phase 4). Readiness of each link:

| Link | Windows portability | Evidence |
|---|---|---|
| **mmap model read** | `eng::MappedFile` (`src\mapped_file.hpp`): `CreateFileW`/`GetFileSizeEx`/`CreateFileMappingW`/`MapViewOfFile`/`UnmapViewOfFile`, RAII via `std::vector<MappedFile>` + move ctor | Compiles + links cleanly (Phase 3A); genuine Windows API |
| **POSIX fd (pread / posix_fadvise / EXL3 scatter)** | `src\posix_shim.hpp`: genuine UCRT `_open_osfhandle`/`_get_osfhandle`/`_close`; `open`→`CreateFileW`, `pread`→`ReadFile`/OVERLAPPED, errno preserved | Verified by successful build; retained fd lets `upload_stage_fd` `::pread` + `release_exl3_page_cache` keep their paths |
| **Metadata / tensor discovery** | `std::filesystem::path`, `nlohmann::json`, `std::regex` — standard C++20 STL, cross-platform | Pure C++; no platform symbols |
| **GPU device select + dispatch** | `src\vk.cpp` / `src\vk.hpp` (genuine loader, Windows device-enum fixes from Phase 2B) | `vk_device_test` + `vk_diagnostic` SUITABLE; 122 shaders validated; GPU smoke PASS |
| **Prefill / decode dispatch** | guarded `<unistd.h>` in `prefill.cpp`/`ple.hpp`; `SYSTEM_INFO` page-size guard in `exl3_loader.cpp`; `#DNOMINMAX`; AVX-512 excluded under MSVC (scalar path retained) | All resolved in Phase 3A; build succeeds |

**Conclusion:** the Windows port is **inference-ready at the engine level** — every
portability-sensitive link in the load→dispatch path is genuine-Windows-API or standard C++20,
already compiled and validated on the 780M. The single unverified step is real-weight model
inference (Phase 4), which is exactly the next milestone.

---

## D. Local model candidates (kruserver, Hugging Face cache)

Bounded search (no download). Findings:

| File | Size | Arch | Quant | Standalone inference? |
|---|---|---|---|---|
| `…\models--drofn--Inkling-2-Mini-8GB-GGUF\…\dspark-Inkling-2-Mini-Q8_0.gguf` | 0.37 GB | Inkling-2-Mini | `Q8_0` (int8-channel / I8) | **No** — this is the **DSpark drafter** (`intuit/Inkling-2-Mini-dspark`), used for speculative decoding, not a main checkpoint |
| `…\…\mmproj-Inkling-2-Mini-F16.gguf` | 0.60 GB | Inkling-2-Mini | `F16` | **No** — the **vision projection head** (`mmproj`), not a text model |

**No full standalone inference checkpoint is present locally.** The cache holds only the
Inkling companion pieces (DSpark drafter + F16 vision projector), consistent with the README's
`Inkling-2-Mini-SHI4.gguf` (main) + `Inkling-2-Mini-DSpark.gguf` (draft) split.

---

## E. Recommended first inference candidate

**Recommendation: Inkling-2-Mini SHI4** (`chrisjaustin/Inkling-2-Mini-SHI4-GGUF`), the smallest
supported model (~16.7 GiB, fits a 24 GB machine) and the one that exercises the engine's
signature SHI4 format. It is fully documented and is the natural first real-weight test on the
Windows port.

**Exact proposed invocation (next phase — NOT run this assessment):**
```
# Native engine (text + decode; DSpark drafter enables speculative MTP):
build\engine.exe --model models/inkling2/Inkling-2-Mini-SHI4.gguf \
  --ids <tokenizer_ids> --gen 32
# Serving form (auto-detects arch, chat template, --spec-k 7 for DSpark K=7):
python serve.py --model models/inkling2/Inkling-2-Mini-SHI4.gguf \
  --draft models/inkling2/Inkling-2-Mini-DSpark.gguf --port 8000
# Launcher:  scripts\serve-inkling.sh
```
The local `dspark-Inkling-2-Mini-Q8_0.gguf` (`Q8_0`/I8) is a valid drafter weight file and could
be wired as `--draft` once the SHI4 main checkpoint is present; the local `mmproj-*.F16` is the
vision companion. **Downloading the SHI4 main checkpoint is out of scope for this Phase 3B.1A
assessment** — the recommendation documents the target; the download + first decode run is Phase 4.

---

## F. Inference-critical test classification + deferred `_Float16` work

- `tests\qwen36_fa_slice.cpp` exercises the **FlashAttention prefill slice** — an
  inference-critical path (deterministic mat-checks against the reference). Its pending
  `_Float16` insertions (62 add / 1 delete, per the assignment) are a **test-correctness**
  change, not a production fix. **Action: preserve, do not repair this session.**
- Other `tests\*.cpp` that touch decode/moe/mtp/vision would become inference-critical once
  weights are loaded; classify as Phase-4 verification targets (compile + run on `kruserver`).

## G. Limitations & next phase
- **Assessment-only:** no model was loaded, no inference ran, no test was compiled/run, no C++
  was changed. The 780M decode dispatch is asserted from source + the Phase 3A build, not
  re-run here.
- **Next phase (Phase 4):** download the recommended checkpoint (bounded HF scope), run the
  proposed invocation on `kruserver`, and let the real decode exercise the Windows port end-to-end.
- **Deferred work preserved:** `tests/qwen36_fa_slice.cpp` `_Float16` + untracked probe artifacts.

## Commits this session
None. Assessment delivered as documentation only; branch `windows-port` left in sync with
`origin/windows-port`; deferred test work and probe artifacts left uncommitted.
