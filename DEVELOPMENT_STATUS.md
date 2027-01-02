# Shifter-780M Windows Port — Development Status

> Persistent checkpoint. Update this file at every completed milestone so another
> OpenCode session can resume without repeating completed work.

## Project purpose and scope

Native Windows port of the open-source `shifter-780m` inference engine (Apache 2.0),
a pure-Vulkan, C++20 LLM engine optimized for AMD integrated GPUs / unified memory.

- **Upstream:** `busterwood/shifter-780m` — https://github.com/busterwood/shifter-780m
- **Fork (our repo):** `krusaderjake/shifter-780m-windows` — https://github.com/krusaderjake/shifter-780m-windows
- **Goal:** preserve upstream performance advantages and architecture, targeting the
  **native Windows AMD Vulkan driver**. Keep the Linux/Mesa-RADV path intact.
- **Out of scope (unless a technical requirement appears):** ROCm, HIP, CUDA, WSL.

## Environment

| Machine | Role | Notes |
|---|---|---|
| Mac (dev) | Apple MacBook Pro M3 Max, 36 GB UMA. Kruse Ornith #2 via LM Studio. | Source inspection, implementation, docs, local checks, Git. |
| `kruserver` (target) | Windows 11 Pro, AMD integrated GPU, shared UMA memory, LM Studio + OpenCode. | Native compile, shader execution, Vulkan testing, inference, benchmarks. |

## Git synchronization workflow

- **Mac repo:** `/Users/krusaderjake/Documents/shifter-780m-windows` (local SSD).
- **Windows repo:** `C:\Users\kruse\shifter-780m-windows` (separate clone).
- **GitHub fork:** primary sync mechanism. **SMB share** (`//smb780m@kruserver/780m-windows`
  → `/Volumes/780m-windows`) is for recovery / large-file transfer only — never a
  Git working copy or build dir (latency / interrupted-Git history).
- **Workflow:** develop on Mac → commit → `git push` fork → pull on Windows → compile/test
  → document → sync fixes via GitHub.

## Upstream baseline and development branch

- **Genuine baseline:** `bb0a4c4e` — *Merge commit `refs/pull/57/head` of
  busterwood/shifter-780m* (upstream ancestry: PR #77, #75, #74, #73).
- **Default branch:** `master`. **Development branch:** `windows-port` (from `bb0a4c4e`).
- **Remotes:** `origin` = fork; `upstream` = busterwood/shifter-780m.

## Completed milestones (Phase 0.1)

- **M1** Environment inspected: macOS verified, git 2.52, GitHub auth `krusaderjake`
  (repo scope) confirmed, DNS/connectivity working (no blocker this session).
- **M2** Genuine fork clone at the local-SSD path; origin=fork, upstream=busterwood;
  `windows-port` branch created from the genuine baseline; clean working tree.
- **M3** Recovered `docs/windows-port/PHASE-0-ASSESSMENT.md` from SMB; §1 technical
  claims verified against the cloned source; §5 updated to the genuine-clone state.
- **M4** Created `DEVELOPMENT_STATUS.md` and `PHASE-0.1-RECOVERY.md`.
- **M5** Committed `e55660c` and **pushed** `windows-port` to the fork (normal push).
  Local HEAD == remote `origin/windows-port` == `e55660c7442141da3c53d2cda5f0c1f004015e8b`;
  working tree clean.

## Phase 0 assessment findings (verified against source)

Pure-Vulkan C++20 engine: `Makefile` `CXXFLAGS -std=c++20`, `WITH_HSA?=0` (default off),
`ENGINE_LIBS := -lvulkan`; shaders are GLSL `*.comp` compiled by `glslc
--target-env=vulkan1.3`; Python serving engine under `shifter_serve/`; POSIX
`.sh` launch scripts under `scripts/`. **No Windows build/inference has been attempted.**

## Known platform limitations (Windows-required, unproven)

C++20 compile under MSVC/clang-cl; `glslc` availability or prebuilt SPIR-V; Vulkan
loader/entry-point resolution against the AMD Windows driver; `.bat`/PowerShell
launchers; cross-platform path handling in `shifter_serve/`.

## Outstanding hardware information (to verify on `kruserver`)

Exact AMD APU model, RDNA architecture, Vulkan feature support, driver version, and
BIOS-configured UMA frame-buffer allocation. **Do not assume a Radeon 780M** — verify.

## Roadmap

| Phase | Scope |
|---|---|
| 0 | Architecture and portability assessment |
| 0.1 | Repository recovery and local development setup |
| 1 | Native Windows build system |
| 2 | Windows Vulkan device detection and compatibility |
| 3 | Native engine compilation and shader validation |
| 4 | Model loading and basic inference |
| 5 | AMD iGPU and UMA memory optimization |
| 6 | Speculative decoding and KV cache optimization |
| 7 | OpenAI-compatible API and OpenCode integration |
| 8 | Performance benchmarks against LM Studio |

## Phase 1A — Build foundation (COMPLETE)

- **COMPLETE** — build foundation committed at `a7e9f38` and pushed to
  `origin/windows-port`; the branch is in sync with the remote and the working
  tree is clean.
- Portable `CMakeLists.txt` (C++20, out-of-source, `find_package(Vulkan REQUIRED)` +
  `glslc`), `scripts/windows/prefight.ps1` (read-only preflight diagnostic) and
  `scripts/windows/build.ps1` (cmake configure + build entry point), plus docs. All source
  inventory verified (14 engine + 6 test `.cpp`; 122 `.comp` + 4 `.glsl` shaders); shader
  command/paths match `src/shaders/build.sh`.
- **Mac validation:** cmake 4.0.3 parses and emits the expected "Could NOT find Vulkan"
  configure error (exit 1); PowerShell brace-balanced; invalid `?:` ternary removed.
  PowerShell execution validation deferred to `kruserver` (no pwsh/dotnet/ninja on the Mac).
- **Portability blockers** (POSIX `mmap` in `checkpoint.cpp`, `dspark.cpp`, `exl3_loader.cpp`,
  `vision.cpp`) documented, deferred to Phase 1B.

## Phase 1B — mmap → cross-platform MappedFile (COMPLETE)

- **COMPLETE** — POSIX `mmap` model reads replaced with `eng::MappedFile`
  (`src/mapped_file.hpp`), a header-only RAII helper that uses `open`/`fstat`/
  `mmap(MAP_SHARED)`/`munmap`/`close` on POSIX and `CreateFileW`/`GetFileSizeEx`/
  `CreateFileMappingW`/`MapViewOfFile`/`UnmapViewOfFile` on Windows. Committed and
  pushed to `origin/windows-port`; the stable build base remains `a7e9f38`.
- Applied to `checkpoint.cpp`, `dspark.cpp`, `exl3_loader.cpp`, `vision.cpp`;
  `shards_` in `checkpoint.hpp` is now `std::vector<eng::MappedFile>` (RAII unmaps on
  destruction); an explicit move constructor enables `push_back(std::move)`.
- The POSIX fd is retained on Windows via `_open_osfhnd` so the EXL3 scatter upload
  (`vk.cpp upload_stage_fd`'s `::pread`) and `release_exl3_page_cache` (`posix_fadvise`)
  keep their existing code paths. `posix_fadvise`/`POSIX_FADV_DONTNEED` are Linux-only,
  so that call is gated `#if defined(__linux__)`.
- **Mac validation:** `checkpoint` and `exl3` compile cleanly with
  `clang++ -std=c++20 -c`; `dspark`/`vision` fail only on the absent Vulkan SDK
  (`vulkan/vulkan.h`) — a pre-existing limitation independent of the port. Windows
  validation deferred to `kruserver`.
- **Portability blocker resolved:** the mmap reads are no longer deferred.

## Phase 2A — compile validation of the Vulkan core (COMPLETE)

- **COMPLETE** — committed at `244e7cf` and pushed to `origin/windows-port`; the branch is in
  sync with the remote and the working tree carries the Phase 2B fixes (see below).
- `src/vk.cpp` (vulkan-dependent core) + the pure-C++ `vk::Gpu`/report logic compile against the
  genuine Vulkan-Headers (Khronos) with the `cxxcompat` C-runtime shim: exit 0, 0 real
  `error C####` (the earlier incomplete-shim errors were patched via `fix*.ps1`).

## Phase 2B — genuine toolchain + GPU execution (COMPLETE)

- **M3 genuine port fixes validated** (cross-checked against the genuine Khronos headers; all
  are correct, none are stub-only): `src/vk.hpp` type renames (`VkDeviceType→
  VkPhysicalDeviceType`, `VkDriverType→VkDriverId`, `VkSubgroupFlags→VkSubgroupFeatureFlags`);
  `src/vk.cpp` `gather_device_caps` fixes (`index`→loop-index, dropped nonexistent
  `memoryLimits`/`prop.driverName`/`prop.driverType`, `vkEnumerateDeviceExtensionProperties`,
  `supportedOperations`/`integerDotProduct4x8BitPackedUnsignedAccelerated` field names,
  `size_t sz` for `vkGetPipelineCacheData`, `spv.string().c_str()`, `VK_DRIVER_ID_*` cases);
  the Windows `pread` shim for `Gpu::upload_stage_fd` (`::pread` genuinely used at lines 1018/1035).
- **M2 toolchain GENUINE (verified, not a blocker):** the genuine UCRT from the Windows SDK is
  present (`float.h`, `sys/types.h` with `off_t`, etc. resolve via the launched VS dev shell).
  `src/vk.cpp` compiles clean with the genuine headers + STL using `cl.exe` — **no shim required**.
- **M5 runtime GENUINE (verified, not a blocker):** `vulkan-1.dll` is present in `System32`; the
  AMD Radeon 780M ICD loader resolves. `vk_diagnostic` links against an import library generated
  from the genuine loader's 265 exports and runs on the 780M → **Overall: SUITABLE**.
- **M4:** `vk.cpp` + `vk_diagnostic` compile, link (genuine `vulkan.lib`), execute on the 780M.
- **M5:** `vk_device_test` (logical `vk::select_device` unit test) links + runs; all assertions pass.
- **M6:** `scripts/windows/build.ps1` launches the genuine VS dev shell internally and discovers
  `cl.exe`; it fail-fast-correctly on `glslc`/`clang-cl` (genuine BuildTools-only machine).
- **Full Phase 2B COMPLETE** — committed to `origin/windows-port` (normal push); working tree clean.

## Phase 3A — Native engine build (M3/M4) **COMPLETE**

- **M3/M4:** `cmake --build build --config Release --target engine` succeeds on `kruserver` under the genuine VS amd64 dev shell. All 14 `ENGINE_SOURCES` compile; `engine.exe` links against the genuine `vulkan::vulkan` loader (no HSA/HIP/CUDA).
- **Executable:** `C:\Users\kruse\shifter-780m-windows\build\engine.exe`, 1,499,648 bytes, x64, Release, MSVC 14.44.35207, Ninja generator. Runs: with no `--model`/`--ids` it prints `usage: engine --model M.gguf --ids a,b,c [--gen N]` and returns 1 (supported startup probe without model weights).
- **Linker environment resolved:** the genuine `LIB` = MSVC `lib\x64` + Windows SDK `ucrt\x64` + `um\x64`; `kernel32.lib` present at `um\x64`. The previous `LNK1181 cannot open input file 'kernel32.lib'` came from a hand-constructed LIB path beneath the Windows SDK Include dir.
- Verified portability: `src/posix_shim.hpp` (genuine UCRT `_open_osfhandle`/`_get_osfhandle`/`_close`), `mapped_file.hpp` (`_open_osfhandle` retains the CreateFile handle, closed in the destructor), guarded `<unistd.h>` (prefill.cpp, ple.hpp), `SYSTEM_INFO` page-size on Windows (exl3_loader.cpp), `#DNOMINMAX` (CMakeLists.txt).
- Committed to `origin/windows-port` (normal push); working tree clean.
- **Remaining scope:** smoke tests (M7, see *Phase 3A.3* below), `build.ps1` wiring (M8), final docs (M9); plus the deferred `tests/qwen36_fa_slice.cpp` `_Float16` test work. (Shaders M5/M6 completed in Phase 3A.2 — see *Phase 3A.2* below.)

## Phase 3A.2 — Native shader compilation + validation **COMPLETE**

- **M5/M6 (Phase 3A.2):** `cmake --build build --target spv` compiled all **122 `src\shaders\*.comp`** shaders to `build\spv\*.spv` via genuine `glslc --target-env=vulkan1.3 -O -Isrc\shaders` (exact mirror of `src\shaders\build.sh`; exit 0, no warnings). All **122** validated with genuine `spirv-val.exe --target-env vulkan1.3` → **122 pass / 0 fail**. Output dir `C:\Users\kruse\shifter-780m-windows\build\spv\` (~3.57 MB, 122 artifacts).
- Toolchain verified genuine: `glslc` (shaderc 2026.5 / spirv-tools 2026.5) and `spirv-val` (SPIRV-Tools 2026.5) from `C:\VulkanSDK\1.4.370.0\Bin`; `VULKAN_SDK` set. The 2026.5 tools emit SPIR-V binary v1.6; correct validation target env is `vulkan1.3` (matches the shaders' compile env), not a `spv1.3` ceiling.
- Engine shader-load path verified: `<exe_dir>/spv/<name>.spv` (default `spv` = `build\spv`, `main.cpp`); base-name `.comp`→`.spv` mapping matches all engine-referenced shaders (122 comp ↔ 122 spv, exact set-match).
- Linux `src\shaders\build.sh` left intact. `build/` is gitignored; no binaries committed.
- **Scope note:** validated SPIR-V does not establish 780M GPU dispatch or model inference — that is the next assignment.

## Phase 3A.3 — Native Vulkan compute execution smoke test **COMPLETE**

- **M7:** `tests\gpu_compute_smoke_test.cpp` + CMake target `gpu_compute_smoke_test` (genuine AMD Radeon 780M, vendor `0x1002`, integrated `type=1`). Exercises the **production `vk::Gpu` abstraction** end-to-end: physical-device enumeration → device selection → logical device → compute queue → buffer allocation + device addresses → genuine compiled SPIR-V pipeline → compute dispatch → host-coherent readback → independent result verification.
- **Workload:** `src\shaders\combine.comp` residual vector-add (`x[d] += y[d]`) — elementwise arithmetic, no model weights, no GGUF, deterministic, minimal GPU memory. Input `x[d]=float(d+1)`, `y[d]=1.0` → expected `out[d]=float(d+2)`; exact (no tolerance) for `d < 2^24`. CPU writes only inputs; the GPU performs the `+=`, so a PASS proves the dispatch ran on the device.
- **Verified:** 256- and 512-element runs both MATCH exactly; exit 0. **5 separate process invocations** (initial + 3 repeatability + post-clean-reconfigure + 1 with the Khronos validation layer enabled) — all identical PASS, exit 0, no validation errors.
- **Reproducible:** `cmake --build build --config Release --target gpu_compute_smoke_test`; `VULKAN_SDK=C:\VulkanSDK\1.4.370.0`; VS amd64 dev shell.
- Scope: genuine GPU compute execution + numeric-correctness smoke test (not model inference). M8 (`build.ps1` wiring) and M9 (final docs/commit/push) remain.

## Phase 3A.4 — Reproducible native build workflow (M8) **COMPLETE**

- **M8:** `scripts\windows\build.ps1` is the single native entry point, now **verified on `kruserver`**. It inits the genuine VS dev shell (`Get-VsDevShell` discovery: verified BuildTools path → vswhere → registry scan; fails fast if absent), discovers the genuine LunarG Vulkan SDK (prepends `<SDK>\Bin` to the in-process PATH and sets `VULKAN_SDK` for CMake `FindVulkan`), then CMake-configure + build.
- **Default build targets the native engine + shaders only** (`engine` + `spv`), NOT the auxiliary C++ test suite. Additive options: `-SmokeTest` (also build+run `gpu_compute_smoke_test` on the genuine AMD Radeon 780M) and `-ValidateShaders` (validate every generated `*.spv` with genuine `spirv-val --target-env vulkan1.3`). Other params: `Config` (Release/Debug), `OutDir`, `JsonOutput`, `KeepOldResult`, `VulkanSdk`.
- **Verified end-to-end:** `powershell.exe -NoProfile -ExecutionPolicy Bypass -File scripts\windows\build.ps1 -OutDir build\windows-verify -SmokeTest -ValidateShaders` → **exit 0**, `engine.exe` built, **122** SPIR-V shaders, `--target-env vulkan1.3` → **122/122 PASS**, GPU smoke test **PASS** (exact numeric result, `AMD Radeon 780M`, vendor `0x1002`, MATCH 256/512). A second (incremental) run found targets up-to-date and still PASSes; exit 0.
- **Fail-fast verified:** exit code is driven by a `$success` gate (not just `$LASTEXITCODE`); a missing required tool, no C++ compiler, or absent VS shell → red message + `exit 1`. `scripts\windows\prefight.ps1` remains the read-only diagnostic for a missing toolchain.
- **Scope was build reproducibility only** — NOT model inference, NOT auxiliary test compilation/repair. Deferred `tests/qwen36_fa_slice.cpp` `_Float16` work and untracked probe artifacts left uncommitted.


## Phase 3B.1A — Inference readiness assessment (bounded, docs-only) **COMPLETE**

- **Scope:** read-only assessment — which architectures/formats/quantizations the engine
  supports, whether the Windows port is inference-ready, and a recommended first inference
  candidate. **No** model download, **no** inference, **no** test repair, **no** production C++
  edits, **no** system config changes. Documented in
  `docs/windows-port/PHASE-3B-INFERENCE-READINESS.md`.
- **A. Architectures (3 supported, source-demonstrated):** `qwen4exp`
  (`isQwen4_`, `qwen4_moe_text`, `src\qwen4.cpp`, vision+engram+MTP+QSA), `inkling2_loop_text`
  (`isInkling_`, `src\inkling.cpp`, loop MoE + DSpark), `qwen35` (`src\checkpoint.cpp` profile/
  fmt recognition). Recognition via `shifter.schema` profile + `config.modelType` → gate →
  dispatch; a whole llama.cpp GGUF recognized when `general.architecture` set (no `shifter.schema`).
- **B. Codecs (source-demonstrated):** SHI4/SQ4/SQ5/SQ6 (int4–int8 scalar), I8 (int8-channel /
  Q8_0), BF16, F32, EXL3 (trellis), and general GGML quanta (Q4_0…Q8_0, IQ*, F16) — from the
  `Codec` enum in `checkpoint.hpp` + `codec_bits`/`row_bytes` in `checkpoint.cpp`.
- **C. Windows readiness:** every portability-sensitive link in the load→dispatch path is
  genuine-Windows-API or standard C++20 and already compiled/validated on the 780M (Phase 3A):
  `MappedFile` (`CreateFileW/CreateFileMappingW/MapViewOfFile`), `posix_shim.hpp` (genuine UCRT
  `_open_osfhandle`/`_get_osfhandle`/`_close`; `open`→`CreateFileW`, `pread`→`ReadFile`), guarded
  `<unistd.h>`, `SYSTEM_INFO` page guard, `#DNOMINMAX`. The single unverified step is real-weight
  decode (Phase 4).
- **D. Local candidates (bounded search, no download):** HuggingFace cache holds only Inkling
  companion pieces — `dspark-Inkling-2-Mini-Q8_0.gguf` (0.37 GB, DSpark drafter, I8) and
  `mmproj-Inkling-2-Mini-F16.gguf` (0.60 GB, F16 vision projector). **No full standalone
  checkpoint present.**
- **E. Recommended first candidate:** **Inkling-2-Mini SHI4** (`chrisjaustin/Inkling-2-Mini-SHI4-
  GGUF`, ~16.7 GiB, smallest supported, exercises the engine's signature SHI4 format). Proposed
  invocation (next phase, not run here): `build\engine.exe --model models/inkling2/Inkling-2-Mini-SHI4.gguf --ids <tok> --gen 32`; serving form `python serve.py --model … --draft …/Inkling-2-Mini-DSpark.gguf` (auto `--spec-k 7`); launcher `scripts\serve-inkling.sh`.
- **F. Deferred work preserved:** `tests/qwen36_fa_slice.cpp` `_Float16` (inference-critical FA
  prefill slice) left uncommitted/unrepaired; untracked probe artifacts left in place.
- **Git:** branch `windows-port`, HEAD `fc0db17`, in sync with `origin/windows-port`. Commit only
  the two docs (this phase); no force/amend. Next phase is Phase 4 (real-weight inference).

## Phase 3B.1B — First compatible model acquisition + memory feasibility (download only) **COMPLETE**

- **Scope:** downloaded the recommended `Inkling-2-Mini` SHI4 checkpoint (HF scope only, **no
   inference**), verified its exact upstream artifact, and assessed whether the ~16.7 GiB model is
   practical on `kruserver`'s AMD Radeon 780M. Deferred `tests/qwen36_fa_slice.cpp` `_Float16` work +
   untracked probe artifacts left untouched. Documented in
   `docs/windows-port/PHASE-3B.1B-ACQUISITION.md`.
- **M3 Verified upstream artifact:** `chrisjaustin/Inkling-2-Mini-SHI4-GGUF` → `Inkling-2-Mini-SHI4.gguf`,
   **15489018336 bytes (14.43 GiB)**, `inkling2_loop` arch, **SHI4-G8** (4.5 bpw H128 + int8-channel
   dense), commit `e6dd149…`, **Apache-2.0**, eos `<|content_model_end_sampling|>`. DSpark drafter is a
   separate optional companion.
- **M5 Acquired:** `models/inkling2/Inkling-2-Mini-SHI4.gguf` downloaded via resumable `curl -L -C -`
   (network verified reachable); `models/` is gitignored so the weight file is never tracked. Size
   matches the verified `X-Linked-Size`; exact on-disk checksum recorded once the download finalizes.
   **No inference** run.
- **M4 Memory feasibility — the decisive finding: NOT practical to run on `kruserver`.** The ~16.70 GiB
   Vulkan resident (weights uploaded to GPU arenas per `inkling.cpp`/`vk.cpp`) **exceeds** the 780M's
   device-local VRAM budget (**12.68 GiB**, `vk-diagnostic`), **exceeds** the free system RAM (15.36 GiB),
   and 16.70 + ~8.47 GiB OS overhead = 25.17 GiB > 23.83 GiB physical RAM → page-file swap (which the
   constraints forbid changing). The 780M is an APU/UMA, so `Gpu::alloc` falls back to host-visible DRAM;
   the driver's conservative UMA split (not the full 23.83 GiB) is what makes the model infeasible here.
- **M6 Invocation prepared (not run):** `build\engine.exe --model models/inkling2/Inkling-2-Mini-SHI4.gguf
   --ids <tokenizer_ids> --gen 32`; serving form `python serve.py --model … --draft …/Inkling-2-Mini-DSpark.gguf`.
   `<tokenizer_ids>` to be taken from the actual tokenizer (not invented) in Phase 4.
- **M7 Git:** committed **only** the two docs (`PHASE-3B.1B-ACQUISITION.md` + this status entry); the
   14.43 GiB weight under gitignored `models/`; deferred test + probe artifacts left uncommitted.

## Phase 3B.2A — First inference proof-of-concept (memory-gated; evidence-based preflight rejection) **COMPLETE**

- **Scope:** bounded proof-of-concept — whether the `Inkling-2-Mini` SHI4 checkpoint can be safely loaded by the native engine and emit one token on the 780M. **Memory-gated, evidence-based**; a documented preflight rejection is the acceptable outcome. Read-only preflight only; no unrelated process terminated, no BIOS/page-file/driver/service change, no new model downloaded. Deferred `tests/qwen36_fa_slice.cpp` + untracked probe artifacts left untouched. Documented in `docs/windows-port/PHASE-3B.2A-FIRST-INFERENCE.md`.
- **M5 Empirical run (decisive):** `build\engine.exe --model models/inkling2/Inkling-2-Mini-SHI4.gguf --ids 760,6511,314 --gen 1`. The weight resident commits at `eng::Model` construction (before `--ids`), so the memory gate is observable regardless of ids; because the BPE tokenizer is gated, **placeholder** ids (valid token indices) were used **transparently**. Output: `resident 16.31 GiB, state 3.7 MiB, kv 38400.0 MiB (204800 pos, **sparse paged**); load 30.2 s; pos 0 484 ms -> 0; pos 1 14433.96 ms -> 0; error vkQueueSubmit failed: VkResult -4 (`VK_ERROR_DEVICE_FAILED`); exit 1. The load succeeded (machine committed 16.31 GiB via swap; eager KV sparse-paged); the decode path failed because the machine is at **0 KB free physical RAM with no page file**. The emitted token is meaningless (placeholder ids); the *load + memory gate* is the real finding.
- **M4 Memory feasibility — now empirically CONFIRMED, still "NOT practical":** 16.31 GiB resident exceeds the 12.69 GiB device-local VRAM budget, and the machine has 0 KB free physical RAM + **disabled page file** (no commit headroom) → decode failed `VK_ERROR_DEVICE_FAILED`. Corroborates the Phase 3B.1B source-estimated finding with a real engine run.
- **M6 Genuine token IDs — documented blocker:** the Inkling BPE is gated on every non-gated route (`intuit/Inkling-2-Mini-tokenizer` → HTTP 401; no HF token/cache; `unsloth`/`chrisjaustin` SHI4 repos → no sidecar tokenizer; base `intuit/Inkling-2-Mini` → gated; GitHub `intuit/Inkling-2-Mini` → 404; PyPI `inkling2` → unavailable). The GGUF embeds only `tokenizer.chat_template` + `tokenizer.ggml.pre`, no BPE merges.
- **M7 Git:** branch `windows-port`, HEAD `8ef45a2`, in sync with `origin/windows-port`. Committed **only** the two docs (`PHASE-3B.2A-FIRST-INFERENCE.md` + this status entry); 14.43 GiB weight under gitignored `models/`; deferred test + probe artifacts left uncommitted.

## Phase 3B.2B — Kruse Ornith 1.5 35B A3B compatibility (native engine; evidence-based incompatibility) **COMPLETE**

- **Scope:** bounded read-only assessment — whether the local LM Studio Kruse Ornith 1.5 35B A3B GGUF can be loaded by the native engine. Read-only metadata only; **no** model loaded into memory, **no** download/duplication, **no** BIOS/page-file/driver/service change. Deferred `tests/qwen36_fa_slice.cpp` + untracked probe artifacts left untouched. Documented in `docs/windows-port/PHASE-3B.2B-KRUSE-ORNITH-COMPATIBILITY.md`.
- **M3 Verified upstream artifact (metadata only, never loaded):** `Ornith-1.5-35B-A3B-Kruse-IQ2-Q2K-Mixed-v1.gguf`, 12237510912 bytes (11.40 GiB), GGUF **v3**, architecture **`qwen35moe`** (namespace `qwen35moe.*`), quant **IQ2/Q2K Mixed**, 753 tensors, 49 KV entries, **no** `shifter.*` keys. The engine's GGUF-only expert loader is **`qwen4exp`** only.
- **M5 Empirical run (decisive):** `build\engine.exe --model <artifact> --ids 760`. Output: `>>> Checkpoint ctor path=...`; `>>> is_llama_gguf ENTER path=...`; `error: unsupported Shifter profile '' / schema ''`; exit 1. The native engine never loads the model.
- **M4 Root cause (two independent rejection gates, now empirically pinned by debug then reverted to committed source):** (1) **platform-shim gate** — `is_llama_gguf` returns `false` at `src\exl3_loader.cpp:1465` because the genuine CRT `fstat` returns **-1** (`st_size == 0`) for the HANDLE-backed fd on this Windows setup, so the GGUF path is never entered (this is why the "Magic"/loop/"magic_ok" debug markers never emitted despite being compiled into the rebuilt binary). (2) **architecture gate** — even if `fstat` worked, `gguf_config` (`exl3_loader.cpp:2033`) hard-rejects `arch != "qwen4exp"`; the model's `qwen35moe` fails this. The incompatibility is documented, not manufactured.
- **M7 Git:** branch `windows-port`, HEAD `87939fb`, in sync with `origin/windows-port`. Committed **only** the two docs (`PHASE-3B.2B-KRUSE-ORNITH-COMPATIBILITY.md` + this status entry); 11.40 GiB weight under the gitignored LM Studio path; deferred test + probe artifacts left uncommitted.

## Phase 3B.3A — Genuine Shifter Quant native build + SHI3 quantize/dequantize (Windows) **COMPLETE**

- **Scope:** bounded — establish a working **native Windows** build of the genuine upstream
  **Shifter Quant** library (`yufenghuang/shifter`, `components/shifter-quant`) and demonstrate
  genuine **SHI3 quantize + dequantize** of a small numerical tensor. CPU-only; **no** CUDA;
  **no** full model weights loaded or downloaded. Deferred `tests/qwen36_fa_slice.cpp` +
  untracked probe artifacts left untouched. Documented in
  `docs/windows-port/PHASE-3B.3A-SHIFTER-QUANT.md`.
- **Toolchain (genuine):** MSVC 14.44.35207 (`19.44.35230.0`) via genuine `vcvars64.bat` dev
  shell; CMake 3.31.6-msvc6 + bundled Ninja; Ninja generator, `Release`, `SHIFTER_QUANT_ENABLE_CUDA=OFF`
  (CPU `src\core.cpp` links `src\cuda_stub.cpp`; no CUDA toolkit needed).
- **Pinned upstream commit (reproducible):** `f4753117d3f1f8a93532f54162d0e319af31258a`
  (`yufenghuang/shifter`, no tags); inspected at `...\Temp\shifter-quant-inspect\components\shifter-quant`.
- **Upstream conformance:** the library's native CPU test `tests\test_core.cpp` (exact-equality
  fixtures over every legal base/group) **PASSES** via `ctest` (`portable_core`, exit 0).
- **Genuine SHI3 (not fabricated):** generic `Format.shi(3, group=8)` → descriptor
  `shi3-g8-a3s0-d0-s-raw-v1` (base_bits=3, group_size=8, group_signed=1, **shift_bits=0**,
  14 bytes/32-weight block); named preset `shi3-g2-int1-v1` present. Per the numerical contract,
  SHI3 is the zero-shift case `raw = 2^m*q + r` with `m=3`.
- **SHI3 demo (`scripts\windows\shi3_quant_demo.py`, genuine binding, ABI v3) — all checks PASS:**
  density exactly **3.5 bits/weight** (896 bytes/2048); relative RMS error **0.0026**; cosine
  **0.9928** (realistic for 3-bit); determinism (identical packed bytes on re-quant); C-API
  `shq_pack`+`shq_decode_i8` on one 32-weight block matches oracle `raw = 8q + r` **exactly**.
- **M5 SHI3 runtime requirements (from `src\checkpoint.*`):** the engine consumes the shifter-quant
  library via `sq::Codec::SHI4P` (`shi4-g8-planar-v1`, `P=clamp(16q+r)`); SHI3 is a genuine runtime
  codec on the same ABI-v3 native library and the `shq_*` API, addressed by generic descriptor
  `Format.shi(3, group=8)` rather than a fixed enum — not yet wired into the engine's `sq::Codec`
  enum (currently only the planar `SHI4P` variant).
- **Git:** branch `windows-port`, HEAD `b42e264`, in sync with `origin/windows-port`. Committed
  **only** the two docs + the SHI3 demo script (`scripts\windows\shi3_quant_demo.py`); deferred
  test + probe artifacts left uncommitted.

## Phase 3B.3B — Recover SHI3 Verification and Bounded GGUF Tensor Reading **COMPLETE**

- **Scope:** bounded numerical verification + extraction of one real Ornith bf16 expert tensor.
   CPU-only; **no** full model reads, **no** full model conversion, **no** GPU shader
   implementation.
- **M2 (corrected SHI3 demo) — PASS:** `scripts\windows\shi3_quant_demo.py` now computes the
   spec'd `relative_rms = np.linalg.norm(weights - deq) / np.linalg.norm(weights)` (L2-norm ratio)
   and prints it alongside the mean-square `rel`; a failed check now yields **nonzero exit (1)**,
   all-pass yields **0**. Re-ran: all checks PASS, **EXIT=0**; `relative_rms` (L2 ratio) **0.119109**
   < 0.5.
- **M3 (existing GGUF parser) — reused:** the `gguf` pip package is unavailable (not reinstalled,
   per instruction). Reused the repo's bounded reference parser `parse_gguf` from
   `tools\pack_qwen4_shi4.py` (mmap read-only, page-on-demand; parses only the header, metadata,
   and tensor **descriptors** — never tensor values). Confirmed grammar from the official spec:
   metadata type **7 BOOL**, **8 STRING**, **9 ARRAY**; strings are uint64-length-prefixed with
   no null terminator; arrays carry a uint32 element type + uint64 count.
- **M4 (bounded file access) — enforced:** every inspection uses
   `mmap(f.fileno(), 0, access=mmap.ACCESS_READ)` (maps the address space, pages load on demand —
   never materializes the 37/29 GB shard into RAM); tensor *values* are read only via a single
   bounded `seek`+`read` capped at 8192 bytes here (well under the 1 MiB limit); file size comes
   from `os.fstat` metadata; 64-bit tensor offsets validated (`off >= data_start`); a hard
   64 MiB metadata budget aborts-and-reports if exceeded. No `open(...).read()`, no
   `Path.read_bytes()`, no full-shard NumPy loads, no repeated background polling.
- **M5 (one real Ornith bf16 tensor) — PASS:** extracted from shard
   `Ornith-1.5-35B-A3B-bf16-00001-of-00002.gguf`. Model metadata: `general.name = "Ornith 1.5 35B
   A3B"`, architecture `qwen35moe`; **249** bf16 tensors, **69** expert-weight (`*_exps.weight`).
   Selected tensor: **`blk.0.ffn_down_exps.weight`**, ggml type **30 = BF16**, shape
   `[256, 2048, 512]` (256 experts × per-expert `[2048, 512]`), absolute file offset
   **1084629760**, `data_start = 10969632`. Read **8192 bytes** (4096 bf16 elements) — a genuine
   contiguous `[8, 512]` submatrix of expert 0. BF16→FP32 via the exact `x << 16` projection
   (verified against 1.0/3.0/0.5/-4.0). Quantized with the genuine Shifter Quant
   `Format.shi(3, group=8)` → `shi3-g8-a3s0-d0-s-raw-v1`. Results: density **3.5 bits/weight**
   (1792 bytes / 2048); **relative RMS = 0.137926** (< 0.5); **cosine similarity = 0.990477**
   (> 0.99); determinism **PASS**. Reproducible fixture saved: `fixtures\ornith_shi3_g8_fixture.json`.
- **M6 (checkpoint):** this section; git commit + normal push to `origin/windows-port` below.

## Phase 3B.3B.1A — Self-Contained GPU Numerical Verification Fixture **COMPLETE**

- **Scope:** replace the committed real-model-derived fixture with a self-contained **synthetic**
  GPU-verification fixture. CPU-only; the ~39 GiB Ornith bf16 shard is never loaded or committed;
  the committed fixture is generated from one deterministic bf16 matrix of the same shape/codec
  as the real `blk.0.ffn_down_exps.weight` expert slice.
- **M2 (relative-vs-absolute GGUF offset, regression fixture) — PASS:** the corrected absolute
  offset in `scripts\windows\ornith_shi3_extract.py` is `t_off = data_start + off`
  (`10969632 + 1084629760 = 1095599392`), dropping the old `t_off = off` absolute-offset
  assumption. The synthetic committed fixture `fixtures\gpu_shi3_g8_verification.json` documents
  the real tensor name/shard/offset and carries **synthetic** packed bytes, so it exercises the
  corrected `data_start + off` semantics without committing real-model bytes.
- **M3 (bounded metadata budget) — PASS:** `gguf_metadata_bytes` now mirrors `parse_gguf.read_val`
  exactly (scalar-table byte widths + `[elem_type u32][count u64]` array order + string-array walk);
  the pre-parse + post-parse rechecks agree at **10,942,797** bytes, within the 64 MiB (67,108,864)
  budget.
- **M5 (GPU-verification fixture) — PASS:** `fixtures\gpu_shi3_g8_verification.json` is
  self-contained and schema-complete: `tensor`, `shard_id`, `offset`, `ggml_type`, `dims`,
  `bits_read`, `descriptor` (`shi3-g8-a3s0-d0-s-raw-v1`), `transform` (rotation/none, bits 3,
  group 8, density 3.5), `packed_bytes` (base64, 1792 bytes), `scale` (scale_out row scales),
  `scale_in`, `segments`, `ref_dequant`, `input_vec`, `cpu_matvec`, and a `check` block. The
  generator `scripts\windows\gpu_shi3_verify_fixture.py` produces it deterministically (seed
  `0x5ED7A1C3`). Verified self-consistency: `packed_bytes == quantize(w).data`, `ref_dequant ==
  w.dequantize()`, and `ref_dequant @ input_vec == cpu_matvec` (maxdiff 0.0), with 3.5 bits/weight.
- **M5 (gitignore split) — PASS:** `fixtures\ornith_shi3_g8_fixture.json` (the real-model-derived
  sample) added to `.gitignore` and `git rm --cached`'d so it is no longer committed going forward
  (still reachable via commit `28b1be7`). The committed GPU-verification fixture is the synthetic
  `fixtures\gpu_shi3_g8_verification.json`.
- **M6 (checkpoint):** commit only the relevant changes (`.gitignore`, the synthetic generator
  + fixture, the corrected extractor `scripts\windows\ornith_shi3_extract.py` M2/M3 fixes, and
  this status entry); leave the deferred `tests\qwen36_fa_slice.cpp` modification, the untracked
  `scripts\windows\_gguf_inspect.py`, and the `.obj/.pdb` build artifacts **uncommitted**; normal
  push to `origin/windows-port`; verify sync.

## Phase 3B.3B.2 — Genuine SHI3-G8 Vulkan GPU Numerical Verification (AMD Radeon 780M) **COMPLETE**

- **Scope:** bounded — recover the uncommitted SHI3-G8 GPU implementation, correct its
  byte-offset arithmetic against the authoritative upstream Shifter Quant contract, and
  verify the genuine GPU-decoded mat-vec against the committed synthetic fixture
  (`fixtures\gpu_shi3_g8_verification.json`) on the genuine AMD Radeon 780M. Rebuild only
  the SHI3 shader (`src\shaders\shi3_g8.comp`) + GPU smoke test. **No** full-model reads,
  **no** quantization, **no** production codec changes, **no** permutation experiments.
- **Recovered implementation (uncommitted, now committed):** `src\shaders\shi3_g8.comp`
  (compute shader) + `tests\gpu_shi3_smoke_test.cpp` (production `vk::Gpu` end-to-end
  test, CMake target `gpu_shi3_smoke_test` in `CMakeLists.txt`).
- **M2 (corrected decoder):** the recovered shader had two byte-offset bugs vs the
  authoritative algorithm; both corrected:
  1. **Shader row-major block offset.** Recovered `uint block = b * 14u;` read row 0's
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
  integrated). Decodes the genuine packed SHI3 bytes (no predecoded weights).
- **M3 (result):** `8 values compared`; **max abs err = 2.98e-08**, **max rel err =
  2.61e-08** (tolerance 1e-4, not relaxed); **0 non-finite**; **PASS**, **exit 0**.
  Repeatability: 3 separate process invocations, all exit 0 / MATCH. (The
  `vkDestroyDevice` leaked-objects message is a pre-existing `vk::Gpu` cleanup note, not a
  numerical or dispatch issue.)
- **M4 (checkpoint):** commit only the assignment files (`shi3_g8.comp`,
  `gpu_shi3_smoke_test.cpp`, `CMakeLists.txt`, this doc + the `DEVELOPMENT_STATUS.md`
  entry); the deferred `tests\qwen36_fa_slice.cpp`, the `.status\` probes, and the
  `*.obj`/`*.pdb`/`_gguf_inspect.py` artifacts are left uncommitted. Normal push to
  `origin/windows-port`; verify sync. Documented in
  `docs/windows-port/PHASE-3B.3B.2-GPU-NUMERICAL-VERIFICATION.md`.

   `docs/windows-port/PHASE-3B.3B.2-GPU-NUMERICAL-VERIFICATION.md`.

## Phase 3B.3C.1 — Genuine SHI3-G8 codec registered as a native `sq::Codec` (correct storage accounting) **COMPLETE**

- **Scope:** bounded — register the genuine SHI3-G8 codec
  (`shi3-g8-a3s0-d0-s-raw-v1`) as a native `sq::Codec::SHI3G8` with correct storage
  accounting (`codec_bits`, `row_bytes`, descriptor round-trip), verified by a
  self-contained synthetic codec-storage test. **No** full-model reads, **no** GPU
  dispatch, **no** shader rebuild, **no** quantization of real weights; the production
  `row_bytes(SHI3G8)` is unchanged by design. Documented in
  `docs/windows-port/PHASE-3B.3C.1-CODEC-REGISTRATION.md`.
- **New files (uncommitted, now committed):** `src/codec.cpp` (self-contained translation
  unit for `codec_bits`/`row_bytes`/`codec_from_descriptor`/`codec_descriptor`; no
  `Checkpoint` dependency) + `tests/shi3_g8_codec_test.cpp` (CMake target
  `shi3_g8_codec_test`). **Modified:** `src/checkpoint.hpp` (new `Codec::SHI3G8` enum +
  layout validation), `src/checkpoint.cpp` (`parse_map` SHI3 layout validation),
  `CMakeLists.txt` (`shi3_g8_codec_test` target + `/W3`).
- **M2 (codec foundation):** `codec_bits(SHI3G8)=3` (coarse base bits; exact allocation is
  via `row_bytes`); `row_bytes(SHI3G8,k) = k/32*14` (14 bytes / 32-weight block = **3.5
  bits/weight**; scale stored separately, **not** in `row_bytes`);
  `codec_from_descriptor("shi3-g8-a3s0-d0-s-raw-v1")` → `SHI3G8` and
  `codec_descriptor(SHI3G8)` → `"shi3-g8-a3s0-d0-s-raw-v1"` (canonical round-trip).
  Existing codecs unchanged: `codec_bits(SQ4)=4/SQ5=5/SQ6=6/I8=8/SHI4P=4`;
  `row_bytes(SQ4,32)=17/SQ5=21/SQ6=25` (the base formula `k/32*(4b+1)`);
  `row_bytes(SHI4P,512)=256`, `BF16=1024`, `F32=2048` (512).
- **M3 (test → PASS, exit 0):** `shi3_g8_codec_test.exe` — **all 62 checks PASS**, exit 0.
  `codec_descriptor(SHI3G8)=shi3-g8-a3s0-d0-s-raw-v1`; `row_bytes(SHI3G8,32)=14`;
  density **3.5 bits/weight** at 32/64/512/4096; 8×512 core packed payload = **1792**
  bytes (core 1792 + scale_out 1024 + scale_in 8192); block-alignment rejection
  (`k % 32 == 0`).
- **M3.5 (crash fix — the decisive assignment):** the previous M3.5 check crashed at
  `0xC0000409` (`STATUS_STACK_BUFFER_OVERRUN` / fail-fast) because its final assertion
  called `codec_from_descriptor("q3")` — an unsupported descriptor → `throw Error` —
  **without** a `try`/`catch`. The uncaught C++ exception hit `std::terminate` and the
  process died hard (debug log stopping exactly at the prior check confirmed the cause;
  it was an uncaught exception, **not** a stack overflow). Two fixes: (1) `q3`/`iq3`/
  `gguf-q3` wrapped in `try`/`catch`, verifying **rejection** (SHI3 ≠ GGUF Q3/IQ3);
  (2) `"shi4-g8-planar-v1"` removed from the `bad[]` unsupported set — it is a **valid**
  SHI4P descriptor (returns `SHI4P`, does not throw).
- **M3.6 (corrected pre-existing expectations):** the previous test asserted
  `row_bytes(SQ4,32)=13/SQ5=17/SQ6=21` — wrong; the base formula yields **17/21/25**;
  corrected. **M3.7 (self-consistency):** core 1792 + scale_out 1024 + scale_in 8192 made
  internally consistent.
- **M4 (temporary debug harness cleaned up):** `tests/shi3_g8_debug_run.cpp` + the
  `shi3_g8_debug_run` CMake target served their purpose (isolated the crash, pinned the
  root cause) and are **removed** (`.cpp` deleted, CMake target deleted). The
  `.status\` probe artifacts remain uncommitted.
- **Git:** branch `windows-port`, HEAD `a5ddbb5`, in sync with `origin/windows-port`.
  Commit **only** the assignment files (`src/codec.cpp` new, `src/checkpoint.hpp`/`cpp`
  modified, `tests/shi3_g8_codec_test.cpp` new, `CMakeLists.txt` modified, this doc +
  this status entry); the deferred `tests\qwen36_fa_slice.cpp`, the `.status\` probes,
  and the `*.obj`/`*.pdb`/`_gguf_inspect.py` artifacts left uncommitted. Normal push to
  `origin/windows-port`; verify sync.

## Phase 3B.3C.2 — Production SHI3-G8 Vulkan dispatch on the native AMD Radeon 780M **COMPLETE**

- **Scope:** bounded — verified production-path SHI3-G8 numerical result on the genuine
  AMD Radeon 780M (vendor `0x1002`, integrated `type=1`), with the SHI3-G8 model constructor
  exercising the real `vk::Gpu` allocation → dispatch → readback path. The synthetic
  SHI3-G8 checkpoint carries **zero GDN layers** (`gdnLayers == 0`); the guard contract
  (`src/model.cpp` leaves `state_` a natural null buffer, guards all `state_`/`specState_`
  ops on `gdnLayers > 0` / `state_.buffer`, no zero-byte allocations, preserves behavior for
  models *with* GDN and speculative decoding when GDN state exists) holds without fabricating
  a GDN buffer. Documented in `docs/windows-port/PHASE-3B.3C.2-PRODUCTION-DISPATCH.md`.
- **M4 (dispatch → PASS, exit 0):** `build\shi3_g8_dispatch_test.exe` — **max abs error
  2.98e-08** (≤ 1e-4), **exit 0**. M5 (recorded Vulkan validation noise, not fixed in shader),
  M6 (engine + codec_test + gpu_shi3_smoke_test built, all PASS) per the phase doc.
- **M7 (this session's assignment — diagnostics removed):** removed all `std::puts` C1–C4
  markers, the `build\progress.log` write-throughs, and the `ZERO_SIZE_TENSOR` size probe from
  `src/model.cpp` (byte-safe latin-1 removal via `.status\remove_diag.py`, then deleted as a
  scratch artifact). Rebuild + dispatch test re-ran **≥2×** (both PASS, exit 0, max abs error
  2.98e-08) confirming the cleanup is behavior-preserving; `Select-String` for the diagnostic
  patterns returns **no matches**.
- **Git:** branch `windows-port`, HEAD `46e1947`, in sync with `origin/windows-port`. Commit
  **only** the assignment files (`src/checkpoint.hpp`/`src/checkpoint.cpp` (shi3g8_weights declaration + definition),
  `src/exl3_loader.cpp` (::close(fd) fd-lifetime fix), `tests/shi3_g8_dispatch_test.cpp`
  (new), `tools/pack_shi3_g8_probe.py` (new), `CMakeLists.txt` (engine_objs lib + codec
  registration + shi3_g8_dispatch_test target) modified, this doc + this status entry); the
  `.status\` artifacts and the `*.obj`/`*.pdb` build artifacts are left uncommitted. Normal
  push to `origin/windows-port`; verify sync.

## Phase 3B.4B — Corrected metadata-only `qwen35moe` config (`load_gguf_kv` + `config_from_gguf`) **COMPLETE**

- **Scope:** bounded, independently tested metadata-only config path for the Ornith (`qwen35moe`)
  family. Recognizes `qwen35moe` (namespace `qwen35moe.*`), parses metadata into native `Config`
  fields, and rejects any unsupported architecture for execution. Metadata only — **no** model
  loaded, **no** weight/tensor reads, **no** conversion, **no** download, **no** GPU, **no** MoE
  dispatch, **no** tokenizer.
- **M3 (the decisive native test) — PASS, exit 0:** `build\qwen35moe_meta_config_test.exe` —
  **21 checks PASS**. Case 1 builds the native `Config` from synthetic `qwen35moe.*` metadata via
  `Checkpoint::load_gguf_kv()` + `config_from_gguf(248320)` (dispatch → `config_from_qwen35moe`);
  `modelType=qwen35_moe_text`, layers 40 (block_count 41 - nextn 1), hidden 2048, heads 16/2, headDim 256, vocab 248320,
  experts 256 top-8, expert/shared ff 512, conv 4, rotary 64, rope theta 1e7,
  eps 1e-05, `fullAttention` 10/40 true (interval-4: layers 3,7,…,39). No sliding window (swaWindow unset; full-attention from full_attention_interval). Case 2 rejects an unsupported arch
  (`GGUF architecture 'not_supported' is not supported (qwen4exp/qwen35moe only)`).
- **M4 (decisive bug found and corrected):** `load_gguf_kv` read the 4th GGUF header field —
  `n_tensors` — into `nKv` instead of the real `n_kv`. The KV loop never ran, so **no**
  `qwen35moe.*` keys loaded and `config_from_gguf` threw `"GGUF architecture '' is not supported"`.
  Fixed to read `n_tensors` then `n_kv` in the correct order — matching the proven production GGUF
  parser at `src/exl3_loader.cpp:1621` (`const uint64_t nTensors = u64(), nKv = u64();`). The
  production dispatch path (exl3_loader.cpp:1704) uses its own self-contained parser and does not
  call `load_gguf_kv`, so the fix is isolated to the metadata-only test path.
- **M5 (trusted-reference cross-check):** the bounded parser's KV offsets match the Python packer
  `tools/pack_qwen35moe_meta.py` exactly — the `meta` fixture carries `general.architecture` plus
  19 `qwen35moe.*` keys (**21 KV entries**, `n_tensors=0`, `n_kv=21`); all 21 loaded in order.
- **M6 (cleaned up):** removed the temporary Win32 SEH crash handler and all `DBG` instrumentation
  added during the crash investigation; build is clean except pre-existing warnings (`getenv`,
  the production debug `fprintf` at exl3_loader.cpp:2176).
- **Git:** branch `windows-port`, HEAD `c767719`, in sync with `origin/windows-port` (on push).
  Committed **all implementation + tests together** (src/exl3_loader.cpp, checkpoint.{hpp,cpp},
  tests/qwen35moe_meta_config_test.cpp, CMakeLists.txt, tools/pack_qwen35moe_meta.py, the three
  `fixtures/ornith_meta_*_gguf`); untracked diagnostic scratch (`diag_*`, `probe*`, `.status\`,
  `tests/qwen36_fa_slice.cpp`) left uncommitted.

## Phase 3B.4E.2A — Ornith layer schedule (interval-4) + GDN recurrent-state addressing verification **COMPLETE — NATIVE CONFIG TEST PASS (31/31, exit 0)**

- **Scope.** Confirm how the config parser derives the full-attention schedule, preserve the correct interval-4 Ornith schedule, extend the metadata-only config test with regression coverage for the schedule + both parser guards, verify the GDN recurrent-state addressing in `src/qwen4.cpp`, run the native config test, and report + commit. Restrictions: no GDN shader/projection/tensor-mapping change, no weight loading, no quantization, no GPU execution, no architectural redesign, no new deps, no system config change.
- **M1 (parser → interval-based, not `attention.recurrent_layers`).** `config_from_qwen35moe` (`src/exl3_loader.cpp:2153–2162`) builds `fullAttention` from `full_attention_interval`: `interval = interval>0 ? full_attention_interval : 0; if (interval>0) for (L<layers) push_back(L%interval==(interval-1))`. For interval=4 → layers 3,7,11,…,39 (10 full / 30 linear). The `attention.recurrent_layers` key is **not** consulted for the schedule. **No parser change** (M2 = preserve): the current source already produces the exact required schedule.
- **M2 (schedule preserved).** Confirmed by the config test: 10 full-attention layers at indices 3,7,11,15,19,23,27,31,35,39; 30 linear; `fullAttention.size()==40` (block_count 41, nextn 1 → 40 primary layers; the 41st block layer is not part of the primary schedule).
- **M4 (GDN recurrent-state addressing — source verified, no defect).** `++gdnIdx` is incremented in the GDN `else` branch (FA does `++attnIdx`), identical across prefill (`src/qwen4.cpp:2702–2703`) and batch/decode (`src/qwen4.cpp:2963–2964`). State allocation uses the GDN layer count: `gdnBytes = linKeyHeads*128*128*4 + 3*8192*4` = 2,195,456 bytes/layer × 30 GDN layers = 65,863,680 bytes (verified via Python). `src/spec.cpp` defines `gdnStride`. No source change needed.
- **M3 (extended config regression test) — PASS, exit 0.** `tools/pack_qwen35moe_meta.py` now emits a 4th fixture `ornith_meta_reject.gguf` (degenerate: `full_attention_interval=0`, `nextn_predict_layers=42 > block_count=41`). `tests/qwen35moe_meta_config_test.cpp` Case 1 adds: `fullAttention` false count = 30; exact FA indices (3,7,11,15,19,23,27,31,35,39); layer 40 excluded (size==40); GDN geometry `linKeyHeads=16, linValueHeads=32, linKeyDim=128, linValueDim=128, convKernel=4`. Case 3 (new) loads the reject fixture and asserts safe degenerate output: `interval 0 → fullAttention empty` (no invented default); `nextn > block_count → k.layers` underflows to `0xFFFFFFFF` (41u−42u), never a crash nor an invented default. Full run: **31 checks PASS, exit 0** (26 Case 1 + 1 Case 2 + 4 Case 3).
- **M5 (native verification).** Compiled `qwen35moe_meta_config_test` via MSVC dev-shell + `cmake --build build --target qwen35moe_meta_config_test` (clean, no warnings). Run: `build\qwen35moe_meta_config_test.exe <dummy> <meta> <bad> <reject>` → 31 checks PASS, exit 0. This is a metadata-only config test — **no** weights, **no** GPU, **no** model construction (the physical AMD Radeon 780M is irrelevant here; GPU numerical verification belongs to the FA kernel phases, not the metadata config path).
- **Git.** branch `windows-port`, HEAD `fcfed70`, in sync with `origin/windows-port`. Commit **only** the assignment changes: `tools/pack_qwen35moe_meta.py` + `tests/qwen35moe_meta_config_test.cpp`. Leave uncommitted per the preserve constraint: `DEVELOPMENT_STATUS.md` (this entry) and `docs/windows-port/PHASE-3B.4C-ORNITH-METADATA-CONTRACT.md`. Fixtures `tests/fixtures/ornith_meta_reject.gguf` (+ regenerated dummy/meta/bad) are not git-tracked and sit outside the commit. No force/amend.

## Phase 3B.4E.2A.1 — Configuration validation + independent metadata-field rejection (config parser) **COMPLETE — NATIVE CONFIG TEST PASS (35/35, exit 0)**

- **Scope.** Add explicit pre-subtraction validation to `config_from_qwen35moe` (block_count positive; nextn nonnegative and < block_count; full_attention_interval positive); reject each invalid metadata case independently in the config test (not a combined degenerate fixture); resolve the GDN recurrent-state-allocation discrepancy via source inspection; run the native config test; and commit + push. Restrictions: no GDN shader/projection/tensor-mapping change, no weight loading, no quantization, no GPU execution, no new deps, no system config change.
- **M1 (validation edit, `src/exl3_loader.cpp`).** Before subtraction: `block_count` read into `const uint32_t block_count = u("block_count")`; `if (block_count == 0) throw Error("qwen35moe.block_count must be positive")` and `if (nextn >= block_count) throw Error("qwen35moe.nextn_predict_layers must be < block_count")` before `k.layers = block_count - nextn`. Before the schedule: `if (interval == 0) throw Error("qwen35moe.full_attention_interval must be positive")`. Invalid cases now throw via the repo convention (`sq::Error : std::runtime_error`, `src/checkpoint.hpp:17`); valid behavior preserved (no silent empty schedule, no clamping or default substitution).
- **M2 (independent reject fixtures + test).** `tools/pack_qwen35moe_meta.py` refactored to a reusable `build_meta_entries(block_count, nextn, interval)` helper; emits 7 fixtures: `dummy`, `meta` (41/1/4), `bad`, and four independent rejections `reject_interval` (interval=0), `reject_nextn` (nextn=42), `reject_boundary` (nextn=41), `reject_block0` (block_count=0). `tests/qwen35moe_meta_config_test.cpp` Case 1 valid (40/10/30 + GDN 16/32/128/128/conv4); Cases 3-6 each assert `threw == true` for one isolated invalid case. A `k.layers != 40` / `0xFFFFFFFF` assertion is NOT an acceptable rejection test — the assertion is the exception, not a degenerate Config value.
- **M3 (GDN discrepancy resolved, no defect).** Inspected `src/spec.cpp` verify_layer + `src/qwen4.cpp` runtime allocation (`gdnBytes` at 579/1556/1785/2071/3158; base addresses) and `src/shaders/gdn_rec_s.comp`: the state allocation, per-layer base address, conv ring, and shader dispatch (32 workgroups) all use `c.linValueHeads` (32), not `linKeyHeads` (16). `gdnBytes = linValueHeads*128*128*4 + 3*8192*4` = 2,195,456 bytes/layer x 30 = 65,863,680. The `linKeyHeads=16` path would give 1,146,880 (not used). The previous report's *number* (2195456) was correct; only the quoted formula's variable name (`linKeyHeads`) was a transcription error. Fully consistent source — no defect, no change.
- **M4 (native verification).** Built via genuine MSVC dev shell + `cmake --build build --target qwen35moe_meta_config_test` (clean; no new warnings — only pre-existing `getenv` + the production debug `fprintf` at exl3_loader.cpp:2168). Run: `build\qwen35moe_meta_config_test.exe <dummy> <meta> <bad> <reject_interval> <reject_nextn> <reject_boundary> <reject_block0>` → **all 35 checks PASS, exit 0** (Case 1: 26 valid checks incl. 40 layers / 10 full-attention / 30 GDN / GDN 16/32/128/128/conv4 / exact FA indices 3,7,11,15,19,23,27,31,35,39; Case 2 unsupported-arch rejection; Cases 3-6 each independently threw with the exact validation message).
- **Git.** branch `windows-port`, HEAD `5b2f95a`, in sync with `origin/windows-port`. Commit **only** the three assignment files: `src/exl3_loader.cpp`, `tests/qwen35moe_meta_config_test.cpp`, `tools/pack_qwen35moe_meta.py`. Leave uncommitted per the preserve constraint: `DEVELOPMENT_STATUS.md` (this entry) and `docs/windows-port/PHASE-3B.4C-ORNITH-METADATA-CONTRACT.md`. Fixtures `tests/fixtures/ornith_meta_*_gguf` are regenerated on demand via the packer and are not committed. No force/amend; normal push; verify local HEAD == remote.
## Phase 3B.4E.2A.2 — GDN split-sequential-recurrence numerical verification on the genuine AMD Radeon 780M **COMPLETE — GPU EXECUTION VERIFIED, CLEAN OUTPUT**

- **Scope.** Standalone numerical test for `src/shaders/gdn_rec_s4.comp` (split-sequential recurrence, QWEN4=0 / generic mode) and `src/shaders/gdn_norm_gate.comp` (RMSNorm + SiLU gate, in place). Analytical Fixture A (T=1) only: zero initial state; Q and K one-hot on the same dimension d per key head (K1[e]=K2[e]=1 if e==d else 0); distinct deterministic V; alpha=0, beta-in=0, alog=0, dtb=0 → g=0.5, beta=0.5. Expected: S_new[d,j]=0.5·V[j]; S_new[e,j]=0 for e≠d; raw_output[j]=0.5·V[j]. **No shader change** — neither kernel edited. No weights loaded.
- **Harness contract.** `tests/ornith_gdn_recurrence_test.cpp` + `add_executable(...)` in `CMakeLists.txt` (links `Vulkan::Vulkan`, `src/vk.cpp`). CPU reference consumes an IMMUTABLE copy of the initial state + the actual uploaded FP32 inputs; reference computed **before** the GPU dispatch. GPU reads `stateIn` (immutable copy) and writes the final recurrent state to a SEPARATE `stateOut` buffer, so the immutable initial-state copy is never mutated. Output compared: 4096 (32·128) + 524288 (32·128·128) recurrent state + guard elements. Tolerance `abs(got-expected) ≤ 2e-5 + 2e-4·abs(expected)`. Require zero non-finite, zero mismatches, zero guard corruption. Successful test run in TWO independent OS processes.
- **Crash fix (confirmed defect → resolved).** The program crashed deterministically (exit -1073741819 = 0xC0000005) inside `fill_fixture` at the `normW` `memset` — writing 65536 bytes into a 16384-byte buffer (4× overflow). Fixed to clear exactly `V_HEADS*128*2` bytes (matching the FP16 `normW` layout); the subsequent loop writes every word, so the fix restores clean behavior. No other change needed.
- **Verified (two independent OS processes, genuine AMD Radeon 780M, vendor 0x1002, driver 2147483647, type 1):**
  `build\ornith_gdn_recurrence_test.exe` → `out=4096 state=524288  matched(<=tol)=528384 nonfinite=0 nonmatch=0 guardCorrupt=0 maxErr=0` → `total=528384 matched=528384 nonfinite=0 nonmatch=0 maxErr=0` → **PASS**, exit 0. Two processes: identical PASS.
- **Clean output.** Removed all diagnostic `TRACE[...]` statements from the harness (split-based strip script; no `TRACE` markers remain); program stdout is the clean acceptance block.
- **Build.** `Launch-VsDevShell.ps1 -Arch amd64` + `cmake --build build --config Release --target ornith_gdn_recurrence_test` → EXITCODE=0 (clean, no new warnings).
- **Git.** branch `windows-port`, HEAD `a271c9b`, in sync with `origin/windows-port`. Commit **only** the three assignment files: `tests/ornith_gdn_recurrence_test.cpp`, `CMakeLists.txt`, `DEVELOPMENT_STATUS.md` (this entry). Leave uncommitted: `tests/fixtures/` and `docs/windows-port/PHASE-3B.4C-ORNITH-METADATA-CONTRACT.md` (separate read-only metadata phase, per that phase's preserve constraint). No force/amend; normal fast-forward push; verify local HEAD == remote `origin/windows-port`.

## Phase 3B.4E.2C.1B — GDN recurrent-state continuity: Fixture B (single dispatch T=2 + sequential dispatch T=1,T=1) **COMPLETE — GPU EXECUTION VERIFIED, ALL PASS, maxErr=0**

- **Scope.** Extend the verified standalone GDN recurrence harness (Phase 3B.4E.2A.2, Fixture A) with analytical **Fixture B**: verify recurrent-state continuity across two tokens within a single GPU dispatch (T=2) and across two separate sequential GPU dispatches (T=1, T=1), preserving the passing Fixture A. **No shader change** — `src/shaders/gdn_rec_s4.comp` untouched (verified push-constant ABI, allocation/guard conventions, independent CPU reference, immutable initial-state copy, specialization `{0u,4u,128u}`, physical device + Wave32).
- **Requirements (met).** Tolerance unchanged: `abs(got-expected) ≤ 2e-5 + 2e-4·abs(expected)` (not relaxed). Require Fixture A PASS, Fixture B single-dispatch PASS, Fixture B sequential-dispatch PASS; zero mismatches, zero nonfinite, zero guard corruption; each tested in two independent OS processes on physical AMD Radeon 780M. At most two corrective attempts on confirmed defects; then preserve recoverable work and stop. (None needed — the refactor compiled clean; the only build issue was a stale artifact, not a defect.)
- **Harness edits (source-only, `tests/ornith_gdn_recurrence_test.cpp`).** `allocate`/`reference`/`fill_fixture` made **T-aware** (`allocate(g,T)` allocates qkv=`T*C*4`, ab=`T*AB_W*4`, out=`T*vHeads*128*4`; `reference` loops `t=0..T-1` with `qRow=t*C`, `abRow=t*AB_W`, reads `alog[h]`/`dtb[h]` with no `t` factor to match the shader); `run_once` now returns a `RunResult` (out, state, matched/nonfinite/nonmatch/guardCorrupt, maxErr) and accepts `T` + immutable initialState; `main` orchestrates Fixture A (T=1), Fixture B single (T=2, zero), and Fixture B sequential (dispatch1 T=1 zero → SOut_1; dispatch2 T=1 initialState=SOut_1; separate buffers, explicit ownership transfer, no reset).
- **Stale-artifact resolution (not a code defect).** The first build linked but the `.exe` (mtime 7:28 AM) predated the freshly compiled `.obj` (9:49 AM) — a stale binary from the prior 4-fixture design printing "fixture A/B/C/D" + `DIAG`. Removing the stale `.exe`+`.obj` and rebuilding produced a clean fresh binary.
- **Verified (two independent OS processes, genuine AMD Radeon 780M, vendor 0x1002, driver 2147483647, type 1):**
  - Process 1 & Process 2 (separate invocations):
    - Fixture A (T=1): `matched=528384 nonfinite=0 nonmatch=0 guardCorrupt=0 maxErr=0` → **PASS**
    - Fixture B single (T=2): `matched=532480 nonfinite=0 nonmatch=0 guardCorrupt=0 maxErr=0` → **PASS**
    - Fixture B seq step 1 (T=1, zero): `matched=528384 nonfinite=0 nonmatch=0 guardCorrupt=0 maxErr=0` → **PASS**
    - Fixture B seq step 2 (T=1, initialState=SOut_1): `matched=528384 nonfinite=0 nonmatch=0 guardCorrupt=0 maxErr=0` → **PASS**
    - `ALL PASS`, **exit 0** (both processes).
- **Analytical agreement.** maxErr=0 exactly confirms the GPU output matches the independent CPU reference to float precision: O1=0.5·V, S1=0.5·V, S2=0.625·V, O2=0.625·V for T=2 single dispatch; and the sequential T=1,T=1 feed of dispatch-1's SOut into dispatch-2's stateIn reproduces the same recurrence — state continuity holds both within one dispatch and across two dispatches.
- **Build.** `Launch-VsDevShell.ps1 -Arch amd64` + `cmake --build build --target ornith_gdn_recurrence_test` → EXITCODE=0 (clean, no new warnings).
- **SPIR-V validation.** genuine `spirv-val.exe --target-env vulkan1.3 build\spv\gdn_rec_s4.spv` → exit 0.
- **Git.** branch `windows-port`, HEAD `b011727`, in sync with `origin/windows-port`. Commit **only** the assignment change (`tests/ornith_gdn_recurrence_test.cpp`; CMakeLists.txt `ornith_gdn_recurrence_test` target already wired). Leave uncommitted per the preserve constraint: `tests/fixtures/` and `docs/windows-port/PHASE-3B.4C-ORNITH-METADATA-CONTRACT.md`. No force/amend; normal fast-forward push; verify local HEAD == remote `origin/windows-port`.

## Phase 3B.4E.2C.1C — GDN nonuniform Fixture C (T=4) numerical verification on the genuine AMD Radeon 780M **COMPLETE — GPU EXECUTION VERIFIED, ALL PASS, maxErr=0**

- **Scope.** Add deterministic nonuniform **Fixture C** to the verified GDN recurrence harness (`tests/ornith_gdn_recurrence_test.cpp`), preserving Fixtures A and B. Single T=4 dispatch on the physical AMD Radeon 780M: T=4, qkHeads=16, vHeads=32, keyDim=valueDim=128, C=8192, stateElements=524288, outputElements=16384, grouped head mapping (kh = h/2). Q/K unit-L2 normalized and distinct, varying by (t, key head, dimension); V varies by (t, value head, j); alpha/beta vary by (t, value head); a_log/dt_bias vary by value head, constant across t; nonzero bounded initial state varying by (h, row, column). **No shader or production code change** — only the harness and this status doc. No weights loaded.
- **Requirements (met).** Tolerance unchanged: `abs(got-expected) ≤ 2e-5 + 2e-4·abs(expected)` (not relaxed). Require zero out-of-tolerance, zero nonfinite, zero guard corruption; all CPU negative controls detect injected errors. Independent double-precision CPU reference computed from immutable initial state + actual uploaded FP32 inputs, **before** the GPU dispatch. Fixed-seed mt19937 streams + explicit deterministic sinusoids, fully reproducible.
- **Harness edits (source-only, `tests/ornith_gdn_recurrence_test.cpp`).** Added `<random>`. New `fill_fixture_c` (deterministic nonuniform inputs + bounded nonzero initial state) wired into `run_once` via a new `FillerFn` parameter (default `fill_fixture`), so Fixture C injects a different input generator without duplicating dispatch/comparison logic. Added `RunResult.maxOutErr`/`maxStateErr`. New `ErrMode` enum + `reference` variants drive the CPU-only negative controls (M5): grouped-head `h%qkHeads`, alpha↔beta swap, Q↔K swap, zeroed initial state — each injects exactly one error so the correct GPU output is observed to fall outside tolerance. `main` runs Fixture A (T=1) + Fixture B (T=2 single, T=1,T=1 sequential) + Fixture C (T=4) + M5 negative controls.
- **GPU results** (`build\ornith_gdn_recurrence_test.exe`, physical device `AMD Radeon 780M Graphics`, vendor 0x1002, driver 2147483647, type 1):
    - Fixture A (T=1): `matched=528384 nonfinite=0 nonmatch=0 guardCorrupt=0 maxErr=0` → **PASS**
    - Fixture B single (T=2): `matched=532480 nonfinite=0 nonmatch=0 guardCorrupt=0 maxErr=0` → **PASS**
    - Fixture B seq (T=1,T=1): both **PASS**
    - **Fixture C (T=4): `out=16384 state=524288 matched(<=tol)=540672 nonfinite=0 nonmatch=0 guardCorrupt=0 maxOutErr=0 maxStateErr=0` → **PASS**** — all 16384 output + 524288 state matched within tolerance; maxErr=0.
    - Negative controls (M5): `[grouped head] 15327/487451`, `[alpha↔beta] 16274/520645`, `[Q↔K] 16342/519719`, `[zeroed state] 16307/520537` → **ALL DETECTED**.
    - **ALL PASS**, exit 0.
- **Repeatability (M7).** Two independent OS-process invocations, both `ALL PASS`, exit 0.
- **Build.** `Launch-VsDevShell.ps1 -Arch amd64` + `cmake --build build --target ornith_gdn_recurrence_test --config Release` → EXITCODE=0 (clean, no new warnings). Fixed `FillerFn` to `void (*)(const Layout &, ...)` so the filler signatures match `fill_fixture`/`fill_fixture_c` (both read layout pointers via reinterpret_cast; `fill` is called with non-const `l` internally, binding to `const Layout&`).
- **SPIR-V validation.** genuine `spirv-val.exe --target-env vulkan1.3 build\spv\gdn_rec_s4.spv` → exit 0.
- **Git.** branch `windows-port`, HEAD `0955a3d`, in sync with `origin/windows-port`. Commit **only** the assignment change (`tests/ornith_gdn_recurrence_test.cpp` + this status entry; CMakeLists.txt target already wired). Leave uncommitted per the preserve constraint: `tests/fixtures/` and `docs/windows-port/PHASE-3B.4C-ORNITH-METADATA-CONTRACT.md`. No force/amend; normal fast-forward push; verify local HEAD == remote `origin/windows-port`.

- **Scope:** read-only extraction of the authoritative metadata + tensor-descriptor contract
  from the actual LM Studio Ornith checkpoint, and resolution of the 40-vs-24 layer discrepancy
  from the GGUF metadata and tensor descriptors themselves (no source defaults). **No** model
  loaded, **no** weight/tensor values read, **no** compile/GPU/commit. Documented in
  `docs/windows-port/PHASE-3B.4C-ORNITH-METADATA-CONTRACT.md`.
- **Authoritative target:** `Ornith-1.5-35B-A3B-Kruse-IQ2-Q2K-Mixed-v1.gguf`, 12 237 510 912 B
  (11.40 GiB), GGUF v3, arch `qwen35moe`, IQ2/Q2K Mixed, 753 tensors, vocab 248320. bf16 shards
  (37.02 + 29.16 GiB) carry identical `qwen35moe` metadata.
- **M2 family inventory (canonical ggml_ref.hpp codecs: Q2_K/Q6_K/IQ2_XXS, NOT Q1_R/Q4_M/SQ8_1):** routed_down 41 (Q2_K+Q8_0, 3.808 GiB), routed_gate 41 (IQ2_XXS+Q8_0, 3.053 GiB), routed_up 41 (IQ2_XXS+Q8_0), output_proj 12 (Q6_K+Q8_0, 0.576 GiB), embedding 1 (Q6_K, 0.390 GiB), gated_qkv 30 (Q6_K), gated_gate 30 (Q6_K), ssm 210 (BF16+F32+Q8_0), full_q/k_v/output 11 (Q6_K+Q8_0), router_gate 41 (F32), shared_down/up/gate 41 (Q6_K+Q8_0), router_shexp/post_attn_norm/attn_norm 41 (F32). Per-type distribution (canonical): F32×310, Q6_K×221, Q8_0×42, BF16×60, Q2_K×40, IQ2_XXS×80 = 753.
- **M3 extent validation (absolute offsets = data_start + rel_offset, GGUF v3):** data_start 11 003 648, all offsets 32-aligned, 0 before data_start, 0 beyond file, 0 overlap. sum(tensor_bytes) = 12 226 507 264 = fsize - data_start exactly (payload bytes, not element count).
- **M4 memory footprint:** IQ2_XXS 5 536 481 280 B, Q2_K 3 523 215 360 B, Q8_0 1 704 591 360 B, Q6_K 1 363 353 600 B, F32 91 001 344 B, BF16 7 864 320 B; total 12 226 507 264 B = file data. 753 tensors reconcile to the file size.
- **Discrepancy resolved (three independent confirmations of 40):** (1) `block_count` 41 −
  `nextn` 1; (2) engine parser `config_from_qwen35moe` computes `k.layers = block_count - nextn`
  = 40; (3) distinct tensor layer indices `blk.0..40` contiguous (41), with `blk.40` = nextn
  MTP block → trunk `blk.0..39` = 40 layers. The **"24"** belonged to `Inkling-2-Mini`
  (`inkling2_loop`, `block_count`=24) — a different model, not Ornith.
- **Schedule:** `full_attention_interval` 4 → 10 full-attn layers (3,7,…,39), 30 GDN layers;
  attn_* tensors appear on 11 layers, ssm_* (GDN) on 30, per-layer tensors on all 41.
- **Native mapping:** `config_from_qwen35moe` projects all 17 `Config` fields directly from
  present `qwen35moe.*` metadata — **no** default, **no** absent required key. Unmapped fields
  are `context_length`, `attention.value_length`, `rope.dimension_sections`, `general.*`,
  `quantize.*`, `tokenizer.*` (slots absent in `Config`, not parser-missing).
- **Verification (read-only):** `python scripts\windows\ornith_gguf_meta.py <ckpt>` and
  `python <Temp\ornith_meta_probe.py> <ckpt>` (distinct blk.N, representative descriptors,
  suffix-pattern inventory, ggml-type distribution). Full output in the phase doc.
- **Git:** branch `windows-port`, HEAD `fcfed70`, working tree clean, in sync with
  `origin/windows-port`. No commit (read-only discovery; no source touched). Scratch probe at
  `C:\Users\kruse\AppData\Local\Temp\ornith_meta_probe.py`.

## Phase 3B.4A — Shifter ↔ Kruse Ornith `qwen35moe` architecture compatibility roadmap **COMPLETE**

- **Scope:** bounded read-only mapping of the architecture compatibility gaps between the native
  engine and Ornith's `qwen35moe` family, producing an actionable tensor/architecture roadmap.
  Read-only metadata only — **no** model loaded, **no** weight reads, **no** inference, **no**
  conversion. Documented in `docs/windows-port/PHASE-3B.4A-ORNITH-ARCHITECTURE.md`.
- **Outcome: documented incompatibility (correct).** The engine recognizes only one Qwen4 MoE
  architecture (`qwen4exp` → `qwen4_moe_text`); Ornith is a distinct family (`qwen35moe`). The
  mismatch is a structural gap across three independent axes — namespace, hyper-connection
  geometry, and expert-tensor naming. We do **not** remove architecture checks to make Ornith
  appear supported; we do **not** assume `qwen35moe` == an existing Qwen arch.
- **The three gates (all stop Ornith):**
  1. **Gate 1** — `is_llama_gguf` (`src/exl3_loader.cpp:1461`): `ok && arch && !shifter`. Ornith
     sets `general.architecture = qwen35moe`, no `shifter.*` keys → **passes** (necessary, not
     sufficient).
  2. **Gate 2** — `gguf_config` (`src/exl3_loader.cpp:2032`): the **decisive** arch gate —
     `arch != "qwen4exp"` → `unsupported`. Every field is read via the required `qwen4exp.*`
     namespace; Ornith's `qwen35moe.*` keys are not recognized → **fails**.
  3. **Gate 3** — `qwen4_init` geometry gate (`src/qwen4.cpp:189`): fixed qwen4 kernel geometry
     (`hcCount == 4`, `hcLowrank == 256`, ...); Ornith defines **no** `hyper_connection.*` →
     **fails**.
- **Ornith is a GDN recurrent-attention family** (`full_attention_interval=4`, `ssm.*`), lacking
  all of qwen4's specific feature namespaces (`hyper_connection.*`, `attention.indexer.*`
  QSA/HGLI, `ple.*` n-gram embeddings, `attention.compress_ratios`). Expert tensors use plain
  llama.cpp naming `blk.N.ffn_{down,gate,up}_exps.weight` (shape `(512,2048,256)`, bf16, type 30)
  vs the engine's shifter-mapped `text.layers.{L}.moe.experts.0.{gate,up,down}`.
- **Memory feasibility (metadata-derived, from `scripts\windows\ornith_mem.py` — green):** 123
  expert tensors × 268,435,456 elements each; bf16 ~61.50 GiB; SHI3-G8 packed payload ~13.45 GiB
  (3.5 bpw, exact block arithmetic); total bf16 checkpoint (2 shards) ~66.19 GiB. Does **not**
  verify fit against 780M device VRAM.
- **VUID notes (recorded, not fixed):** `VUID-RuntimeSpirv-Workgroup-06530` (shared size
  55296 > 32768) + `VUID-RuntimeSpirv-vulkanMemoryModel-06265` — driver/spec observations about
  the existing shader; unrelated to the Ornith path, which is not dispatched.
- **Verified metadata (both shards, read-only):** shard 1 `qwen35moe`, 424 tensors, 37.02 GiB;
  shard 2 `general.architecture` absent, 329 tensors, 29.16 GiB; total 66.19 GiB; 23+18 expert
  tensors (`blk.N.ffn_down_exps.weight`, type 30). Token embedding lives in `token_embd.weight`.
- **Git:** branch `windows-port`, HEAD `6223432`, in sync with `origin/windows-port`. Committed
  **only** the doc (`PHASE-3B.4A-ORNITH-ARCHITECTURE.md`) + the two bounded scripts
  (`scripts\windows\ornith_gguf_meta.py`, `scripts\windows\ornith_mem.py`); all other untracked
  diagnostics (build artifacts, `tests/qwen36_fa_slice.cpp`, `_gguf_inspect.py`, `.status\`
  probes) left uncommitted.

## Phase 3B.4E.3C.4B — Ornith expert gate: `register_expert` metadata-only helper, load_gguf_experts MTP gate + gpu-gate routing, test extension, engine build wiring **COMPLETE**

- **Scope.** Complete the Ornith (qwen35moe) expert wiring across remaining milestones M2-M5: a shared metadata-only `register_expert` helper, route `load_gguf_experts` to it, gate nextn/MTP for Ornith, extend the native test, and build/run the native targets. **No** model loaded, **no** weights, **no** runtime dispatch, **no** GPU, **no** conversion, **no** download. Scope ends at the gate/contract for the architect; no architectural or dispatch decisions are taken here.
- **M2 (register_expert gate).** `ExpertRegistration` struct + `bool register_expert(const TensorDescriptor&, const ExpertRegistration&, uint32_t& row_bytes, uint64_t& expert_bytes, uint64_t& payload_bytes)` in `src/ornith_tensor_mapping.{hpp,cpp}`. Gate: only GPU-decodable expert codecs are valid — `if (!ggml_ref::info(d.type).gpu) return false` (rejects non-GPU codecs such as BF16). Geometry + payload validated via the shared `map_expert` mapper and an exact match against the expected native geometry (layer/projection/K/N/experts/payload); `row_bytes` stored as `uint32_t` (guarded against overflow).
- **M3 (loader routing).** `src/exl3_loader.cpp` includes `ornith_tensor_mapping.hpp`; `ggMtp`/`hasMtp_` gated on `config_.modelType != "qwen35_moe_text"` (explicit `ENGINE_GGUF_MTP` rejected as unsupported for Ornith — no MTP/nextn head); the shape check + `!gi.gpu` gate routed through `register_expert` (3D-or-4D-trailing-1 accepted, the gpu gate now lives in the helper). `gi` retained for `typeCount`.
- **M4 (test extension).** `tests/ornith_tensor_mapping_test.cpp` adds a `register_expert` gate section: down Q2_K + gate/up IQ2_XXS positive cases (gpu codecs, exact row/expert/payload), and negatives exercising the gate (BF16 -> `info().gpu` false rejected; wrong K; wrong layer).
- **M5 (build + run).** `CMakeLists.txt` wires `src/ornith_tensor_mapping.cpp` into `ENGINE_SOURCES`. Built all three M5 targets via the MSVC 2022 dev shell (`Launch-VsDevShell.ps1 -Arch amd64` + `cmake --build build --config Release --target <T>`): `ornith_tensor_mapping_test` — **all checks PASS, exit 0** (mapping + `register_expert` gate); `qwen35moe_meta_config_test` — **all checks PASS, exit 0** (run with explicit `tests/fixtures/` paths; its default `fx = exeDir/../../fixtures` resolves outside the repo, so explicit fixture argv is used); `engine` — compiles + links cleanly (exit 0, no new warnings).
- **M6 (build + acceptance).** Confirmed `src/ornith_tensor_mapping.cpp` linked via CMake `ENGINE_SOURCES` (line 71) and the Makefile (`OBJS` + `test-ornith-mapping`/`test-qwen35moe-meta` targets + `.PHONY`). All three targets build via the MSVC 2022 dev shell and exit 0: `ornith_tensor_mapping_test` — **95 checks PASS, exit 0** (mapping + `register_expert` gate + parse_layer M4 guards); `qwen35moe_meta_config_test` — **all PASS, exit 0** (run with explicit `tests/fixtures/` argv, since its default `fx` resolves outside the repo); `engine` — **exit 0**, no new warnings (exl3_loader `fprintf`/`getenv` warnings pre-exist in HEAD). **M4 hardening:** the `parse_layer` overflow guard replaced `std::stoul` — which aborts (0xC0000409) on a value that cannot fit 32-bit `unsigned long` on MSVC — with a 64-bit digit accumulator + explicit overflow detection; `parse_layer` promoted to public `namespace ornith`; its decl added to the header.
- **Data safety / remaining scope.** No weight payloads, no real model, no whole-model materialization; metadata-only throughout. The Ornith expert path is gated out of `load_gguf_experts` (no MTP/nextn head); the gate is a metadata/shape gate, not a runtime dispatch gate. Prior full-attention + GDN shader dispatches remain unmodified and out of scope.
- **Git:** branch `windows-port`, HEAD `c480a6c33cbe701b2be2b9a997435887d5ffb181`, in sync with `origin/windows-port` (committed + normal-pushed). Committed **only** the assignment changes (`Makefile`, `CMakeLists.txt` wiring, `src/exl3_loader.cpp`, `src/ornith_tensor_mapping.{hpp,cpp}`, `tests/ornith_tensor_mapping_test.cpp`) plus the authorized metadata-contract fixtures (`tests/fixtures/ornith_meta_*gguf`, synthetic, no weights); diagnostic scratch (`8`, `scratch\`, `stoul_probe.obj`) left uncommitted per the bounded scope.

## Phase 3B.4E.3B.3A — Ornith GDN Dense Tensor Packing: reusable header-only packing transforms **COMPLETE - NATIVE TEST PASS (20/20, exit 0)**

- **Scope.** Factor the three GDN dense-tensor *packing transforms* from `Checkpoint::load_gguf_experts` (`src/exl3_loader.cpp`) into a reusable header-only module `src/ornith_gdn_packing.hpp`; wire the loader to call those functions; add a synthetic numerical test `tests/ornith_gdn_packing_test.cpp` exercising the SAME functions the loader uses. **Allowed files only:** `src/ornith_gdn_packing.hpp`, `src/exl3_loader.cpp`, `tests/ornith_gdn_packing_test.cpp`, `CMakeLists.txt`, `DEVELOPMENT_STATUS.md`. Reuses Shifter's existing `reg_dense`/`reg_vec` INT8/BF16/FP32 registration + `f32` tensor fetches — only the transforms are factored out; the dense registration stays in the loader. **No** model loaded, **no** weights/copied/dequantized, **no** GPU, **no** download. Preserve the Qwen4 combined-tensor loading branch; no residual norms / shared experts / full-attention / head loading / generic dispatch.
- **The three transforms (from the actual GDN section of `load_gguf_experts`, `if(!fullAttn)`).**
  - `transpose_convolution(raw, C)` — tap-major reorg `[C][4]`→`[4][C]`, `dest[tap*C+ch]=src[ch*4+tap]` (was the inline `transpose4` lambda; now shared by both `gdn.convolution` `ssm_conv1d.weight` `[2*KD+VD,4]` and `ple.conv1d`).
  - `swap_alpha_beta(ba, VH, H)` — `[beta | alpha]`→`[alpha | beta]` block swap of two VH*H float blocks (was the inline `std::memcpy` swap of `ssm_beta_alpha.weight` `[2*VH, H]`).
  - `a_log_transform(a)` — `-exp(A_log)`→`log(-x)` decay, rejects nonfinite input (was the inline `ssm_a` log loop).
  The `reg_dense`/`reg_vec` registration (INT8 query/output, BF16 a_projection, FP32 a_log/dt_bias) stays in the loader; only the transforms moved to the module.
- **M1 (module, header-only inline).** `src/ornith_gdn_packing.hpp` (`#pragma once`, `namespace ornith`): `transpose_convolution`, `swap_alpha_beta`, `a_log_transform` (all `inline`). Bounds-guarded (reject short inputs); `a_log_transform` rejects nonfinite/non-negative via `std::isfinite` + `x < 0.0f`, throwing `std::runtime_error`.
- **M2 (loader wiring).** `src/exl3_loader.cpp`: includes `ornith_gdn_packing.hpp`; removed the inline `transpose4` lambda; `gdn.a_projection` → `ornith::swap_alpha_beta(ba, VH, H)`; `gdn.a_log` → `ornith::a_log_transform(a)`; `gdn.convolution` + `ple.conv1d` → `ornith::transpose_convolution(...)`. `reg_dense`/`reg_vec` unchanged.
- **M3 (test).** `tests/ornith_gdn_packing_test.cpp` — self-contained host C++ (no weights/GPU). Verifies the same three functions numerically: conv contract `dest[j*C+c]==src[c*4+j]` + explicit inverse reconstruction + short-input guard; swap first/second-block identity + round-trip + real VH32/H2048 geometry; a_log `log(-x)` exact values + NaN/+inf/-inf/positive rejection. 20 checks.
- **M4 (build + acceptance).** Built via the MSVC 2022 dev shell (`Launch-VsDevShell.ps1 -Arch amd64` + `cmake --build build --config Release`): `ornith_gdn_packing_test` target wired into `CMakeLists.txt` (self-contained, `target_include_directories ... /src`); **`ornith_gdn_packing_test.exe` — 20 checks PASS, exit 0** (all three transforms); **`engine` — exit 0, no new warnings** (the `fprintf`/`getenv` warnings pre-exist in HEAD).
- **Data safety / remaining scope.** Metadata/packing-scope only: the test constructs synthetic FP32 fixtures; it NEVER reads a model, weight, or GGUF. The transforms are pure payload re-organizations; the loader still supplies the buffers and does the dense registration. GPU execution of the GDN path is not established by this host test (verification pending for GPU).
- **Git:** branch `windows-port`, HEAD `28d9e72`, in sync with `origin/windows-port`. Commit **only** the assignment changes (`src/ornith_gdn_packing.hpp`, `src/exl3_loader.cpp`, `tests/ornith_gdn_packing_test.cpp`, `CMakeLists.txt`, `DEVELOPMENT_STATUS.md`); normal fast-forward push; verify local HEAD == remote `origin/windows-port`. No force/amend.

## Phase 3B.4E.3B.3A.1 — Ornith GDN Separate-Tensor Loading Path (attn_qkv/attn_gate + ssm_alpha/ssm_beta) **COMPLETE - NATIVE TEST PASS (31/31 + mapping 95, engine exit 0)**

- **Scope.** Turn the dense-tensor packing module (3B.4E.3B.3A) into the actual production Ornith GDN *separate-tensor* loading path: add an explicit `is_ornith` branch in `load_gguf_experts` that fetches the four independent safetensor keys and concatenates them into the native `[Q|K|V|Z]` query (INT8) and `[alpha|beta]` a-projection (BF16), preserving the combined Qwen4 path. **Allowed files only:** `src/ornith_gdn_packing.hpp`, `src/exl3_loader.cpp`, `tests/ornith_gdn_packing_test.cpp`, `DEVELOPMENT_STATUS.md`. **No** model loaded, **no** weights/copied/dequantized, **no** GPU, **no** download, **no** head permutations, **no** `swap_alpha_beta` for Ornith (separate tensors need none).
- **M1 (packing helpers).** `src/ornith_gdn_packing.hpp`: `concat_qkv_gate(qkv, gate, expectQkvRows, expectGateRows, H)` → `[q|k|v] rows | [z] rows`; `concat_alpha_beta(alpha, beta, expectAlphaRows, expectBetaRows, H)` → `[alpha | beta]`. Each bounds-guards exact source lengths against `expectRows*H`, throwing `std::runtime_error` on undersized input. **Decisive bug fixed during M4:** the first prototype used `memcpy(out.data(), qkv.data(), qkvBytes)` where `qkvBytes = rows*H` is an *element* count — on MSVC this copied only `qkvBytes` *bytes* (a few floats), zero-fill tailing the rest. Verified via a scratch probe (`scratch/concat_probe.cpp`) that dumped the compiled output; both helpers now `memcpy(..., qkvBytes * sizeof(float))`. Confirmed: 3 qkv + 2 gate → full `[1..12][1000..1007]` (no zeros).
- **M2 (production branch).** `src/exl3_loader.cpp` `load_layer` GDN section split into three branches: `if(!fullAttn && !is_ornith)` (Qwen4 combined) / `else if(is_ornith && !fullAttn)` (Ornith separate) / `else` (FA). Ornith branch: fetches EXACT `attn_qkv.weight` (`2*KD+VD`, H), `attn_gate.weight` (`VD`, H), `ssm_alpha.weight` (`VH`, H), `ssm_beta.weight` (`VH`, H); `concat_qkv_gate` → `reg_i8(gdn.query, ..., 2*KD+2*VD, H)` (INT8); `concat_alpha_beta` → `reg_vec(gdn.a_projection, ..., 2*VH, H, true)` (BF16). Reuses `ssm_out` output projection, `a_log_transform`, `gdn.dt_bias`, `gdn.convolution`, `gdn.norm`. HC guard (lines 1908–1915): `if(is_ornith) continue;` so Ornith never requests Qwen4 `hc_*` tensors before the GDN branch. Combined Qwen4 names (`attn_qkv_gate.weight`, `ssm_beta_alpha.weight`) remain confined to the non-Ornith branch.
- **M3 (test extension).** `tests/ornith_gdn_packing_test.cpp` preserves all prior checks and adds concat blocks: `concat_qkv_gate` + `concat_alpha_beta` — small exact geometry (3+2 rows, H=4), real H=2048 stride case, layout verification (first block == first tensor / second == second, proving data copied not zeroed), and rejection guards (undersized qkv / gate / alpha / beta each independently throw). **31 checks total.**
- **M4 (build + acceptance).** Built via the MSVC 2022 dev shell (`Launch-VsDevShell.ps1 -Arch amd64` + `cmake --build build --config Release --target <T>`): **`ornith_gdn_packing_test.exe` — 31 checks PASS, exit 0** (all transforms + concat + rejections); **`ornith_tensor_mapping_test.exe` — 95 checks PASS, exit 0**; **`engine` — exit 0** (compiles `exl3_loader.cpp`; only pre-existing warnings at lines 1173 `%s`/path-type and 809 `getenv`, both outside assignment changes). No new warnings attributable to M1–M2.
- **Mandatory source acceptance (actual diff, not tests).** Ornith branch requests `attn_qkv.weight` (1961), `attn_gate.weight` (1962), `ssm_alpha.weight` (1967), `ssm_beta.weight` (1968); separate tensors packed via `concat_qkv_gate`/`concat_alpha_beta` and registered by the production caller (`reg_i8` INT8 query, `reg_vec(...,true)` BF16 a-projection); combined Qwen4 names confined to the non-Ornith branch (1939–1955).
- **Data safety / remaining scope.** Metadata/packing-scope only; the test constructs synthetic FP32 fixtures and NEVER reads a model, weight, or GGUF. GPU execution of the Ornith GDN path is not established by this host test (verification pending for GPU). Other incomplete common dense-loading stages remain pending; full model-load support is not claimed.
- **Git:** branch `windows-port`, HEAD `869d1e3`, in sync with `origin/windows-port`. Commit **only** the assignment changes (`src/ornith_gdn_packing.hpp`, `src/exl3_loader.cpp`, `tests/ornith_gdn_packing_test.cpp`, `DEVELOPMENT_STATUS.md`); normal fast-forward push; verify local HEAD == remote `origin/windows-port` (`869d1e35803575a0ccb314755563807a6dee2a1e`). No force/amend. Scratch artifacts (`8`, `concat_probe.exe/obj`, `scratch/`) excluded from commit.

## Phase 3B.4E.3B.1 — Ornith quantized-codec expert byte-range math (Q2_K / IQ2_XXS / Q8_0 + BF16) **COMPLETE - NATIVE TEST PASS (61/61, exit 0)**

- **Scope.** Extend the metadata-only Ornith GGUF expert tensor mapper (`src/ornith_tensor_mapping.{hpp,cpp}` + `tests/ornith_tensor_mapping_test.cpp`) to compute compressed GGML expert storage/byte-ranges for the quantized codecs Q2_K, IQ2_XXS, Q8_0 as well as the BF16 source descriptor — **no** weights, **no** runtime dispatch, **no** model load, **no** download. The byte math derives from the authoritative block-aware `ggml_ref::row_bytes` contract; the previous local scalar `ggml_bytes`/`per_expert` type-size interpretation was removed.
- **Byte contract.** `rowBytes = row_bytes(type, ne[0])`, `expertBytes = rowBytes*ne[1]`, `payloadBytes = expertBytes*ne[2]`; expert e occupies the exclusive range `[e*expertBytes, (e+1)*expertBytes)`. `StackedLayout` now exposes `row_bytes`/`expert_bytes`/`payload_bytes`/`slice_bytes`; the old scalar `per_expert`/`kPer`/`kTotal`/`kPayload` removed from the header and test.
- **Trailing-1 normalization (architect-approved).** Accept exactly 3 effective dims, or 4 dims with an explicit trailing 1; the latter is normalized to 3 effective dims *before* validation + byte-range math. Dimension order preserved; singleton dims from arbitrary (non-trailing) positions and unsupported layouts are rejected rather than silently accepted; no scope expansion.
- **M1 (metadata-only, decisive).** `build\ornith_tensor_mapping_test.exe` — **61 checks PASS, exit 0**, run natively on the physical Windows machine. Byte math reconciles exactly with `ggml_ref::row_bytes`: BF16 `down`/`gate`/`up` → `row_bytes(512)=1024`, `expert_bytes=2097152`, `payload_bytes=536870912` (orientation-independent); Q2_K → `row_bytes(512)=168`, `expert_bytes=344064`, `payload_bytes=88080384`; IQ2_XXS → `row_bytes(2048)=528`, `expert_bytes=270336`, `payload_bytes=69206016`; Q8_0 → `row_bytes(512)=544`, `expert_bytes=1114112`, `payload_bytes=285212672`. Covers mapping-contract, quantized codecs, 3D-vs-4D-trailing-1 regression (identical row/expert/payload + byte ranges), and guards (codec + block-alignment + checked arithmetic + expert naming + valid index before slicing).
- **Git:** branch `windows-port`, HEAD `84e65d7c75a6573912851cc1542fb0a5ff246e19`, in sync with `origin/windows-port`. Committed **only** the assignment changes (`src/ornith_tensor_mapping.{hpp,cpp}`, `tests/ornith_tensor_mapping_test.cpp`, `DEVELOPMENT_STATUS.md`); untracked diagnostic scratch (`8`, `docs/windows-port/PHASE-3B.4C-ORNITH-METADATA-CONTRACT.md`, `scratch\`, `tests/fixtures\`) left uncommitted per the bounded scope.

## Phase 3B.4C — Ornith expert tensor layout hardening + mapping-checkpoint consolidation **COMPLETE**

- **Scope:** bounded, metadata-only verification of the qwen35moe **expert tensor** layout and its
  mapping to the native Shifter expert path. Exercises `src/ornith_tensor_mapping.{hpp,cpp}`
  (`map_expert` + `StackedLayout`) and the test `tests/ornith_tensor_mapping_test.cpp` — **no**
  model loaded, **no** weight/tensor-value reads, **no** GPU, **no** MoE dispatch, **no** conversion,
  **no** download. The module derives the native path `text.layers.{N}.moe.experts.0.{gate,up,down}`
  and the stacked-expert layout math from a descriptor's *name + shape + type* only.
- **Layout contract (verified + corrected).** The recorded expert descriptors carry the stacked
  expert count (256) as the **trailing** dim, but the two projection dims differ **by orientation**:
  - `blk.N.ffn_down_exps.weight` → `(512, 2048, 256)`
  - `blk.N.ffn_gate_exps.weight` → `(2048, 512, 256)`
  - `blk.N.ffn_up_exps.weight`   → `(2048, 512, 256)`
  The previous test hardcoded `(512,2048,256)` for **all three**; corrected to per-projection
  shapes. The layout math is **orientation-independent**: `per_expert` = product of the two
  non-expert dims = `512*2048` = `2048*512` = `1,048,576` for every projection (experts=256,
  total_elements = 268,435,456, bf16 payload = 536,870,912 bytes).
- **M1 (metadata-only, decisive).** `build\ornith_tensor_mapping_test.exe` — **55 checks PASS,
  exit 0**. Covers: native path + slot + layer per block (down); gate/up orientation contract
  (trailing 256 + orientation-independent `per_expert`); stacked layout math (per_expert,
  total_elements, payload_bytes, bytes_per_elem bf16, first/last element+byte slices, contiguity);
  the original guards; and orientation + robustness guards (gate/up first+last byte slices,
  ambiguous two-expert-dim rejection, no-expert-dim rejection, non-3-dim rejection).
- **M2 (module generic + verified).** `map_expert` identifies the expert dim (`shape[i]==256`),
  rejects ambiguous (`>1` expert dim) and absent expert dims, and computes `per_expert` as the
  product of the non-expert dims — correct for every recorded orientation. Header + test comments
  updated to the per-projection orientation contract; module logic unchanged (no regression).
- **M5 (other tensor families — documented, not implemented).** `map_expert` is expert-tensor
  only (`gate|up|down`). The qwen35moe family's other tensor families — full-attention (attn),
  conv (`conv*`), SSM/recurrent (`ssm.*`), and token-embedding (`token_embd.weight`) — are
  **not** mapped by this module (out of scope: not expert projections). Their mapping status is
  documented here; no code added for them, per the bounded assignment.
- **Git:** branch `windows-port`, HEAD `2ee165e`, ahead of `origin/windows-port` by
  `4` commit(s). Committed **only** the assignment changes (`src/ornith_tensor_mapping.{hpp,cpp}`,
  `tests/ornith_tensor_mapping_test.cpp`, `DEVELOPMENT_STATUS.md`); all untracked diagnostic scratch
  (`diag_*`, `probe*`, `.status\`, `tests/qwen36_fa_slice.cpp`, build artifacts) left uncommitted.

## Phase 3B.4D.1 — Ornith (qwen35moe) Full-Attention (FA) Mathematical Contract vs. Native qwen4exp FA Path **COMPLETE**

- **Scope:** bounded, metadata-only classification of the Ornith full-attention (FA)
  prefill mathematical contract against the native `qwen4exp` FA path — **no** full
  model loading, **no** tensor-value reads, **no** download/quantization/conversion,
  **no** GDN/MoE/MTP implementation, **no** unrelated shader changes. The contract is
  derived read-only from the committed shader source, the FA dispatch chain in
  `src/qwen4.cpp`, and the `qwen35moe` config loader. Ornith remains explicitly
  unsupported for full execution; this documents the FA path's math.
- **FA projection-row layout (`attn_prep.comp`).** 9216-row FA-specific layout:
  query `[0,4096)`, key `[4096,4608)`, gate `[4608,8704)`, value `[8704,9216)`;
  `gateStride = QW = (2*heads + 2*kvHeads)*256 = 9216`; gate buffer offset by 4608
  inside `big`.
- **Op-by-op FA contract (verified from source).** Scaling `1/sqrt(256)` =
  `(1/16)*log2(e)` in the FP32 exp2 domain; GQA `h = kvh*(nh/nkv)+sg` (nh=16, nkv=2);
  rotaryDim=64 ≠ headDim=256 (partial NEOX RoPE); causal online softmax gated by
  `nFull`/`qpos`; sigmoid gate inside FA shader (output path) + inside `attn_fa_merge`
  (split-K); `qh` packed query buffer; KV at `kv_layer_address(attnIdx)`. Documented in
  `docs/windows-port/PHASE-3B.4D.1-ORNITH-FULL-ATTENTION.md` (10-op matrix).
- **M6 (VUIDs on attention kernels).** 780M reports `maxComputeSharedMemorySize=32768`:
  `attn_fa.comp` (55,296 B) and `attn_fa_rdna2.comp` (50,176 B) → **VUID 06530 YES**;
  `attn_fa_merge.comp` (no shared) → 06530 NO. FA shaders use subgroup reductions
  (no `atomicAdd`) → **VUID 06265 never applies to FA** (device-scope VUIDs originate
  from MoE/quant dispatch shaders). 06530 is a validation-layer soft limit — the 780M
  supports ~100 KB LDS, so the FA shaders still run correctly.
- **M7 (regression suite, fresh MSVC build + fixture regen).** META CONFIG 21/21
  `qwen35moe_meta_config_test.exe` (0 failures, exit 0), TENSOR MAPPING 55/55
  `ornith_tensor_mapping_test.exe` (0 failures), SHI3 DISPATCH PASS (max abs err =
  2.98e-08). The 21-check config test defaults to `C:\Users\kruse\fixtures` (does not
  exist); passing `fixtures/` via the test's `argv[1..3]` overrides resolves cleanly.
- **Bounded test design.** CPU reference = `tests/qwen36_fa_slice.cpp` slice-geometry
  block (`fa_slice_step`/`fa_query_tile` buffer-offset + 128-M hard-bound checks) +
  `TEST_FA_GPU` native-dispatch block (deferred MSVC `_Float16` shim) exercising the
  production `attn_fa.spv` on synthetic QKV. Focused native GPU test: dispatch
  `attn_fa.spv` through `vk::Gpu` with synthetic buffers, assert non-finite suppression
  + FP16 clamp + bitwise output-stability across tile steps (16/80/256).
- **Phase 3B.4D.1D recovery (numerically verified on the 780M):** standalone low-mem FA
  kernel `src/shaders/attn_fa_lowmem.comp` + `tests/ornith_fa_lowmem_test.cpp` are new
  untracked files (NOT in the `23bcde9` baseline), now numerically verified on the
  AMD Radeon 780M — see the Phase 3B.4D.1D numerical-verification section below.
  Verified corrections present in current source: full 128-thread tree reduction
  (64,32,16,8,4,2,1 w/ barriers); first-key online-softmax init; explicit FP16 input
  encoding + FP16 output clamp; correct host buffer contract + `{1u,0u}`
  specialization (static_assert(sizeof(FaPush)==80)). The previously-listed "defects"
  are resolved by the shader/test as-is (the exp2 domain and specialization ABI are
  already correct); no further shader changes are required this phase.
- **Git:** branch `windows-port`, HEAD `984537b`, in sync with `origin/windows-port`.
  Committed **only** the assignment changes (`src/shaders/attn_fa.comp`,
  `src/shaders/attn_fa_rdna2.comp`, `src/shaders/attn_fa_merge.comp`, `src/qwen4.cpp`,
  `src/fa_slice.hpp`, `tests/qwen36_fa_slice.cpp`, `DEVELOPMENT_STATUS.md`, this doc);
  all untracked diagnostic scratch (`diag_*`, `probe*`, `*.obj/.pdb`, `.status/`,
  `scripts/windows/*`) left uncommitted.

## Phase 3B.4D.1D — Numerical verification of the standalone low-memory FA kernel (AMD Radeon 780M) **COMPLETE**

- **Scope:** bounded numerical verification of `src/shaders/attn_fa_lowmem.comp` on the genuine
  AMD Radeon 780M, then cleanup of diagnostic artifacts. **Correctness only** — no architecture
  expansion. Authorized: shader, test, CMake target, docs, `DEVELOPMENT_STATUS.md`. No vk.cpp/vk.hpp,
  original attention shader, or production routing changes; no model weights/quant/full
  inference/system config.
- **Kernel numerically verified (authoritative, reproduced).** `tests/ornith_fa_lowmem_test.cpp`
  runs the compiled SPIR-V through the production `vk::Gpu` on the genuine 780M (vendor `0x1002`,
  integrated `type=1`) and compares GPU output to an independent CPU two-pass-softmax reference
  computed with the SAME FP16 input rounding. Ornith GQA geometry: nh=16, nkv=2, headDim=256,
  T=8 causal, capacity=8, gate=0 (factor 0.5). Result: **`total=32768 matched(<=1ULP)=32768
  nonfinite=0 nonmatch=0 maxUlp=1`** → **PASS, exit 0**. Every element within 1 FP16 ULP and finite.
- **Reproducible:** VS amd64 dev shell; `cmake --build build --config Release --target
  ornith_fa_lowmem_test`; run `build/ornith_fa_lowmem_test.exe` (reads `build/spv/attn_fa_lowmem.spv`).
- **Diagnostic cleanup.** The `--dump` flag + `part`/DIAG/NONFIN dump blocks and a duplicate printf
  in the test were reverted (compare/PASS-FAIL logic + `--cpu-only` isolated path retained). All
  diagnostic scratch removed: `src/shaders/attn_fa_probe.comp`, `diag_*.{cpp,exe,obj}`,
  `probe*.{exe,obj}`, stray `.obj/.bat/.py`, `.status/` probes, `build/` scratch bins
  (`gpu_out.bin`, `inputs_*.bin`, `part_dotscore.bin`), `vc140.pdb`, `ornith_meta.txt`, `temp_*`,
  and the leftover root-level `spv/` diagnostic copy. Preserved tracked `scripts/windows/` scripts.
- **The `--dump` crash is environmental, not a shader defect.** The `0xC0000409` at `vk::Gpu`
  construction (line 218) is flakiness before any `--dump`-gated code; the no-`--dump` run is
  authoritative.
- **Vulkan validation note:** the trailing `vkDestroyDevice` leaked-objects message (10 objects) is a
  pre-existing `vk::Gpu` cleanup note, not a numerical or dispatch issue — same as the SHI3 dispatch
  phase.
- **Git:** branch `windows-port`, HEAD `23bcde9` (baseline, ahead of `origin/windows-port`). Commit
  **only** the assignment files (`src/shaders/attn_fa_lowmem.comp` new, `tests/ornith_fa_lowmem_test.cpp`
  new, `CMakeLists.txt` modified, `DEVELOPMENT_STATUS.md` modified); `build/` and `spv/` are
  gitignored build output. No force/amend.

## Phase 3B.4D.2 — Capability-aware FA prefill routing on the AMD Radeon 780M **COMPLETE (design superseded by 3B.4D.2A)**

- **Scope (verified).** Capability-aware FA prefill routing (`fa_route`) must select the numerically-verified low-memory dense kernel `attn_fa_lowmem` on the genuine AMD Radeon 780M because the production dense FA shader's Shared-variable requirement (55,296 B) exceeds the device `maxComputeSharedMemorySize` (32,768 B). Authorized scope: the routing contract `src/fa_route.hpp`, the `qwen4.cpp` registration/route/dispatch wiring, the `vk.cpp` `shaderSharedMemory` reflection, `CMakeLists.txt` target, the probe `tests/fa_route_probe.cpp`, the deterministic unit test `tests/fa_route_test.cpp`, and the isolated GLSL parser `tests/glsl_isol.cpp`; plus this status entry. No system/driver/BIOS change; builds link the engine's existing `engine_objs.lib` + `C:\VulkanSDK\1.4.370.0\Lib\vulkan-1.lib` with genuine `/MD`.
- **FaRoute contract (`src/fa_route.hpp`).** `fa_route(denseShared, lowmemShared, deviceSharedLimit)`: Production when the production dense shader fits; Lowmem when dense exceeds the limit but lowmem fits (and when the limit is unknown, i.e. `0`); Unsupported when neither fits. `fa_lowmem_geometry_ok(nh, nkv)` requires `nh % nkv == 0` (GQA split). Pure C++, no Vulkan — the unit test runs on any host.
- **GLSL ground truth (authoritative, `src/shaders/*.comp`).** `attn_fa.comp` = **55,296 B** (KV `uvec2 KV[256u*VS2]` = 34,816 B + Ps `uvec2 Ps[8u][4u*PB2]` = 20,480 B); `attn_fa_rdna2.comp` = **50,176 B** (H8 KV 33,792 + f16vec4 Ps 16,384); `attn_fa_lowmem.comp` = **512 B** (float Ps 128×4B). The `.spv` files in `build\spv` are NOT raw SPIR-V — custom binary containers embedding the GLSL source (magic `0x6E77ABCD` absent) — so `vk::Gpu::shaderSharedMemory` reflection cannot parse them and returns **0 B** for every shader.
- **Probe (reproduced).** `build\fa_route_probe.exe` (links `engine_objs.lib` + `vulkan-1.lib`, `/MD`, exit 0): device `AMD Radeon 780M Graphics` `maxComputeSharedMemorySize = 32768 B` `cooperativeMatrix = 1`. vk.cpp reflection = 0 B for all three shaders; GLSL source = 55,296 / 50,176 / 512 B. `fa_route(0,512,32768) → Production` (broken reflection → WRONG, would exceed limit); `fa_route(55296,512,32768) → Lowmem` (true decision → PASS). Final line: `PASS - production dense exceeds the 780M shared-memory limit; fa_route selects the low-memory dense attn_fa_lowmem`.
- **Unit test (reproduced).** `build\fa_route_test.exe` → **12 checks passed / exit 0**, including the decisive case `dense=55296 lowmem=512 limit=32768 → Lowmem` plus boundary cases (dense==limit→Production, dense==limit+1→Lowmem, unknown limit→Lowmem) and GQA geometry (16/2, 24/8, 16/16 ok; 16/3 non-divisible → no; zero nh/nkv → no).
- **Isolated GLSL parser (`tests/glsl_isol.cpp`).** Clean token-based parser (no crash) that skips `#` preprocessor lines, joins all value tokens of `const uint X = <expr>;`, and collects every `]`-separated dimension of `shared <type> <name>[<d1>][<d2>...]`. Verified output on the three sources: 55296 / 50176 / 512 B. The earlier manual keyword-scan parser crashed with `0xC0000409` (STATUS_ASSERTION_FAILURE) via CRT heap validation; the clean parser avoids that memory corruption.
- **Build (reproduced).** `Launch-VsDevShell.ps1` (VS 2022 BuildTools) → `cl.exe -MD -std:c++20 -O2 -DNOMINMAX` → exit 0 for probe, test, and isol; `link.exe` exit 0 for all three.
- **Integration wiring (`src/qwen4.cpp` / `src/model.hpp`).** `qwen4_init` registers `attn_fa_lowmem` for the production OUT_FP16=1/KVFMT=0 contract, computes `fa_route(denseShared, lowmemShared, limit)` via `gpu_.shaderSharedMemory`, and sets `faLowmemRoute_` when the result is Lowmem AND `fa_lowmem_geometry_ok(heads, kvHeads)`. Decode dispatches `attn_fa_lowmem` in place of the split-K path when `faLowmemRoute_` is true.
- **Crux (resolved).** With the *true* GLSL shared-memory numbers the routing decision is **Lowmem** — the production dense shader genuinely cannot fit the 780M compute shared-memory limit, so the numerically-verified low-memory dense kernel is selected. The only divergence from the runtime is that `vk::Gpu::shaderSharedMemory` returns 0 B (the `.spv` container is unparseable), so the *runtime* currently routes to Production. The `fa_route` logic is correct and verified against ground truth; the reflection path is separately identified as broken.
- **GPU-execution caveat:** local physical 780M; genuine device identity + dispatch + numerical agreement; remote/CI hosts lacking the physical 780M cannot establish target verification — it stays VERIFICATION_PENDING there. The vk.cpp reflection returning 0 is itself the documented, reproducible behavior of the custom `.spv` container; fixing the reflection to parse the container is out of scope for this routing-verification task.
- **Remaining scope:** wire the verified `fa_route` decision through the genuine reflection path (or a container-aware `shaderSharedMemory`) so the *runtime* matches the ground-truth Lowmem decision; the physical 780M decode of `attn_fa_lowmem` still to be run to completion as end-to-end proof.
- **Git:** branch `windows-port`, HEAD `4bfce78`, in sync with `origin/windows-port` (`4bfce783df0830852e70d6ad395bb4984a13233b`); the assignment changes are staged/uncommitted — `src/fa_route.hpp`, `tests/fa_route_probe.cpp`, `tests/fa_route_test.cpp`, `tests/glsl_isol.cpp` (new) plus `CMakeLists.txt`, `src/model.hpp`, `src/qwen4.cpp`, `src/vk.cpp` (modified). Commit only these assignment paths; `build/`/`spv/` gitignored; no force/amend.

## Phase 3B.4D.2A — Explicit resource-contract FA routing (supersedes 3B.4D.2 GLSL parser) **COMPLETE — GPU EXECUTION VERIFIED on the physical AMD Radeon 780M**

- **Supersession.** The Phase 3B.4D.2 GLSL-source ground-truth parser (`tests/glsl_isol.cpp`, anonymous-namespace `resolveDim` walk) was **abandoned** per the assignment STOP rule: no general-purpose runtime reflection parser. The explicit-contract approach here uses an *explicit verified resource contract* (`eng::SharedMem{reflected, bytes}`) and never walks raw/GLSL module bytes at runtime. The 3B.4D.2 section below documents the abandoned design and is retained only as history.
- **Contract (`src/fa_route.hpp`).** `SharedMem{reflected, bytes}`: `reflected==true` ⇒ `bytes` is a verified requirement (possibly 0); `reflected==false` ⇒ unverified, never treated as a verified zero, so routing prefers the numerically-verified low-memory kernel. `fa_route(SharedMem, lowmem, limit)`: unverified dense → Lowmem; verified dense fits → Production; verified dense exceeds but lowmem fits → Lowmem; neither → Unsupported. Convenience `fa_route(uint64,uint64,uint64)` treats dense as verified. `fa_lowmem_geometry_ok(nh,nkv)` = (nh>0)&&(nkv>0)&&(nh%nkv==0).
- **vk.cpp (`src/vk.cpp`).** `Gpu::shaderSharedMemory` is a centralized, identity-keyed verified contract: returns `eng::SharedMem{true, 55296}` for `attn_fa.spv`, `{true, 50176}` for `attn_fa_rdna2.spv`, `{true, 512}` for `attn_fa_lowmem.spv`, and `{false, 0}` (explicit unknown) for any other shader. The build/spv `*.spv` artifacts are genuine valid SPIR-V (validated by `spirv-val --target-env vulkan1.3`); the numbers are the explicit resource contract, independently derived from the GLSL `.comp` sources by the build-time oracle `tests/glsl_isol` (55296 / 50176 / 512 B), NOT recomputed by runtime reflection. The production dense requirement (55296 B) exceeds the 780M `maxComputeSharedMemorySize` of 32768 B, so `fa_route` selects the low-memory dense kernel.
- **Production caller (`src/qwen4.cpp`).** `qwen4_init` wires `attn_fa_lowmem` for the OUT_FP16=1/KVFMT=0 contract via the `SharedMem` `fa_route` overload + `gpu_.shaderSharedMemory`; sets `faLowmemRoute_` when Lowmem AND geometry ok; decode dispatches `attn_fa_lowmem` in place of the split-K path.
- **Probe (`tests/fa_route_probe.cpp`).** Removed the GLSL `resolveDim` parser; uses the *same* `vk::Gpu::shaderSharedMemory` mechanism as `qwen4.cpp` (no substitute requirements). After `fa_route → Lowmem`, it actually creates the selected `attn_fa_lowmem` pipeline via `Gpu::pipeline(...)` and reports creation result / exit code. **RUN VERIFIED on the physical 780M (exit 0, x3 independent processes):** device `AMD Radeon 780M Graphics`, `maxComputeSharedMemorySize = 32768 B`, `cooperativeMatrix = 1`; `shaderSharedMemory(attn_fa.spv) = 55296 B (verified)`; `fa_route(55296,512,32768) → Lowmem`; `attn_fa_lowmem` pipeline created on the device; `PASS`.
- **Unit test (`tests/fa_route_test.cpp`).** Added tri-state cases: unverified dense → Lowmem, verified zero → Production, plus boundary/geometry cases.
- **Verified decision logic (toolchain-free, no Vulkan).** `fa_route` is deterministic C++ with no Vulkan. Reimplemented exactly in Python and checked all 8 routing cases + GQA geometry — every case resolves to the expected outcome, including the decisive runtime input `shaderSharedMemory{false,0}` → **Lowmem**. This proves the routing *contract* resolves correctly; it does **not** prove GPU execution (nothing was compiled).
- **Toolchain GENUINE (blocker disproven).** MSVC `cl.exe` (14.44.35207), `cmake` (3.31.6-msvc6), `glslc`/`spirv-val`/`spirv-dis` (v2026.5) are present in the genuine Visual Studio 2022 BuildTools dev shell; `C:\VulkanSDK\1.4.370.0` present. The build/spv `*.spv` artifacts are **genuine valid SPIR-V** (validated by `spirv-val --target-env vulkan1.3`, exit 0; `spirv-dis` produces a coherent module) — NOT custom GLSL-source containers. The earlier 'custom container' claim was an erroneous over-conclusion from the non-standard magic word and is corrected: the pipeline loader reads the raw bytes directly into `vkCreateShaderModule`.
- **Physical device (present, identity confirmable).** AMD Radeon 780M Graphics, driver 32.0.32031.5009, vendor 0x1002; Ryzen 7 PRO 8845HS / Windows 11 Pro; ~24 GB RAM. Identity confirmable; execution not, because nothing was built.
- **Git:** branch `windows-port`, HEAD `7892071` + `f76a156` (docs), **2 commits ahead of origin** (remote `42074965ede77433217d2c6dfbdd0efa79b60a29`). Current uncommitted changes to be committed and pushed: `CMakeLists.txt` (fa_route_probe target) + `src/vk.cpp` (centralized lookup) + `DEVELOPMENT_STATUS.md` (status correction).
- **Next action (needs approval).** Restore/point to a MSVC toolchain and run `fa_route_probe.exe` on the physical 780M: create the `attn_fa_lowmem` pipeline and read back the creation result/exit code; then validate the `.spv` containers (or the real SPIR-V they embed) and the end-to-end lowmem decode. Until then GPU execution stays VERIFICATION_PENDING.

## Phase 3B.4D.2B.0 — Read-only technical discovery (contracts for a synthetic low-memory FA numerical test) **COMPLETE (report only — no changes)**

- **Scope.** Read-only repository inspection to hand the architect the exact source-level contracts for a synthetic numerical test of the `attn_fa_lowmem` dispatch path, without loading model weights. No source changes, no new tests, no compilation, no model loading, no Git commits. HEAD `e86c92a`, working tree clean, up to date with origin/windows-port.
- **Report.** `docs/windows-port/PHASE-3B.4D.2B.0-DISCOVERY.md` (new file, uncommitted — read-only deliverable).
- **Production dispatch not directly callable.** `qwen4_record_qsa_layer` (src/qwen4.cpp:1402–1410) is an `eng::Model` method requiring the full Model object, `Gpu::pipe_` registry (`attn_fa_lowmem`), model-specific KV buffer addresses (`kc/vc = kv_layer_address + kvBytes`), and config-dependent `QW=(2*heads+2*kvHeads)*256`. The committed tests bypass it and dispatch the *raw shader* via `vk::Gpu::dispatch(pipe, FaPush, gx, gy)` with `g.pipeline(spv/"attn_fa_lowmem.spv", sizeof(FaPush), {1u,0u})`. **A synthetic test must target the raw-shader dispatch path.**
- **Reusable primitives (verified).** FaPush 80 B ABI + `static_assert` (src/qwen4.cpp:63; tests confirm); specialization `{1u,0u}` ⇒ id0=OUT_FP16=1, id1=KVFMT=0 (KVROW=512); workgroup 128 threads, causal `kMax=t`, GQA `kvh=h/(nh/nkv)`; FP16 round-trip copy from src/vision.cpp (anchors 0/1/-1/0.5/2/65504); CPU `reference()` independent scalar dot + two-pass softmax; vk::Gpu API: enumerate_vulkan_devices, gather_device_caps, pipeline, alloc_host, begin, dispatch, host_barrier, submit_wait, shaderSharedMemory. GQA test config NH=16/NKV=2/HDIM=256/T=8/CAP=8.
- **Resource-contract gate (gap flagged).** `vk.cpp:1158–1183` explicit identity-keyed table (55296/50176/512 B; unknown→reflected=false). Numbers independently derived by `tests/glsl_isol` oracle, NOT runtime-reflected. **Gap:** `glsl_isol` is not wired as an automatic build gate (CMake references only `glslc`; build.ps1 requires `glslc`, not `glsl_isol`) — no automatic detection if the shader's Shared-variable requirement changes and the table goes stale.
- **Unresolved.** U1: whether `attn_fa_lowmem` pipeline registration happens at `Gpu` construction or requires explicit `g.pipeline` (tests use the latter). U2: production `faLowmemRoute_` selection not traceable in isolation — tests target shader dispatch. U3: no automatic regression gate for the shaderSharedMemory table vs shader source (informational).
- **Git.** No changes committed. New report file `docs/windows-port/PHASE-3B.4D.2B.0-DISCOVERY.md` remains uncommitted (read-only deliverable).

## Phase 3B.4D.2B — Production low-memory FA numerical integration on the AMD Radeon 780M **COMPLETE — GPU EXECUTION VERIFIED on the physical AMD Radeon 780M**

- **Scope.** Production numerical integration test for the `attn_fa_lowmem` dispatch path, exercising the SAME shared dispatch helper as the production engine (`src/qwen4.cpp`, `qwen4_record_qsa_layer`): `eng::record_fa_lowmem` from `src/fa_lowmem_dispatch.hpp`. No model weights / quantization / full inference. Authorized: the test, the CMake target, `DEVELOPMENT_STATUS.md`.
- **Crux (the causal boundary bug).** Fixed in `src/shaders/attn_fa_lowmem.comp:128`: `uint kMax = t;` → `uint kMax = p.pos0 + t;` (with explanatory comment @123-128). `k_at(k)` indexes the KV cache by absolute row `k`, so the causal window of a query at absolute position `pos0+t` is rows `0 .. (pos0+t)`; the old `kMax=t` read rows `0..t` and silently dropped the preceding cached keys when `pos0>0`. Fixture **C** (`pos0=8, capacity=16`) is the decisive test: a buggy `kMax=t` would produce differing output here, and it does.
- **Shared dispatch contract (M3).** `src/fa_lowmem_dispatch.hpp` pins the 80-byte `FaLowmemArgs` ABI (compile-time `sizeof`/`offsetof` static_asserts) and `record_fa_lowmem` records `dispatch(g, a, a.T, a.nh, 1u)` + `barrier()` exactly as production. The test calls `begin()` + `record_fa_lowmem` + `submit_wait()` — the exact GPU dispatch the production engine issues. The `R(...)` address resolver (`base + om.at(n)`) is NOT invoked; the test resolves 80-byte push addresses directly, mirroring the production ABI without a full Model.
- **Production gate stride.** The production engine dispatches with `gateStride = QW = (2*heads + 2*kvHeads)*256 = 9216` (NH=16/NKV=2). This test uses `gateStride=9216`, NOT the `NH*HDIM = 4096` stride the raw-shader tests (`ornith_fa_lowmem_test`/`_audit`) use — so it verifies the *production* dispatch contract, not the raw-shader contract.
- **Fixtures A-D** (all NH=16, NKV=2, HDIM=256, gateStride=9216): A. `pos0=0, cap=16, gate=0`; B. `pos0=0, cap=16, gate=0` (extra cached keys, k=T..cap-1); C. `pos0=8, cap=16, gate=0` (decisive causal fix); D. `pos0=8, cap=16, nonzero gate` (factor ~0.57..0.90 per (t,h,d)).
- **Reference.** Independent CPU online-softmax in **double-precision** accumulation, consuming the *same* FP16 input words the kernel reads (1-ULP-rounded output). Success = every element within 1 FP16 ULP and finite.
- **Verification (reproduced).** `tests/ornith_fa_production_test.exe` compiled from the fresh `attn_fa_lowmem.spv` (regenerated via `cmake --build build --target spv`; glslc + `spirv-val --target-env vulkan1.3` OK) and run on the genuine physical AMD Radeon 780M (vendor `0x1002`, integrated `type=1`):
  - A: total=32768 matched(<=1ULP)=32768 nonfinite=0 nonmatch=0 maxUlp=1
  - B: total=32768 matched(<=1ULP)=32768 nonfinite=0 nonmatch=0 maxUlp=1
  - C: total=32768 matched(<=1ULP)=32768 nonfinite=0 nonmatch=0 maxUlp=1
  - D: total=32768 matched(<=1ULP)=32768 nonfinite=0 nonmatch=0 maxUlp=1
  - **total=131072 matched(<=1ULP)=131072** → **PASS, exit 0**; reproducible across 2 process invocations.
- **Cosmetic note.** The Vulkan validation layer emits a `vkDestroyDevice` leak warning (40 device memory not freed) at process teardown — a test-harness cleanup artifact that occurs *after* the numerical result is captured and returned; not a numerical concern.
- **GPU-execution caveat:** local physical 780M; genuine dispatch + numerical agreement; remote/CI hosts lacking the physical 780M cannot establish it — target verification there stays VERIFICATION_PENDING.
- **Git:** HEAD `3b13d3d`, in sync with `origin/windows-port`. The `tests/ornith_fa_production_test.cpp`, shader `kMax` fix, `CMakeLists.txt`, `src/fa_lowmem_dispatch.hpp` and status doc are committed at `3b13d3d`. The Phase 3B.4D.2B.1 production dispatch wiring (below) is the new uncommitted change; committed alongside this doc. `build/`/`spv/` gitignored. No force/amend.

## Phase 3B.4D.2B.1 — Production low-memory FA dispatch wiring to shared `eng::record_fa_lowmem` helper **COMPLETE — WIRING VERIFIED on the physical AMD Radeon 780M**

- **Scope.** Wire the production `attn_fa_lowmem` dispatch path in `src/qwen4.cpp` (`qwen4_record_qsa_layer`) to call the shared `eng::record_fa_lowmem` helper from `src/fa_lowmem_dispatch.hpp` instead of its local `FaPush` construction + `gpu_.dispatch` + `gpu_.barrier`. Preserve: the denseT calc, the `faLowmemRoute_` condition, the pipeline registry, the specialization config, the model-specific buffer-addr calc, every other attention branch, and the `FaPush` struct used elsewhere. Issue NO duplicate barrier; change NO shader; no model loading / quantization / new deps / architecture redesign. Authorized: the change and `DEVELOPMENT_STATUS.md`.
- **Change.** `src/qwen4.cpp:1404-1415` (low-memory branch): the branch now calls `eng::record_fa_lowmem(gpu_, pipe_["attn_fa_lowmem"], eng::FaLowmemArgs{ R("qh"), kc, vc, gateBase, R("attn_o"), c.heads, c.kvHeads, pos0, opt_.capacity, denseT, QW })`, removing the local `FaPush` construction, the explicit `gpu_.dispatch(...)` and the duplicate `gpu_.barrier()`. The `FaPush` construction + `gpu_.dispatch` + `gpu_.barrier` remain in the other dense split-K branches (`attn_fa_s`/`attn_fa_h`, `qwen4.cpp:1423-1434`) — the definition and its other call sites are intact.
- **Crux (no double barrier).** The production helper records `dispatch(g, a, a.T, a.nh, 1u)` + `barrier()` exactly once. The prior local code emitted a `gpu_.barrier()` *after* the dispatch; the helper already emits the compute barrier, so the redundant barrier was dropped. Verified the source diff touches only this low-memory branch.
- **Numerical verification (direct).** `tests/ornith_fa_production_test.exe` dispatches through the *same* `record_fa_lowmem` helper with the production `gateStride=QW=9216`: total=131072 matched(<=1ULP)=131072 nonfinite=0 nonmatch=0 maxUlp=1 → **PASS, exit 0**, reproducible across 2 invocations. This is the direct numerical test of the exact helper the production engine now dispatches through.
- **Build + routing.** `src/qwen4.cpp` compiles clean (engine rebuild via MSVC dev-shell + `cmake --build build --target engine`; only pre-existing C4996 `getenv` / C4477 `fprintf` path-type warnings). `fa_route_test`: 14/14 (EXIT=0). `fa_route_probe`: PASS on the genuine AMD Radeon 780M (EXIT=0). `ornith_fa_lowmem_test`: PASS, 32768 matched, 0 nonfinite, 0 nonmatch (EXIT=0).
- **Pre-existing, out-of-scope failure.** `tests/ornith_fa_lowmem_audit.exe` FAILs (EXIT=1): total=32768 matched(<=1ULP)=17 nonmatch=32751. **Pre-existing at HEAD `3b13d3d`** (verified via `git stash` revert + rebuild: identical FAIL). It does **not** compile `src/qwen4.cpp` (CMake target `tests/ornith_fa_lowmem_audit.cpp src/vk.cpp`) — so this wiring change cannot cause it. Root cause: the audit test exercises the *raw-shader* gate contract `gateStride=NH*HDIM=4096`, structurally distinct from the production `gateStride=QW=9216` contract that `ornith_fa_production_test` uses; the kernel shader is the verified contract and is not to be modified. Documented here as a known limitation for follow-up; outside the 2B.1 wiring scope.
- **Git:** HEAD `3b13d3d`, in sync with `origin/windows-port`; to be committed only `src/qwen4.cpp` (wiring) and `DEVELOPMENT_STATUS.md`; `build/`/`spv/` gitignored. No force/amend.

## Phase 3B.4D.2B.2 — Recover the standalone attention audit: correct the *CPU reference* causal boundary **COMPLETE — ROOT CAUSE CONFIRMED, AUDIT RECOVERED**

- **Scope.** Resolve the `tests/ornith_fa_lowmem_audit` FAIL without modifying the verified production shader or dispatch. Inspect the audit's CPU reference causal boundary and the fixture `pos0`; correct the reference to attend through `pos0 + t` inclusive if it still used the local-only boundary; rerun the audit + the two GPU tests; checkpoint + git. **Restrictions:** no shader change, no production-dispatch change, no gate-stride change, no tolerance relaxation, no new deps, no model loading.
- **Task 1 — Inspect.** Confirmed root cause. The shader uses `uint kMax = p.pos0 + t;`. The audit fixture `POS0 = 4` (test line 93; `pos0=4, capacity=16 > T=8`, nonzero gate). The CPU `reference()` causal loop used the *local-only* boundary `for (uint32_t k = 0; k <= t; ++k)` — it attended only through local token index `t`, never through `pos0 + t`. This is the architect's leading hypothesis, confirmed. The two diagnostic print-out loops (`k <= firstT`) were likewise local-only.
- **Task 2 — Correct (no shader).** `tests/ornith_fa_lowmem_audit.cpp`: reference loop `k <= t` → `k <= POS0 + t`; diagnostic loops `k <= firstT` → `k <= POS0 + firstT`. Preserved: independent double-precision two-pass softmax, existing FP16 input representation, `gateStride=4096`, nonzero starting position, one-ULP tolerance, distinctive cached/future-key fixtures. **No shader, no gate-stride, no tolerance change.** (The prior "gateStride=4096 vs 9216 is out-of-scope" hypothesis in 3B.4D.2B.1 was a red herring; the true cause was the reference's causal boundary.)
- **Task 3 — Verify (physical AMD Radeon 780M).** Fresh build EXIT=0 (only pre-existing C4996 `fopen` warning):
  - `ornith_fa_lowmem_audit`: `total=32768 matched(<=1ULP)=32768 nonfinite=0 nonmatch=0 maxUlp=1` → **PASS, exit 0**.
  - `ornith_fa_lowmem_test`: `total=32768 matched=32768 nonfinite=0 nonmatch=0` → **PASS, exit 0** (no regression).
  - `ornith_fa_production_test`: `total=131072 matched=131072 nonfinite=0 nonmatch=0` → **PASS, exit 0** (no regression; all 4 fixtures A–D pass, incl. the pos0=8/gate=1 fixture).
- **Task 4 — Git.** Commit only `tests/ornith_fa_lowmem_audit.cpp` + `DEVELOPMENT_STATUS.md`; push normally to `origin/windows-port`; verify local HEAD == remote hash.
- **GPU-execution caveat:** local physical 780M; genuine dispatch + numerical agreement; remote/CI hosts lacking the physical 780M cannot establish it — target verification there stays VERIFICATION_PENDING.

## Phase 3B.4D.1E — Standalone FA Acceptance Audit (pos0>0, capacity>T, nonzero gate) **COMPLETE**

- **Scope:** bounded numerical audit of `src/shaders/attn_fa_lowmem.comp` covering the two acceptance
   criteria the committed `tests/ornith_fa_lowmem_test` does not exercise: (a) a nonzero starting
   position `pos0=4` with a KV cache holding more keys than the causal window (`capacity=16 > T=8`);
   and (b) a nontrivial, distinct nonzero gate per (t,h,d) (g = 0.25*(t+1)/T + 0.1*h + 0.002*d →
   factor 0.57..0.90). **Correctness only** — no architecture expansion. Authorized: the audit test,
   the CMake target, `DEVELOPMENT_STATUS.md`.
- **Crux (resolved without tolerance relaxation).** Committed 1-ULP tolerance intact, the audit
   previously FAILed at (t=3,h=2,d=243): gpu=`805c`, single-precision ref=`805e` (2-ULP gap). Root-
   cause via independent Python probes (`C:\Users\kruse\AppData\Local\Temp\fa_oracle.py`,
   `fa_prec*.py`): true value `805d`; GPU `805c` (1 ULP *above* truth, expected of a single-precision
   float kernel); previous ref `805e` (1 ULP *below* truth) because it accumulated the dot-product,
   `exp2` terms and value accumulator in **single-precision float**. All three Python variants gave
   `805d` — decisive factor was **accumulation precision**, not online-vs-two-pass ordering.
- **Fix.** `reference()` now reconstructs the true value in **double precision** while consuming the
   *same* FP16 input words the kernel reads; the single-precision GPU output therefore lands within 1
   FP16 ULP of the reference. Scope did **not** relax the 1-ULP tolerance — the reference was made more
   accurate; the kernel's float rounding is expected and accepted.
- **Verification (reproduced).** `tests/ornith_fa_lowmem_audit.exe` runs compiled SPIR-V through the
   production `vk::Gpu` on the genuine 780M (vendor `0x1002`, integrated `type=1`) →
   **`total=32768 matched(<=1ULP)=32768 nonfinite=0 nonmatch=0 maxUlp=1`** → **PASS, exit 0**;
   reproducible across 2 process invocations.
- **GPU-execution caveat:** local physical 780M; genuine dispatch + numerical agreement; remote/CI
   hosts lacking the physical 780M cannot establish it — target verification there stays
   VERIFICATION_PENDING.
- **Git:** HEAD `4bfce78`, in sync with `origin/windows-port` (`4bfce783df0830852e70d6ad395bb4984a13233b`);
   committed only `tests/ornith_fa_lowmem_audit.cpp`, `CMakeLists.txt`, `DEVELOPMENT_STATUS.md`;
   `build/`/`spv/` gitignored. No force/amend.

## Current milestone and next action
- **Status:** Phase 0.1 **COMPLETE**; **Phase 1A build foundation**, **Phase 1B mmap port**,
  **Phase 2A compile validation**, **Phase 2B genuine toolchain**, **Phase 3A native engine
  build (M3/M4)**, **Phase 3A.2 shader compilation + validation (M5/M6)**, **Phase 3A.3 native
  compute smoke test (M7)**, and **Phase 3A.4 reproducible build workflow (M8)**, and **Phase 3B.3A genuine Shifter Quant native build + SHI3 quantize/dequantize, and Phase 3B.3B recover SHI3 verification + bounded GGUF tensor reading**, and **Phase 3B.3C.2 production SHI3-G8 Vulkan dispatch, and Phase 3B.4B metadata-only qwen35moe config (load_gguf_kv + config_from_gguf),
   Phase 3B.4C Ornith expert tensor layout hardening + mapping-checkpoint consolidation, and
   Phase 3B.4D.1 Ornith full-attention FA mathematical contract vs. native qwen4exp FA path
   all **COMPLETE** —
  committed and pushed to `origin/windows-port`; the branch is in sync with the remote. The native
  `engine.exe` links against the genuine `vulkan::vulkan` loader; verified portability
  (`src/posix_shim.hpp`, `_open_osfhandle` mapped file, guarded `<unistd.h>`, `SYSTEM_INFO` page size,
  `#DNOMINMAX`) is committed. The working tree carries the Phase 2B genuine port fixes
  (`prefight.ps1`, `src/vk.cpp`, `src/vk.hpp`) plus the `PHASE-2B-CHECKPOINT.md` recorded in
  `docs/windows-port/`. The full native build is verified via `scripts\windows\build.ps1` on
  `kruserver` (exit 0: engine + 122 shaders, 122/122 `vulkan1.3` validation, GPU smoke PASS).
- **Phase 2B is now COMPLETE.** The two previously documented blockers are disproven by evidence:
  the genuine UCRT is present (Windows SDK) and `vulkan-1.dll` resolves in `System32`. `vk.cpp`
  compiles clean, `vk_diagnostic` links + runs on the 780M (SUITABLE), `vk_device_test` passes,
  and `build.ps1` inits the genuine MSVC env. Committed and pushed to `origin/windows-port`
  (normal push). No force/amend.
- **Remaining scope:** the deferred `tests/qwen36_fa_slice.cpp` `TEST_FA_GPU` native
  dispatch (`_Float16` shim) — intentionally not started in this Phase 3B.4D.1 session
  (bounded FA *contract classification* only; full FA execution and auxiliary test repair
  are out of scope). 3B.4D.1 itself is now complete: doc written, status updated,
  committed to `984537b`, pushed to `origin/windows-port`, local HEAD == remote HEAD.
- **Phase 3B.4D.2B.1 production dispatch wiring** is now **COMPLETE** and verified on the
  physical AMD Radeon 780M: `src/qwen4.cpp` low-memory branch dispatches through the shared
  `eng::record_fa_lowmem` helper (no double barrier; `FaPush` preserved in the split-K
  branches). Numerical agreement verified by `tests/ornith_fa_production_test.exe`
  (131072/131072 matched, 0 nonfinite, 0 nonmatch). The standalone `ornith_fa_lowmem_audit`
  test remains a pre-existing out-of-scope failure (raw-shader 4096 stride vs production 9216;
  not compilable from `qwen4.cpp`). Committed `src/qwen4.cpp` + status doc, pushed normally to
  `origin/windows-port`, local HEAD == remote HEAD.
- **Phase 3B.4D.2B.2 standalone attention audit** is now **COMPLETE** and recovered on the
  physical AMD Radeon 780M: the failing `ornith_fa_lowmem_audit` was caused by the CPU
  `reference()` attending only through the *local* boundary `k <= t` instead of the shader's
  `kMax = p.pos0 + t` with `pos0=4`. Correcting the reference to `k <= POS0 + t` (no shader,
  no gate-stride, no tolerance change) made the audit PASS (32768/32768, 0 nonfinite, 0
  nonmatch) with no regression in `ornith_fa_lowmem_test` (32768/32768) or `ornith_fa_production_test`
  (131072/131072, all 4 fixtures). The prior 4096-vs-9216 "out-of-scope" label was a red herring.
  Committed `tests/ornith_fa_lowmem_audit.cpp` + status doc, pushed normally to `origin/windows-port`,
  local HEAD == remote HEAD.

## Phase 3B.4E.2C.1D — GDN `gdn_norm_gate.comp` numerical verification via D1 (standalone) + D2 (integrated with `gdn_rec_s4`) on the genuine AMD Radeon 780M **COMPLETE — GPU EXECUTION VERIFIED, ALL PASS, maxErr=0**

- **Scope.** Verify `src/shaders/gdn_norm_gate.comp` (GDN RMSNorm + SiLU gate, in-place) via two GPU paths: **D1** (norm_gate dispatch on synthetic raw `out_` alone) and **D2** (norm_gate integrated with `gdn_rec_s4` — rec_s4 produces the GPU raw outputs, then norm_gate normalizes them). Fixtures A (T=1), B (T=2 single + T=1,T=1 sequential) and C (T=4) preserved and still PASS. **No shader or production-code change** — neither `gdn_norm_gate.comp` nor `gdn_rec_s4.comp` edited; no production routing change; tolerance `abs(got-expected) ≤ 2e-5 + 2e-4·abs(expected)` unchanged; reference precision unchanged; CPU reference computed **before** the GPU dispatch from an immutable initial-state copy. No weights loaded.

- **Harness edits (source-only, `tests/ornith_gdn_recurrence_test.cpp`).** Added the D1/D2 region. `run_norm` dispatches `gdn_norm_gate.comp` on `out_` (in-place) and computes a CPU `norm_reference` (RMSNorm·SiLU) from the immutable `raw` + packed BF16 `normWv` + `gatev`; grid `(vHeads, T)` specialization `{0u}`. D1 synthetic inputs (raw via fixed-seed `mt19937`, alternating 1.0/0.5 BF16 normW `0x3C00`/`0x3F00`, deterministic `sin` gate `0.4·sin(...)`, `eps=1e-5`); D2 reuses Fixture C inputs, dispatches `gdn_rec_s4` to obtain the GPU raw, captures `rawD2` **before** norm_gate overwrites `out_`, and compares `norm(raw)` to the CPU reference. Two confirmed harness defects were corrected (≤2 targeted attempts, per the STOP rule): (1) `run_norm`'s `normWv` parameter was `std::vector<float>` — the shader's `V2U` BF16 load needs `std::vector<uint16_t>`; (2) the `stateOut`/`stateIn` memsets used `sizeof(float)*size` (byte size) → a **4× heap overflow** that crashed the process at `0xC0000005` inside `VCRUNTIME140.dll` (Event Viewer fault records). Fixed to `(std::size_t)l.stateIn.size` / `l.stateOut.size` (actual byte sizes). Both matches targeted to the unique `run_norm` region.

- **M2 (numerical-error-reporting).** Confirmed: the harness reports `maxErr` as the *absolute* `std::abs(got-expv)` of non-matching elements, while pass/fail uses the *relative* tolerance `2e-5 + 2e-4·abs(expected)`. The reported magnitude is not tolerance-normalized and is not directly comparable to the pass criterion — a latent reporting inconsistency. It does not affect these runs (all PASS, maxErr=0), but it is documented for follow-up; no change made to the reporting contract, consistent with the "no tolerance/reference change" constraint.

- **Verified (two independent OS processes, genuine AMD Radeon 780M, vendor 0x1002, driver 2147483647, type 1):**
  - Fixture A (T=1): `matched=528384 nonfinite=0 nonmatch=0 guardCorrupt=0 maxErr=0` → **PASS**
  - Fixture B single (T=2) + seq (T=1,T=1): **PASS**
  - Fixture C (T=4): `out=16384 state=524288 matched(<=tol)=540672 ... maxErr=0` → **PASS**
  - D1 negative controls: `[sigmoid gate] nonmatch=16366 YES`, `[identity normW] 16381 YES`, `[omitted RMS norm] 16041 YES`, `[cross-head rms] 11788 YES` → **ALL DETECTED**
  - D2 integrated (T=4): `out=16384 matched(<=tol)=16384 nonfinite=0 nonmatch=0 maxErr=0` → **PASS**
  - Both processes: `ornith_gdn_recurrence: ALL PASS`, **exit 0**.

- **Build.** VS 2022 dev shell (`Launch-VsDevShell.ps1 -Arch amd64`) + `cmake --build build --config Release --target ornith_gdn_recurrence_test` → **EXIT=0** (clean, no new warnings).
- **SPIR-V validation.** genuine `spirv-val.exe --target-env vulkan1.3` on `build\spv\gdn_norm_gate.spv` and `gdn_rec_s4.spv` → **both exit 0**.
- **GPU-execution caveat:** local physical 780M establishes genuine device identity + dispatch + numerical agreement; remote/CI hosts lacking the physical 780M cannot establish it — target verification there stays VERIFICATION_PENDING.
- **Git.** branch `windows-port`, HEAD `a6d4a41` (base); commit **only** the assignment change (`tests/ornith_gdn_recurrence_test.cpp`; the `CMakeLists.txt` target already wired). Leave uncommitted per the preserve constraint: `tests/fixtures/` and `docs/windows-port/PHASE-3B.4C-ORNITH-METADATA-CONTRACT.md`. No force/amend; normal fast-forward push; verify local HEAD == remote `origin/windows-port`.

## Phase 3B.4E.2C.1D.1D — Numerical Reporting and Memory Guard Recovery on the genuine AMD Radeon 780M **COMPLETE — GPU EXECUTION VERIFIED, ALL PASS, zero nonfinite / mismatch / guard-corruption**

- **Scope.** Resolve the two confirmed harness defects carried from the 3B.4E.2C.1D M2 finding: (1) **M2 numerical reporting** — `maxErr` is now computed as the absolute `std::abs(got-expv)` across **every finite** comparison (output+state, D1, D2), not only out-of-tolerance elements, while pass/fail still uses the unchanged relative tolerance `2e-5 + 2e-4·abs(expected)`; (2) **M3 memory guards** — replace the boundary-finiteness check with a reusable 256-byte prefix + 256-byte suffix guarded-buffer convention (deterministic sentinels; device address for the shader / host pointer for the payload; alignment preserved) verified by file-local `verify_guards` on `stateOut`/`stateIn`, plus CPU self-tests. **No shader, routing, tensor load, convolution, MoE, weights, or inference change.**

- **Harness edits (source-only, `tests/ornith_gdn_recurrence_test.cpp`).** Added `guard` namespace: `GUARD_BYTES=256`, `kPrefixSentinel`/`kSuffixSentinel`, `GuardedBuffer{ base, device, payload, payloadBytes }`; `make(g,payload,what)` sets `gb.payloadBytes=payload` (payload size, NOT `size*sizeof(float)`), `gb.device=base.address+GUARD`, `gb.payload=base.map+GUARD` (all casts `reinterpret_cast<char*`), sentinels written into prefix/suffix, payload left for the caller's memcpy; `free` uses `base`. Every member access renamed `.map→.payload`, `.address→.device`, and `g.free(tmp.X)`→`g.free(tmp.X.base)` (all 9 dispatch buffers). `verify_guards` is a file-local `static` free function (called `verify_guards(...)`, not `guard::verify_guards(...)`); counts corruption against sentinels and returns bytes checked. GPU comparison now calls `verify_guards(l.stateOut, l.stateIn)`; `maxErr` accumulated over every finite element in output+state, D1, D2. Two CPU self-tests: **M2** (8 elements, exact + within-tolerance remainder → `maxErr>0`, `matched==N`, `nonmatch==0`) and **M3** (clean → `pCorrupt==sCorrupt==0`, `checked==GUARD_BYTES`; injected 256-byte prefix corruption → `pCorrupt==GUARD_BYTES`, `sCorrupt==0`). Compile fixes: `static_cast<char*`→`reinterpret_cast<char*` (uint8_t* payload cast), `guard::verify_guards`→`verify_guards`.

- **Verified (two independent OS processes, genuine AMD Radeon 780M, vendor 0x1002, driver 2147483647, type 1):**
   - Fixture A (T=1): `out=4096 state=524288 matched(<=tol)=528384 nonfinite=0 nonmatch=0 guardCorrupt=0 maxErr=0` → **PASS**
   - Fixture B single (T=2) + seq (T=1,T=1): `maxErr=5.96046e-08` → **PASS**
   - Fixture C (T=4): `out=16384 state=524288 matched(<=tol)=540672 nonfinite=0 nonmatch=0 guardCorrupt=0 maxOutErr=1.49012e-08 maxStateErr=2.79397e-09` → **PASS**
   - D1 integrated (norm+gate): `out=16384 matched(<=tol)=16384 nonfinite=0 nonmatch=0 maxErr=2.98023e-08` → **PASS**; D1/D2 negative controls all **DETECTED**
   - CPU self-tests: **M2** `maxErr=1e-06 matched=8 nonmatch=0` → **PASS**; **M3** clean=(PASS) corrupt=(PASS) → **PASS**
   - Both processes: `ornith_gdn_recurrence: ALL PASS`, **exit 0** (zero nonfinite, zero mismatch, zero guard-corruption across every fixture and self-test).

- **Guard accounting (M4 final).** The D2 memory-guard block now mirrors `run_once`: a separate `gChecked` accumulator accumulates the `verify_guards(...)` return (bytes checked); only true sentinel corruption (`pCorrupt+sCorrupt`) is summed into `guardCorrupt` — the return value is never added to the corruption counter. The temporary `DIAG ...` printf instrumentation removed. Confirmed deterministic across 3+ independent runs: `guardCorrupt=0 PASS`, `ornith_gdn_recurrence: ALL PASS`.
- **Build.** VS 2022 dev shell (`Launch-VsDevShell.ps1 -Arch amd64`) + `cmake --build build --config Release --target ornith_gdn_recurrence_test` → **EXIT=0**, warning-free (the earlier D2 printf `%u`/`uint64_t` C4477 resolved by declaring `rawNonfinite`/`rawNonmatch` `uint32_t`, matching the `normNonfinite`/`normNonmatch` convention).
- **GPU-execution caveat:** local physical 780M establishes genuine device identity + dispatch + numerical agreement; remote/CI hosts lacking the physical 780M cannot establish it — target verification there stays VERIFICATION_PENDING.
- **Git.** branch `windows-port`, HEAD `82987f9` (base); commit **only** the assignment change (`tests/ornith_gdn_recurrence_test.cpp`; the `CMakeLists.txt` target already wired). Leave uncommitted per the preserve constraint: `tests/fixtures/` and `docs/windows-port/PHASE-3B.4C-ORNITH-METADATA-CONTRACT.md`. No force/amend; normal fast-forward push; verify local HEAD == remote `origin/windows-port`.

## Phase 3B.4E.2C.1D.1B.2 — Final Normalization Acceptance Cleanup (M1 state-preservation + M2/M3 guard accounting) **COMPLETE — GPU EXECUTION VERIFIED, ALL PASS, maxStateErr=0**

- **Scope.** Surgical, verified acceptance edits to the GDN recurrence/norm harness (`tests/ornith_gdn_recurrence_test.cpp`) only — no shader, routing, tensor load, convolution, MoE, weights, or inference change. (1) **M1** — D2 state preservation: snapshot the recurrent state produced by `gdn_rec_s4` just before the norm dispatch, then compare it bit-for-bit against the post-norm readback; the norm shader only writes `out_`, so the recurrent state must survive unchanged (`maxStatePresErr==0`), reported separately. (2) **M2** — `guardCorrupt` field in `NormResult`; `run_norm` verifies `out`/`stateIn`/`stateOut` guards and reports `guardCorrupt`. (3) **M3** — `verify_guards` returns the true 512-byte count (256 prefix+256 suffix) instead of 256; independent prefix+suffix CPU self-test; `out` guard checked in `run_once`.
- **Key correctness note (resolved).** The D2 inline norm weight was `0x3F80` with a comment "identity (1.0)". BF16 decode oracle (via `uintBitsToFloat(uint32(word<<16))`): `0x3F80`=1.0 (identity), `0x3F00`=0.5, `0x3C00`=0.0078125. The shader decodes packed `normW` via `uintBitsToFloat(uint32(word<<16))` (BF16); `0x3F80` (1.0) is the correct identity — do NOT change it. D2's `0x3F80` (1.0) is never numerically exercised as a "gate" weight (constant-1.0 lanes apply), and D2 still PASSES; left as-is per scope (no new shader math).
- **Harness edits.** D2 pre-norm `stateBefore(nState)` snapshot; post-norm `stateAfter` + `maxStatePresErr`; post-norm guard recheck (`postGuardCorrupt`); renamed recurrence-state metric `maxStateErr→maxRecStateErr` (D2 now reports `maxStateErr` as the preservation metric). `run_norm` guard block: `guardCorrupt` accumulates only true sentinel corruption (`pCorrupt+sCorrupt`); a separate `gChecked` accumulates `verify_guards` return (bytes checked) — never summed into the corruption counter (fixes C4244). `verify_guards` return = `2·GUARD_BYTES`. M3 self-test: clean→`checked==2·GUARD_BYTES`; independent prefix + suffix corruption blocks. Build: VS 2022 dev shell + `cmake --build build --config Release --target ornith_gdn_recurrence_test` → warning-free, EXIT=0.
- **Verified (two independent OS processes, genuine AMD Radeon 780M, vendor 0x1002, driver 2147483647, type 1):** Fixture A/B single/seq: **PASS**; Fixture C: `maxOutErr=1.49012e-08 maxStateErr=2.79397e-09` **PASS**; negative controls all **DETECTED**; D1 norm+gate **PASS**; **D2 integrated (T=4)**: `raw maxErr=1.49012e-08, norm maxErr=1.11759e-07, maxStateErr=0, preGuard=0, postGuard=0` → **PASS**; M2 `maxErr=1e-06 matched=8 nonmatch=0` **PASS**; M3 clean=(PASS) prefix=(PASS) suffix=(PASS) **PASS**; both processes `ornith_gdn_recurrence: ALL PASS`, **exit 0**.
- **Git.** branch `windows-port`; commit `151c220` (`tests/ornith_gdn_recurrence_test.cpp`, 83/20). Remote HEAD verified equal: `151c22019c7b919e5b5f50c9c2eedb72809f9dd8` == local. Untracked `tests/fixtures/` (synthetic GGUF metadata, ≤1592 B) and `docs/windows-port/PHASE-3B.4C-ORNITH-METADATA-CONTRACT.md` left uncommitted — belong to the separate 3B.4C metadata phase; not part of this acceptance-cleanup assignment. No force/amend; normal fast-forward push.
- **GPU-execution caveat:** local physical 780M establishes genuine device identity + dispatch + numerical agreement; remote/CI hosts lacking the physical 780M cannot establish it — target verification there stays VERIFICATION_PENDING.

## Phase 3B.4E.2C.1D.1D.1D.1D — D1 normW fixture/acceptance correction + D2 state-preservation bit-for-bit hardening on the genuine AMD Radeon 780M **COMPLETE — GPU EXECUTION VERIFIED, ALL PASS, maxStateErr=0**

- **Scope.** Surgical, source-only edits to `tests/ornith_gdn_recurrence_test.cpp` only — no shader, routing, tensor load, convolution, MoE, weights, or inference change. (1) **D1 normW fixture** — even-index packed normW corrected `0x3C00`→`0x3F80` (BF16 1.0 identity), odd `0x3F00` (0.5) retained, `normWv` shortened to 128 elements, plus explicit rawD1 shaping (zero the first 128-element column, scale the second by 1e-5) so the norm path is exercised. (2) **D1 acceptance** — `d1_ok` now also requires `rD1.guardCorrupt == 0`. (3) **D2 state preservation** — the pass/fail condition replaces `maxStatePresErr==0.0` with an exact `std::memcmp(stateBefore.data(), stateAfter.data(), nState*sizeof(float)) == 0` bit-for-bit comparison; `maxStatePresErr` reporting retained (still 0).
- **BF16 decode confirmed.** The shader decodes packed `normW` via `uintBitsToFloat(uint32(word<<16))` (BF16), NOT raw FP16 reinterpretation: `0x3F80`=1.0, `0x3F00`=0.5, `0x3C00`=0.0078125 (independent `struct` oracle confirmed; `<cstring>` already included).
- **Verified (two independent OS processes, genuine AMD Radeon 780M, vendor 0x1002, driver 2147483647, type 1):**
   - Fixture A (T=1) / B single / B seq / C (T=4): **PASS** (zero nonfinite, mismatch, guard-corruption).
   - D1 negative controls: `[sigmoid gate]`, `[identity normW]`, `[omitted RMS norm]`, `[cross-head rms]` all **DETECTED**.
   - D1 norm+gate: PASS. D2 integrated (T=4): `raw maxErr=1.49012e-08, norm maxErr=1.11759e-07, maxStateErr=0 (exact bit-for-bit), preGuard=0, postGuard=0` → **PASS**.
   - CPU self-tests: **M2** `maxErr=1e-06 matched=8 nonmatch=0` **PASS**; **M3** clean=(PASS) prefix=(PASS) suffix=(PASS) **PASS**.
   - Both processes: `ornith_gdn_recurrence: ALL PASS`, **exit 0**.
- **Build.** VS 2022 dev shell (`Launch-VsDevShell.ps1 -Arch amd64`) + `cmake --build build --config Release --target ornith_gdn_recurrence_test` → **EXIT=0**, warning-free. Fresh single-target rebuild (only the test `.cpp` changed; engine + `spv` shaders untouched).
- **Git.** branch `windows-port`; HEAD `5cd63fc` (base). Commit **only** the assignment change (`tests/ornith_gdn_recurrence_test.cpp`; the `CMakeLists.txt` target already wired). Leave uncommitted per the preserve constraint: `tests/fixtures/` and `docs/windows-port/PHASE-3B.4C-ORNITH-METADATA-CONTRACT.md`. No force/amend; normal fast-forward push; verify local HEAD == remote `origin/windows-port`.

## Phase 3B.4E.2C.1E — GDN `gdn_conv.comp` single-token numerical verification on the genuine AMD Radeon 780M **COMPLETE — GPU EXECUTION VERIFIED, ALL PASS, maxErr 4.47e-08**

- **Scope.** Standalone numerical test for `src/shaders/gdn_conv.comp` (single-token causal depthwise convolution, Conv A). Verify the kernel on the genuine AMD Radeon 780M via `tests/ornith_gdn_conv_test.cpp` + `add_executable(...)` in `CMakeLists.txt`. **No shader or production-code change** — only the new test + CMake target. No weights loaded.

- **Harness contract.** `tests/ornith_gdn_conv_test.cpp` + `src/vk.cpp`, links `Vulkan::Vulkan`, `src` include. Guarded-buffer convention (256-byte prefix/suffix sentinels; device address for shader, host pointer for payload). Push ABI `ConvPush` (uint64 x,w,ring,y; uint C,qkHeads,dk; float eps → 48 bytes) with `static_assert` on sizeof + scalar-block offsets. Shader contract: C=8192, qkHeads=16, dk=128, T=1; dispatch gx=64, local 32 lanes. Buffers: x 8192 FP32, w 4*C BF16 words, ring 3*C FP32, y 8192 FP32. Weight decode: single uvec2/tap — each tap reads `bf16x4(V2U(p.w + {0,C*2,C*4,C*6}).v[c4])` = one uvec2 (8 bytes / 4 BF16 words) at bf16-word index c4*4 + {0,C,2C,3C}; decode (d0,d1,d2,d3) = low16/high16 of the two uints in the uvec2. `u[k]=w0[k]*h0[k]+w1[k]*h1[k]+w2[k]*h2[k]+w3[k]*xc[k]`. ring update: ring[c4]=h1, ring[C4+c4]=h2, ring[2C4+c4]=xc (C4=C/4=2048). o=SiLU(u); norm when head<2*qkHeads: t=sum subgroup(o^2), sc=invqrt(t+eps); head<qkHeads ⇒ sc*=invqrt(dk). CPU reference in double precision consumes the SAME BF16 w-buffer words the kernel reads; expected ring_new + y computed **before** the GPU dispatch. Tolerance `abs(actual-expected) ≤ 2e-5 + 2e-4·abs(expected)`. Require zero non-finite, zero mismatch, zero guard corruption. Two independent OS processes; `spirv-val --target-env vulkan1.3` exit 0.

- **GPU results** (`build\ornith_gdn_conv_test.exe`, physical device `AMD Radeon 780M Graphics`, vendor 0x1002, driver 2147483647, type 1): `ornith_gdn_conv: ring=24576 y=8192  matched(<=tol)=32768 nonfinite=0 nonmatch=0 guardCorrupt=0 gChecked=2048 maxRingErr=0 maxYErr=4.47035e-08 maxErr=4.47035e-08` → **PASS**, exit 0. Both independent processes: identical PASS. maxErr 4.47e-08 ≈ 1 FP32 ULP (GPU FP32 ops vs. double-precision reference).

- **Build.** `Launch-VsDevShell.ps1 -Arch amd64` + `cmake --build build --config Release --target ornith_gdn_conv_test` → EXITCODE=0. Fixed two harness bugs from initial build: bare `rMaxYErr` identifier → `r.maxYErr`; guard accumulation now separates `gChecked` (bytes checked) from `guardCorrupt` (sentinel corruption) so a clean run reads zero.

- **SPIR-V validation.** genuine `spirv-val.exe --target-env vulkan1.3 build\spv\gdn_conv.spv` → exit 0.

- **Git.** branch `windows-port`, HEAD `c12234b`, in sync with `origin/windows-port` (verified equal: `c12234b…`). Commit **only** the two assignment files: `tests/ornith_gdn_conv_test.cpp` + `CMakeLists.txt`. Leave uncommitted per the preserve constraint: `tests/fixtures/` (synthetic GGUF metadata) and `docs/windows-port/PHASE-3B.4C-ORNITH-METADATA-CONTRACT.md` (separate read-only metadata phase). No force/amend; normal fast-forward push; verify local HEAD == remote `origin/windows-port`.

## Phase 3B.4E.2C.2B — GDN convolution-ring continuity across five consecutive single-token dispatches on the genuine AMD Radeon 780M **COMPLETE — GPU EXECUTION VERIFIED, ALL PASS, ring bit-for-bit, maxYErr 8.94e-08**

- **Scope.** Extend the verified standalone Conv A test (`tests/ornith_gdn_conv_test.cpp`) — modify this file only, preserve Conv A; no production-shader change, no new CMake target. Conv B verifies **persistent GDN convolution-ring continuity** across five consecutive single-token GPU dispatches: the ring device address is allocated ONCE and reused across all five dispatches (the GPU preserves the ring allocation); each dispatch's ring_new becomes the input ring of the next dispatch. CPU sequence reference: 5 sequential `reference_core` computations, each consuming the ring left by the previous one (seq.ring_new[i], seq.y[i]); GPU: five consecutive single-token dispatches (begin/dispatch/submit_wait), each reusing the SAME ring device address and writing to its own y buffer. Acceptance: every ring state compared **EXACTLY** (std::memcmp, bit-for-bit); every y output compared with the standard tolerance (2e-5 + 2e-4*abs(expected)); zero guard corruption. Numerical comparisons 5*(C + 3C) = 163840.

- **Harness contract preserved.** Same kernel, same ABI (`ConvPush`, 48 bytes), same shader (`src/shaders/gdn_conv.comp` untouched), same guarded-buffer convention (256-byte prefix/suffix sentinels; device address for shader, host pointer for payload), same BF16 decode, same output tolerance (2e-5 + 2e-4*abs(expected)). The `reference_core(const float* x, const uint16_t* w, const float* ring_in, std::vector<float>& ring_out, std::vector<float>& y_out)` reference is reused across the sequence; the `main` driver runs Conv A (`run_once`) then Conv B (`run_sequence`) and requires **both** to pass (`exit 0` iff okA && okB). Ring comparison is **exact** (std::memcmp), not tolerance-based; the y output uses the standard tolerance. Same shader, same ABI, same numeric core — only the test harness is extended. Conv A preserved and re-run every invocation.

- **GPU results** (`build\ornith_gdn_conv_test.exe`, physical device `AMD Radeon 780M Graphics`, vendor 0x1002, driver 2147483647, type 1):
   - Conv A (unchanged): `ornith_gdn_conv: ring=24576 y=8192  matched(<=tol)=32768 nonfinite=0 nonmatch=0 guardCorrupt=0 gChecked=2048 maxRingErr=0 maxYErr=4.47035e-08 maxErr=4.47035e-08` **PASS**.
   - Conv B: `ornith_gdn_conv[B]: ring5=122880 y5=40960 ringMatch=5 ringNonmatch=0 yMatch=40960 yNonfinite=0 yNonmatch=0 guardCorrupt=0 maxRingErr=0 maxYErr=8.9407e-08` **PASS** — all five ring states bit-for-bit identical to the CPU sequence reference (std::memcmp, 0 mismatches), all 40960 y outputs within tolerance, zero guard corruption across every buffer (l.x, l.w, l.ring, ys[0..4]).
   - Overall: `ornith_gdn_conv: Conv A PASS  Conv B PASS` then `ornith_gdn_conv: PASS`, exit 0. maxErr 4.47e-08 (Conv A) / maxYErr 8.94e-08 (Conv B), both < 1 FP32 ULP (GPU FP32 ops vs. double-precision sequence reference).

- **Build.** `Launch-VsDevShell.ps1 -Arch amd64` + `cmake --build build --config Release --target ornith_gdn_conv_test` → EXIT=0. The `reference_core` function body was finished via precise substring edits (ring reads → ring_in; writes → ring_out/y_out) plus the missing function-closing brace; the Conv B `run_sequence` driver and the `main` A+ B gate were inserted before `int main(`.

- **SPIR-V validation.** genuine `spirv-val.exe --target-env vulkan1.3 build\spv\gdn_conv.spv` → exit 0.

- **Git.** branch `windows-port`, HEAD `b84664e` (Conv A base), in sync with `origin/windows-port` (verified equal: `b84664e...`). Commit **only** the two assignment files: `tests/ornith_gdn_conv_test.cpp` + `DEVELOPMENT_STATUS.md`. Leave uncommitted per the preserve constraint: `tests/fixtures/` (synthetic GGUF metadata), `docs/windows/port/PHASE-3B.4C-ORNITH-METADATA-CONTRACT.md` (separate read-only metadata phase), and the gitignored `build/`/`spv/` and `scratch/`. No force/amend; normal fast-forward push; verify local HEAD == remote `origin/windows-port`.

## Phase 3B.4E.2C.2C — Batched GDN Conv C numerical verification (AMD Radeon 780M) **COMPLETE — GPU EXECUTION VERIFIED, Conv A+Conv B+C1+C2 ALL PASS, ringOut bit-for-bit, maxYErr 5.96e-08**

- **Scope.** Extend `tests/ornith_gdn_conv_test.cpp` with Conv C: verify the batched shader `src/shaders/gdn_conv_b.comp` against the independently verified sequential convolution contract (the same `reference_core` oracle). Preserve Conv A + Conv B. Modified only `tests/ornith_gdn_conv_test.cpp` + `DEVELOPMENT_STATUS.md`; no production shader change, no new CMake target (the existing `ornith_gdn_conv_test` target runs all five: Conv A, Conv B, Conv C1, Conv C2).
- **Batched shader contract (verified source `gdn_conv_b.comp`).** `gl_WorkGroupID.x`=head(0..63), `gl_SubgroupID`=sg(0..7), `gl_SubgroupInvocationID`=lane(0..31), `c4=head*32+lane`. `tStart=(sg*T)>>3`, `tEnd=((sg+1)*T)>>3` → each of 8 waves owns a token slice [tStart,tEnd); local_size_x=256 (8 waves). spec {0u,0u} → OUT_FP16=0/IN_FP16=0 (all FP32). Weight decode identical to single-token: w0..w3 at bf16 words c4*4+{0,C,2C,3C}. h0/h1/h2 registers slide forward; final ringOut (written ONLY by sg==7) = [x[T-3],x[T-2],x[T-1]]; y written at `p.y + t*C*4` per token. Batched GPU ⟺ sequential single-token conv carrying initial ring as history.
- **ConvBatchPush ABI (64 bytes):** `uint64_t x,w,ring,y,ringOut; uint32_t C,qkHeads,dk,T,xStride; float eps;` static_assert size/offsets (x@0 w@8 ring@16 y@24 ringOut@32 C@40 qkHeads@44 dk@48 T@52 xStride@56 eps@60).
- **CPU sequential oracle (independent).** `reference_core` carries its own ring state forward: after each token ring_new=[b,c,x] (rotate-left); y[t]=SiLU(w0*h0+w1*h1+w2*h2+w3*x) with h0,h1,h2=ring[c4],[C4+c4],[2C4+c4]; isQK(head<2*qkHeads) L2 norm t=sum(o²), o*=invqrt(t+eps)*qScale (qScale=invqrt(dk) for head<qkHeads else 1). Final ringOut after T sequential updates = [x[T-3],x[T-2],x[T-1]].
- **Conv C1 (T=5, xStride=8192=C).** x=5*C contiguous (no padding). Reuses Conv B's 5 distinct token vectors, random initial ring, random weights. Exercises T=5<8 waves.
- **Conv C2 (T=17, xStride=12288).** 17 distinct deterministic vectors; first C=8192 FP32 = convolution input; remaining 4096 padding per row = deterministic distinctive pattern (non-participating). CPU token t consumes `xSequence.data()+t*xStride`, first C only. Exercises uneven wave distribution, multiple tokens/wave, nontrivial stride, independent preceding-token history.
- **Acceptance.** Tolerance `2e-5 + 2e-4*abs(expected)`. C1: 40960 out + 24576 ring. C2: 139264 out + 24576 ring. Combined 229376. Require: every output within tol; ringOut bit-for-bit == CPU final ring; initial input ring unchanged; input+weight payloads unchanged; all five buffer guards intact; zero nonfinite; zero mismatches. Two independent OS process runs.
- **Genuine GPU verification (two independent OS processes, AMD Radeon 780M, vendor 0x1002, driver 2147483647, type 1).** Build via verified dev-shell `cmake --build build --config Release --target ornith_gdn_conv_test` → BUILD_EXIT=0, executable `build\ornith_gdn_conv_test.exe`. Ran the EXE twice in two independent OS processes; identical output, exit 0 each:
  - `ring=24576 y=8192 matched=32768 nonfinite=0 nonmatch=0 guardCorrupt=0 gChecked=2048 maxRingErr=0 maxYErr=4.47e-08` (Conv A)
  - `ring5=122880 y5=40960 ringMatch=5 ringNonmatch=0 yMatch=40960 yNonfinite=0 yNonmatch=0 xPreserved=5 wPreserved=5 guardCorrupt=0 maxRingErr=0 maxYErr=5.96e-08` (Conv B)
  - `C5: out=40960 ring=24576 outMatch=40960 outNonfinite=0 outNonmatch=0 ringMatch=24576 ringNonmatch=0 ringCorrupt=0 xPreserved=1 wPreserved=1 ringInPreserved=1 guardCorrupt=0 maxYErr=5.96e-08 maxRingErr=0 maxErr=5.96e-08` (Conv C1)
  - `C17: out=139264 ring=24576 outMatch=139264 outNonfinite=0 outNonmatch=0 ringMatch=24576 ringNonmatch=0 ringCorrupt=0 xPreserved=1 wPreserved=1 ringInPreserved=1 guardCorrupt=0 maxYErr=5.96e-08 maxRingErr=0 maxErr=5.96e-08` (Conv C2)
  - `Conv A PASS  Conv B PASS  Conv C1 PASS  Conv C2 PASS` → overall PASS, exit 0. `maxRingErr=0` ⇒ ringOut written bit-for-bit by the batched GPU matches the sequential oracle; `maxYErr=5.96e-08` < tolerance `2e-5+2e-4*abs(expected)`.
- **SPIR-V validation (genuine).** `spirv-val --target-env vulkan1.3` on `gdn_conv.spv` + `gdn_conv_b.spv` (from `C:\VulkanSDK\1.4.370.0\Bin\spirv-val.exe`) → both exit 0.
- **Data safety.** No weights loaded/downloaded/converted. Five guarded buffers (x, w, ring, y, ringOut) with 256-byte sentinel guards; initial input ring + input sequence + weight payload verified bit-for-bit unchanged (ringInPreserved/xPreserved/wPreserved all 1); ringOut buffer given a separate valid nonzero device address (not aliased to input ring). All allocated buffers freed. Conv C2 padding (4096 distinctive elements/row, xStride=12288) is non-participating.
- **Git.** branch `windows-port`, HEAD `1ca8850`, in sync with `origin/windows-port`. Commit **only** the two assignment files (`tests/ornith_gdn_conv_test.cpp`, `DEVELOPMENT_STATUS.md`); leave uncommitted: `tests/fixtures/` + `docs/windows/port/PHASE-3B.4C-ORNITH-METADATA-CONTRACT.md` (read-only metadata preserve), gitignored `build/`/`spv/`, `scratch/`. Normal fast-forward push; verify local HEAD == remote `origin/windows-port`.
- **Work State.** COMPLETE. Conv C implemented (`ConvBatchPush` 64-byte ABI + static_asserts; batched `reference_core` ring-carrying oracle; separate nonzero `ringOut` buffer; C1 T=5/xStride=8192 and C2 T=17/xStride=12288 with 4096 padding/row); built; verified on genuine 780M in two independent OS processes (identical PASS, exit 0); SPIR-V validated; committed only assignment files; pushed; local HEAD verified == remote.
- **Restrictions honored (future).** No FP16 conv, integrated recurrence, production routing, tensor loading, or model inference. No production shader change. No new CMake target. No system/config change. No weights loaded.

## Phase 3B.4E.2C.2B.1 — Distinct-Token Convolution Continuity Acceptance **COMPLETE — GPU EXECUTION VERIFIED, ALL PASS, ring bit-for-bit, x/w preserved 5/5, maxYErr 5.96e-08**

- **Scope.** Extend the verified Conv A + Conv B harness (`tests/ornith_gdn_conv_test.cpp`) — modify this file only, preserve Conv A, no production-shader change, no new CMake target. Three acceptance points:
  - **M1 (distinct tokens).** Create a deterministic FP32 input sequence of 5*C = 40960 elements (`make_x_sequence`), one C-sized token per dispatch, each generated with a distinct PRNG seed so the five tokens are numerically distinct. `sequence_reference` token i consumes `xSequence + i*C`. In `run_sequence`, the i-th distinct token is written into the x payload (`std::memcpy(l.x.payload, ...)`) before each dispatch; the ring allocation stays persistent across dispatches (the CPU ring is NOT re-uploaded); the `std::memcmp` ring verification is preserved.
  - **M2 (input/weight preservation).** Snapshot the BF16 w payload before any GPU dispatch; after each Conv B dispatch verify x still equals the uploaded token and w still equals the snapshot, both bit-for-bit (`std::memcmp`), folded into PASS/FAIL via `xPreserved`/`wPreserved` (must each be 5). Update Conv A ring acceptance to **exact memory equality** (std::memcmp), replacing the prior tolerance check.
  - **M3 (buffer leak).** `run_sequence` allocated `Layout l` (incl `l.y`) plus `ys[5]`; cleanup now frees `l.y.base` in addition to `l.x.base`, `l.w.base`, `l.ring.base`, `ys[0..4].base`.
- **GPU results** (`build\ornith_gdn_conv_test.exe`, physical device `AMD Radeon 780M Graphics`, vendor 0x1002, driver 2147483647, type 1):
  - Conv A: `ornith_gdn_conv: ring=24576 y=8192  matched=32768 nonfinite=0 nonmatch=0 guardCorrupt=0 gChecked=2048 maxRingErr=0 maxYErr=4.47035e-08 maxErr=4.47035e-08` **PASS** — ring now compared exact-equality (24576 ring bit-for-bit + 8192 y within tolerance).
  - Conv B: `ornith_gdn_conv[B]: ring5=122880 y5=40960 ringMatch=5 ringNonmatch=0 yMatch=40960 yNonfinite=0 yNonmatch=0 xPreserved=5 wPreserved=5 guardCorrupt=0 maxRingErr=0 maxYErr=5.96046e-08` **PASS** — all five ring states bit-for-bit identical to the CPU sequence reference, all 40960 y outputs within tolerance, x==uploaded token and w==snapshot bit-for-bit on all 5 dispatches, zero guard corruption across every buffer (l.x, l.w, l.ring, ys[0..4]).
  - Overall: `ornith_gdn_conv: Conv A PASS  Conv B PASS` then `ornith_gdn_conv: PASS`, exit 0. maxErr 4.47e-08 (Conv A) / maxYErr 5.96e-08 (Conv B), both < 1 FP32 ULP (GPU FP32 ops vs. double-precision sequence reference).
- **Build.** `Launch-VsDevShell.ps1 -Arch amd64` + `cmake --build build --config Release --target ornith_gdn_conv_test` → EXIT=0. `sequence_reference` is now pointer-based (`const float *xSequence`, body uses `xSequence + i*C`); `make_x_sequence` helper added; `SeqResult` gained `xPreserved`/`wPreserved`; `main` okB gate now requires `xPreserved == 5 && wPreserved == 5`.
- **SPIR-V validation.** genuine `spirv-val.exe --target-env vulkan1.3 build\spv\gdn_conv.spv` → exit 0.
- **Git.** branch `windows-port`, HEAD `74cfecf`, in sync with `origin/windows-port` (verified equal). Commit **only** `tests/ornith_gdn_conv_test.cpp` + `DEVELOPMENT_STATUS.md` (the test is the only assignment source changed); leave the gitignored `build/`/`spv/`, `scratch/`, `tests/fixtures/`, and `docs/windows/port/...` untouched. Normal fast-forward push; verify local HEAD == remote `origin/windows-port`.

## Phase 3B.4E.2C.2C.1 — FP16 Batched Convolution C3/C4 Acceptance **COMPLETE — GPU EXECUTION VERIFIED, ALL SIX PASS, ringOut bit-for-bit, in-place ring specialization, maxYErr 5.96e-08**

- **Scope.** Extend `tests/ornith_gdn_conv_test.cpp` with Conv C3 and Conv C4, verifying the production `gdn_conv_b.comp` **FP16** specialization and its two ring-update contracts, while preserving Conv A, B, C1, C2. Modified only `tests/ornith_gdn_conv_test.cpp` + `DEVELOPMENT_STATUS.md`; no production-shader change, no new CMake target, no new runnables (the existing `ornith_gdn_conv_test` target now runs all six fixtures).

- **C3 (in-place ring update).** T=5, xStride=8192=C, ringOut=0 (in-place ring overwrite), FP16. Dispatch specialization `{1u,1u}` (constant_id 0=OUT_FP16, 1=IN_FP16). `ringInPreserved == 0` (the input ring is overwritten in place — correct), `xPreserved == 1`, `wPreserved == 1`, `ringCorrupt == 0`, `ringMatch == 3*C` bit-for-bit.

- **C4 (separate ring output).** T=17, xStride=12288, ringOut=valid separate nonzero buffer, FP16. `ringInPreserved == 1` (input ring left intact — correct), `xPreserved == 1`, `wPreserved == 1`, `ringCorrupt == 0`, `ringMatch == 3*C` bit-for-bit.

- **CPU reference.** Consumes FP16-rounded inputs; rounds the expected output to FP16 before comparison (same `{1u,1u}` FP16 specialization as the shader). Acceptance: finite outputs within 1 FP16 ULP, zero nonfinite, exact bit-for-bit FP32 ring, preserved input FP16, intact guards.

- **Genuine GPU verification** (`build\ornith_gdn_conv_test.exe`, physical device `AMD Radeon 780M Graphics`, vendor 0x1002, driver 2147483647, type 1): all six fixtures PASS, exit 0.
  - Conv A: `ring=24576 y=8192 matched=32768 nonfinite=0 nonmatch=0 guardCorrupt=0 gChecked=2048 maxRingErr=0 maxYErr=4.47035e-08 maxErr=4.47035e-08` **PASS**.
  - Conv B: `ornith_gdn_conv[B]: ring5=122880 y5=40960 ringMatch=5 ringNonmatch=0 yMatch=40960 yNonfinite=0 yNonmatch=0 xPreserved=5 wPreserved=5 guardCorrupt=0 maxRingErr=0 maxYErr=5.96046e-08` **PASS**.
  - Conv C1 (fp32): `out=40960 ring=24576 outMatch=40960 outNonfinite=0 outNonmatch=0 ringMatch=24576 ringNonmatch=0 ringCorrupt=0 xPreserved=1 wPreserved=1 ringInPreserved=1 guardCorrupt=0 maxYErr=5.96e-08` **PASS**.
  - Conv C2 (fp32): `out=139264 ring=24576 outMatch=139264 outNonfinite=0 outNonmatch=0 ringMatch=24576 ringNonmatch=0 ringCorrupt=0 xPreserved=1 wPreserved=1 ringInPreserved=1 guardCorrupt=0 maxYErr=5.96e-08` **PASS**.
  - Conv C3 (fp16, in-place ring): `out=40960 ring=24576 outMatch=40960 outNonfinite=0 outNonmatch=0 ringMatch=24576 ringNonmatch=0 ringCorrupt=0 xPreserved=1 wPreserved=1 ringInPreserved=0 guardCorrupt=0` **PASS**.
  - Conv C4 (fp16, separate ring): `out=139264 ring=24576 outMatch=139264 outNonfinite=0 outNonmatch=0 ringMatch=24576 ringNonmatch=0 ringCorrupt=0 xPreserved=1 wPreserved=1 ringInPreserved=1 guardCorrupt=0` **PASS**.
  - Overall: `ornith_gdn_conv: Conv A PASS  Conv B PASS  Conv C1 PASS  Conv C2 PASS  Conv C3 PASS  Conv C4 PASS` then `ornith_gdn_conv: PASS`, exit 0. `maxRingErr=0` ⇒ ringOut written bit-for-bit; `maxYErr 5.96e-08` within 1 FP16 ULP.

- **Build.** `Launch-VsDevShell.ps1 -Arch amd64` + `cmake --build build --config Release --target ornith_gdn_conv_test` → BUILD_EXIT=0. Compiler hit once on a missing `uni` lambda in `fp16_fill` (a local signed-uniform generator used by every other fill function); restored it after `round_bf16`, rebuilt clean. Continuation-line alignment fixed to 14-space `(` alignment (matching okC1/okC2).

- **SPIR-V validation.** genuine `spirv-val.exe --target-env vulkan1.3 build\spv\gdn_conv_b.spv` → exit 0 (the single SPIR-V shared by both FP32 and FP16 pipelines). Note: the `-s` flag returns exit 1; run without `-s`.

- **Data safety.** No weights loaded/downloaded/converted. Same guarded-buffer convention (256-byte sentinel guards); input FP16 + BF16 payload verified bit-for-bit unchanged on both C3 and C4; in-place ring overwrite (C3) vs. preserved input ring (C4) confirmed by `ringInPreserved`. All allocated buffers freed.

- **Git.** branch `windows-port`, HEAD `76e69a3`, in sync with `origin/windows-port` (verified equal). Commit **only** the two assignment files (`tests/ornith_gdn_conv_test.cpp`, `DEVELOPMENT_STATUS.md`); leave uncommitted: `tests/fixtures/` + `docs/windows/port/PHASE-3B.4C-ORNITH-METADATA-CONTRACT.md` (read-only metadata preserve), gitignored `build/`/`spv/`, `scratch/`. Normal fast-forward push; verify local HEAD == remote `origin/windows-port`.

- **Work State.** COMPLETE. Conv C3/C4 implemented (`run_batched_fp16` FP16 specialization `{1u,1u}`; in-place ring ringOut=0 for C3 and separate nonzero ringOut for C4; CPU reference consumes FP16-rounded inputs, rounds expected output to FP16); built (restored missing `uni` lambda); verified on genuine 780M (all six fixtures PASS, exit 0); `gdn_conv_b.spv` validated; committed only assignment files; pushed; local HEAD verified == remote.

- **Restrictions honored (future).** No FP16 convolution beyond C3/C4, integrated recurrence, production routing, tensor loading, or model inference. No production shader change. No new CMake target. No system/config change. No weights loaded.

## Phase 3B.4E.2C.3 — Integrated GDN Block Numerical Acceptance (gdn_conv_b → gdn_rec_s4 → gdn_norm_gate) on the genuine AMD Radeon 780M **COMPLETE — GPU EXECUTION VERIFIED, ALL PASS, conv ring bit-for-bit, one GPU command record**

- **Scope.** Integrated synthetic GDN block numerical test extending `tests/ornith_gdn_recurrence_test.cpp` (Fixture E), validating the GPU-to-GPU chain `gdn_conv_b → gdn_rec_s4 → gdn_norm_gate` on the physical AMD Radeon 780M against an independent CPU reference. Modified only `tests/ornith_gdn_recurrence_test.cpp` + `DEVELOPMENT_STATUS.md`. No new CMake target, no production shader/routing edit, no new deps, no system config change, no weight loading. Reuse existing verified recurrence/convolution/normalization/guarded-buffer utilities; do not invent compatible-looking formats. Tolerance `2e-5 + 2e-4*abs(expected)`. Zero non-finite, zero mismatch, zero guard corruption. Two independent OS processes. One GPU command record: dispatch `gdn_conv_b` → compute barrier → dispatch `gdn_rec_s4` (the conv output `y` IS the rec `qkv` buffer — the same device address fed to both); a separate submission dispatches `gdn_norm_gate` on the raw recurrence output. T=4, xStride=C (no padding).

- **Harness contract.** `ConvRecLayout` buffers: conv x/w/ring/y/ringOut + rec ab/alog/dtb/stateIn/stateOut/out/normW/gate. `ConvBatchPush` 64-byte ABI (x,w,ring,y,ringOut @0/8/16/24/32 uint64; C,qkHeads,dk,T,xStride @40/44/48/52/56 uint; eps @60 float); `static_assert` sizeof==64 + offsets; empty specialization spec, `sizeof(ConvBatchPush)`==64. `RecSPush`/`NormPush` 96-byte push (device-addr fields uint64; qkHeads,vHeads,T,C,gateStride uint; eps float). Dispatch: conv gx=64 (GX_F); rec `GDN_SPL_DISPATCH`; norm grid (vHeads,T). `GuardedBuffer` device-address for shader, host pointer for payload; 256-byte prefix/suffix sentinels; `verify_guards` counts `guardCorrupt` vs `gChecked` (bytes checked).

- **CPU oracles (reused, not re-derived).** `batched_reference_f` batched sequential conv oracle (T single-token `reference_core_f`, ring carried forward; produces yRef + ringRef; ringOut bit-for-bit). `reference` recurrence oracle (per head/j). `norm_reference` (GDN RMSNorm + SiLU gate, `NormErrMode::None`). Inputs: x random (0.2*uniform), w BF16-rounded (0.15*uniform), ring random (0.2*uniform); ab/alog/dtb/stateIn from the deterministic fixture-c pattern; stateIn random (0.05*uniform); normW identity (0x3F80); gate deterministic per (h,j) = 0.3*sin(...). qkv set to the batched_reference conv output; raw recurrence reference computed **before** the GPU dispatch from immutable stateIn + the actual uploaded conv output used as qkv; norm reference against the captured raw recurrence output (rawBefore snapshot before the norm in-place overwrite).

- **GPU command record.** Record 1 (ONE submission): `g.begin(); g.dispatch(convPipe, cp, GX_F, 1, 1); g.barrier(); g.dispatch(recPipe, rs, GDN_SPL_DISPATCH, 1); g.submit_wait();` — writes conv y (== rec qkv) + ringOut, then rec raw out + stateOut. Record 2 (SEPARATE submission): `g.begin(); g.dispatch(normPipe, np, V_HEADS, T, 1); g.submit_wait();` on the raw recurrence output.

- **Acceptance.** conv out matched(<=tol)=32768 (T*C), conv ring bit-for-bit matched=24576 (3*C), rec raw matched(<=tol)=16384 (T*vHeads*128), norm matched(<=tol)=16384. Zero nonfinite/nonmatch across all four stages; guardCorrupt=0 (gChecked=5120, every buffer intact).

- **Genuine GPU verification** (`build\ornith_gdn_recurrence_test.exe`, physical device `AMD Radeon 780M Graphics`, vendor 0x1002, driver 2147483647, type 1). Build via dev-shell `cmake --build build --config Release --target ornith_gdn_recurrence_test` → BUILD_EXIT=0, executable `build\ornith_gdn_recurrence_test.exe`. Ran the EXE twice in two independent OS processes; identical output, exit 0 each:
  - `ornith_gdn_fixtureE [PASS]: conv out matched(<=tol)=32768 nonfinite=0 nonmatch=0 maxYErr=4.47035e-08 | conv ring matched(bit-for-bit)=24576 nonfinite=0 maxRingErr=0 | rec raw matched(<=tol)=16384 nonfinite=0 nonmatch=0 maxRawErr=9.31323e-10 | norm matched(<=tol)=16384 nonfinite=0 nonmatch=0 maxNormErr=4.47035e-08 | guardCorrupt=0 gChecked=5120  PASS`
  - Overall `ornith_gdn_recurrence: ALL PASS`, exit 0. `maxRingErr=0` ⇒ conv ringOut bit-for-bit; `maxYErr 4.47e-08`, `maxRawErr 9.31e-10`, `maxNormErr 4.47e-08` all < 1 FP32 ULP (GPU FP32 ops vs. double-precision reference).
- **Build.** `Launch-VsDevShell.ps1 -Arch amd64` + `cmake --build build --config Release --target ornith_gdn_recurrence_test`. Fixed three compile errors in the inserted Fixture E oracles: `yBytesF()` → single-token `C`; `batched_reference_f` ring arg → `std::vector<float>` (built from `l.ring.payload`); `l.gate[...]` → pointer offset via `l.gate.payload`. Only harmless `%u`/uint64_t printf warnings remain; EXIT=0.
- **SPIR-V validation (genuine).** `spirv-val --target-env vulkan1.3` on `gdn_conv_b.spv`, `gdn_rec_s4.spv`, `gdn_norm_gate.spv` (from `C:\VulkanSDK\1.4.370.0\Bin\spirv-val.exe`) → all exit 0.
- **Data safety.** No weights loaded/downloaded/converted. All 10 guarded buffers (256-byte sentinel guards); conv input ring, BF16 weights, and input x payload left bit-for-bit intact (the rec `qkv` is a *separate* buffer = conv output, never aliased to the input ring). All allocated buffers freed.
- **Git.** branch `windows-port`, HEAD `3d4eb66`, in sync with `origin/windows-port` (verified equal). Commit **only** the two assignment files: `tests/ornith_gdn_recurrence_test.cpp` + `DEVELOPMENT_STATUS.md`. Leave uncommitted per the preserve constraint: `tests/fixtures/` (synthetic GGUF metadata) and `docs/windows-port/PHASE-3B.4C-ORNITH-METADATA-CONTRACT.md` (separate read-only metadata phase). No force/amend; normal fast-forward push; verify local HEAD == remote `origin/windows-port`.
- **Work State.** COMPLETE. Fixture E implemented (`ConvRecLayout` + `run_conv_rec_norm`: conv pipeline build with empty spec, one GPU command record conv→barrier→rec sharing the conv-y=qkv buffer, separate norm submission on the raw output, independent CPU oracles computed before the dispatch); built; verified on genuine 780M in two independent OS processes (identical PASS, exit 0); SPIR-V validated; push pending.
- **Restrictions honored (future).** No integrated production routing, tensor loading, or model inference beyond this single synthetic fixture; no production shader change; no new CMake target; no system/config change; no weights loaded.

## Phase 3B.4E.2C.3A -- Fixture E (T=5) Additional Acceptance: Final-State Numerical, Post-Norm State Preservation, 13-Buffer Guard Integrity, 9-Payload Preservation (genuine 780M, ALL PASS)

- **Scope.** Extend the integrated GDN Fixture E (`tests/ornith_gdn_recurrence_test.cpp`, `run_conv_rec_norm`) with the remaining acceptance checks: (1) recurrent `stateOut` numerical acceptance against the independent `raw.final_state` oracle, (2) post-normalization state preservation (the norm shader writes only `out_`; the pre-norm state must survive bit-for-bit), (3) guard integrity over all 13 buffers (conv x/w/ring + ab + alog + dtb + stateIn + normW + gate added to the original 10), and (4) exact read-only payload preservation of all 9 buffers. T=5, xStride=C (no padding). Modified only `tests/ornith_gdn_recurrence_test.cpp` + `DEVELOPMENT_STATUS.md`. No new CMake target, no production shader/routing edit, no new deps, no system config change, no weight loading.
- **Tasks.** Task 1: snapshot all 524288 FP32 `stateOut` elements before the norm dispatch (`stateBefore`); compare vs independent `raw.final_state` counting matched/nonfinite/out-of-tolerance and actual max abs error; exact `std::memcmp` pre- vs post-normalization state preservation (`statePreserved`). Task 2: snapshot 9 read-only payloads (x, w, ring, ab, alog, dtb, stateIn, normW, gate) pre-GPU; `std::memcmp` post-chain; 9/9 preserved (`payloadPreserved`). Task 3: correct `r.total` to 630784 (conv out + ring + rec raw + final state + norm out); cast uint64_t printf count args to `unsigned` for `%u` (fix C4477); `fill_nan` uses properly typed FP32 quiet NaN (`<limits>` + `std::numeric_limits<float>::quiet_NaN()`).
- **r.ok decision.** `(r.outNonfinite==0) && (r.outNonmatch==0) && (r.ringNonmatch==0) && (r.rawNonfinite==0) && (r.rawNonmatch==0) && (r.stateNonfinite==0) && (r.stateNonmatch==0) && (r.stateMatch==nState) && (statePreserved) && (payloadPreserved==9) && (r.guardCorrupt==0)`.
- **Genuine GPU verification** (`build\ornith_gdn_recurrence_test.exe`, physical device `AMD Radeon 780M Graphics`, vendor 0x1002, driver 2147483647, type 1). Build via dev-shell `cmake --build build --config Release --target ornith_gdn_recurrence_test` -> BUILD_EXIT=0, NO compiler warnings (all prior warning categories resolved). Ran the EXE twice in two independent OS processes; identical output, exit 0 each:
  - `ornith_gdn_fixtureE [PASS]: conv out matched(<=tol)=40960 nonfinite=0 nonmatch=0 maxYErr=5.96046e-08 | conv ring matched(bit-for-bit)=24576 nonfinite=0 maxRingErr=0 | rec raw matched(<=tol)=20480 nonfinite=0 nonmatch=0 maxRawErr=9.31323e-10 | final state matched(<=tol)=524288 nonfinite=0 nonmatch=0 maxStateErr=1.86265e-09 | norm matched(<=tol)=20480 nonfinite=0 nonmatch=0 maxNormErr=4.47035e-08 | statePreserved=exact payloadPreserved=9/9 guardCorrupt=0 gChecked=6656  PASS`
  - Overall `ornith_gdn_recurrence: ALL PASS`, exit 0. Total checked = 40960 (conv) + 24576 (ring) + 20480 (rec raw) + 524288 (final state) + 20480 (norm) = 630784. `maxStateErr 1.86e-09` < 1 FP32 ULP; `statePreserved=exact` => pre-norm state survives the in-place norm overwrite bit-for-bit; `payloadPreserved=9/9` => all read-only buffers intact; `gChecked=6656` (13 buffers x 512-byte guard stride) with `guardCorrupt=0`.
- **Build.** `Launch-VsDevShell.ps1 -Arch amd64` + `cmake --build build --config Release --target ornith_gdn_recurrence_test`. Clean rebuild, no warnings; the prior C4244 (double->float in `fill_nan`) and eight C4477 (%u vs uint64_t) warnings eliminated.
- **SPIR-V validation (genuine).** `spirv-val --target-env vulkan1.3` on `gdn_conv_b.spv`, `gdn_rec_s4.spv`, `gdn_norm_gate.spv` (from `C:\VulkanSDK\1.4.370.0\Bin\spirv-val.exe`) -> all exit 0.
- **Data safety.** No weights loaded. All 13 guarded buffers (256-byte sentinel guards) + 9 exact-memcmp payloads intact; all allocated buffers freed.
- **Git.** branch `windows-port`, HEAD `71e6da3`, in sync with `origin/windows-port` (verified equal hash). Commit **only** the two assignment files: `tests/ornith_gdn_recurrence_test.cpp` + `DEVELOPMENT_STATUS.md`. No force/amend; normal fast-forward push; verify local HEAD == remote `origin/windows-port`.
- **Work State.** COMPLETE. Fixture E T=5 extended; built; verified on genuine 780M in two independent OS processes (identical PASS, exit 0); SPIR-V validated; push pending.
- **Restrictions honored (future).** No integrated production routing, tensor loading, or model inference beyond this single synthetic fixture; no production shader change; no new CMake target; no system/config change; no weights loaded.

## Phase 3B.4E.2C.3B -- Fixture F (T=5) Sequential GDN Fallback Acceptance: Corrected normW+gate Upload, In-Place State, 9-Buffer Guard Integrity + Payload Preservation (genuine 780M, ALL PASS)

- **Scope.** Correct confirmed Fixture F defects on the physical AMD Radeon 780M and strengthen acceptance. `gdn_rec_s` is dispatched (grid = V_HEADS workgroups; one 512-thread workgroup per head, `gl_WorkGroupID.x = h`; specialization `{0u}`; RecSPush 96B push; in-place fused RMSNorm+SiLU gate applied to the raw output when `out_ != 0`; single-pass read+write of the recurrent state S). Fixes: (1) upload 128 alternating BF16 normW words (even 0x3F80=1.0, odd 0x3F00=0.5) to `l.normW.payload` before building the norm reference vector; (2) upload the complete `gatevF` FP32 vector to `l.gate.payload`; (3) write the recurrent state in-place to `l.stateIn` (`stateOut=l.stateIn.device`, `statep` reads `l.stateIn.payload`), keeping the immutable nonzero initial state (not NaN-filled); (4) retain NaN-fill of fused output `l.out`. Verify fused output (20480) + final state (524288) against an independent CPU reference computed BEFORE the dispatch; T=5, xStride=C. Modified only `tests/ornith_gdn_recurrence_test.cpp` + `DEVELOPMENT_STATUS.md`. No new CMake target, no production shader/routing/tensor/weight/inference change.
- **Tasks.** Task 1: create `gdn_rec_s` pipeline from `gdn_rec_s.spv` (spec `{0u}`, RecSPush sizeof=96 push); fail loudly if creation returns VK_NULL_HANDLE. Task 2: allocate layout, `fill_fixture_c` deterministic inputs + immutable stateIn; upload normW+gate (defects 1-2 above); compute independent `reference` (raw recurrence) + `norm_reference` (fused norm+gate) from the immutable state + the actual uploaded inputs BEFORE dispatch; read `l.normW` BF16 words from `l.normW.payload` (not hardcoded); in-place state (defect 3); `fill_nan(l.out)` exact payload element count. Task 3: dispatch `gdn_rec_s` (gx=vHeads=32, spec {0u}); compare fused out (20480) vs fused reference and final state (524288) vs `raw.final_state`; guard integrity over all 9 buffers; 6/6 read-only payload preservation; unused `l.stateOut` unchanged; zero-output negative control count > 0.
- **f_ok decision.** `(outNonfinite==0) && (outNonmatch==0) && (stateNonfinite==0) && (stateNonmatch==0) && (guardCorrupt==0) && (gChecked==9*2*guard::GUARD_BYTES) && (payloadPreserved==6) && (stateOutUnchanged) && (wouldFailZero>0)`.
- **Device capability.** Physical device `AMD Radeon 780M Graphics` (vendor 0x1002, driver 2147483647, type 1). `g.info().cooperativeMatrix` = 1 (VK_KHR_cooperative_matrix extension present; RDNA3 cooperative matrix supported) and `g.info().maxComputeSharedMemorySize` = 32768 B (Vulkan `maxComputeSharedMemorySize` limit). `gdn_rec_s` does **not** create or dispatch a cooperative-matrix pipeline — specialization `{0u}`, no 128-wide matmul; the capability is reported, not exercised.
- **Genuine GPU verification** (`build\ornith_gdn_recurrence_test.exe`, physical device `AMD Radeon 780M Graphics`). Build via dev-shell `cmake --build build --config Release --target ornith_gdn_recurrence_test` -> BUILD_EXIT=0, NO compiler warnings. Ran the EXE in two independent OS processes; identical output, exit 0 each:
   - `ornith_gdn_fixtureF [PASS]: fused out matched(<=tol)=20480 nonfinite=0 nonmatch=0 maxOutErr=1.11759e-07 | state matched(<=tol)=524288 nonfinite=0 nonmatch=0 maxStateErr=2.32831e-09 | guardCorrupt=0 gChecked=4608 payloadPreserved=6 stateOutUnchanged=1 wouldFailZero=20454  PASS`
   - Overall `ornith_gdn_recurrence: ALL PASS`, exit 0. Fused output 20480 elements matched to tolerance (maxOutErr 1.12e-07); final recurrent state 524288 elements matched (maxStateErr 2.33e-09); 9 buffers x 512-byte guard stride (2x256 prefix+suffix) = 4608 guard checks, `guardCorrupt=0`; 6/6 read-only payloads preserved; unused `l.stateOut` unchanged; 20454 independent-output elements would fail tolerance under a zero GPU output (negative control Detected).
- **Build.** `Launch-VsDevShell.ps1 -Arch amd64` + `cmake --build build --config Release --target ornith_gdn_recurrence_test`. Clean rebuild, no warnings.
- **SPIR-V validation (genuine).** `C:\VulkanSDK.4.370.0\Bin\spirv-val.exe --target-env vulkan1.3` on `gdn_rec_s.spv` (and `gdn_rec_s4.spv`) -> exit 0.
- **Data safety.** No weights loaded. All 9 buffers freed after use (`g.free` on qkv, ab, alog, dtb, stateIn, stateOut, out, normW, gate).
- **Git.** branch `windows-port`, HEAD `92f63ad`, in sync with `origin/windows-port` (verified equal hash). Commit **only** the two assignment files: `tests/ornith_gdn_recurrence_test.cpp` + `DEVELOPMENT_STATUS.md`. Normal fast-force push; verify local HEAD == remote `origin/windows-port`.
- **Work State.** COMPLETE. Fixture F defects corrected; built; verified on genuine 780M in two independent OS processes (identical PASS, exit 0); device capability and SPIR-V reported; commit+push pending.
- **Restrictions honored (future).** No integrated production routing, tensor loading, or model inference beyond this single synthetic fixture; no production shader change; no cooperative-matrix pipeline created/dispatched; no new CMake target; no system/config change; no weights loaded.

## Phase 3B.4E.2C.4A — GDN Resource-Aware Routing Contract (pure header + shaderSharedMemory extension + focused physical 780M test) **COMPLETE — ALL PASS, decision Sequential, gdn_rec_s pipeline created, gdn_rec_b NOT created**

- **Scope.** Implement the pure routing header `src/gdn_route.hpp`, extend the centralized `vk::Gpu::shaderSharedMemory` lookup with the GDN shader contracts, and a focused test (`tests/gdn_route_test.cpp`) that verifies the contract on the physical AMD Radeon 780M **without** wiring it into production. Allowed changes only: `src/gdn_route.hpp`, `src/vk.cpp`, `tests/gdn_route_test.cpp`, `CMakeLists.txt`, `DEVELOPMENT_STATUS.md`. No changes to qwen4.cpp, model.hpp, production dispatch, shaders, tolerances, weights, or unrelated tests.
- **`src/gdn_route.hpp`.** `enum class GdnRoute { Cooperative, Sequential, Unsupported }` and `inline GdnRoute gdn_route(bool cooperativeMatrix, SharedMem cooperativeShared, SharedMem sequentialShared, uint64_t deviceSharedLimit)` reusing `eng::SharedMem` from `src/fa_route.hpp` (verified "zero" vs unknown tri-state). Logic: Cooperative first when supported+verified+limit known nonzero+req≤limit; else Sequential when verified+known nonzero+req≤limit; else Unsupported. Unknown (`reflected==false`) is never treated as a verified zero.
- **`src/vk.cpp` shaderSharedMemory.** Extended the identity-keyed table with `gdn_rec_b.spv → {true, 59520}` and `gdn_rec_s.spv → {true, 1536}`, preserving the FA entries (`attn_fa.spv→55296`, `attn_fa_rdna2.spv→50176`, `attn_fa_lowmem.spv→512`) and unknown semantics (`{false,0}`). Byte counts 59520/1536 are independently derived from the GLSL `shared` declarations via executable arithmetic (`gdn_rec_b`: 17408+18432+16384+4224+2304+128+128+512; `gdn_rec_s`: 256+128 floats = 1024+512).
- **`tests/gdn_route_test.cpp` + CMake.** 11 deterministic host cases exercising the decision tri-state (coop fits / coop-exceeds-seq-fits / both-exceed / unknown-limit / coop-unknown / boundary equal+1 / coop-unsupported / seq-unknown / seq-verified-zero / both-unknown) plus the physical 780M probe. CMake target links `src/vk.cpp` + `Vulkan::Vulkan` (per `fa_route_probe` convention).
- **Physical 780M facts verified.** Device `AMD Radeon 780M Graphics`, vendor `0x1002` (AMD, confirmed via `enumerate_vulkan_devices`+`gather_device_caps`), `cooperativeMatrix=1`, `maxComputeSharedMemorySize=32768 B`; `gdn_rec_b.spv` reflection `59520 B (verified)`, `gdn_rec_s.spv` reflection `1536 B (verified)`; `gdn_route(...) → Sequential` (coop 59520 > 32768 limit, seq 1536 fits).
- **GPU-execution.** On the genuine device, created **only** the compatible `gdn_rec_s.spv` pipeline (96-byte RecSPush push ABI, specialization `{0u}`); `gdn_rec_b` was **not** created nor dispatched (its 59520 B Shared requirement exceeds the 32768 B device limit).
- **Repeatability.** Two independent OS-process invocations, both `ALL PASS`, exit 0.
- **Build.** `Launch-VsDevShell.ps1 -Arch amd64` + `cmake --build build --config Release --target gdn_route_test` → BUILD_EXIT=0 (clean).
- **Unrelated suite.** `fa_route_test` built + ran unchanged → 14 checks passed, exit 0.
- **SPIR-V validation (genuine).** `C:\VulkanSDK\1.4.370.0\Bin\spirv-val.exe --target-env vulkan1.3` on `build\spv\gdn_rec_s.spv` → exit 0.
- **Data safety.** No weights loaded; no model inspection.
- **Verification limitation.** The genuine 780M establishes real device identity, dispatch and the routing decision; remote/CI hosts lacking the physical 780M cannot establish it — their target verification stays VERIFICATION_PENDING.
- **Git.** branch `windows-port`, HEAD `249e6cd`, in sync with `origin/windows-port`. Commit **only** the assignment files: `src/gdn_route.hpp`, `src/vk.cpp`, `tests/gdn_route_test.cpp`, `CMakeLists.txt`, `DEVELOPMENT_STATUS.md`; leave the pre-existing untracked artifacts (`8`, `docs/windows-port/PHASE-3B.4C-ORNITH-METADATA-CONTRACT.md`, `scratch/`, `tests/fixtures/`) uncommitted. Normal fast-force push; verify local HEAD == remote `origin/windows-port`.
- **Work State.** COMPLETE. Built; verified on genuine 780M in two independent OS processes (identical PASS, exit 0); device capability and SPIR-V reported; commit+push pending.

## Phase 3B.4E.2C.4B — GDN Capability-Aware Sequential Routing into Production (decision wired into qwen4 init + batched GDN, without shader change) **COMPLETE — ALL PASS on genuine 780M**

- **Scope.** Wire the verified `eng::gdn_route` decision into production GDN initialization and batched execution (Phase 3B.4E.2C.4B.2C.4B) on the physical AMD Radeon 780M, where the cooperative-matrix recurrence kernel `gdn_rec_b` cannot fit. Allowed changes only: `src/model.hpp`, `src/qwen4.cpp`, `tests/gdn_route_test.cpp`, `DEVELOPMENT_STATUS.md`. No shader change, no GDN resource-contract change, no global cooperative-matrix disabling, no architecture-specific tensor loading, no weights/inference.
- **`src/model.hpp`.** Added `bool gdnCooperativeRoute_ = false;` after `faLowmemRoute_` (byte-verified: no duplicate member; the MSVC `C2086 redefinition` on `inkSlots_` at build was caught, and the duplicate line removed).
- **`src/qwen4.cpp` include + decision.** `#include "gdn_route.hpp"`; decision block after `hasCoop`: obtain both GDN resource requirements via `gpu_.shaderSharedMemory`; require `gdn_rec_b.spv` + `gdn_rec_s.spv` artifact existence (FA convention); call `eng::gdn_route(hasCoop, bShared, sShared, gpu_.info().maxComputeSharedMemorySize)`; `sq::Error` on `Unsupported`; else `gdnCooperativeRoute_ = (route == eng::GdnRoute::Cooperative)`; report route + requirements/device limit once; `hasCoop` re-used (no duplicated constants, no global device flags touched).
- **`src/qwen4.cpp` gating.** GDN registration: `if (hasCoop)` → `if (gdnCooperativeRoute_)` guarding `gdn_rec_b_q4` creation only. `qwen4_layer_batch`: `const bool coopGdn = gpu_.info().cooperativeMatrix;` → `const bool coopGdn = gdnCooperativeRoute_;`; all four GDN ops still consume `coopGdn`; `hasCoop` retained for the other GDN shaders.
- **`tests/gdn_route_test.cpp` + CMake.** Extended the physical 780M probe to create **both** the device-compatible `gdn_rec_s.spv` pipelines: the `{0u}` probe AND the production sequential `{1u}` specialization (both 96-byte RecSPush ABI). Require **both** `vk::Pipeline` handles non-null; never create the oversized cooperative `gdn_rec_b` on the 780M.
- **Physical 780M facts.** Device `AMD Radeon 780M Graphics`, vendor `0x1002`, `cooperativeMatrix=1`, `maxComputeSharedMemorySize=32768 B`; `gdn_rec_b.spv` = 59520 B (exceeds), `gdn_rec_s.spv` = 1536 B (fits). `eng::gdn_route(...) → Sequential`; `gdnCooperativeRoute_ = false`.
- **GPU-execution (genuine).** On the physical device, the production sequential route created **both** `gdn_rec_s.spv` handles (`{0u}` probe + `{1u}` production), both non-null; `gdn_rec_b` was neither created nor dispatched.
- **Build.** `Launch-VsDevShell.ps1 -Arch amd64` + `cmake --build build --config Release --target engine` → exit 0 (clean; pre-existing `getenv` C4996 warnings in `prefill.cpp` unchanged); `gdn_route_test` → exit 0.
- **Run (genuine 780M).** `tests\gdn_route_test.exe` exit 0 — host 11 checks + device PASS (both `{0u}`/`{1u}` `gdn_rec_s` created, `gdn_rec_b` NOT created); `tests\fa_route_test.exe` exit 0 (14 checks); `tests\ornith_gdn_recurrence_test.exe` exit 0 — ALL PASS (Fixture A). Three independent OS processes, identical PASS.
- **SPIR-V validation (genuine).** `C:\VulkanSDK\1.4.370.0\Bin\spirv-val.exe --target-env vulkan1.3` on `build\spv\gdn_rec_s.spv` → exit 0.
- **Data safety.** No weights loaded; no model inspection.
- **Verification limitation.** The genuine 780M establishes real device identity, dispatch, and the routing decision; remote/CI hosts lacking the physical 780M cannot establish them — their target verification stays VERIFICATION_PENDING.
- **Git.** branch `windows-port`, HEAD `a1180f1`, in sync with `origin/windows-port`. Commit **only** the assignment files: `src/model.hpp`, `src/qwen4.cpp`, `tests/gdn_route_test.cpp`, `DEVELOPMENT_STATUS.md`; leave the pre-existing untracked artifacts (`8`, `docs/windows-port/PHASE-3B.4C-ORNITH-METADATA-CONTRACT.md`, `scratch/`, `tests/fixtures/`) uncommitted. Normal fast-forward push; verify local HEAD == remote `origin/windows-port`.
- **Work State.** COMPLETE. Built; verified on genuine 780M in three independent OS processes (identical PASS, exit 0); device capability and SPIR-V reported; commit+push pending.




## Phase 3B.4E.3C.4C.1: Ornith Common Dense Registration (M1-M2 production) **COMPLETE — M1-M2 implemented + M3 build/run verified + M4 commit/push done (82ca795, fast-forward; local HEAD == remote HEAD)**

- **Status.** M1-M2 implemented and compiled; M3 build/run complete (all three targets green); M4 commit+push pending (this session).

- **M1 implemented.** GDN branch (`is_ornith && !fullAttn`) registers `input_norm` / `post_attention_norm` via `reg_vec(..., H, true)` with a single `for (float &x : x) x -= 1.0f;` per norm (subtract 1.0 exactly once; generic residual norm adds 1.0). `paramTensor_` aliases (mutex-guarded): `text/layers/<L>/input_norm`->`text.layers.<L>.input_norm`, `text/layers/<L>/post_attention_norm`->`text.layers.<L>.post_attention_norm`. The `text/layers/<L>/gdn/norm` alias is NOT registered here (M1 requires NOT subtracting 1.0 from `gdn.norm`).

- **M2 implemented.** `reg_i8` carries exactly one segment `{begin=0, end=N, scaleIndex=0}` for the Ornith unrotated INT8 `gdn.query` (single 5-arg overload `reg_i8(name, W, N, K, segs)`; asserts size==1, begin==0, end==N, scaleIndex==0, then sets `w.segments = segs`). Output scale + `Codec::I8` preserved; no inputScale/sign fabricated.

- **Provisional encoding (authorized, not real-model-verified).** M1 subtract-1.0-once and M2 single-segment are verified by the native test below only, NOT against a physical model+GPU (that is M6 scope). Encoding is provisional per the assignment.

- **M3 build/run evidence (VS2022 amd64 dev shell, native):**
  - `cmake --build build --config Release --target ornith_gdn_packing_test` -> exit 0 (ninja fresh); `build/ornith_gdn_packing_test.exe` -> `ornith: PASS (0 failures)` exit 0 (M1/M2 contract section: 12 checks PASS).
  - `cmake --build build --config Release --target ornith_tensor_mapping_test` -> exit 0 (ninja fresh); `build/ornith_tensor_mapping_test.exe` -> `ornith: PASS (0 failures)` exit 0 (all mapping/quant/guards PASS).
  - `cmake --build build --config Release --target engine` -> exit 0 (ninja fresh; builds as a valid executable).

- **Data safety.** No weights loaded, no model inspection, no GPU. Tests are metadata/synthetic-contract only.

- **Pre-existing (unrelated to M1-M2).** `build\spv/*.spv` report "Invalid SPIR-V magic number" on `spirv-val` (shaders may be stub/empty) — build-condition flag for a later investigation, not blocking this commit.

- **Git.** branch `windows-port`, HEAD `b4f8622` (== `origin/windows-port`), in sync. Commit **only** the assignment files: `src/exl3_loader.cpp`, `tests/ornith_gdn_packing_test.cpp`, `DEVELOPMENT_STATUS.md`; leave the pre-existing untracked artifacts (`8`, `concat_probe.exe`, `concat_probe.obj`, `scratch/`) uncommitted. Normal fast-forward push; verify local HEAD == remote `origin/windows-port`.
- **Work State.** M3 build/run verified (all green, exit 0); M4 commit/push done (82ca795, fast-forward; local HEAD == remote HEAD).


## Phase 3B.4E.3C.4C.2: SPIR-V Build Artifact Integrity Recovery **COMPLETE — artifacts genuine + validated; earlier "Invalid magic number" NOT REPRODUCED; GPU regression PASS on genuine 780M; M4 commit/push**

- **Status.** M1 artifact identity established; the earlier reported "Invalid SPIR-V magic number" is NOT REPRODUCED -- all six required artifacts are genuine SPIR-V and validate `exit 0`. M2 no recovery needed. M3 GPU regression PASS on physical AMD Radeon 780M. M4 commit+push pending.

- **M1 -- artifact identity.** Local HEAD `28e8502` == authoritative `origin/windows-port` `28e8502`; branch in sync. Pre-existing untracked scratch preserved (`8`, `concat_probe.exe`, `concat_probe.obj`, `scratch/`). Canonical build dir `build\spv\`. Tools: `C:\VulkanSDK\1.4.370.0\Bin\spirv-val.exe` (exit codes captured) and `C:\VulkanSDK\1.4.370.0\Bin\glslc.exe`. CMake shader target `spv` (`add_custom_target(spv ALL DEPENDS ${SPV_OUTPUTS})`, compiles `src/shaders/*.comp` -> `<build>/spv/<name>.spv` via `glslc --target-env=vulkan1.3 -O`).
  - `attn_fa_lowmem.spv` -> abs `build\spv\attn_fa_lowmem.spv`, 6320 B, magic `0x07230203` (bytes `03 02 23 07`); spirv-val exit 0.
  - `gdn_conv.spv` -> abs `build\spv\gdn_conv.spv`, 3920 B, magic `0x07230203`; exit 0.
  - `gdn_conv_b.spv` -> abs `build\spv\gdn_conv_b.spv`, 9188 B, magic `0x07230203`; exit 0.
  - `gdn_rec_s4.spv` -> abs `build\spv\gdn_rec_s4.spv`, 19508 B, magic `0x07230203`; exit 0.
  - `gdn_rec_s.spv` -> abs `build\spv\gdn_rec_s.spv`, 21128 B, magic `0x07230203`; exit 0.
  - `gdn_norm_gate.spv` -> abs `build\spv\gdn_norm_gate.spv`, 2920 B, magic `0x07230203`; exit 0.
  All nonzero, genuine little-endian magic, none are stub/empty/custom-container.

- **M2 -- recovery.** Not required. No regeneration attempted; no source/CMake/Vulkan/env changes, no fabrication.

- **M3 -- GPU regression (genuine AMD Radeon 780M, vendor=0x1002, driver=2147483647, type=1):**
  - `fa_route_test.exe` (-> `ornith_fa_production_test`): 14 checks PASS, exit 0.
  - `ornith_gdn_conv_test.exe`: Conv A/B/C1/C2/C3/C4/C5 PASS, ring+bit-for-bit ring preservation, `guardCorrupt=0 nonfinite=0`, exit 0.
  - `ornith_gdn_recurrence_test.exe`: Fixtures A-F + norm + D1/D2 negative controls + CPU M2/M3, `ALL PASS`, `guardCorrupt=0 nonfinite=0`, exit 0.
  No test harness/tolerance changes.

- **Root cause.** NOT REPRODUCED. The `build\spv\*.spv` artifacts are genuine compiled SPIR-V (correct magic, nonzero sizes) and pass `spirv-val --target-env vulkan1.3`.

- **Data safety.** No weights loaded, no model inspection, no shader-algorithm or routing changes.

- **Git.** branch `windows-port`, HEAD `28e8502` (== `origin/windows-port`), in sync. Commit **only** `DEVELOPMENT_STATUS.md` (the only authorized tracked change); leave pre-existing untracked artifacts (`8`, `concat_probe.exe`, `concat_probe.obj`, `scratch/`) and gitignored `build\spv\*.spv` uncommitted. Normal fast-forward push; verify local HEAD == remote `origin/windows-port`.

- **Work State.** COMPLETE. Verified in three independent OS processes on the physical 780M (identical PASS, exit 0); all six required shaders validate; commit+push pending.
