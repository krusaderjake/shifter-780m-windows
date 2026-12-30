# Phase 3A — Native Windows Engine Compilation and Shader Validation

> Active checkpoint. Update after each verified milestone so another session can resume.

## Assignment (M1–M9)
Produce a reproducible native Windows x64 build of the shifter-780m pure-Vulkan C++20 engine and
its Vulkan compute shaders on the real AMD Radeon 780M. Build the complete native engine
(M3/M4), compile upstream `*.comp`/`*.glsl` shaders into SPIR-V via the genuine SDK `glslc`
(M5), validate via `spirv-val` (M6), run smoke tests without loading a model (M7), wire it all
into `scripts\windows\build.ps1` (M8), then document + commit + push to `origin/windows-port`
(M9). Preserve the genuine Linux/Mesa-RADV behavior. Out of scope: ROCm/HIP/HSA/CUDA, model
weights, full inference, perf optimization, algorithm/quantization rewrites, system driver/BIOS
changes. No fabricated validation.

## Verified environment (kruserver)
- AMD Radeon 780M Graphics, driver `26.12.1 (LLPC)`, Vulkan 1.4.367, vendor `0x1002`, device `0x1900`, integrated.
- Visual Studio Build Tools 2022 17.14.47; MSVC 14.44.35207; Windows SDK/UCRT 10.0.26100.0.
- Genuine loader `C:\Windows\System32\vulkan-1.dll` present (265 exports).
- Genuine Vulkan SDK headers: **installed** at `C:\VulkanSDK\1.4.370.0` (official LunarG installer, genuine single-source — no Khronos temp copy, no NuGet shim). `VULKAN_SDK` set to that path (user env).
- `glslc.exe` (5366712 B, reports shaderc 2026.5 / glslang 11.1.0), `spirv-val.exe` (2781624 B, SPIRV-Tools 2026.5), `vulkaninfoSDK.exe` (the SDK's vulkaninfo) present in `<SDK>\Bin`. Genuine loader `C:\Windows\System32\vulkan-1.dll` present.
- `dotnet`, `vswhere`: absent. `git`: present. Network: reachable (Khronos/LunarG).

## M1 — Resume & verify (COMPLETE)
- Repo `C:\Users\kruse\shifter-780m-windows`, branch `windows-port`, HEAD `534e140` (Phase 2B genuine toolchain recovery). Working tree clean; in sync with `origin/windows-port`.
- Last synced commit `534e140` = "Phase 2B genuine toolchain recovery (no shim; build.ps1 inits VS dev shell; `_OFF_T`/`_SSIZE_T` guards)".
- **Phase 2B device test scope (not conflated):** `tests/vk_device_test.cpp` is a *logical* unit test of `vk::select_device` selection logic with a fake `VkPhysicalDeviceProperties` — it does **not** create a real logical device. The genuine real-device creation/execution was `vk_diagnostic` → `Overall: SUITABLE` (separate, M4). The two are distinct.

## M2 — Build prerequisites (COMPLETE)
- Genuine MSVC + cmake + ninja present (cmake/ninja bundled in BuildTools). Genuine loader present.
- Genuine LunarG Vulkan SDK 1.4.370.0 installed at `C:\VulkanSDK\1.4.370.0`: headers (`vulkan.h`, `vulkan_core.h`, `vulkan_win32.h`, …), `glslc.exe`, `spirv-val.exe`, `vulkaninfoSDK.exe`. `VULKAN_SDK=C:\VulkanSDK\1.4.370.0` (user env); `<SDK>\Bin` prepended to user PATH.
- End-to-end verified: `glslc.exe -fshader-stage=vert <shader> -o out.spv` → exit 0; `spirv-val.exe out.spv` → exit 0.
- Earlier plan to build a CONPTY pty to defeat the IFW disk-space prompt was **not needed**: C: had ~1023 GB free, so the prompt never triggered; the official installer ran with `-n` and completed.

## M3 — Native engine build **COMPLETE**
- `cmake --build build --config Release --target engine` (VS amd64 dev shell inited; genuine `LIB` = MSVC `lib\x64` + Windows SDK `ucrt\x64` + `um\x64`) succeeds: compile of all 14 `ENGINE_SOURCES` + link.
- **Executable:** `build\engine.exe`, 1,499,648 bytes, x64, Release, MSVC 14.44.35207, Ninja. Path: `C:\Users\kruse\shifter-780m-windows\build\engine.exe`.
- Runs on `kruserver`: with no `--model`/`--ids` it emits `usage: engine --model M.gguf --ids a,b,c [--gen N]` and returns 1 (supported startup probe without model weights).
- Portability changes verified by the successful build: `src/posix_shim.hpp` (genuine UCRT `_open_osfhandle`/`_get_osfhandle`/`_close`), `mapped_file.hpp` (`_open_osfhandle` retains the CreateFile handle, closed in the destructor), guarded `<unistd.h>` (prefill.cpp, ple.hpp), `SYSTEM_INFO` page-size on Windows (exl3_loader.cpp), `#DNOMINMAX` (CMakeLists.txt global). AVX-512 in `src\sampler.cpp` still excluded by `#if defined(__x86_64__) && defined(__GNUC__)` (MSVC scalar path retained).
- Resolved the previous `LNK1181 cannot open input file 'kernel32.lib'`: the genuine VS dev shell sets `LIB` correctly; prior attempts used a hand-constructed LIB path beneath the Windows SDK Include dir.

## M4 — Native engine linking
- Link `build\engine.exe` x64 against genuine `vulkan::vulkan` loader; no HSA/HIP/CUDA.

## M5 — Shader compilation **COMPLETE** (Phase 3A.2)
- `cmake --build build --target spv` compiled all **122 `*.comp`** shaders to `build\spv\*.spv` via genuine `glslc --target-env=vulkan1.3 -O -Isrc\shaders` (exact mirror of `src\shaders\build.sh`; the 4 `.glsl` files are `#include` dependencies, compiled as transitive deps, not standalone). Exit 0; no warnings/errors. Output dir: `C:\Users\kruse\shifter-780m-windows\build\spv\` (122 artifacts, ~3.57 MB total).
- Driven by the existing CMake `spv` custom target (CMakeLists.txt lines 89-114); the engine loads `<exe_dir>/spv/<name>.spv` (`main.cpp` default `spv` = `build\spv`), and the base-name `.comp`→`.spv` mapping matches every shader the engine references at runtime (quant, h512_rot, gemv_i8, fit_rotate/rows/stats, dspark/qwen4/inkling/vit variants). Set-equality check: 122 comp ↔ 122 spv, exact match.
- Reproducible command (genuine SDK; glslc + spirv-val both genuine, shaderc 2026.5 / spirv-tools 2026.5):
  `cmake --build build --target spv`
- Linux `src\shaders\build.sh` left intact and unmodified.

## M6 — SPIR-V validation **COMPLETE** (Phase 3A.2)
- Every one of the 122 generated `*.spv` validated with genuine `spirv-val.exe` via `spirv-val <file> --target-env vulkan1.3` → **122 pass / 0 fail**.
- Tooling note: the 2026.5 spirv-tools emit SPIR-V binary version 1.6; the correct validation target env is `vulkan1.3` (matches the shaders' `--target-env=vulkan1.3`). A hard `spv1.3` ceiling fails with "Invalid SPIR-V binary version 1.6 for target environment SPIR-V 1.3"; `vulkan1.3` accepts the 1.6 binary and validates it cleanly.
- Record: 122 required shaders, 122 compiled, 122 validated. Output dir `build\spv\`; representative sizes e.g. `act_a4.spv` 13020 B, `vit_qkv_rope.spv` ~4.5 KB, total ~3.57 MB.
- Successful SPIR-V validation does NOT establish GPU dispatch or model inference; that is the next assignment's scope.

## M7 — Native smoke tests **COMPLETE** (Phase 3A.3)
- `tests\gpu_compute_smoke_test.cpp` + dedicated CMake target `gpu_compute_smoke_test` (M4). Exercises the **production `vk::Gpu` abstraction** end-to-end on the genuine AMD Radeon 780M: physical-device enumeration → device selection → logical device → compute queue → buffer allocation + device addresses → genuine compiled SPIR-V pipeline → compute dispatch → host-coherent readback → independent result verification.
- **Workload:** `src\shaders\combine.comp` residual vector-add (`x[d] += y[d]`), an elementwise arithmetic kernel — no model weights, no GGUF, deterministic, minimal GPU memory. With `wts==0, K==0` the shader computes `x[d] = x[d] + y[d]`; input `x[d]=float(d+1)`, `y[d]=1.0` → expected `out[d]=float(d+2)`. For `d < 2^24 every value is exactly representable in IEEE-754 single precision, so the comparison is exact (no tolerance). The CPU only writes the inputs; the GPU performs the `+=`, so a passing result proves the dispatch actually ran on the device.
- **Verified:** 256- and 512-element runs both MATCH exactly; exit 0. Repeated across **5 separate process invocations** (1 initial + 3 repeatability + 1 post-clean-reconfigure + 1 with the Khronos validation layer enabled) — all identical PASS, exit 0, no validation errors.
- **Reproducible command:** `cmake --build build --config Release --target gpu_compute_smoke_test` then `build\gpu_compute_smoke_test.exe` from `build\`.
- Scope: genuine GPU compute execution + numeric-correctness smoke test (not model inference). M8 (`build.ps1` wiring) and M9 (final docs/commit/push) remain.

## M8 — Reproducible build workflow **COMPLETE** (Phase 3A.4)
- `scripts\windows\build.ps1` is the single native entry point. It inits the genuine VS dev shell (via `Get-VsDevShell` discovery: verified BuildTools path → vswhere → registry scan), discovers the genuine LunarG Vulkan SDK, then runs CMake configure + build.
- **Default build targets the native engine + shaders only** (`engine` + `spv`), NOT the auxiliary C++ test suite. Additive options: `-SmokeTest` (also build+run `gpu_compute_smoke_test` against the genuine AMD Radeon 780M) and `-ValidateShaders` (validate every generated `*.spv` with genuine `spirv-val --target-env vulkan1.3`). Other params: `Config` (Release/Debug), `OutDir`, `JsonOutput`, `KeepOldResult`, `VulkanSdk`.
- **Verified on kruserver** (fresh, then incremental):
  - Command: `powershell.exe -NoProfile -ExecutionPolicy Bypass -File scripts\windows\build.ps1 -OutDir build\windows-verify -SmokeTest -ValidateShaders`
  - Fresh build: **exit 0**, `engine.exe` built, **122** SPIR-V shaders, `--target-env vulkan1.3` → **122/122 PASS**, GPU smoke test **PASS** (exact numeric result, `AMD Radeon 780M`, vendor `0x1002`, MATCH across 256/512 elements).
  - Second (incremental) run: targets up-to-date (ninja), same PASS; exit 0.
  - Fail-fast verified logic: missing required tool / no C++ compiler / VS shell absent → red message + `exit 1` (exit code driven by `$success`, not just `$LASTEXITCODE`).
- Toolchain discovery notes: the SDK's `<SDK>\Bin` (genuine `glslc`/`spirv-val`) is prepended to the in-process PATH so both the prereq checks and CMake's `find_program` resolve them; `VULKAN_SDK` is set so CMake `FindVulkan` locates the SDK. The `if (...){}` style expressions and the invalid `ninja --verbosity` flag that appeared in earlier drafts were removed; each CMake target is built with its own explicit `cmake --build` call.
- `scripts\windows\prefight.ps1` remains the read-only diagnostic for a missing toolchain.

## M9 — Documentation & Git sync
- This doc + `DEVELOPMENT_STATUS.md`; review diff; commit only reviewed source/build/test/doc changes; normal push to `origin/windows-port`; verify local==remote. No force/amend. Do not commit binaries/weights/temp/SDK files.

## Known blockers / decisions
- Genuine Vulkan SDK (headers + glslc + spirv-val) absent → installing official LunarG SDK 1.4.370.0 (genuine single-source dependency, network available).
- `prefill.cpp` unconditional `<unistd.h>` include (unused) — likely Windows portability fix (remove/guard).

## Next action
- **M3/M4 engine build + link COMPLETE** (see M3). **M5 shader compilation + M6 SPIR-V validation COMPLETE** (Phase 3A.2). **M8 reproducible build workflow now COMPLETE** (Phase 3A.4) — see M8 above: `scripts\windows\build.ps1` verified to produce native Release `engine.exe` + 122 SPIR-V shaders (engine + spv targets only), with `-SmokeTest` (GPU smoke PASS) and `-ValidateShaders` (122/122 `vulkan1.3`) on kruserver.
- **Phase 3A.4 scope was build reproducibility only** — NOT model inference, NOT auxiliary test compilation/repair. The `tests/qwen36_fa_slice.cpp` `_Float16` work (62 insertions/1 deletion, uncommitted) is preserved uncommitted for the next assignment; probe artifacts (conpty/probe*.obj, vc140.pdb) left uncommitted.
- **Remaining:** M9 — final docs + commit + push to `origin/windows-port`; commit ONLY `scripts\windows\build.ps1` + this doc; never the deferred `qwen36_fa_slice.cpp` nor untracked artifacts.
