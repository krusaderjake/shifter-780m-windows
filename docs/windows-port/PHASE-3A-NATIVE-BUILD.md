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

## M5 — Shader compilation
- Compile `src\shaders\*.comp`/`*.glsl` → `build\spv\*.spv` via genuine `glslc --target-env=vulkan1.3 -O` (mirrors `src\shaders\build.sh`). Inventory: 122 `.comp` + 4 `.glsl`.

## M6 — SPIR-V validation
- Validate generated artifacts via genuine `spirv-val`.

## M7 — Native smoke tests
- Engine launch / version, Vulkan device enumeration, shader artifact discovery, existing device + mapped-file tests, genuine logical device creation where supported without a model.

## M8 — Reproducible build workflow
- `scripts\windows\build.ps1` init genuine VS env, discover deps, compile engine + shaders, predictable output, accurate exit codes.

## M9 — Documentation & Git sync
- This doc + `DEVELOPMENT_STATUS.md`; review diff; commit only reviewed source/build/test/doc changes; normal push to `origin/windows-port`; verify local==remote. No force/amend. Do not commit binaries/weights/temp/SDK files.

## Known blockers / decisions
- Genuine Vulkan SDK (headers + glslc + spirv-val) absent → installing official LunarG SDK 1.4.370.0 (genuine single-source dependency, network available).
- `prefill.cpp` unconditional `<unistd.h>` include (unused) — likely Windows portability fix (remove/guard).

## Next action
- **M3/M4 engine build + link COMPLETE** (see M3). Next scope per Phase 3A: compile `src\shaders\*.comp`/`*.glsl` → `build\spv\*.spv` via `glslc -fshader-stage=<stage> -O --target-env=vulkan1.3` (M5), validate with `spirv-val` (M6), run smoke tests without a model (M7), wire into `scripts\windows\build.ps1` (M8), then document + commit + push (M9).
- **Phase 3A.1 narrow scope:** only the native `engine.exe` was in this session's objective; comprehensive shader validation (M5/M6), auxiliary test compilation, and model inference (M7+) are deferred to subsequent assignments. The `tests/qwen36_fa_slice.cpp` `_Float16` work is preserved uncommitted for the next assignment.
