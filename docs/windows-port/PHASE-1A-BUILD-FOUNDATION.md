# Phase 1A — Windows Build Foundation

> Native Windows build foundation for the shifter-780m pure-Vulkan C++20 engine.
> Phase 1A does **not** require a native Windows build or execution; it establishes the
> build system, diagnostic entry points, and documentation, validated on the Mac side.

## Scope (per Phase 1A requirements)

- Preserve the Linux `Makefile` workflow; exclude ROCm/HIP/HSA/CUDA (default `WITH_HSA?=0`).
- No speculative inference / model / shader changes.
- Read-only preflight diagnostic; no installs, no config/BIOS/driver changes.
- No native Windows build/execution required; PowerShell execution validation deferred to
  `kruserver`.
- Push normally to `origin/windows-port` (no force-push); verify local == remote.

## Artifacts

| Path | Purpose |
|---|---|
| `CMakeLists.txt` (root) | Portable CMake build foundation (C++20, out-of-source). |
| `scripts/windows/prefight.ps1` | Read-only Windows preflight diagnostic (hardware, env, Vulkan). |
| `scripts/windows/build.ps1` | Windows build entry point (cmake configure + build). |
| `docs/windows-port/PHASE-1A-BUILD-FOUNDATION.md` | This doc. |
| `docs/windows-port/PHASE-1A-CHECKPOINT.md` | Persistent checkpoint. |

## Build model (mirrors the Linux `Makefile`)

- **Compiler:** clang-cl primary (Linux flags pass through unchanged); MSVC as alternative
  (documented rationale: MSVC lacks `-Wshadow`, so the Linux flag set is adapted).
- **C++ standard:** 20. Out-of-source (`cmake -B build`). Default build type: Release.
- **Required dependency:** Vulkan SDK (headers + loader). `find_package(Vulkan REQUIRED)` —
  a missing SDK produces a clear configure-time error.
- **Shader compiler:** `glslc` (shaderc). `find_program(GLSLC)`; missing → clear error.
  Override with `-DGLSLC=/path/to/glslc`.
- **Engine:** 14 engine `.cpp` → `engine`/`engine.exe`, colocated with `build/spv/*.spv`.
- **Shaders:** `src/shaders/*.comp` (122) → `<build>/spv/<name>.spv` via
  `glslc --target-env=vulkan1.3 -O -Isrc/shaders <f> -o build/spv/<name>.spv`, exactly as
  `src/shaders/build.sh`. The 4 `.glsl` shared includes (`common`, `ggml_dec`,
  `exl3_common`, `iq_tables`) are treated as shared-include dependencies.
- **Tests:** `tool_grammar_test`, `vk_device_test`, `sampler_test`, `gdn_split_test`,
  `kv_layout_test`, `fa_slice_test`(+gpu) — object links mirror the Makefile.

## Windows portability blockers (documented, deferred to Phase 1B)

`checkpoint.cpp`, `dspark.cpp`, `exl3_loader.cpp`, `vision.cpp` use POSIX `mmap` +
`<sys/mman.h>` for zero-copy model reads. Windows requires `CreateFileMapping` +
`MapViewOfFile`. Not addressed in Phase 1A.

## Required Vulkan features / extensions (from `src/vk.cpp`)

The engine enables these at device creation; the preflight script cross-references them so
the analyst can confirm the AMD Windows driver exposes them.

- **Features:** `storageBuffer16BitAccess`, `bufferDeviceAddress`, `storageBuffer8BitAccess`,
  `shaderInt8`, `shaderFloat16`, `scalarBlockLayout`, `vulkanMemoryModel`,
  `synchronization2`, `subgroupSizeControl`, `computeFullSubgroups`, `shaderIntegerDotProduct`,
  `maintenance4`, `shaderInt64`, `shaderInt16`, `shaderFloat64`, `sparseBinding`,
  `sparseResidencyBuffer`.
- **Extensions:** `VK_KHR_cooperative_matrix` (unless `ENGINE_NO_WMMA`), `VK_EXT_memory_budget`,
  `VK_KHR_external_memory_fd`, `VK_EXT_external_memory_dma_buf`, `VK_KHR_global_priority` /
  `VK_EXT_global_priority`, `VK_KHR_pipeline_executable_properties`.

## Mac-side validation performed

- **cmake parse + explicit-error path:** `cmake -B <scratch>` (out-of-source, cmake 4.0.3,
  AppleClang detected) parses cleanly and emits
  `Could NOT find Vulkan (missing: Vulkan_LIBRARY Vulkan_INCLUDE_DIR)`, exit 1. This
  validates the configure parses and the missing-dependency path is explicit and clear.
- **Source inventory:** all 14 engine `.cpp` + 6 test `.cpp` exist; 122 `.comp` + 4 `.glsl`
  shaders present; shader command/paths match `src/shaders/build.sh`.
- **PowerShell scripts:** brace-balanced (prefight 69/69, build 59/59); invalid `?:`
  ternary removed; no auto-installs. **PowerShell execution validation deferred** to
  `kruserver` — the Mac has no pwsh, dotnet, ninja, glslc, or libvulkan/MoltenVK.

## How to build on `kruserver`

```powershell
# diagnose first
powershell -File scripts\windows\prefight.ps1
# build (Release; pass -Config Debug, -OutDir, -JsonOutput as needed)
powershell -File scripts\windows\build.ps1 -Config Release
```

Artifacts: `<build>\engine.exe` and `<build>\spv\<name>.spv`.
