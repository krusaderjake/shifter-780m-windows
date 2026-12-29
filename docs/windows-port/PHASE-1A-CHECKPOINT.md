# Phase 1A — Checkpoint (Build Foundation)

> Active checkpoint. Update after each verified milestone.

## Assignment (M1–M8)
Native Windows build foundation for shifter-780m: portable CMake build, build inventory,
Windows preflight (PowerShell) script + build entry point (PowerShell), Mac-side validation,
docs + Git push. Target: pure-Vulkan engine on AMD integrated GPU. Linux build preserved.
HSA/HIP/CUDA excluded. No speculative inference changes.

## M1 — Resume & verify (COMPLETE)
- Branch: `windows-port`. HEAD: `df531920a788c8cbdbfae1f73fceb56e40ea8961`
  (`df53192`). Working tree clean.
- Topology: `windows-port` = `bb0a4c4e` (upstream/genuine baseline, = origin/master,
  = upstream/master) → `df53192`. Nothing to fast-forward; upstream master sits exactly at
  the baseline. No local work to preserve.
- Read: DEVELOPMENT_STATUS.md, PHASE-0-ASSESSMENT.md, PHASE-0.1-RECOVERY.md.

## M2 — Build inventory (COMPLETE)
Verified against repo at df53192. Full inventory recorded in the Phase 1A doc.

**Default pure-Vulkan engine**
- CXX `c++` (auto) → Windows: MSVC `cl`/clang-cl. CXXFLAGS `-O2 -g -std=c++20 -Wall -Wextra -Wshadow -Wno-missing-field-initializers`. `ENGINE_FLAGS -Ithird_party` (nlohmann/json). `ENGINE_LIBS -lvulkan`. `WITH_HSA?=0` (default off; HSA/HIP/CUDA excluded).
- 14 engine .cpp: vk, checkpoint, exl3_loader, model, prefill, inkling, qwen4, vision, dspark, spec, sampler, tool_grammar, serve, main → `build/engine` (Linux) / `engine.exe` (Windows, CMake-native).

**Shaders:** 122 `.comp` + 4 `.glsl` (common, ggml_dec, exl3_common, iq_tables shared includes) at src/shaders/. `glslc --target-env=vulkan1.3 -O -Isrc/shaders <f> -o build/spv/<name>.spv`. Stamp `build/spv/.stamp`.

**Tests:** tool_grammar_test, vk_device_test, sampler_test, gdn_split_test, kv_layout_test, fa_slice_test(+gpu). **Bench:** 12 bench_/test_* linking `-lvulkan`+vk.o.

**Python serving:** shifter_serve/ (app,engine,generation,http_api,metrics,output,paths,prompt,responses,tool_grammar). serve.py entry. deps numpy,tokenizers<1,jinja2,pillow,huggingface-hub; uv; requires-python>=3.10. **Scripts:** POSIX .sh (serve-*, fetch-*, eval, fetch-parallel.py) → need .bat/PowerShell.

**Vulkan required features (from src/vk.cpp):** 1.1 storageBuffer16BitAccess; 1.2 bufferDeviceAddress,storageBuffer8BitAccess,shaderInt8,shaderFloat16,scalarBlockLayout,vulkanMemoryModel; 1.3 synchronization2,subgroupSizeControl,computeFullSubgroups,shaderIntegerDotProduct,maintenance4; base shaderInt64,shaderInt16,shaderFloat64; sparse(s): sparseBinding,sparseResidencyBuffer. **Ext:** VK_KHR_cooperative_matrix (unless ENGINE_NO_WMMA), VK_EXT_memory_budget, VK_KHR_external_memory_fd+VK_EXT_external_memory_dma_buf(HSA export), global priority (KHR/EXT), pipeline-executable props (SHIFTER_DUMP_*). **Loader:** links `-lvulkan`, `vkCreateInstance`/`vkEnumeratePhysicalDevices`/`vkGetDeviceProcAddr` → resolves `vulkan-1.dll` via system loader.

**WINDOWS PORTABILITY BLOCKERS (documented, deferred to Phase 1B):** checkpoint.cpp, dspark.cpp, exl3_loader.cpp, vision.cpp use POSIX `mmap` + `<sys/mman.h>` for zero-copy model reads (mmap lines in checkpoint.cpp:117, dspark.cpp:86, exl3_loader.cpp:751; `sysconf(_SC_PAGESIZE)` in exl3_loader.cpp:455). Windows needs CreateFileMapping+MapViewOfFile.

## M3 — CMake build foundation (COMPLETE)
- `CMakeLists.txt` at repo root. C++20, out-of-source (`cmake -B build`), clang-cl primary
  (Linux flags pass through) / MSVC alt. `find_package(Vulkan REQUIRED)` + `find_program(GLSLC)`.
- Engine source list (14 .cpp) mirrors Makefile. Shaders: `src/shaders/*.comp` →
  `<build>/spv/<name>.spv` via `glslc --target-env=vulkan1.3 -O -Isrc/shaders` (mirrors
  `src/shaders/build.sh`; 4 `.glsl` shared-include deps). Tests mirror Makefile object links.
- Validated on Mac: cmake 4.0.3 parses (AppleClang detected) and emits the expected
  "Could NOT find Vulkan (missing: Vulkan_LIBRARY Vulkan_INCLUDE_DIR)", exit 1. Parse +
  explicit-error path confirmed.

## M5 — preflight.ps1 (COMPLETE)
- `scripts/windows/prefight.ps1`. Fixed all prior bugs: invalid PowerShell `?:` ternary →
  `if/else`; removed unused `Add-Key` helper; rewrote buggy `$drive`/`$freeSpace` storage
  computation (clean `Get-PSDrive C`); removed unused `$hasCompute` / `$vkReport`; completed
  the human-readable `.txt` body (StringBuilder now populated + written via `Out-File`).
- Required features/extensions cross-reference verified to match the enablement chain in
  `src/vk.cpp` (f13/f12/f11 + base + sparse). Brace-balanced (69/69); no ternary pattern.
  PowerShell execution validation remains deferred to the Windows server (no pwsh/dotnet/
  parser on the Mac — documented).

## M6 — build.ps1 (COMPLETE)
- `scripts/windows/build.ps1`. Config (Release/Debug), out-of-source build dir, prereq check
  (cmake, ninja, glslc, compiler via vswhere/clang-cl, vulkan-1.dll), cmake configure + build,
  artifact reporting (`build/engine.exe`, `build/spv/*.spv`), JSON result, exit-code
  propagation, no auto-installs. Brace-balanced (59/59); PowerShell validation deferred.

## M7 — Source inventory verification (COMPLETE)
- All 14 engine .cpp + 6 test .cpp exist. Shaders: 122 `.comp` + 4 `.glsl` (common, ggml_dec,
  exl3_common, iq_tables) present. Shader compile command + in/out paths match
  `src/shaders/build.sh` exactly.

## Created artifacts
- docs/windows-port/PHASE-1A-CHECKPOINT.md (this file)
- CMakeLists.txt (root, portable build foundation)
- scripts/windows/prefight.ps1, scripts/windows/build.ps1

## Mac tooling (M7 context)
- cmake 4.0.3 (/opt/homebrew) ✓. make ✓ (BSD). No glslc, no libvulkan/MoltenVK, no pwsh, no
  dotnet, no ninja. PowerShell execution validation therefore deferred to the Windows target.

## Next action (M8)
Write docs/windows/port/PHASE-1A-BUILD-FOUNDATION.md, update DEVELOPMENT_STATUS.md, commit the
build foundation + scripts, then push branch `windows-port` to origin and verify local==remote.
