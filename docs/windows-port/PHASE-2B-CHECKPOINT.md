# Phase 2B — Checkpoint (Windows Vulkan Device Detection & Compatibility: Genuine Toolchain + GPU Execution)

> Active checkpoint. Update after each verified milestone so another session can resume.

## Assignment (M1–M6)
Establish a genuine native MSVC toolchain (no temporary `cxxcompat` C-runtime shim), compile, link,
and execute the Vulkan diagnostic on the real AMD 780M GPU, then document + commit + push to
`origin/windows-port`. Preserve the genuine Linux/Mesa-RADV behavior and optimized inference
architecture. Out of scope: ROCm/HIP/HSA/CUDA, inference kernel rewrites, quantization, new
matmul algorithms, memory-allocator redesign, speculative decoding, new model arches, full model
inference. No Windows validation from the Mac; no fabricated capabilities.

## M1 — Resume & verify (COMPLETE)
- Working dir: real repo `C:\Users\kruse\shifter-780m-windows`, branch `windows-port`.
- HEAD `c73e2c1` == `origin/windows-port` (normal push, no force). Working tree clean after the
  Phase 2B recovery commit.
- GPU confirmed via WMI: **AMD Radeon 780M Graphics**, driver `26.12.1 (LLPC)`, Device Vulkan
  1.4.367, vendor `0x1002`, device `0x1900`, integrated.

## M2 — Genuine toolchain (COMPLETE — disproven blocker, verified)
- The genuine UCRT from the Windows SDK **is present**: `float.h`, `sys/types.h` (with `off_t`),
  `stdio.h`, `errno.h`, `locale.h`, etc. all resolve via the launched VS dev shell at
  `C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Tools\MSVC\14.44.35207`.
- Root cause of the earlier confusion: this MSVC **is** BuildTools (core-SDT), but it still ships
  the full C++ STL + **genuine UCRT** (the UCRT is part of the C++ workload). The old cxxcompat
  shim hand-wrote a `sys/types.h` lacking `off_t`, so `vk.cpp`'s `using off_t = __int64;` only
  conflicted once the genuine `sys/types.h` (where `off_t` = `long`) was in scope. The session's
  new port fix guards the redefinitions with `#ifndef _OFF_T_DEFINED` / `#ifndef _SSIZE_T_DEFINED`
  so the genuine headers win.
- **Verification:** `src/vk.cpp` compiles clean (`cl.exe /std:c++20 /EHsc /c`) with genuine headers
  + STL, **no cxxcompat shim**. Exit 0.
- **No network intervention needed.** The toolchain is genuine; the diagnostic builds/links/runs.

## M3 — Inspect & validate the vk.cpp / vk.hpp port fixes (COMPLETE — verified against genuine SDK)
Cross-checked every change against the genuine Vulkan-Headers (Khronos) at
`C:\Users\kruse\AppData\Local\Temp\vulkan-headers\include`. **All changes are genuine, correct port
fixes** — none are stub-only hacks:

- `src/vk.hpp`: `VkDeviceType→VkPhysicalDeviceType`, `VkDriverType→VkDriverId`,
  `VkSubgroupFlags→VkSubgroupFeatureFlags`. The old names do **not** exist in the header; the new
  names do (`VkPhysicalDeviceType`, `VkDriverId`, `VkSubgroupFeatureFlags` all confirmed present).
- `src/vk.cpp` `gather_device_caps`:
  - `h.index = mem.memoryHeaps[i].index` → `h.index = i`; `t.index = …` → `t.index = i`.
    `VkMemoryHeap`/`VkMemoryType` have **no** `index` field (`VkMemoryType` uses `heapIndex`).
    Loop index is correct.
  - Removed `h.memoryLimits = mem.memoryHeaps[i].memoryLimits` — `VkMemoryHeap` has **no**
    `memoryLimits` field. Correct removal.
  - Removed `out.driverName = prop.driverName;` and `out.driverType = prop.driverType;` —
    `VkPhysicalDeviceProperties` (Vulkan 1.2+) has **no** `driverName`/`driverType` fields
    (`driverType` was removed in 1.2; `driverName` never existed). The old lines were compile
    errors; removal is correct. `DeviceCaps.driverName` stays `""` and `driverType` stays
    `VK_DRIVER_ID_MAX_ENUM` (→ `"unknown"`); there is no genuine way to populate them from
    `VkPhysicalDeviceProperties` in 1.3.
  - `vkEnumerateDeviceExtensions` → `vkEnumerateDeviceExtensionProperties` — the genuine 4-arg
    function signature is the latter (`pLayerName` = `nullptr` → device extensions). Confirmed.
  - `VK_KHR_subgroup_size` / `VkPhysicalDeviceSubgroupSizeProperties` absent from this header, so
    the removed `subgroupSize` struct + pNext chain were required removals; `subgroupSize` is now
    read from `VkPhysicalDeviceSubgroupProperties.subgroupSize` (confirmed field).
  - `subgroup.subgroupOperations` → `subgroup.supportedOperations` (confirmed field);
    `dotp.integerDotProduct4x8Accelerated` →
    `dotp.integerDotProduct4x8BitPackedUnsignedAccelerated` (confirmed field).
- `src/vk.cpp` other fixes: `vkGetPipelineCacheData` `uint32_t sz` → `size_t sz` (genuine signature
  is `size_t*`); `spv.c_str()` → `spv.string().c_str()` (`std::filesystem::path` has no `.c_str()`);
  `devtype_name(VkDeviceType …)` → `VkPhysicalDeviceType`; `driver_type_name` switched to the
  genuine `VK_DRIVER_ID_*` enum values (AMD/MOLTENVK/MESA/…/`MAX_ENUM` — all confirmed).
- **Windows `pread` abstraction** (`#if defined(_WIN32)`, lines 9–24): the *legit* M3-style
  platform shim. `::pread` is genuinely used in `Gpu::upload_stage_fd` (lines 1018/1035); on
  Windows it resolves to the shim's global `pread`, on POSIX to `<unistd.h>`'s. Correct and needed.
- **Compile evidence:** fresh `cl.exe /std:c++20 /Wall /c` of the **current** `src/vk.cpp` with
  the genuine headers + cxxcompat shim → **exit 0, 0 real `error C####`** (the earlier 18 errors
  in `vk13.out` were incomplete-shim headers, since patched by `fix*.ps1`).

## M4 — Compile, link & execute the diagnostic on the 780M (COMPLETE)
- `src/vk.cpp` + `src/vk_diagnostic.cpp` compile clean (`cl.exe /std:c++20 /EHsc /c`) with genuine
  headers + STL, no shim. Exit 0.
- Link: generated an import library `vulkan.lib` from the genuine loader's 265 exports
  (`dumpbin /exports` of `System32\vulkan-1.dll` → `.def` → `lib.exe`), then `link.exe`
  `vk_diagnostic.obj vk.obj vk_diag_report.obj vulkan.lib` → `vkdiag.exe`. Exit 0.
- Run on the 780M → **Overall: SUITABLE**. Confirms AMD Radeon 780M (vendor 0x1002, device 0x1900,
  integrated), compute queue, subgroup, integer dot product, cooperative matrix, memory heaps,
  and a full extension list (`VK_KHR_cooperative_matrix`, `VK_AMD_*`, etc.).

## M5 — Logical device unit test (COMPLETE)
- `tests/vk_device_test.cpp` (logical `vk::select_device` unit test with fake
  `VkPhysicalDeviceProperties`) links + runs. Exit 0, all `CHECK` assertions pass.
- Note: this is a *logical* unit test of selection logic — it does **not** create a real logical
  device, so it is a lighter check than a full device-creation test.

## Next session's action
**Phase 2B is COMPLETE.** The two documented blockers (M2 C-runtime headers, M5 Vulkan loader)
are disproven by evidence — the genuine UCRT and `vulkan-1.dll` are present, and the diagnostic
builds/links/runs on the 780M (SUITABLE). The `vk.cpp` `_OFF_T_DEFINED`/`_SSIZE_T_DEFINED` guard
is the only new port fix.

- **Remaining (Phase 3+):** native engine compilation + shader validation (`glslc`/SPIR-V), which
  this BuildTools-only machine cannot do (no `glslc`, no full VS). Out of scope for Phase 2B.
- **M6 (this session):** commit the genuine toolchain recovery (`src/vk.cpp`,
  `scripts/windows/build.ps1`) + doc updates, then `git push` normal to `origin/windows-port`.

## Preserved diagnostic artifacts (do NOT delete)
`C:\Users\kruse\AppData\Local\Temp\tk\tkbuild` — muddled-session compile evidence: `vkbuild.obj`,
`vkF.out`, `vk13.out`, `compile_vk.ps1`, `fix*.ps1`, `probe*.out`, etc. Machine-local; outside
the repo.

## Toolchain facts (recorded)
- `cl.exe`: `C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Tools\MSVC\14.44.35207\bin\Hostx64\x64\cl.exe`; STL at `…\14.44.35207\include`.
- Flags historically used: `/nologo /EHsc /std:c++20 /Wall /c`.
- False-positive note: `Select-String 'error'` matches `vk::Error`; count real errors via
  `error C\d{4}:`.
