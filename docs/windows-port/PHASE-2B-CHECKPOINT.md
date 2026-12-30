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
- HEAD `244e7cf` == `origin/windows-port` (normal push, no force). Working tree had 3 unstaged
  files: `scripts/windows/prefight.ps1`, `src/vk.cpp`, `src/vk.hpp`.
- GPU confirmed via WMI: **AMD Radeon 780M Graphics**, driver `32.0.32031.5009`.

## M2 — Genuine toolchain (BLOCKED — documented, remediation recorded)
- Attempted to compile `m2test.cpp` **without** the `cxxcompat` C-runtime shim using only MSVC STL
  + genuine Vulkan headers. Result: **FAILED** — `fatal error C1083: Cannot open include file:
  'float.h'`.
- Root cause confirmed: this MSVC is **BuildTools (core-SDT)** — has the C++ STL + `link.exe`,
  but **no C runtime headers** (`float.h`, `stdio.h`, `errno.h`, `locale.h`, …). The `cxxcompat`
  shim exists precisely because of this. The muddled session patched the shim to completeness via
  `fix*.ps1` scripts (errno/locale/stdio/wchar/time/pglobal), after which vk.cpp compiles clean.
- **Genuine fix (not a shim):** install the proper MSVC component that ships the C runtime headers
  — the full *Desktop Development with C++* workload (MSVC C++ CRT / UCRT / Windows SDK). This is
  the intended remediation, not hand-maintained shim headers.
- **Blocker:** network unavailable (`github.com:443` not reachable via `Test-NetConnection`; only
  git-over-HTTPS is permitted). Cannot run the VS installer to add the workload. **→ requires
  human intervention / network access.**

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

## M4 — Compile vk.cpp (COMPLETE, with the genuine-headers + cxxcompat-shim toolchain)
`cl.exe -I<stl> -I<compat> -I<vulkan-headers> /c src/vk.cpp` → exit 0, 0 errors in `src/vk.cpp`.
(See M2: the cxxcompat shim is the pragmatic C-runtime dependency on this BuildTools-only install;
the intended remediation is to install the full Desktop C++ workload so the shim is unnecessary.)

## M5 — Link & execute the diagnostic on the 780M (BLOCKED — documented, remediation recorded)
- **Blocker:** no `libvulkan.dll` anywhere on the machine (searched `C:\`, Windows dirs,
  `C:\Program Files\AMD`, `(x86)\AMD`); the Vulkan ICD registry is **empty**
  (`…\Local\Microsoft\Windows\Vulkan\data\icd.list` absent). The AMD Radeon 780M driver
  (`32.0.32031.5009`) is installed, but the AMD Adrenes **Vulkan loader / ICD** is not registered.
- **Genuine fix:** install/register the AMD Vulkan loader (`libvulkan.dll`) and the ICD entry
  (AMD Adrenes software includes it; registers via the loader). Requires network access to
  obtain the loader. **→ requires human intervention / network access.**

## Next session's action
1. Resolve M2: install the *Desktop Development with C++* MSVC workload (or ship the C runtime
   headers) so vk.cpp compiles **without** the cxxcompat shim; confirm the exact component.
2. Resolve M5: obtain + register the AMD Vulkan loader (`libvulkan.dll`) + ICD, then run the
   `vk_diagnostic` on the 780M and validate logical device creation.
3. Once toolchain + loader are genuine: re-run M4 compile clean (no shim), then link + execute
   the diagnostic on the GPU.
4. M6: commit (normal push, no force) and update `DEVELOPMENT_STATUS.md`.

## Preserved diagnostic artifacts (do NOT delete)
`C:\Users\kruse\AppData\Local\Temp\tk\tkbuild` — muddled-session compile evidence: `vkbuild.obj`,
`vkF.out`, `vk13.out`, `compile_vk.ps1`, `fix*.ps1`, `probe*.out`, etc. Machine-local; outside
the repo.

## Toolchain facts (recorded)
- `cl.exe`: `C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Tools\MSVC\14.44.35207\bin\Hostx64\x64\cl.exe`; STL at `…\14.44.35207\include`.
- Flags historically used: `/nologo /EHsc /std:c++20 /Wall /c`.
- False-positive note: `Select-String 'error'` matches `vk::Error`; count real errors via
  `error C\d{4}:`.
