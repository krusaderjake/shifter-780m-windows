# Phase 2A — Checkpoint (Windows Vulkan Device Detection & Compatibility)

> Active checkpoint. Update after each verified milestone so another session can resume.

## Assignment (M1–M9)
Windows Vulkan device discovery, capability detection, and compatibility foundation for the
pure-Vulkan shifter-780m engine on AMD integrated GPU / UMA. Preserve Linux Mesa RADV behavior
and optimized inference architecture. Out of scope: ROCm/HIP/HSA/CUDA, inference kernel
rewrites, quantization, new matmul algorithms, memory-allocator redesign, speculative decoding,
new model arches, full model inference. No Windows validation from the Mac; no fabricated
capabilities.

## M1 — Resume & verify (COMPLETE)
- Working dir moved from empty `780m-windows` to real repo `/Users/krusaderjake/Documents/shifter-780m-windows`.
- Branch `windows-port`. HEAD `fdd8536` (task "last verified synchronized commit" ✓). Working tree clean.
- Remote `origin` = fork `krusaderjake/shifter-780m-windows`; `upstream` = busterwood/shifter-780m.
  Local HEAD == `origin/windows-port` == `fdd8536`. No fast-forward work to preserve.
- Read DEVELOPMENT_STATUS.md, PHASE-1A docs, CMakeLists.txt, vk.hpp/cpp, vk_device_test.cpp, vk_fit.cpp,
  scripts/windows/*.ps1, mapped_file.hpp.
- **mapped_file.hpp review (Windows branch):** no portability defects. `CreateFileW`+`c_str_w()`,
  `GetFileSizeEx`, `CreateFileMappingW(PAGE_READONLY)`, `MapViewOfFile(m, FILE_MAP_READ,0,0,0)` all correct.
  Move ctor transfers fd_/base_/size_/h_/m_ and nulls the moved-from; dtor closes only live handles
  (`h_ != INVALID_HANDLE_VALUE && h_ != NULL`) — the NULL sentinel is correct because `_open_osfhnd`
  sets the handle to NULL on success (the fd owns the file object); on _open_osfhnd failure h_ stays the
  original handle and is closed, while base_ still maps via MapViewOfFile (graceful degradation). POSIX
  branch uses open/fstat/mmap(MAP_SHARED,PROT_READ)/munmap/close — correct. **Unvalidated on Windows**
  (deferred to Phase 3), as the task requires.

## M2 — Vulkan architecture inventory (COMPLETE)
Full inventory recorded in PHASE-2A doc. Key facts from src/vk.cpp:
- Instance: apiVersion VK_API_VERSION_1_3. Enumerate → select_device (type: INTEGRATED/DISCRETE first, else 0; index/name match; CPU fallback).
- Feature enablement chain f2→f11→f12→f13 (all required); sparse conditional. Extensions guarded by has_ext: cooperative_matrix (unless ENGINE_NO_WMMA), memory_budget, external_memory_fd+dma_buf (→ canExport_, Linux-only HSA), pipeline_executable (if SHIFTER_DUMP_*), global priority (KHR/EXT).
- Compute queue: prefer async-compute (+timestamp) unless ENGINE_GPU_QUEUE=gfx; else gfx, else any.
- Memory: find_memory by bits+props; alloc falls back device-local→host-visible(GTT) when heap full.
- **Windows-relevant:** VK_EXT_external_memory_dma_buf + vkGetMemoryFdKHR are Linux-only → canExport_ false on Windows (HSA out of scope, documented). `#include <unistd.h>` + `::pread`/`off_t` in vk.cpp/ple.hpp/exl3_loader are POSIX-only IO paths (mapped_file.hpp already Windows-converts via _open_osfhnd; the pread code path itself is Phase 3).

## M3 — Device capability detection (IN PROGRESS)
New `DeviceCaps` (vk.hpp) + `gather_device_caps` (vk.cpp): enumerate ALL devices with one Vulkan call per
query; capture identity, compute queue, memory heaps/types/budgets, sparse, subgroup, cooperative matrix,
integer dot product, extensions+features. Query structs guarded by extension/version presence.

## Mac-side reality (HONEST constraint)
Mac has NO confirmed Vulkan SDK (no `<vulkan/vulkan.h>`, no libvulkan/MoltenVK, per PHASE-1A). Therefore
the `vk::Gpu`/enumeration path (which includes vk.hpp→vulkan.h) cannot be compiled or run on the Mac.
The diagnostic's *report/classification* logic is extracted into a **pure C++ module** (no vulkan.h) so it
CAN be compiled + unit-tested on the Mac; the actual Vulkan enumeration + logical-device creation is deferred
to `kruserver` (Phase 3/2B). No Vulkan capabilities or Windows results are fabricated.

## Verified so far
- `tests/vk_diag_report_test` (pure C++ report+classification) — compiles + passes on the Mac:
  `g++ -std=c++20 -Isrc tests/vk_diag_report_test.cpp src/vk_diag_report.cpp` → `all checks passed`, exit 0.
- `src/vk.cpp` (vulkan-dependent core) compiles against a bounded stub at `/tmp/vkhack/vulkan/vulkan.h`
  (matches real `vulkan.h` signatures; real SDK never present on Mac):
  `g++ -std=c++20 -I/tmp/vkhack -c src/vk.cpp -o /tmp/vkhack/vk.o` → compiles (2 harmless
  `-Wextra-qualification` warnings from the file's established `vk::method` style inside `namespace vk`).
- `src/vk_diagnostic.cpp` (standalone diagnostic) compiles against the same stub:
  `g++ -std=c++20 -I/tmp/vkhack -Isrc -c src/vk_diagnostic.cpp -o /tmp/vkhack/vk_diagnostic.o` → exit 0.
- Deferred to kruserver: `vk_diagnostic` run + Gpu device-creation test + full Windows validation.

## Genuine code bugs found via compile, fixed in the CODE (not the stub)
- `has_ext` was used inside `gather_device_caps` (lines 149/160) before its definition (was line 231).
  Moved it into its own anonymous namespace block before `gather_device_caps`.
- `exts` vector was scoped inside `if (ne)` but used outside; `vkEnumerateDeviceExtensions` called with 3
  args. Fixed: declare `exts` at outer scope; 4-arg call `vkEnumerateDeviceExtensions(phys, nullptr, &ne, ext)`;
  count-first `&ne,nullptr` then real `&ne,exts.data()`.
- `vkGetPipelineCacheData` signature wants `uint32_t*`; `sz` was `std::size_t` → changed to `uint32_t sz`.
- `VkSpecializationInfo` braced init narrowed `size_t → uint32_t` (`specialization.size() * 4`) → explicit
  `(uint32_t)(specialization.size() * 4)`.
- `vk_diagnostic.cpp`: ternary branch `"_"` (const char*) vs `char` → `'_'`; invalid `(enum)rank` cast →
  `static_cast<decltype(overall)>(rank)`; missing `#include <fstream>`; `fs::path` has no `.path()` → `f.string()`.

## Stub completed (bounded synthetic header; NOT the real SDK)
`/tmp/vkhack/vulkan/vulkan.h` extended to match real `vulkan.h` signatures used by the code:
4-arg `vkEnumerateDeviceExtensions`, `vkCreateShaderModule` PFN, `vkGetPipelineCacheData(uint32_t*)`,
`VK_PIPELINE_SHADER_STAGE_CREATE_REQUIRE_FULL_SUBGROUPS_BIT`, `VkPipelineExecutableInfoKHR` struct,
`VK_PIPELINE_EXECUTABLE_STATISTIC_FORMAT_{INT64,UINT64,FLOAT64,BOOL32}_KHR` defines.

## Next action
Compile validation (M3/M4/M6 core) is complete on the Mac. Commit the uncommitted changes
(CMakeLists.txt, src/vk.cpp, src/vk.hpp, new diag files, checkpoint doc) and push `origin/windows-port`
(no force). Then verify local HEAD == remote HEAD. Full Windows execution (vk_diagnostic run + Gpu
device-creation) is deferred to `kruserver` where the real Vulkan SDK exists.
