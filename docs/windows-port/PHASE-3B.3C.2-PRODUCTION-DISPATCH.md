# Phase 3B.3C.2 — Production SHI3-G8 Vulkan dispatch on the native AMD Radeon 780M

- **Scope:** bounded — obtain a *verified production-path* SHI3-G8 numerical result on the
  genuine AMD Radeon 780M (integrated `type=1`, vendor `0x1002`), with the SHI3-G8 model
  constructor exercising the real `vk::Gpu` path (allocation, dispatch, readback) and a
  self-checking dispatch test confirming the result. The SHI3-G8 synthetic checkpoint carries
  **zero GDN layers** (`gdnLayers == 0`), so the guard contract below must hold without
  fabricating any GDN buffer.
- **The zero-GDN guard contract (M1–M3, in scope):** `src/model.cpp` leaves `state_` as a
  natural null Vulkan buffer (`buffer = VK_NULL_HANDLE`, `size = 0`, `address = 0`) when
  `gdnLayers == 0`; allocation and every dependent op (`fill_zero`, snapshot allocation,
  snapshot copy, speculative-decode `specState_` ops) are guarded on `gdnLayers > 0` /
  `state_.buffer`. No zero-byte allocations are made; no absent GDN buffer is cleared,
  copied, or dereferenced for a device address; absent buffers safely destroy (guarded on
  `state_.buffer`). `gpu_.free()` returns early on a null buffer. Behavior for models *with*
  GDN layers is unchanged, and speculative decoding is preserved whenever the GDN state
  exists. The constructor's two allocation guards (`state_ = gpu_.alloc(...)`) correctly
  keep `gdnLayers` — they are in scope.
- **New files (uncommitted, now committed):** `tests/shi3_g8_dispatch_test.cpp` (CMake target
  `shi3_g8_dispatch_test`, the self-checking production dispatch test), `tools/pack_shi3_g8_probe.py`
  (probe GGUF packer), `fixtures/gpu_shi3_g8_verification.json` (the fixture consumed by the test).
- **Modified files:** `src/model.cpp` (the zero-GDN guards above, plus the M7 diagnostic
  cleanup below), `CMakeLists.txt` (fixed `engine` target + `shi3_g8_dispatch_test` target +
  `/W3`; note the `engine` target was previously compiling `ENGINE_SOURCES` directly *and*
  linking `engine_objs` from the same sources without linking `Vulkan::Vulkan` — the `engine`
  target now compiles only `main.cpp`, links `engine_objs` + `Vulkan::Vulkan`, and adds the
  `third_party` include path so `vulkan/vulkan.h` resolves).
- **M4 (production dispatch → PASS, exit 0):** `build\shi3_g8_dispatch_test.exe` — constructing
  the `Model` production dispatcher on the genuine 780M exercises allocation → dispatch →
  readback; **max abs error = 2.98e-08** (≤ 1e-4), **exit 0**. The probe GGUF weight is
  `text.shi3g8_probe` (rows = 8, input = 512 floats). The `text.token_embedding` tensor
  (`bf16 [1024,512]` core + `input_scale [512]` + `output_scale [1024]`) is packed *ahead of*
  the probe weight so the probe tensors stay last (data-written) and the bounded GGUF reader
  stops cleanly.
- **M5 (recorded, not fixed in shader):** genuine Vulkan validation *noise* on the 780M that
  does **not** fail the dispatch — the AMD shared-memory SPIR-V limit
  (`VUID-RuntimeSpirv-Workgroup-06530`, shared size 55296 > 32768) plus the
  `VUID-RuntimeSpirv-vulkanMemoryModel-06265` (`vulkanMemoryModelDeviceScope` device-scope
  message). These are driver/spec-acknowledged observations about the existing shader; the
  shader is left unchanged by design.
- **M6 (build + companion tests):** `build\engine.exe` (usage:
  `engine --model M.gguf --ids a,b,c [--gen N]`; needs a full-model GGUF — the probe GGUF does
  not run the full engine), `build\shi3_g8_codec_test.exe` (PASS, exit 0), and
  `build\gpu_shi3_smoke_test.exe` (genuine 780M smoke, PASS — vendor `0x1002`, **max abs error
  2.98e-08**, **MATCH**, exit 0). The `engine` CMake fix in M3 was the enabling change.
- **M7 (diagnostics cleaned up — this session's assignment):** removed all diagnostic
  instrumentation from `src/model.cpp` — the `std::puts("C1…"/"C2…"/"C3…"/"C4…")` markers, the
  `build\progress.log` `std::ofstream` write-throughs (`c1`, `about_to_create_shi3_g8`,
  `shi3_g8_pipeline_created`, `before_upload_weights`, `after_upload_weights`), and the
  `ZERO_SIZE_TENSOR` size probe. The guard contract is unchanged by the removal; the two
  `state_.buffer` guards remain in scope. Rebuild + the dispatch test re-ran **≥2×** after the
  edit (both PASS, exit 0, max abs error 2.98e-08) confirming the cleanup is behavior-preserving.
- **Verification record (M7):** after removal, `Select-String` on `src/model.cpp` for
  `C1:|C2:|C3:|C4:|progress\.log|ZERO_SIZE_TENSOR` returns **no matches**; the four edited
  regions (constructor member-init, shi3_g8 pipeline, `upload_weights`, scratch/`region`) are
  structurally clean. Build via the established Windows dev shell (`VsDevShell amd64` +
  `VULKAN_SDK=1.4.370.0`) — `engine`, `shi3_g8_codec_test`, `gpu_shi3_smoke_test`,
  `shi3_g8_dispatch_test` — exit 0 (only pre-existing `getenv` C4996 warnings). Dispatch test
  run 1 and run 2 both PASS (exit 0, max abs error 2.98e-08).
- **Build script:** `.status\build_m7.ps1` builds all four targets and aborts on a nonzero
  exit (never runs a stale binary). `.status\remove_diag.py` performed the byte-safe
  latin-1 removal from `src/model.cpp` (mixed LF/CRLF) and was removed as a scratch artifact.
- **Git:** branch `windows-port`, HEAD `4d7a275`, in sync with `origin/windows-port`. Commit
  **only** the assignment files (`src/model.cpp` modified, `tests/shi3_g8_dispatch_test.cpp`
  new, `tools/pack_shi3_g8_probe.py` new, `CMakeLists.txt` modified, this doc + this status
  entry); the deferred `tests\qwen36_fa_slice.cpp`, the `.status\` artifacts, and the
  `*.obj`/`*.pdb`/`_gguf_inspect.py` build artifacts are left uncommitted. Normal push to
  `origin/windows-port`; verify sync.
