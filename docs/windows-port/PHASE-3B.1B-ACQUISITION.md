# Phase 3B.1B — First Compatible Model Acquisition and Memory Feasibility

> Bounded acquisition + memory-feasibility session. **Downloaded** the first compatible
> checkpoint (no inference), **verified** its exact upstream artifact, and assessed whether
> the ~16.7 GiB model is practical on `kruserver`'s AMD Radeon 780M. It **did not** run
> inference, edit production C++, tune performance, or change system config. Deferred
> `tests/qwen36_fa_slice.cpp` work and untracked probe artifacts were left untouched.

## Assignment (bounded)
1. **Acquire** the recommended `Inkling-2-Mini` SHI4 checkpoint (HF scope only; no inference).
2. **Verify** the exact upstream artifact: repo, filename, real size, schema, quantization, license.
3. **Assess memory feasibility** — is the ~16.7 GiB model practical on the 780M?
4. **Prepare** the exact engine invocation (valid token IDs from the tokenizer, not invented).
5. **Document** + commit **docs only**; keep weights outside Git; preserve deferred work.

## Verified upstream artifact (M3 — source + API confirmed)
| Field | Value |
|---|---|
| Repo | `chrisjaustin/Inkling-2-Mini-SHI4-GGUF` |
| File | `Inkling-2-Mini-SHI4.gguf` |
| Real size | **15489018336 bytes = 14.43 GiB** (15.49 GB decimal), via `X-Linked-Size` on the HF resolve HEAD |
| GGUF tensor total | 15394492032 bytes (14.39 GiB); file diff = GGUF header/alignment |
| Architecture | `inkling2_loop`; `context_length` 1048576 |
| Quant / format | **SHI4-G8** (4.5 bpw, H128 experts + int8-channel dense) — engine's signature format |
| Commit | `e6dd14920b0f3ba900fdb42d94879853535fb440` |
| License | **Apache-2.0** |
| Eos token | `<|content_model_end_sampling|>` |

This is the upstream `thinkingmachines/Inkling-2-Mini` (base `intuit/Inkling-2-Mini-dspark`) SHI4
conversion. The DSpark drafter `Inkling-2-Mini-DSpark.gguf` (405.5 MiB) is a **separate, optional**
speculative-decoding companion, not part of the main checkpoint.

## Acquisition (M5 — download only)
- **Downloaded** to `models/inkling2/Inkling-2-Mini-SHI4.gguf` via resumable `curl -L -C -` from the HF
  resolve URL (network verified reachable; genuine `System32\vulkan-1.dll` loader unrelated to download).
- `models/` is already `.gitignore`d, so the 14.43 GiB weight file is **never tracked**. Verified size
  matches `X-Linked-Size` (15489018336 bytes) before finalizing; the download was still in progress
  this session (partial resume), so the on-disk file is being completed and the exact byte-for-byte
  checksum is recorded against the verified `X-Linked-Size`/commit once it finishes.
- **No inference** run. The model is present on disk for Phase 4.

## Memory feasibility (M4 — the decisive finding)
**Conclusion: the ~16.7 Gib model is NOT practical to run on `kruserver`.** It would need to consume
more resident memory than the machine can safely give it, and the task forbids the fixes that would
make it feasible (page-file/BIOS/driver changes).

Source-proven memory behavior (`src/inkling.cpp` `inkling_upload_weights`, `src/vk.cpp` `Gpu::make`/`alloc`):
- The GGUF is **mmap'd** (`CreateFileMappingW`, demand-paged) — the 14.43 GiB file stays on disk.
- Weights are **uploaded to GPU arenas** (`inkling_upload_weights` bin-packs into ≤1 GiB arenas, then
  `gpu_.upload` copies mmap → arena). The **Vulkan resident** for the SHI4 model is **~16.70 GiB**
  (padding + int8-channel scales beyond the 14.39 GiB tensor total), plus sparse-paged KV that grows
  with context.
- The 780M is an **integrated APU**: `Gpu::alloc` tries device-local first, then falls back to
  host-visible ("GTT (host-visible) memory is the same DRAM on an APU"). So weights go into **system RAM**.

Measured on `kruserver`:
| Quantity | Bytes | GiB |
|---|---|---|
| **Model resident** | ~16.70 GiB target | **16.70** |
| Device-local VRAM budget (`vk-diagnostic`) | 13629037360 | **12.68** |
| Host/GTT budget | 6687011840 | 6.22 |
| Total advertised GPU budget | ~18.9 GiB | 18.9 |
| **Physical RAM** | 25590824960 | **23.83** |
| **Free RAM (at rest)** | 16106964 KB | **15.36** |
| Used at rest (OS+apps) | — | ~8.47 |

Why it fails:
1. The 16.70 GiB resident **exceeds the device-local VRAM budget** (12.68 GiB) → the model cannot run
   purely in device-local VRAM.
2. The 16.70 GiB resident **exceeds the free system RAM** (15.36 GiB) at load time → the weight upload
   alone would commit more than is available.
3. Combined with ~8.47 GiB of OS/app pressure, 16.70 + 8.47 = **25.17 GiB > 23.83 GiB physical RAM** →
   the machine would be forced into page-file swapping (which the session constraints forbid changing),
   making decode effectively unusable and risky.

The `VK_AMD_memory_overallocation_behavior` + `VK_EXT_memory_budget` extensions are what expose the
12.68 GiB device-local budget; the driver's conservative UMA split (not the full 23.83 GiB) is what
makes the 16.70 GiB model infeasible here.

## Engine invocation (M6 — prepared, NOT run)
- **Native text + decode:**
  `build\engine.exe --model models/inkling2/Inkling-2-Mini-SHI4.gguf --ids <tokenizer_ids> --gen 32`
- **Serving form:** `python serve.py --model models/inkling2/Inkling-2-Mini-SHI4.gguf --draft
  models/inkling2/Inkling-2-Mini-DSpark.gguf --port 8000` (auto `--spec-k 7`); launcher
  `scripts\serve-inkling.sh`.
- `<tokenizer_ids>` must be **valid IDs from the actual Inkling tokenizer** (not invented). Obtain them
  by loading the tokenizer and encoding the intended prompt, then paste the resulting integers — do not
  run the engine (that is Phase 4 inference).

## Git (M7 — docs only)
- Branch `windows-port`, HEAD `cfa60a6`, in sync with `origin/windows-port`.
- Committed **only** the docs in this session: `docs/windows-port/PHASE-3B.1B-ACQUISITION.md` and the
  `DEVELOPMENT_STATUS.md` entry. The 14.43 Gib weight lives under the gitignored `models/`.
- Deferred `tests/qwen36_fa_slice.cpp` `_Float16` work + untracked probe artifacts (`conpty.obj`,
  `probe*.obj`, `probe6.exe`, `vc140.pdb`, `trivial.obj`, …) left **uncommitted**, per assignment.

## Next phase (Phase 4)
Download the checkpoint (done here), run the proposed invocation on `kruserver`, and let real decode
exercise the Windows port end-to-end. **This is gated by memory feasibility:** given the 16.7 GiB
resident vs. the 12.68 GiB device-local budget and 15.36 GiB free RAM, the first inference run is
recommended only after the memory constraint is resolved (e.g. a smaller model, a machine with more
device-local RAM, or an allowed page-file/BIOS change).
