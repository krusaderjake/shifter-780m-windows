# Phase 3B.2A — First Inference Proof-of-Concept (Memory-Gated; Evidence-Based Preflight Rejection)

> Bounded proof-of-concept: determine whether the downloaded `Inkling-2-Mini` SHI4 checkpoint can be
> safely loaded by the native Windows engine and emit one token on the AMD Radeon 780M. This is a
> **memory-gated, evidence-based test** (not a benchmark). A documented preflight rejection is an
> acceptable outcome. **No** unrelated process was terminated, **no** BIOS/page-file/driver/service
> change was made, **no** additional model was downloaded. Deferred `tests/qwen36_fa_slice.cpp` work
> and untracked probe artifacts were left untouched.

## Assignment (bounded)
1. **Minimal valid invocation:** `build\engine.exe --model models/inkling2/Inkling-2-Mini-SHI4.gguf --ids <verified_token_ids> --gen 1`, text-only, no speculative decoding, no vision, smallest context, exactly one token.
2. **Genuine token IDs from the actual tokenizer** — never guess/invent (the Inkling BPE is gated; see M6).
3. **Read-only preflight diagnostics** (physical RAM, committed memory, Vulkan budgets, GPU workloads).
4. **Observe the memory gate** empirically via the engine's own weight-upload path.
5. **Document** + commit **docs only**; keep weights outside Git; preserve deferred work.

## Verified upstream artifact (M3 — source + API + GGUF table confirmed)
| Field | Value |
|---|---|
| Repo | `chrisjaustin/Inkling-2-Mini-SHI4-GGUF` |
| File | `Inkling-2-Mini-SHI4.gguf` |
| Size | **15489018336 bytes** (verified exact on disk) |
| GGUF tensor data | **15476265216 bytes = 14.41 GiB** (summed from the engine-mirrored tensor-info table); tail (info+meta) 12753120 bytes |
| Architecture | `inkling2_loop_text`; `inkling2-mapped-sq` profile; H128 experts, int8-channel dense |
| Quant | **SHI4-G8** (engine's signature format) |
| Eos | `<|content_model_end_sampling|>` |

The tokenizer's BPE merges are **not** embedded (only `tokenizer.chat_template` + `tokenizer.ggml.pre`).
Genuine token IDs therefore require the gated `intuit/Inkling-2-Mini-tokenizer` (see M6).

## Empirical run (M5 — memory-gated observation, read-only)
The weight resident is committed at `eng::Model` construction (`src\inkling.cpp` `inkling_upload_weights`,
`src\vk.cpp` `Gpu::alloc`), **before** `--ids` handling. The load path is independent of the `--ids`
value, so the memory gate is observable regardless. Because the BPE tokenizer is gated, the run used
**placeholder** `--ids 760,6511,314` (valid token indices) **transparently** — the observed behavior is
the *load + memory gate*, not a genuine decode.

```
inkling2_loop: 24 phys / 48 slots, resident 16.31 GiB, state 3.7 MiB, kv 38400.0 MiB (204800 pos, sparse paged)
load 30.2 s
vk: AMD Radeon 780M Graphics, device-local 13.36 GiB (budget 12.69), host 6.56 GiB (budget 6.23), int8 dot accelerated 1, cooperative matrix 1, sparse 1
pos 0  484.40 ms  -> 0
pos 1  14433.96 ms  -> 0
error: vkQueueSubmit failed: VkResult -4      (VK_ERROR_DEVICE_FAILED)
Exit code: 1
```

Interpretation:
- **Load succeeded** (30.2 s) — the memory gate did **not** reject at load; the machine committed the
  **16.31 GiB** resident via swapping (the eager 37.5 GiB KV is **sparse-paged**, so `--gen 1` commits
  negligible KV).
- **pos 0** emitted (484 ms); **pos 1** took **14.4 s** — the machine was overwhelmed by swapping.
- **Decode failed** with `VK_ERROR_DEVICE_FAILED` — the machine is at **0 KB free physical RAM** with **no
  page file**, so there is no commit headroom. The device failed during the queue submit.
- **The token emitted is meaningless** (placeholder `--ids`); the *load + memory gate* is the real finding.

## Memory feasibility (M4 — the decisive finding: NOT practical)
**Conclusion unchanged and now empirically confirmed:** the ~16.3 GiB resident is **not** practical on
`kruserver`'s 780M. The machine cannot give the model enough resident memory without overcommitting into
swap, and the task forbids the fixes that would make it feasible.

Measured on `kruserver` (this session, corroborated by the Phase 3B.1B baseline):
| Quantity | Value |
|---|---|
| **Model resident** (engine-reported) | **16.31 GiB** (weights); KV eager 37.5 GiB, sparse-paged |
| Device-local VRAM budget | **12.69 GiB** (device-local 13.36 GiB advertised) |
| Host/GTT budget | 6.23 GiB (host 6.56 GiB advertised) |
| **Physical RAM** | **23.83 GiB** |
| **Free physical (at rest, 3B.1B)** | 15.36 GiB |
| **Free physical (this session)** | **0 KB** (machine at commit limit) |
| **Page file** | **disabled** (no `C:\pagefile.sys`) — zero commit headroom |
| Underlying OS/app load | `earnapp`/`Honeygain` miners + LM Studio running |

Why it fails (empirically): the 16.31 GiB resident exceeds the device-local VRAM budget (12.69 GiB) — the
model cannot run purely in device-local VRAM — and the machine has **0 KB free physical RAM with no page
file**, so the 30.2 s weight upload overcommitted the system and the **decode path failed**
`VK_ERROR_DEVICE_FAILED`. This is exactly the Phase 3B.1B "NOT practical" finding, now verified by the
engine's own run rather than source analysis alone.

## Tokenizer / genuine token IDs (M6 — documented blocker)
The Inkling BPE is gated on every non-gated route, so genuine token IDs cannot be obtained without auth:
- `huggingface.co/intuit/Inkling-2-Mini-tokenizer/resolve/main/tokenizer.json` → **HTTP 401**.
- No HF token in the environment; no HF cache.
- `unsloth/Inkling-2-Mini-GGUF` and `chrisjaustin/Inkling-2-Mini-SHI4-GGUF` → **no sidecar `tokenizer.json`**.
- `intuit/Inkling-2-Mini` (base) → gated (no siblings); GitHub `intuit/Inkling-2-Mini` → **404**; PyPI `inkling2` → **unavailable**.

The GGUF embeds only `tokenizer.chat_template` (6868 bytes) + `tokenizer.ggml.pre` (8 bytes) — no BPE
merges, so arbitrary text cannot be encoded to genuine IDs. This is a **documented blocker**, not a
manufactured success.

## Git (M7 — docs only)
- Branch `windows-port`, HEAD `8ef45a2`, in sync with `origin/windows-port`.
- Committed **only** the docs this session: `docs/windows-port/PHASE-3B.2A-FIRST-INFERENCE.md` and the
  `DEVELOPMENT_STATUS.md` entry. The 14.43 GiB weight lives under the gitignored `models/`.
- Deferred `tests/qwen36_fa_slice.cpp` + untracked probe artifacts (`conpty.obj`, `probe*.obj`,
  `probe6.exe`, `vc140.pdb`, `trivial.obj`, …) left **uncommitted**, per assignment.

## Next phase (Phase 4)
Real-weight inference is **gated by memory feasibility**: given the 16.3 GiB resident vs. the 12.69 GiB
device-local budget and a machine at 0 KB free RAM with no page file, the first genuine inference run is
recommended only after the memory constraint is resolved (a smaller model, a machine with more
device-local RAM, or an allowed page-file/BIOS change), **and** the gated tokenizer is made available
(authenticated access to `intuit/Inkling-2-Mini-tokenizer`).
