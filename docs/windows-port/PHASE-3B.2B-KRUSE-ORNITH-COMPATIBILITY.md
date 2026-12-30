# Phase 3B.2B — Kruse Ornith 1.5 35B A3B Compatibility (Native Engine; Evidence-Based Incompatibility)

> Bounded assessment: determine whether the local Windows **Kruse Ornith 1.5 35B A3B** LM Studio
> GGUF artifact can be loaded by the native Shifter engine. This is a **read-only, evidence-based**
> assessment (not a benchmark, not a benchmark of success). A documented *incompatibility* is the
> correct outcome here. **No** model was downloaded or duplicated, **no** system config
> (BIOS/page-file/driver/Windows services) was changed, **no** full model was loaded into memory.
> Deferred `tests/qwen36_fa_slice.cpp` and untracked probe artifacts (`*.obj`, `probe6.exe`,
> `vc140.pdb`) were left untouched.

## Assignment (bounded)
1. **Read-only metadata inspection only** of the LM Studio GGUF — never load the full model into
   memory. The GGUF v3 header (arch + quantization) is recoverable from the metadata block alone.
2. **One bounded native inference test**, if the model is compatible.
3. **Document the gaps** empirically (metadata gate + runtime gate) when incompatible.
4. **Commit docs only**; keep weights outside Git; preserve deferred work.

## Verified upstream artifact (M3 — metadata only; no model loaded)
| Field | Value |
|---|---|
| Artifact | `Ornith-1.5-35B-A3B-Kruse-IQ2-Q2K-Mixed-v1.gguf` |
| Path | `C:\Users\kruse\.lmstudio\models\kruse\Ornith-1.5-35B-A3B-Kruse-GGUF\` |
| Size | **12237510912 bytes** (verified exact on disk; 11.40 GiB) |
| GGUF version | **v3** (major/minor = 3/3) |
| Architecture | **`qwen35moe`**, namespace `qwen35moe.*` |
| Quantization | **IQ2 / Q2K Mixed** (not SHI4) |
| Tensors (`nTensor`) | **753** |
| KV entries (`nKV`) | **49** |
| `shifter.*` keys | **none** (no `shifter.schema`, no `shifter.profile`) |
| Engine-accepted arch | the GGUF-only expert loader is **`qwen4exp` only** |

The model is a plain **llama.cpp** GGUF: `general.architecture="qwen35moe"`, quantization
`IQ2/Q2K Mixed`. It carries **no** `shifter.*` profile/schema keys, and its architecture is
`qwen35moe` — **not** the `qwen4exp` architecture the native engine's GGUF-only expert loader
accepts, and **not** the SHI4 shader format (`inkling2_loop_text`) the in-box Shifter checkpoints use.

## Runtime gate — the decisive empirical finding (M5)
One bounded native invocation, `build\engine.exe --model <artifact> --ids 760` (placeholder ids):

```
>>> Checkpoint ctor path=C:\Users\kruse\.lmstudio\models\kruse\Ornith-1.5-35B-A3B-Kruse-GGUF\Ornith-1.5-35B-A3B-Kruse-IQ2-Q2K-Mixed-v1.gguf
>>> is_llama_gguf ENTER path=C:\Users\kruse\.lmstudio\models\kruse\Ornith-1.5-35B-A3B-Kruse-GGUF\Ornith-1.5-35B-A3B-Kruse-IQ2-Q2K-Mixed-v1.gguf
error: unsupported Shifter profile '' / schema ''
Exit code: 1
```

The full runtime chain, pinned by debug instrumentation (later reverted to committed source):

1. `Checkpoint` ctor prints the path and dispatches to `is_llama_gguf`.
2. `is_llama_gguf` **ENTER** prints → the function is entered.
3. `::open(path, O_RDONLY)` succeeds (`fd >= 0`).
4. `fstat(fd, &sb)` returns **-1** with `st_size == 0` on this Windows setup, so the function
   returns `false` at `src\exl3_loader.cpp:1465`
   (`if (fstat(fd, &sb) != 0 || sb.st_size < 24) { ::close(fd); return false; }`) **before** any
   GGUF parsing runs. (This is why the "Magic", "past try/catch", loop, and `magic_ok` debug
   markers never emitted even when compiled into the binary.)
5. Because `is_llama_gguf` returned `false`, the `Checkpoint` dispatch runs `parse_header`
   (not `load_llama_gguf`), which reports `unsupported Shifter profile '' / schema ''` → **exit 1**.
6. `main.cpp:607` catch is never hit — a thrown `MappedFile`/`std::exception` would have printed
   `error: %s`; the observed message confirms `is_llama_gguf` returned `false` (did **not** throw).

## Two independent gates that reject the model
The incompatibility is **not** a single bug — there are two independent gates:

1. **Platform-shim gate (the actual first blocker).** `is_llama_gguf` returns `false` at
   `exl3_loader.cpp:1465` because the genuine CRT `fstat` returns `-1` (`st_size == 0`) for the
   HANDLE-backed fd on this Windows setup. This is a genuine **Windows port limitation**: the shim
   opens the file but does not resolve the size for this fd, so the GGUF path is never entered.
   Even the `general.architecture`/quantization facts are therefore *never observed* by the native
   engine — they were recovered separately by a **read-only** GGUF-v3 header parser
   (`gguf_trace.py`), not by loading the model.
2. **Architecture gate (the would-be next blocker).** Even if the `fstat` shim worked, the model
   would still be rejected. The GGUF-only expert loader (`gguf_config`) hard-rejects any architecture
   other than `qwen4exp`:
   ```cpp
   // src\exl3_loader.cpp:2033
   auto arch = ggufKvStr_.count("general.architecture") ? ggufKvStr_.at("general.architecture") : std::string();
   if (arch != "qwen4exp") throw Error("GGUF architecture '" + arch + "' is not supported (qwen4exp only)");
   ```
   The Kruse Ornith model's `general.architecture = "qwen35moe"` fails this check. The engine's
   GGUF-only expert path is gated to **`qwen4exp`** only.

**Conclusion:** the Kruse Ornith 1.5 35B A3B is **not compatible** with the native Shifter engine.
It is a plain llama.cpp GGUF (`qwen35moe`, `IQ2/Q2K Mixed`) — neither the SHI4 shader format of the
in-box Shifter checkpoints nor the `qwen4exp` GGUF expert path the engine's GGUF-only loader
accepts. The `fstat` shim is the empirical first rejection; the `qwen4exp`-only architecture gate is
the decisive incompatibility that would reject the model even if parsing were reached.

## Constraints respected (M7)
- Read-only metadata inspection only; the full model was **never** loaded into memory.
- No model downloaded or duplicated; **no** BIOS/page-file/driver/Windows-service change.
- Deferred `tests/qwen36_fa_slice.cpp` + untracked probe artifacts left untouched.
- This session commits **only** docs.

## Git (M7)
- Branch `windows-port`, HEAD `87939fb`, in sync with `origin/windows-port`.
- Committed **only** the two docs this session:
  `docs/windows-port/PHASE-3B.2B-KRUSE-ORNITH-COMPATIBILITY.md` and the
  `DEVELOPMENT_STATUS.md` entry. The 11.40 GiB weight lives under the gitignored LM Studio path
  (outside Git).
- Deferred `tests/qwen36_fa_slice.cpp` + untracked probe artifacts (`conpty.obj`, `min_test.obj`,
  `probe*.obj`, `probe6.exe`, `vc140.pdb`, `trivial.obj`, …) left **uncommitted**, per assignment.

## Remaining scope
The Kruse Ornith model is out of scope for the native engine. Genuine native inference would require
**both** gates to be resolved: a working `fstat` shim for the HANDLE-backed fd **and** a GGUF expert
loader that accepts a `qwen35moe` architecture (or a model that is actually `qwen4exp` / SHI4).
Neither is in scope here; the finding is a documented incompatibility, not a manufactured success.
