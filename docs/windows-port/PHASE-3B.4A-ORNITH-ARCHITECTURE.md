# Phase 3B.4A — Shifter ↔ Kruse Ornith 1.5 35B A3B (`qwen35moe`) Architecture Compatibility Roadmap

> Bounded, **read-only** assessment. The local Windows **Kruse Ornith 1.5 35B A3B** LM Studio
> GGUF (`qwen35moe`) is mapped against the native Shifter engine's recognized architecture
> (`qwen4_moe_text` / `qwen4exp`) to produce an actionable architecture roadmap. **No** model was
> loaded into memory, **no** weight values read, extracted, hashed, copied, or converted, and
> **no** inference was performed. The documented outcome is a **disqualified architecture**: the
> artifact is structurally incompatible with the native engine's qwen4 kernels by design.

## 1. Objective

Map the precise **architecture compatibility gaps** between the Shifter engine and Ornith's
`qwen35moe` family, producing a tensor/architecture roadmap for native Ornith inference. The
engine recognizes only a single Qwen4 MoE architecture (`qwen4exp` → `qwen4_moe_text`); Ornith is
a distinct family (`qwen35moe`). The task is to *prove the mismatch structurally* — not to assume
`qwen35moe` equals an existing Qwen arch.

**Outcome: Ornith is not supported by the native engine.** The incompatibility is *documented*,
not worked around. We do **not** remove architecture checks to make Ornith appear supported, and we
do **not** assume `qwen35moe` == an existing Qwen architecture.

## 2. Methodology (bounded metadata inspection only)

- **Scope:** GGUF v3 header + tensor *names, shapes, and ggml type ids* only. Never decode weights.
- **Reuse:** the bounded GGUF metadata inspector `scripts/windows/ornith_gguf_meta.py` (untracked).
- **Budget:** per-shard inspection reads only the metadata block; tensors are never materialized.
- **Evidence:** verified on both shards. See §7.

## 3. Engine recognition contract

The engine recognizes a *single* Qwen4 MoE architecture. Recognition is a funnel of three gates;
Ornith is stopped by **all three** (Gates 1 & 2 are GGUF-level; Gate 3 is kernel-geometry-level).

| Gate | Location | Decision | Ornith |
|---|---|---|---|
| **1** | `src/exl3_loader.cpp:1461` `is_llama_gguf` | `arch && !shifter` | **passes** |
| **2** | `src/exl3_loader.cpp:2032` `gguf_config` | `arch == "qwen4exp"` | **fails** |
| **3** | `src/qwen4.cpp:189` `qwen4_init` | fixed qwen4 kernel geometry | **fails** |

### Gate 1 — `is_llama_gguf` (`exl3_loader.cpp:1461–1505`)

```cpp
return ok && arch && !shifter;      // arch = key "general.architecture" present; shifter = any "shifter.*" key
```

Ornith sets `general.architecture = qwen35moe` and carries **no** `shifter.*` keys → this gate
returns `true`. It is a *necessary-but-not-sufficient* gate: it admits the file as a
"llama.cpp GGUF" but does **not** make it a recognized qwen4 architecture.

### Gate 2 — `gguf_config` (`exl3_loader.cpp:2032–2063`) — the **arch gate**

```cpp
auto arch = ... "general.architecture" ...;
if (arch != "qwen4exp")
    throw Error("GGUF architecture '" + arch + "' is not supported (qwen4exp only)");
```

The `get()` lambda below it requires the **`qwen4exp.`** namespace for *every* field:

```cpp
auto get = [&](const std::string &key) -> ... {
    auto it = ggufKv_.find("qwen4exp." + key);
    if (it == ggufKv_.end() || it->second.empty())
        throw Error("GGUF has no key qwen4exp." + key);   // <-- throws
    return it->second;
};
```

Ornith's keys live in the **`qwen35moe.`** namespace. The `qwen4exp.` prefix is therefore absent
for every field, and the `hyper_connection.count` / `hyper_connection.low_rank` extractions
(`k.hcCount`, `k.hcLowrank`) would throw even if the arch check were bypassed. **This gate fails
and is decisive.**

### Gate 3 — `qwen4_init` geometry gate (`qwen4.cpp:189–194`)

```cpp
if (c.hidden != 2048 || c.hcCount != 4 || c.hcLowrank != 256 || c.headDim != 256 ||
    c.linKeyDim != 128 || c.linValueDim != 128 || c.experts != 256 || c.topK + 1 > A8Slots)
    throw sq::Error("Qwen4 model geometry differs from kernels' assumptions");
```

The qwen4 kernels assume hyper-connection constants (`hcCount == 4`, `hcLowrank == 256`) that
Ornith does not define. `qwen35moe` has no `hyper_connection.*` keys, so the geometry contract is
violated. **This gate fails.**

## 4. The three-gap roadmap

The mismatch is not a single bug but a structural gap across three independent axes:

1. **Namespace gap** — Ornith's `qwen35moe.*` metadata keys vs the engine's required
   `qwen4exp.*` namespace (Gate 2). Every field extraction is key-namespace-bound.
2. **Hyper-connection gap** — qwen4 kernels assume `hyper_connection.count == 4` and
   `hyper_connection.low_rank == 256` (Gate 3). Ornith defines **no** hyper-connection config.
3. **Expert-tensor-naming gap** — the engine loads routed experts from the shifter-mapped
   `text.layers.{L}.moe.experts.0.{gate,up,down}` (see `src/qwen4.cpp:286`, `T4(L)` →
   `text.layers.{L}.`). Ornith uses **plain llama.cpp** expert naming:
   `blk.N.ffn_{down,gate,up}_exps.weight` (BF16, shape `(512, 2048, 256)`, ggml type 30).
   These names are never seen by the engine's expert loader.

## 5. What Ornith **does** have (vs. what qwen4 *requires*)

Ornith is a **GDN recurrent-attention** family, not a full qwen4 stack. It supplies the trunk
coefficient keys the engine can read, but lacks the qwen4 *specific* feature namespaces:

| Ornith `qwen35moe` | Present | qwen4-specific (absent) |
|---|---|---|
| `attention.head_count` = 16, `head_count_kv` = 2 | ✓ | `attention.indexer.*` (QSA/HGLI) |
| `ssm.*` (group_count=16, inner_size=4096, state_size=128, time_step_rank=32, conv_kernel=4) | ✓ | `hyper_connection.*` (HC low-rank) |
| `full_attention_interval` = 4 (GDN recurrent attention) | ✓ | `ple.*` (positional n-gram embeddings) |
| `rope.*` (dim 64, freq_base 1e7) | ✓ | `attention.compress_ratios` |
| `block_count` = 41, `embedding_length` = 2048, `expert_count` = 256, `expert_used_count` = 8 | ✓ | — |

Ornith **lacks** all of: `hyper_connection.*`, `attention.indexer.*`, `ple.*`,
`attention.compress_ratios`. It uses **GDN recurrent attention** (`full_attention_interval=4`,
`ssm.*`) in place of qwen4's full-attention machinery.

## 6. Kernel-level notes (Vulkan, recorded not fixed)

The 780M Vulkan validation *noise* recorded earlier is documented but left unchanged by design —
it is about the **existing** shader, not about Ornith:

- `VUID-RuntimeSpirv-Workgroup-06530` — AMD shared-memory SPIR-V limit (shared size 55296 >
  32768).
- `VUID-RuntimeSpirv-vulkanMemoryModel-06265` — `vulkanMemoryModelDeviceScope` device-scope
  message (`src/vk.cpp:460` enables `vulkanMemoryModel`).

These are driver/spec-acknowledged observations about the current kernels; they neither fail the
dispatch nor imply an Ornith path. The Ornith roadmap requires **no** shader changes, because
Ornith is not dispatched at all.

## 7. Memory feasibility (from `scripts/windows/ornith_mem.py`)

Bounded arithmetic on metadata-derived geometry (no weights resident):

- **Expert tensors:** 123 tensors × 268,435,456 elements each (512 × 2048 × 256).
  - bf16 payload: ~61.50 GiB.
  - SHI3-G8 packed payload: ~13.45 GiB (3.5 bpw, scales separate; exact block arithmetic
    14 bytes / 32-weight block, not 3 bpw).
  - SHI3-G8 scale/decriptor: ~5.38 GiB.
- **Total bf16 checkpoint (2 shards):** ~66.19 GiB (expert weights dominate).
- KV cache: `L × context × heads × head_dim × 4` bytes (sparse paged per engine).

The SHI3-G8 feasibility arithmetic is *self-consistent* and green; it does **not** verify fit
against the 780M device VRAM (~12.7 GiB) or system RAM. It only establishes the packing math.

## 8. Verified metadata inspection (both shards, read-only)

| | Shard 1 (`...00001-of-00002.gguf`) | Shard 2 (`...00002-of-00002.gguf`) |
|---|---|---|
| size | 39,753,383,968 B (37.02 GiB) | 31,313,610,240 B (29.16 GiB) |
| `general.architecture` | `qwen35moe` | `<absent>` |
| tensors | 424 | 329 |
| ggml types | BF16 × 249, F32 × 175 | BF16 × 194, F32 × 135 |
| expert tensors | 23 | 18 |
| expert name/shape | `blk.N.ffn_down_exps.weight` `(512,2048,256)` type=30 | same |

`total inspected bytes: 71,066,994,208 (66.19 GiB)` — matches the memory arithmetic.

The expert tensors confirm the naming gap (§5): `blk.0.ffn_down_exps.weight` `(512, 2048, 256)`,
type 30 (bf16). No tensor contains "embedding"; the token embedding lives in `token_embd.weight`.

## 9. Conclusion

Ornith `qwen35moe` is **structurally incompatible** with the native Shifter engine on three
independent axes — namespace (Gate 2), hyper-connection geometry (Gate 3), and expert-tensor
naming. The `gguf_config` arch gate is the decisive blocker: the engine reads **only** the
`qwen4exp.*` namespace, and Ornith's `qwen35moe.*` keys are not recognized. The engine will throw
`GGUF architecture 'qwen35moe' is not supported (qwen4exp only)`. This is the correct, evidence-based
outcome: an incompatibility is documented, not masked.

The roadmap for a *future* native Ornith path would require: (a) a `qwen35moe` arch gate / codec,
(b) a GDN-attention kernel family (vs. qwen4 full-attention + HC/QSA/PLE), and (c) an expert loader
that reads `blk.N.ffn_*_exps.weight`. All three are currently absent.

## 10. Files

- `docs/windows-port/PHASE-3B.4A-ORNITH-ARCHITECTURE.md` — this document (new commit).
- `scripts/windows/ornith_gguf_meta.py` — bounded metadata inspector (untracked; commit per M7).
- `scripts/windows/ornith_mem.py` — bounded memory-feasibility arithmetic (untracked; commit per M7).

## 11. Safety & scope

- Read-only: no model loaded, no weight reads, no inference, no conversion.
- Do not remove architecture checks to make Ornith appear supported; do not assume `qwen35moe` ==
  an existing Qwen arch.
- Unrelated diagnostic artifacts (build artifacts, `tests/qwen36_fa_slice.cpp`, probe objects)
  left untouched; only this doc + the two bounded scripts are committed.
