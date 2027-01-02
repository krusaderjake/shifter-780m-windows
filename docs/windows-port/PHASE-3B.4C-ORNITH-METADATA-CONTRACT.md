# Phase 3B.4C — Kruse Ornith 1.5 35B A3B `qwen35moe` GGUF **authoritative metadata contract** (read-only)

> Bounded, **read-only** technical discovery. Extracted the authoritative metadata + tensor-
> descriptor contract from the actual LM Studio Ornith checkpoint, and resolved the 40-vs-24
> layer-count discrepancy **without deriving from source defaults** — from the GGUF metadata and
> the tensor descriptors themselves. **No** model loaded, **no** weight/tensor values read, **no**
> conversion, download, compile, or GPU. Scope ends at the contract for the architect; no
> architectural or loader decisions are taken here.

## 1. Checkpoint identity (authoritative target)

| Field | Value |
|---|---|
| Path | `C:\Users\kruse\.lmstudio\models\kruse\Ornith-1.5-35B-A3B-Kruse-GGUF\Ornith-1.5-35B-A3B-Kruse-IQ2-Q2K-Mixed-v1.gguf` |
| Size | 12 237 510 912 bytes (11.40 GiB) |
| GGUF header | v3 |
| `general.architecture` | `qwen35moe` (namespace `qwen35moe.*`) |
| Quant | IQ2 / Q2K Mixed |
| Tensors | 753, `data_start` = 11 003 648 |
| Vocab | 248 320 (`token_embd`/`output.weight` dim) |
| bf16 shards (separate rep) | `Ornith-1.5-35B-A3B-bf16-00001-of-00002.gguf` (37.02 GiB), `…-00002-of-00002.gguf` (29.16 GiB) — identical `qwen35moe` metadata |

The IQ2/Q2K Mixed (11.40 GiB) is the load target; the bf16 shards are a separate, larger
representation of the same architecture.

## 2. Full metadata contract (`qwen35moe.*` + tokenizer ids)

| Key | Value |
|---|---|
| `attention.head_count` | 16 |
| `attention.head_count_kv` | 2 |
| `attention.key_length` | 256 |
| `attention.value_length` | 256 |
| `attention.layer_norm_rms_epsilon` | 1e-7 |
| `block_count` | **41** |
| `context_length` | 262 144 |
| `embedding_length` | 2048 |
| `expert_count` | 256 |
| `expert_feed_forward_length` | 512 |
| `expert_shared_feed_forward_length` | 512 |
| `expert_used_count` | 8 |
| `full_attention_interval` | 4 |
| `nextn_predict_layers` | 1 |
| `rope.dimension_count` | 64 |
| `rope.dimension_sections` | [11, 11, 10, 0] |
| `rope.freq_base` | 1e7 |
| `ssm.conv_kernel` | 4 |
| `ssm.group_count` | 16 |
| `ssm.inner_size` | 4096 |
| `ssm.state_size` | 128 |
| `ssm.time_step_rank` | 32 |
| `tokenizer.ggml.bos_token_id` | 248044 |
| `tokenizer.ggml.eos_token_id` | 248046 |
| `tokenizer.ggml.padding_token_id` | 248044 |
| `tokenizer.ggml.pre` | qwen35 |
| `tokenizer.ggml.model` | gpt2 |

## 3. Tensor-family inventory (from tensor **descriptors**; values never read)

Distinct `blk.N` layer indices: **41**, contiguous, **0..40** (so the trunk is 0..39 and
`blk.40` is the nextn/MTP block). Suffix-pattern counts:

| Pattern | Count | Meaning |
|---|---|---|
| `attn_norm`, `post_attention_norm`, `ffn_down_exps`, `ffn_up_exps`, `ffn_gate_exps`, `ffn_down_shexp`, `ffn_up_shexp`, `ffn_gate_shexp`, `ffn_gate_inp`, `ffn_gate_inp_shexp` | 41 each | per-layer tensors, all 41 blocks |
| `attn_gate`, `attn_qkv`, `ssm_a`, `ssm_alpha`, `ssm_beta`, `ssm_conv1d`, `ssm_dt.bias`, `ssm_norm`, `ssm_out` | 30 each | GDN / linear-attention tensors (present on 30 layers) |
| `attn_k`, `attn_k_norm`, `attn_output`, `attn_q`, `attn_q_norm`, `attn_v` | 11 each | standard attention tensors |
| `token_embd`, `output`, `output_norm` | 1 each | global embedding / output projection / final norm |
| `nextn.eh_proj`, `nextn.enorm`, `nextn.hnorm`, `nextn.shared_head_norm` | 1 each | nextn/MTP block (`blk.40`) |

Representative descriptors (name → shape, ggml type):

| Family | Name | Shape | ggml type |
|---|---|---|---|
| Embedding | `token_embd.weight` | (2048, 248320, 1, 1) | Q6_K (14) |
| Output projection | `output.weight` | (2048, 248320, 1, 1) | Q8_0 (8) |
| Final norm | `output_norm.weight` | (2048, 1, 1, 1) | F32 (0) |
| Attention norm | `blk.N.attn_norm.weight` | (2048, 1, 1, 1) | F32 (0) |
| Expert (down) | `blk.N.ffn_down_exps.weight` | (512, 2048, 256, 1) | Q2_K (10) |

**Quant distribution (753 tensors):** F32×310, Q6_K×221, Q8_0×42, BF16×60, Q2_K×40,
IQ2_XXS×80. The mixed quantization is the "IQ2/Q2K Mixed" family: scalar/mixed-quant blocks
(`IQ2_XXS`) plus `Q2_K`, `Q6_K`, `Q8_0`, plus a large F32 set (norms, ssm scalars, gating).

## 4. Layer count + full-attention schedule

- **Trunk layers = 40** (`block_count` 41 − `nextn_predict_layers` 1). `blk.40` is the nextn
  MTP block; the trunk is `blk.0..39`.
- **Full-attention schedule:** `full_attention_interval = 4` → layers `L` with `L % 4 == 3`
  are full attention, the rest are GDN linear-attention. That yields **10** full-attn layers
  (3, 7, 11, 15, 19, 23, 27, 31, 35, 39); **30** GDN layers. The engine's `config_from_qwen35moe`
  computes this identically (`k.fullAttention.push_back(L % interval == interval - 1)`).

## 5. Resolution of the 40-vs-24 discrepancy

| Figure | Origin | Verdict |
|---|---|---|
| **40** | `block_count` 41 − `nextn` 1 **and** distinct tensor layer indices 0..39 (41 contiguous `blk.N`, `blk.40` = nextn) | **Authoritative — matches the actual checkpoint** |
| **24** | `Inkling-2-Mini-8GB-32K.gguf` (`inkling2_loop`, `block_count` = 24) — a **different model** | **Not Ornith; irrelevant to the discrepancy** |

The 40 is **not** derived from source defaults: it is confirmed three independent ways —
(GGUF `block_count`/`nextn` metadata, the engine parser's `block_count - nextn` computation,
and the actual tensor-descriptor layer indices). The synthetic 40 used in the earlier
`qwen35moe_meta_config_test` matched the real checkpoint. The "24" belonged to Inkling and was
never an Ornith figure.

## 6. Native `Config` mapping (`src/exl3_loader.cpp` `config_from_qwen35moe`)

Every field reads **directly** from the GGUF `qwen35moe.*` metadata; **no** defaults are used,
**no** field is absent:

| Config field | GGUF key | Value |
|---|---|---|
| `modelType` | — | `qwen35_moe_text` (constant) |
| `layers` | `block_count - nextn` | 40 |
| `hidden` | `embedding_length` | 2048 |
| `heads` | `attention.head_count` | 16 |
| `kvHeads` | `attention.head_count_kv` | 2 |
| `headDim` | `attention.key_length` | 256 |
| `experts` | `expert_count` | 256 |
| `topK` | `expert_used_count` | 8 |
| `expertFf` / `sharedFf` | `expert_feed_forward_length` / `expert_shared_feed_forward_length` | 512 / 512 |
| `eps` | `attention.layer_norm_rms_epsilon` | 1e-7 |
| `rotaryDim` | `rope.dimension_count` | 64 |
| `ropeTheta` | `rope.freq_base` | 1e7 |
| `linKeyHeads` | `ssm.group_count` | 16 |
| `linValueHeads` | `ssm.time_step_rank` | 32 |
| `linValueDim` | `ssm.inner_size / linValueHeads` | 128 |
| `convKernel` | `ssm.conv_kernel` | 4 |
| `fullAttention` | `full_attention_interval` | 10/40 true (interval-4) |
| `vocab` | arg | 248320 |

## 7. Parser gaps (metadata fields not mapped to a `Config` field)

The contract carries several keys that the parser does **not** project — not because they are
missing, but because the native `Config` has no slot:

- `context_length` (262144) — sequence budget; no native field.
- `attention.value_length` (256) — mirrors `key_length`; not read separately.
- `rope.dimension_sections` [11, 11, 10, 0] — rope sub-section partition; not read.
- `general.*` (name, license, sampling temp/top_k/top_p) — model/protocol metadata.
- `quantize.*` (imatrix dataset/file/counts) — quantization provenance.
- `tokenizer.*` (chat template, `pre=qwen35`, vocab tokens, `token_type`) — out of scope
  (this discovery never loads a tokenizer).

None of these are *parser-missing keys* (the parser would throw on an absent required key);
they are simply unmapped fields. No required field is absent — all 17 `Config` fields populate
from present metadata.

## 8. Verification commands & git state

- **Commands (read-only):**
  - `python scripts\windows\ornith_gguf_meta.py "<checkpoint>"` — header + 21 `qwen35moe.*` keys.
  - `python "C:\Users\kruse\AppData\Local\Temp\ornith_meta_probe.py" "<checkpoint>"` — distinct
    `blk.N` indices, representative descriptors, suffix-pattern inventory, ggml-type distribution.
- **Git:** branch `windows-port`, HEAD `fcfed70`, working tree clean, in sync with
  `origin/windows-port`. No commit/push for this read-only discovery (no source touched).
- **Scratch:** probe script at `C:\Users\kruse\AppData\Local\Temp\ornith_meta_probe.py`.
