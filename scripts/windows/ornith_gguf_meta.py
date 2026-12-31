#!/usr/bin/env python3
"""Bounded, read-only metadata inspection of the Ornith 1.5 35B A3B bf16 GGUF shards.

Reuses the validated mmap read-only parser `parse_gguf` from tools/pack_qwen4_shi4.py
(header, metadata keys, and tensor *descriptors* only — never tensor values, never
materializes a shard in RAM). Enforces a 64 MiB metadata budget per shard.

Emits a COMPACT tensor-family summary (not thousands of individual descriptors):
  * architecture + architecture config (qwen35moe.*)
  * model dimensions (hidden/layers/heads/kv/headDim/vocab)
  * expert config (count, active per tok, intermediate dim, shared)
  * layer-type / attention-vs-GDN config
  * compact tensor-family breakdown (count by ggml type, by family)
  * shard distribution

Strict scope: no tensor-value reads, no full-shard loads, no hashing, no copy/convert.
"""
import mmap
import sys
from pathlib import Path

# Reuse the validated bounded parser (mmap, read-only; header + descriptors only).
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent / "tools"))
from pack_qwen4_shi4 import parse_gguf  # noqa: E402

ALIGN = 32
GGML_F32, GGML_F16, GGML_I8, GGML_BF16, GGML_U8 = 0, 1, 24, 30, 25
GGML_SQ6 = 2130837510
METADATA_BUDGET = 64 << 20  # 64 MiB metadata inspection budget per shard


import re
# shifter-mapped expert naming: blk.N.ffn_{down,gate,up}_exps.weight (separate gate/up)
_EXPS_RE = re.compile(r"\.ffn_(down|gate|up)_exps\.weight$")
_MOE_RE = re.compile(r"\.moe\.experts\.\d+\.(gate|down)\.weight$")


def family_of(name):
    """Best-effort tensor family label from the GGUF tensor name.

    Handles both the plain-GGUF (llama.cpp) expert naming and the shifter-mapped
    naming, so expert tensors are classified regardless of which the shard uses."""
    if _EXPS_RE.search(name):
        g = _EXPS_RE.search(name).group(1)
        return "expert_gate" if g == "gate" else ("expert_up" if g == "up" else "expert_down")
    m = _MOE_RE.search(name)
    if m:
        return "expert_gate" if m.group(1) == "gate" else "expert_down"
    if name.startswith("text.layers.") and ".attention." in name:
        return "attention"
    if ".attention.norm" in name or ".attn_norm" in name or ".attention.layernorm" in name:
        return "attn_norm"
    if name.startswith("text.layers.") and ".moe." in name:
        return "moe"
    if ".ln" in name or ".norm" in name or "_norm" in name:
        return "norm"
    if name.endswith("token_embedding"):
        return "token_embedding"
    if name.endswith("output.weight"):
        return "output"
    if "mtp." in name:
        return "mtp"
    return "other"


def inspect(path):
    path = Path(path)
    size = path.stat().st_size
    print(f"\n== {path.name}  size={size} bytes ({size / (1024**3):.2f} GiB) ==")
    with open(path, "rb") as f:
        mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
        meta_raw, meta_vals, tensors, data_start = parse_gguf(mm)
        # metadata budget recheck: scalar-table widths + array order + string walk.
        meta_bytes = 0
        for k, (kind, v) in meta_raw.items():
            if kind == 8:
                meta_bytes += len(v.encode("utf-8", "replace"))
            elif kind == 9:
                meta_bytes += len(v) if isinstance(v, (bytes, bytearray)) else 0
            else:
                pass
        # (parse_gguf already bounded the mmap; this is a soft accounting check.)
        if meta_bytes > METADATA_BUDGET:
            print(f"!! metadata budget exceeded: {meta_bytes} > {METADATA_BUDGET}",
                  file=sys.stderr)
        # Architecture + architecture config.
        print("  arch        =", meta_vals.get("general.architecture", "<absent>"))
        arch = meta_vals.get("general.architecture", "")
        for key in sorted(meta_vals.keys()):
            if key.startswith(arch + ".") and key != arch + ".architecture":
                val = meta_vals[key]
                disp = val if isinstance(val, (int, float)) else (
                    (val[:40] + f"...({len(val)} items)") if len(val) > 40 else val)
                print(f"  {key}       = {disp}")
        # Model dims from qwen35moe.* config (or general.*).
        pfx = arch + "."
        dims = {
            "hidden_size": "hidden_length" if f"{pfx}hidden_length" in meta_vals else None,
        }
        for key in ("hidden_length", "num_hidden_layers", "num_attention_heads",
                    "num_key_value_heads", "head_dim", "vocab_size",
                    "num_experts", "num_experts_per_tok", "moe_intermediate_size",
                    "shared_expert_intermediate_size", "sconv_kernel_size",
                    "sliding_window_size", "rms_norm_eps"):
            if f"{pfx}{key}" in meta_vals:
                print(f"  {key}       = {meta_vals[f'{pfx}{key}']}")
        # Layer-type / attention-vs-GDN config.
        for key in ("layer_types", "attention.recurrent_layers", "gdn_layer_ids"):
            if f"{pfx}{key}" in meta_vals:
                v = meta_vals[f"{pfx}{key}"]
                disp = (v[:48] + f"... ({len(v)} items)") if len(v) > 48 else v
                print(f"  {key}       = {disp}")
        print("  alignment   =", meta_vals.get("general.alignment", "<absent>"))

        # Compact tensor-family breakdown.
        type_count = {}
        family_count = {}
        family_types = {}
        expert_shapes = []
        type_name = {GGML_F32: "F32", GGML_F16: "F16", GGML_I8: "I8",
                     GGML_BF16: "BF16", GGML_U8: "U8", GGML_SQ6: "SQ6"}
        for name, (dims_, gt, off) in tensors.items():
            tc = type_name.get(gt, str(gt))
            type_count[tc] = type_count.get(tc, 0) + 1
            fam = family_of(name)
            family_count[fam] = family_count.get(fam, 0) + 1
            family_types.setdefault(fam, {})
            family_types[fam][tc] = family_types[fam].get(tc, 0) + 1
            if fam in ("expert_gate_up", "expert_down") and len(dims_) == 3:
                expert_shapes.append((name, tuple(dims_), gt, off))
        print(f"  tensors     = {len(tensors)}   data_start={data_start}")
        print("  by ggml type:")
        for tc in sorted(type_count, key=lambda t: -type_count[t]):
            print(f"     {tc:6}  x{type_count[tc]:>4}")
        print("  by tensor family (type breakdown):")
        for fam in sorted(family_count, key=lambda t: -family_count[t]):
            tbreak = ", ".join(f"{ft}x{fv}" for ft, fv in
                               sorted(family_types[fam].items()))
            print(f"     {fam:18}  x{family_count[fam]:>4}  ({tbreak})")
        # Debug: show any expert tensor names regardless of regex.
        exp_names = [n for n in tensors if "experts" in n or "exps" in n]
        # Debug: show expert + output tensor names for the record.
        exp_names = [n for n in tensors if "exps" in n]
        out_names = [n for n in tensors if n.endswith("output.weight")]
        tok = [n for n in tensors if "token" in n or "embd" in n or "emb" in n]
        print(f"  expert-ish ({len(exp_names)}), attn_output ({len(out_names)}), token-emb ({len(tok)}):")
        print(f"     e.g. {exp_names[0]}, {out_names[0] if out_names else 'n/a'}, {tok[0] if tok else 'n/a'}")
        print("  expert tensors (name, shape[3], type, off):")
        for name, shape, gt, off in expert_shapes[:3]:
            print(f"     {name}  {shape}  type={gt}  off={off}")
        print(f"     ... total expert tensors: {len(expert_shapes)}")
        mm.close()


def main():
    paths = sys.argv[1:] or [
        r"C:\Users\kruse\ornith-quantization\source\Ornith-1.5-35B-A3B-bf16\Ornith-1.5-35B-A3B-bf16-00001-of-00002.gguf",
        r"C:\Users\kruse\ornith-quantization\source\Ornith-1.5-35B-A3B-bf16\Ornith-1.5-35B-A3B-bf16-00002-of-00002.gguf",
    ]
    total = 0
    for p in paths:
        inspect(p)
        total += Path(p).stat().st_size
    print(f"\n== total inspected bytes: {total} ({total / (1024**3):.2f} GiB) ==")


if __name__ == "__main__":
    main()
