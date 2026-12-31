#!/usr/bin/env python3
"""Pack a synthetic GGUF that loads a Model carrying a single SHI3-G8 probe
weight, so tests/shi3_g8_dispatch_test.cpp can exercise the production
Model::probe dispatcher (Phase 3B.3C.2).

  pack_shi3_g8_probe.py OUT.gguf [fixture.json]

Reads the SHI3-G8 verification fixture (packed_bytes, scale.values, scale_in)
and injects them as a probe weight whose core/scale tensors resolve through the
production upload/addr path. A minimal qwen35 config supplies the dummy
per-layer tensors that Model::upload_weights() requires, so Model constructs
cleanly and the SHI3-G8 weight is resident for probe().

The probe weight name "text.shi3g8_probe" is a shared constant between this
packer and the dispatch test. It must NOT contain ".moe.experts." so probe()
treats it as a non-stacked 8x512 matrix (rows = w.n = 8).
"""
import argparse
import base64
import json
import struct
import sys
from pathlib import Path

ALIGN = 32
GGML_BF16 = 30          # dummy weights + scale tensors
GGML_SHI3G8 = 2130837509  # sentinel; reader treats the map codec as authoritative

def put_str(f, s):
    b = s.encode("utf-8")
    f.write(struct.pack("<Q", len(b)))
    f.write(b)

def put_value(f, kind, v):
    scal = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?",
            10: "Q", 11: "q", 12: "d"}
    f.write(struct.pack("<" + scal[kind], v))

def bf16_words(values):
    """Return raw little-endian bf16 byte blob from uint16 words."""
    out = b"".join(struct.pack("<H", int(round(v))) for v in values)
    return out

def build_config(layers):
    # Minimal qwen35 config. Enforced by the kernel-geometry guard in
    # Model::constructor: linKeyDim==128, linValueDim==128, headDim==256,
    # experts==256, hidden%512==0, topK+1<=A8Slots(16).
    return {
        "model_type": "qwen35",
        "hidden_size": 512,
        "num_hidden_layers": layers,
        "vocab_size": 1024,
        "num_attention_heads": 2,
        "num_key_value_heads": 2,
        "head_dim": 256,
        "rms_norm_eps": 1e-06,
        "rope_parameters": {"partial_rotary_factor": 2.0, "rope_theta": 5000000.0},
        "linear_num_key_heads": 128,
        "linear_num_value_heads": 128,
        "linear_key_head_dim": 128,
        "linear_value_head_dim": 128,
        "linear_conv_kernel_dim": 1,
        "num_experts": 256,
        "num_experts_per_tok": 8,
        "moe_intermediate_size": 512,
        "shared_expert_intermediate_size": 512,
        "layer_types": ["full_attention"],
    }

def bf16_tensor(name, shape):
    """A dummy BF16 weight: core tensor == weight name, raw zeros.

    Returns a plan 5-tuple (name, ggmlType, ne, bytes, shape) consistent with
    the SHI3-G8 plan entries, plus the model-map Weight dict.
    """
    n, k = shape
    w = {"codec": "bf16", "name": name, "shape": shape, "core": name}
    plan = (name, GGML_BF16, list(reversed(shape)), n * k * 2, shape)
    return plan, w

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out_gguf")
    ap.add_argument("fixture", default="fixtures/gpu_shi3_g8_verification.json")
    args = ap.parse_args()

    fx = json.load(open(args.fixture))
    core_bytes = base64.b64decode(fx["packed_bytes"])
    so_words = [int(round(x)) for x in fx["scale"]["values"]]   # 8 output-scale words
    si_words = [int(round(x)) for x in fx["scale_in"][0]]       # 512 input-scale words

    # Probe weight core/scale tensor names (shared constant with the dispatch test).
    PW = "text.shi3g8_probe"
    pw_core = PW + ".core"
    pw_si = PW + ".input_scale"
    pw_so = PW + ".output_scale"

    layers = 1
    cfg = build_config(layers)

    # Dummy per-layer BF16 tensors that Model::upload_weights() requires.
    dummy = {
        "text.final_norm": (1, 512),
        "text.output_head": (1024, 512),
        "text.layers.0.input_norm": (1, 512),
        "text.layers.0.post_attention_norm": (1, 512),
        "text.layers.0.moe.router": (256, 512),
        "text.layers.0.moe.experts.0.gate": (256, 512),
        "text.layers.0.moe.experts.0.down": (256, 512),
        "text.layers.0.moe.shared.gate": (512, 512),
        "text.layers.0.moe.shared.down": (512, 512),
        "text.layers.0.attention.query": (512, 512),
        "text.layers.0.attention.output": (512, 512),
        "text.layers.0.attention.query_norm": (1, 512),
        "text.layers.0.attention.key_norm": (1, 512),
    }

    plan = []       # (name, ggmlType, ne, bytes, shape)
    weights = []    # model-map "weights" list
    for wname, shape in dummy.items():
        p, w = bf16_tensor(wname, shape)
        plan.append(p)
        weights.append(w)

    # token_embedding: bf16 (vocab, hidden) core plus separate input/output scale
    # vectors. The non-exl3 Model constructor requires this weight, so the
    # synthetic probe GGUF must yield a cleanly constructible Model. Kept ahead of
    # the probe weight so the probe tensors remain the final (data-written) entries.
    te = "text.token_embedding"
    te_si = te + ".input_scale"
    te_so = te + ".output_scale"
    te_vocab = cfg["vocab_size"]
    te_hidden = cfg["hidden_size"]
    plan.append((te, GGML_BF16, list(reversed([te_hidden, te_vocab])), te_vocab * te_hidden * 2, [te_vocab, te_hidden]))
    plan.append((te_si, GGML_BF16, list(reversed([1, te_hidden])), te_hidden * 2, [1, te_hidden]))
    plan.append((te_so, GGML_BF16, list(reversed([te_vocab, 1])), te_vocab * 2, [te_vocab, 1]))
    weights.append({"codec": "bf16", "name": te, "shape": [te_vocab, te_hidden], "core": te,
                    "input_scale": te_si, "output_scale": te_so})

    # SHI3-G8 probe weight: raw F32 decode + dot product (no input quantization).
    shi3g8_w = {
        "codec": "shi3-g8-a3s0-d0-s-raw-v1",
        "name": PW,
        "shape": [8, 512],
        "core": pw_core,
        "input_scale": pw_si,
        "output_scale": pw_so,
        "input_scale_segments": [],
        "quantization": {
            "bits": 3, "group": 8, "shift_bits": 0, "drop_lsb_bits": 0,
            "saturation": "none", "base_signed": True,
            "correction": "unsigned_append", "transform": "raw",
        },
    }
    plan.append((pw_core, GGML_SHI3G8, [512, 8], len(core_bytes), [8, 512]))
    plan.append((pw_si, GGML_BF16, [512, 1], len(si_words) * 2, [1, 512]))
    plan.append((pw_so, GGML_BF16, [8, 1], len(so_words) * 2, [8, 1]))
    weights.append(shi3g8_w)

    # Gate/down dummy weights need input-scale segments covering every expert
    # (expert_scale_rows requires each expert mapped). One segment [0, n) does it.
    for wname, shape in dummy.items():
        if wname.endswith(".moe.experts.0.gate") or wname.endswith(".moe.experts.0.down"):
            n = shape[0]
            for w in weights:
                if w["name"] == wname:
                    w["input_scale_segments"] = [{"begin": 0, "end": n, "scale_index": 0}]

    storage, offset, entries = [], 0, []
    for mname, gt, ne, sz, shape in plan:
        entries.append((mname, gt, ne, offset))
        storage.append({"name": mname, "offset": offset, "bytes": sz, "shape": shape, "type": gt})
        offset += (sz + ALIGN - 1) // ALIGN * ALIGN

    model_map = {
        "contract": {"format_version": "ggml-qwen35-mapped-0.1", "execution_profile": "protected-a8"},
        "preset": "SHI3-G8 probe (synthetic)",
        "provenance": {"source": "tools/pack_shi3_g8_probe.py", "fixture": args.fixture},
        "model_components": {"text": {"config": cfg}},
        "weights": weights,
        "parameters": {},
        "storage": storage,
    }

    meta = {
        "shifter.schema": (8, "shifter-ggml-0.1"),
        "shifter.profile": (8, "qwen35-mapped-sq"),
        "shifter.model_map": (8, json.dumps(model_map, separators=(",", ":"))),
    }

    out = Path(args.out_gguf)
    with open(out, "wb") as f:
        f.write(b"GGUF")
        f.write(struct.pack("<IQQ", 3, len(entries), len(meta)))
        for k, (kind, v) in meta.items():
            put_str(f, k)
            f.write(struct.pack("<I", kind))
            if kind == 8:
                put_str(f, v)
            else:
                put_value(f, kind, v)
        for mname, gt, ne, off in entries:
            put_str(f, mname)
            f.write(struct.pack("<I", len(ne)))
            f.write(struct.pack(f"<{len(ne)}Q", *ne))
            f.write(struct.pack("<IQ", gt, off))
        pad = (-f.tell()) % ALIGN
        f.write(b"\x00" * pad)
        start = f.tell()
        for idx, (mname, gt, ne, off) in enumerate(entries):
            assert f.tell() - start == off, mname
            if mname == pw_core:
                f.write(core_bytes)
            elif mname == pw_si:
                f.write(bf16_words(si_words))
            elif mname == pw_so:
                f.write(bf16_words(so_words))
            # otherwise: dummy BF16 tensor = raw zeros (size taken from storage)
            if idx + 1 < len(entries):
                next_off = entries[idx + 1][3]
                f.write(b"\x00" * (next_off - (f.tell() - start)))
    print(f"wrote {out}: {len(entries)} tensors, {offset} data bytes", file=sys.stderr)

if __name__ == "__main__":
    main()
