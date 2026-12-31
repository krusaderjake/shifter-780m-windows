#!/usr/bin/env python3
"""Generate a self-contained synthetic SHI3-G8 GPU-verification fixture.

Produces a committed fixture that lets a *GPU* SHI3-G8 dequant + matvec kernel be
verified against a CPU reference WITHOUT the 39 GiB Ornith shard. The packed bytes,
scale, ref_dequant, input_vec, and cpu_matvec all come from one deterministic
synthetic bf16 matrix (same shape/codec as the real
``blk.0.ffn_down_exps.weight`` expert slice), so no real-model data is committed.

Run:  python scripts\\windows\\gpu_shi3_verify_fixture.py
Writes: fixtures\\gpu_shi3_g8_verification.json
"""
import base64
import json
import os
import sys

import numpy as np

import shifter_quant as sq

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "tools"))
from pack_qwen4_shi4 import GGML_BF16  # noqa: F401  (marker; not used numerically)

# Real reference target this synthetic sample mirrors (shape + codec only).
TENSOR = "blk.0.ffn_down_exps.weight"
SHARD_ID = "00001"
# Corrected absolute offset = data_start + off from the extractor (M2). The
# packed bytes below are SYNTHETIC; these two fields document the real tensor.
OFFSET = 10969632 + 1084629760        # 1095599392
ROWS, COLS = 8, 512                    # per-expert [in, 512] submatrix

SEED = 0x5ED7A1C3


def main():
    rng = np.random.default_rng(SEED)

    # Synthetic bf16-precision matrix, scaled like the real expert slice
    # (real Ornith sample std ~= 0.0065). bf16 round trips at this scale.
    w = (rng.standard_normal((ROWS, COLS)) * 0.0065).astype(np.float32)

    fmt = sq.Format.shi(3, group=8)
    packed = sq.quantize(w, fmt, rotation=False)
    deq = packed.dequantize().astype(np.float32)

    packed_bytes = bytes(packed.data)
    b64 = base64.b64encode(packed_bytes).decode("ascii")
    bpw = packed.data.size * 8 / (ROWS * COLS)

    # scale/correction: genuine Shifter Quant row scales (scale_out) + the
    # internal matrix the codec used to build the groups.
    scale_out = [float(x) for x in packed.scale_out]
    scale_in = np.asarray(packed.scale_in).astype(np.float32)

    # Deterministic input vector (same length as the matvec's contraction dim).
    inv = rng.standard_normal(COLS).astype(np.float32)
    cpu_matvec = (deq @ inv).astype(np.float32)

    fixture = {
        "schema": "shi3-g8-gpu-verification/1",
        "synthetic": True,
        "note": ("Synthetic bf16 sample matching the real "
                 f"{TENSOR} shape/codec; no real-model bytes committed."),
        "tensor": TENSOR,
        "shard_id": SHARD_ID,
        "offset": OFFSET,
        "ggml_type": GGML_BF16,
        "dims": [ROWS, COLS],
        "nelems": ROWS * COLS,
        "bits_read": (ROWS * COLS * 2),
        "descriptor": packed.codec,
        "transform": {
            "rotation": "none",          # quantize(rotation=False); a3 bits only
            "bits": 3,
            "group": 8,
            "group_signed": 1,
            "shift_bits": 0,
            "density": bpw,
        },
        "packed_bytes": b64,
        "packed_size": packed.data.size,
        "bits_per_weight": bpw,
        "scale": {"kind": "scale_out", "values": scale_out},
        "scale_in": scale_in.tolist(),
        "segments": [tuple(s) for s in packed.segments],
        "ref_dequant": deq.tolist(),
        "input_vec": inv.tolist(),
        "cpu_matvec": cpu_matvec.tolist(),
        "check": {
            "cpu_matvec_len": len(cpu_matvec),
            "input_vec_len": len(inv),
            "ref_dequant_shape": [deq.shape[0], deq.shape[1]],
        },
    }

    repo = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
    out = os.path.join(repo, "fixtures", "gpu_shi3_g8_verification.json")
    with open(out, "w") as jf:
        json.dump(fixture, jf, indent=2)
    print(f"fixture written: {out}")
    print(f"  packed_size = {packed.data.size} bytes  "
          f"({packed.data.size * 8 / (ROWS * COLS):.4f} bits/weight)")
    print(f"  scale_out   = {scale_out}")
    print(f"  cpu_matvec[:8] len = {len(cpu_matvec)}")


if __name__ == "__main__":
    main()
