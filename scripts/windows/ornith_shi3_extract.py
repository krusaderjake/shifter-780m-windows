"""Bounded extraction + SHI3 quantization of one real Ornith bf16 expert tensor.

Reuses parse_gguf from tools/pack_qwen4_shi4.py: mmap (read-only, page-on-demand)
with a hard cap on metadata bytes scanned. It reads only the GGUF header,
metadata, and tensor *descriptors* (name, shape, type, offset) -- never tensor
values. Reads a single small slice of one bf16 expert-weight tensor via its
verified file offset, converts bf16 -> f32, quantizes with the genuine Shifter
Quant SHI3 encoder, dequantizes, and reports relative RMS + cosine similarity.

Usage:
    python scripts\windows\ornith_shi3_extract.py SHARD.gguf

Strictly avoids whole-shard reads: no open(...).read(), no Path.read_bytes(),
no full-shard memory-mapping-to-bytes, no NumPy loads of whole shards.
"""
import mmap
import json
import os
import struct
import sys

import numpy as np

import shifter_quant as sq

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "tools"))
from pack_qwen4_shi4 import GGML_BF16, parse_gguf  # noqa: F402

MAX_META_BYTES = 64 << 20  # conservative overall metadata-inspection budget.


def bf16_to_f32(b):
    """Convert a uint16 bf16 bit-pattern array to float32.

    bf16 -> f32 is an exact projection: the 16-bit pattern is the top 16 bits of
    the f32. Shift left 16 bits and reinterpret. Verified against 1.0/3.0/0.5/-4.0.
    """
    x = b.astype(np.uint32)
    return (x << 16).view(np.float32)


def choose_slice(shape, rows=8, cols=512):
    dims = list(reversed(shape))        # GGUF shape == reversed python rows/cols
    if len(dims) < 2 or dims[0] < rows or dims[1] < cols:
        raise ValueError(f"tensor {shape} too small for {rows}x{cols} slice")
    return rows, cols


def main():
    shard = sys.argv[1]
    print(f"inspecting {os.path.basename(shard)} (bounded)")

    with open(shard, "rb") as f:
        size = os.fstat(f.fileno()).st_size
        print(f"  shard file size = {size:,} bytes  (not read)")
        mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
        meta_raw, meta_vals, tensors, data_start = parse_gguf(mm)

        scanned = sum(len(v) for _, v in meta_raw.items()
                      if hasattr(v, "__len__") and not isinstance(v, (str, tuple)))
        if scanned > MAX_META_BYTES:
            sys.exit(f"metadata exceeds budget: {scanned:,} > {MAX_META_BYTES:,}")
        print(f"  metadata bytes scanned: {scanned:,} (budget {MAX_META_BYTES:,})")

    print("\nmodel metadata (subset):")
    for k in ("general.name", "general.architecture",
              "qwen4exp.expert_count", "general.quant_type"):
        if k in meta_vals:
            print(f"  {k} = {meta_vals[k]!r}")

    by_type = {}
    for (_, gt, _) in tensors.values():
        by_type[gt] = by_type.get(gt, 0) + 1
    print("\ntensor count by ggml type:", {t: c for t, c in sorted(by_type.items())})

    # Locate routed expert-weight tensors: names ending in *_exps.weight.
    expert = {n: v for n, v in tensors.items()
              if n.endswith("_exps.weight") and v[1] == GGML_BF16}
    print(f"\nbf16 expert-weight tensors (_exps.weight): {len(expert)}")
    for name in sorted(expert)[:12]:
        ne, gt, off = expert[name]
        print(f"  {name}  shape={list(reversed(ne))}")

    if not expert:
        # Fall back to any bf16 tensor that looks like a routed expert weight.
        bf16 = {n: v for n, v in tensors.items() if v[1] == GGML_BF16}
        print(f"  (no *_exps.weight found; bf16 total = {len(bf16)})")
        sys.exit("no bf16 expert tensor found")

    # Prefer a routed expert tensor whose per-expert weight matrix is 2D with a
    # 512-column output, so that a contiguous read of `rows*cols` elements from
    # expert 0 yields exactly an `rows x cols` submatrix (rows=8, cols=512).
    #   ffn_down_exps : [num_experts, in, 512]  -> per-expert [in, 512]
    #   ffn_gate_up_exps / ff * : [num_experts, 512, in]  -> not column-contiguous
    selected = None
    for name in expert:
        ne, gt, off = expert[name]
        ps = list(reversed(ne))        # python shape
        if len(ps) >= 3 and ps[0] >= 8 and ps[-1] == 512:
            selected = (name, ne, gt, off, ps)
            break
    if selected is None:
        name, (ne, gt, off) = next(iter(expert.items()))
        selected = (name, ne, gt, off, list(reversed(ne)))
    name, ne, gt, off, shape = selected

    print("\nselected tensor:")
    print(f"  name       = {name}")
    print(f"  GGUF shape = {ne}  (python {shape})")
    print(f"  ggml type  = {gt}  (GGML_BF16={GGML_BF16}, match={gt == GGML_BF16})")
    print(f"  tensor off = {off}   data_start = {data_start}")
    print(f"  off >= data_start: {off >= data_start}  (absolute offset)")
    assert gt == GGML_BF16, "tensor is not bf16"
    assert off >= data_start, f"off {off} < data_start {data_start}; offset semantics unexpected"

    rows, cols = choose_slice(shape, 8, 512)
    nelems = rows * cols
    nbytes = nelems * 2             # bf16 = 2 bytes/element
    t_off = off                     # absolute file offset of tensor data
    print(f"\nslice: {rows}x{cols} = {nelems} elements = {nbytes} bytes")
    print(f"  reading {nbytes} bytes at file offset {t_off} (bounded seek+read)")

    # Read ONLY the slice via a bounded seek + read (<= 1 MiB per read).
    with open(shard, "rb") as f:
        f.seek(t_off)
        raw = f.read(nbytes)
    assert len(raw) == nbytes, f"short read: {len(raw)} != {nbytes}"

    bits = np.frombuffer(raw, dtype=np.uint16)
    w = bf16_to_f32(bits).reshape(rows, cols)
    print(f"  sample stats: min={w.min():.4f} max={w.max():.4f} "
          f"mean={w.mean():.5f} std={w.std():.5f}")

    # SHI3-G8 quantize with the genuine Shifter Quant encoder.
    fmt = sq.Format.shi(3, group=8)
    packed = sq.quantize(w, fmt, rotation=False)
    deq = packed.dequantize()

    relative_rms = (np.linalg.norm(w - deq) / np.linalg.norm(w))
    orig_norm = np.linalg.norm(w)
    dq_norm = np.linalg.norm(deq)
    cs = np.sum(w * deq) / (orig_norm * dq_norm + 1e-30)
    bpw = packed.data.size * 8 / (rows * cols)

    print("\nSHI3-G8 quantization of real Ornith bf16 expert slice:")
    print(f"  codec        = {packed.codec}")
    print(f"  packed bytes = {packed.data.size}")
    print(f"  density      = {bpw:.4f} bits/weight")
    print(f"  relative RMS = {relative_rms:.6f}")
    print(f"  cosine sim   = {cs:.6f}")
    print(f"  dtype sample = {w.dtype}")

    # Determinism: re-quantize identical inputs -> identical packed bytes.
    packed2 = sq.quantize(w, fmt, rotation=False)
    det = np.array_equal(packed.data, packed2.data)
    print(f"  determinism  = {'PASS' if det else 'FAIL'}")

    # Save a small reproducible fixture for the future GPU SHI3 test.
    fixture = {
        "tensor": name, "shape": shape, "nelems": nelems, "bytes_read": nbytes,
        "min": float(w.min()), "max": float(w.max()), "mean": float(w.mean()),
        "std": float(w.std()), "relative_rms": float(relative_rms),
        "cosine": float(cs), "bits_per_weight": float(bpw),
    }
    repo = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
    out = os.path.join(repo, "fixtures", "ornith_shi3_g8_fixture.json")
    with open(out, "w") as jf:
        json.dump(fixture, jf, indent=2)
    print(f"\nfixture written: {out}")

    sys.exit(0 if (relative_rms < 0.5 and cs > 0.99 and det) else 1)


if __name__ == "__main__":
    main()
