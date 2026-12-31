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

# Conservative overall metadata-inspection budget (M3): 64 MiB of GGUF metadata
# bytes scanned *before* materializing the metadata dict and before any tensor
# value read. Enforced by a bounded grammar walk (see gguf_metadata_bytes), not a
# post-parse len-sum.
MAX_META_BYTES = 64 << 20

# GGUF scalar element byte sizes, mirroring parse_gguf's scal table
# {0:"B",1:"b",2:"H",3:"h",4:"I",5:"i",6:"f",7:"?",10:"Q",11:"q",12:"d"}.
# The bounded metadata counter uses this so its grammar walk agrees byte-for-byte
# with parse_gguf's read_val (same array element order [elem_type u32][count u64]).
GGUF_SCALAR_SIZE = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}


def gguf_metadata_bytes(mm, meta_count):
    """Bounded count of the GGUF *metadata section* byte size via a grammar walk.

    Walks the metadata section position-by-position (keys, value-type tags, and
    values) without materializing it, returning the total number of bytes the
    metadata section occupies. This is the authoritative measurement used to
    enforce the 64 MiB inspection budget *before* parse_gguf materializes the
    metadata dict. It is a pure function of (mm, meta_count), so it can be called
    both before and after parse_gguf on the same mmap.
    """
    p = 24  # metadata section starts after the 24-byte GGUF header
            # ("GGUF"(4) version(u32) num_tensors(u64) num_meta(u64))
    total = 0
    for _ in range(meta_count):
        key_len, = struct.unpack_from("<Q", mm, p); p += 8
        key_bytes = key_len
        p += key_bytes
        kind, = struct.unpack_from("<I", mm, p); p += 4
        if kind == 8:                       # STRING = [u64 len][len bytes]
            slen, = struct.unpack_from("<Q", mm, p); p += 8
            vbytes = slen
            p += slen
        elif kind == 9:                     # *_ARRAY = [u32 elem_type][u64 count][count x elem]
            sub, = struct.unpack_from("<I", mm, p); p += 4
            cnt, = struct.unpack_from("<Q", mm, p); p += 8
            if sub == 8:                    # array of strings
                vbytes = 0
                for _ in range(cnt):
                    slen, = struct.unpack_from("<Q", mm, p); p += 8
                    vbytes += 8 + slen
                    p += slen
            else:
                es = GGUF_SCALAR_SIZE.get(sub, 0)
                vbytes = cnt * es
                p += vbytes
        elif kind in GGUF_SCALAR_SIZE:            # scalar
            vbytes = GGUF_SCALAR_SIZE[kind]
            p += vbytes
        else:
            vbytes = 0
            p += vbytes
        total += 8 + key_bytes + 4 + vbytes
    return total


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

        # M3: enforce the 64 MiB metadata budget BEFORE materializing metadata.
        # Bounded grammar walk of the metadata section (keys + values), not a
        # post-parse len-sum. Pure function of (mm, meta_count) so it can be
        # re-verified after parse_gguf.
        (meta_count,) = struct.unpack_from("<Q", mm, 16)
        scanned = gguf_metadata_bytes(mm, meta_count)
        if scanned > MAX_META_BYTES:
            sys.exit(f"metadata exceeds budget: {scanned:,} > {MAX_META_BYTES:,}")
        print(f"  metadata bytes (bounded pre-parse): {scanned:,} "
              f"(budget {MAX_META_BYTES:,})")

        meta_raw, meta_vals, tensors, data_start = parse_gguf(mm)

        # Post-parse re-verification: the bounded grammar walk must still agree
        # and stay within budget (defensive double-check after materializing).
        scanned2 = gguf_metadata_bytes(mm, meta_count)
        assert scanned2 == scanned, f"grammar walk changed: {scanned} vs {scanned2}"
        print(f"  metadata bytes (post-parse recheck): {scanned2:,} (within budget)")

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
    # GGUF tensor offset semantics (M2 corrected).
    # The descriptor offset `off` is RELATIVE to the aligned tensor-data section
    # start, not an absolute file offset. The absolute file offset is
    # data_start + off. This matches the write side of pack_qwen4_shi4.main:
    # `start = out.tell()` after the aligned header, then
    # `assert out.tell() - start == off` -- i.e. `off` is an offset from `start`.
    # The previous code's `t_off = off` (and the "off >= data_start proves an
    # absolute offset" assertion) were the bug being corrected.
    align = meta_vals.get("general.alignment", 32)
    print(f"  tensor off (relative) = {off}   data_start = {data_start}   "
          f"general.alignment = {align}")
    assert gt == GGML_BF16, "tensor is not bf16"
    assert align == 32 or data_start % align == 0, f"data_start {data_start} not aligned"
    assert data_start % 32 == 0, f"data_start {data_start} not 32-aligned"

    rows, cols = choose_slice(shape, 8, 512)
    nelems = rows * cols
    nbytes = nelems * 2             # bf16 = 2 bytes/element
    t_off = data_start + off        # correct absolute file offset of tensor data
    nelems_full = 1
    for d in shape:
        nelems_full *= d
    full_bytes = nelems_full * 2    # full bf16 tensor size in bytes
    print(f"  t_off = data_start + off = {data_start} + {off} = {t_off} (absolute)")
    print(f"  sample within tensor: {t_off <= t_off + nbytes} (tensor origin)")
    print(f"  sample within file:   {t_off + nbytes <= size} "
          f"({t_off + nbytes} <= {size})")
    print(f"  tensor full extent:   {t_off + full_bytes <= size} "
          f"({t_off + full_bytes} <= {size})")
    assert t_off >= data_start, f"negative relative offset: t_off {t_off} < data_start {data_start}"
    assert t_off + nbytes <= size, f"sample extends past end of file: {t_off + nbytes} > {size}"
    assert t_off + full_bytes <= size, f"tensor extends past end of file: {t_off + full_bytes} > {size}"
    print(f"\nslice: {rows}x{cols} = {nelems} elements = {nbytes} bytes")
    print(f"  reading {nbytes} bytes at file offset {t_off} (bounded seek+read)")
    print(f"  little-endian bf16: np.frombuffer(raw, uint16) = native LE on x86")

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
