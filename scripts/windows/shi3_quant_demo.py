"""SHI3 quantization/dequantization demonstration against the genuine Shifter Quant
CPU backend (yufenghuang/shifter components/shifter-quant, pinned commit).

Exercises the native library through the genuine Python binding (ctypes to
shq_pack/shq_unpack/shq_decode_i8/shq_dequantize_f32) and a direct C-API integer
round-trip. Verifies the genuine SHI3 (zero-shift signed-correction) semantics.

Prerequisite: install the genuine shifter-quant from the pinned upstream commit
    pip install <path-to-shifter-quant>
then run:  python scripts\windows\shi3_quant_demo.py
"""
import ctypes as C
import numpy as np
import shifter_quant as sq
import sys

FAILS = []


def check(label, cond, detail=""):
    status = "PASS" if cond else "FAIL"
    print(f"  [{status}] {label}" + (f" ({detail})" if detail else ""))
    if not cond:
        FAILS.append(label)


def c_api_roundtrip():
    """Direct C API on one full 32-weight block, verifying raw = 8*q + r exactly.

    Per the numerical contract, SHI3 is the zero-shift case: raw = 2^m*q + r
    with m=3. With drop=0 and no clamp, shq_decode returns exactly 8*q + r.
    """
    fmt = sq.Format.shi(3, group=8)
    sel = fmt.selector
    B = sq._binding
    # One block: B = max(32, group) = 32, so rows=1, cols=32 (group=8 -> 4 fields)
    rows, cols = 1, 32
    rng = np.random.default_rng(7)
    # base codes in valid 3-bit signed range [-4, 3]
    q = np.clip(rng.integers(-4, 4, size=(rows, cols)), -4, 3).astype(np.int8)
    # signed 3-bit group corrections [-4, 3], one per group of 8 columns
    r = np.clip(rng.integers(-4, 4, size=(rows, cols // 8)), -4, 3).astype(np.int8)
    sz = C.c_size_t()
    B.check(B.packed_size(sel, rows, cols, C.byref(sz)))
    packed_bytes = np.empty(sz.value, np.uint8)
    dec = np.empty((rows, cols), np.int8)
    B.check(B.pack(sel, rows, cols, B.ptr(q), q.size, B.ptr(r), r.size,
                   B.ptr(packed_bytes), packed_bytes.size))
    B.check(B.decode(sel, rows, cols, B.ptr(packed_bytes), packed_bytes.size,
                     B.ptr(dec), dec.size))
    # Independent oracle: raw = 8*q + broadcast(group field across its 8 columns)
    expected = q * 8 + np.repeat(r, 8, axis=1)
    check("C-API SHI3-G8 decode matches raw = 8q + r exactly",
          np.array_equal(dec, expected),
          f"verified SHI3 zero-shift signed-correction arithmetic")


def main():
    print("Genuine Shifter Quant SHI3 demonstration")
    print(f"  native ABI version: {sq._binding.lib.shq_abi_version()}")

    # 1. Genuine SHI3 group-of-eight descriptor via the parameterized factory.
    fmt = sq.Format.shi(3, group=8)
    info = fmt.info
    print("\n[1] Genuine SHI3-G8 descriptor (parameterized factory):")
    print(f"    name = {fmt.name}")
    print(f"    base_bits={info.base_bits} group_size={info.group_size} "
          f"group_bits={info.group_bits} group_signed={info.group_signed}")
    print(f"    block_elements={info.block_elements} block_bytes={info.block_bytes}")
    check("genuine SHI3 descriptor: base_bits=3", info.base_bits == 3)
    check("genuine SHI3 descriptor: group_size=8", info.group_size == 8)
    check("genuine SHI3 descriptor: signed correction (group_signed=1)",
          info.group_signed == 1)
    check("genuine SHI3 descriptor: zero shift bits (shift_bits=0)",
          info.shift_bits == 0)

    # Named SHI3 family member cross-check.
    presets = [n for n in sq.codecs() if n.startswith("shi3")]
    print(f"\n    named SHI3 presets in library: {presets}")
    check("named SHI3 preset present (shi3-g2-int1-v1)",
          "shi3-g2-int1-v1" in presets)

    # 2. Quantize a small FP32 weight matrix (CPU reference, genuine backend).
    rows, cols = 8, 256  # cols divisible by block size 32; rotation=False keeps it modest
    rng = np.random.default_rng(0)
    weights = rng.normal(size=(rows, cols)).astype(np.float32)
    packed = sq.quantize(weights, fmt, rotation=False)
    print("\n[2] Quantized small FP32 matrix (SHI3-G8, calibration-free fit):")
    print(f"    input  shape = {weights.shape}, dtype = {weights.dtype}")
    print(f"    packed codec = {packed.codec}")
    print(f"    packed bytes = {packed.data.size}")

    # 3. Dequantize the representation.
    deq = packed.dequantize()

    # 4. Verify tensor dimensions.
    print("\n[4] Tensor dimensions:")
    print(f"    dequantized shape = {deq.shape}")
    check("dequantized shape preserves input shape",
          deq.shape == (rows, cols), f"got {deq.shape}")
    check("codes() group dimension is cols/group_size",
          packed.codes()[1].shape == (rows, cols // 8))

    # 7. Actual packed bits per weight.
    bpw = packed.data.size * 8 / (rows * cols)
    print(f"\n[7] Actual packed density: {bpw:.4f} bits/weight "
          f"({packed.data.size} bytes / {rows * cols} weights)")
    check("SHI3-G8 density is 3.5 bits/weight (byte-padded)",
          abs(bpw - 3.5) < 1e-9, f"{bpw:.4f}")

    # 5. Reconstruction error.
    diff = weights - deq
    rms = np.sqrt(np.mean(np.square(diff)))
    orig_norm = np.sqrt(np.sum(np.square(weights)))
    rel = rms / (orig_norm + 1e-30)
    # Corrected relative RMS per assignment spec: L2-norm ratio (not mean-of-squares).
    relative_rms = (
        np.linalg.norm(weights - deq)
        / np.linalg.norm(weights)
    )
    print("\n[5] Reconstruction error:")
    print(f"    RMS absolute error (mean sq) = {rms:.6f}")
    print(f"    relative RMS (L2 norm ratio) = {relative_rms:.6f}")
    print(f"    relative-to-signal (mean sq) = {rel:.6f}")
    # SHI3-G8 should reconstruct to a small fraction of the scale.
    check("reconstruction is a meaningful fraction of weight scale",
          relative_rms < 0.5, f"{relative_rms:.6f}")

    # 6. Cosine similarity between original and reconstructed.
    cs = np.sum(weights * deq) / (orig_norm *
          np.sqrt(np.sum(np.square(deq)) + 1e-30))
    print(f"\n[6] Cosine similarity (original vs SHI3-G8 reconstruction): {cs:.6f}")
    # 3-bit reconstruction realistically exceeds ~0.99 cosine; the exact integer
    # round-trip above (raw = 8q + r) is the true conformance guarantee.
    check("cosine similarity high (>0.99, realistic for 3-bit)", cs > 0.99, f"{cs:.6f}")

    # 8. Determinism: re-quantize the identical inputs -> identical packed bytes.
    packed2 = sq.quantize(weights, fmt, rotation=False)
    print("\n[8] Determinism:")
    check("re-quantization reproduces identical packed bytes",
          np.array_equal(packed.data, packed2.data))

    # Direct C-API integer round-trip on genuine SHI3-G8 codes.
    print("\n[extra] Direct C-API SHI3-G8 integer round-tr (shq_pack/shq_decode):")
    c_api_roundtrip()

    print("\n" + ("=" * 50) + "\n" +
          f"SHI3 demonstration: {'PASS' if not FAILS else 'FAIL'} " +
          (f"(failed: {FAILS})" if FAILS else ""))
    # Nonzero exit code on any failed verification condition.
    sys.exit(1 if FAILS else 0)


if __name__ == "__main__":
    main()
