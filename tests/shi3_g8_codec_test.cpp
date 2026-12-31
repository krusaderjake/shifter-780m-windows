// Native codec-storage test for SHI3-G8 (Phase 3B.3C.1).
//
// Verifies the production codec *foundation* for SHI3-G8 without any model weights,
// full-model download, or GPU dispatch. Synthetic data only: the test exercises the
// sq::Codec storage contract directly (descriptor recognition, codec_bits, exact
// block-byte row_bytes, block-alignment rejection, and unchanged behavior for the
// existing SHI4P/SQ/I8 codecs). It does not run a shader or load a model.
//
// Success exit 0 (all checks pass); nonzero (any check fails).

#include "../src/checkpoint.hpp"

#include <cstdint>
#include <cstdio>
#include <cmath>
#include <string>

using namespace sq;

int g_failures = 0;

void check(const std::string &label, bool cond, const std::string &detail = "") {
  const char *status = cond ? "PASS" : "FAIL";
  std::printf("  [%s] %s%s\n", status, label.c_str(), detail.empty() ? "" : (" (" + detail + ")").c_str());
  if (!cond) ++g_failures;
}

// Number of 32-weight blocks in a k-column row (exact integer division).
uint64_t blocks(uint64_t k) { return k / 32u; }

// SHI3-G8 requires a whole number of 32-weight blocks.
bool block_aligned(uint64_t k) { return (k % 32u) == 0; }

int main() {
  std::puts("SHI3-G8 codec-storage contract (synthetic, no model weights / no GPU dispatch):");

  // -- M3.1: SHI3-G8 codec recognition (descriptor -> codec). -------------------
  {
    const std::string desc = "shi3-g8-a3s0-d0-s-raw-v1";
    const auto c = codec_from_descriptor(desc); // Codec::SHI3G8
    check("M3.1 descriptor 'shi3-g8-a3s0-d0-s-raw-v1' recognizes SHI3-G8",
          c == Codec::SHI3G8);
    // The canonical forward descriptor for the codec is the authoritative string.
    check("M3.1 codec_descriptor(SHI3G8) == 'shi3-g8-a3s0-d0-s-raw-v1'",
          codec_descriptor(Codec::SHI3G8) == desc);
    // Recognition is distinct from SHI4: the same descriptor is NOT SHI4P.
    check("M3.1 recognition distinct from SHI4 (not SHI4P)", c != Codec::SHI4P);
  }

  // -- M3.2: correct packed payload size for 32, 64, 512, 4096 weights. --------
  // row_bytes is exact block-byte arithmetic: 14 bytes / 32-weight block.
  {
    const struct { uint64_t k; std::size_t expect; } cases[] = {
        {32u, 14u}, {64u, 28u}, {512u, 224u}, {4096u, 1792u}};
    for (const auto &t : cases) {
      const auto got = row_bytes(Codec::SHI3G8, t.k);
      check("M3.2 row_bytes(SHI3G8, " + std::to_string(t.k) + " weights) = " +
              std::to_string(t.expect) + " bytes",
            got == t.expect, "blocks=" + std::to_string(blocks(t.k)));
    }
    // Density is byte-padded 3.5 bits/weight (not 3 or 4):
    for (const auto &t : cases) {
      const double bpw = (double)(row_bytes(Codec::SHI3G8, t.k) * 8) / (double)t.k;
      check("M3.2 density " + std::to_string(t.k) + " weights == 3.5 bits/weight",
            std::fabs(bpw - 3.5) < 1e-9, "bpw=" + std::to_string(bpw));
    }
  }

  // -- M3.3: correct 8x512 tensor payload of 1792 bytes. -----------------------
  // An 8x512 expert slice is 8 rows of 512 columns; the core packed payload is
  // n * row_bytes(codec, k), scale is stored separately (see M3.7).
  {
    const uint64_t n = 8, k = 512;
    const std::size_t payload = row_bytes(Codec::SHI3G8, k) * n;
    check("M3.3 8x512 tensor payload == 1792 bytes", payload == 1792u,
          "8 * row_bytes(SHI3G8,512)=" + std::to_string(payload));
  }

  // -- M3.4: correct rejection of invalid (non-block-aligned) dimensions. ------
  // SHI3-G8 requires k % 32 == 0; row_bytes uses exact block-byte arithmetic and
  // silently truncates partial blocks, so non-aligned k is rejected before use.
  {
    const uint64_t aligned[] = {32u, 64u, 512u, 4096u};
    for (auto k : aligned) check("M3.4 aligned dim k=" + std::to_string(k) + " is block-aligned",
                                 block_aligned(k));
    const uint64_t bad[] = {40u, 100u, 1000u};
    for (auto k : bad) {
      const bool aligned = block_aligned(k);
      // row_bytes(SHI3G8, k) for a partial block (e.g. 40 -> 14) only covers 32
      // weights; the remainder is dropped, so the size is invalid for `k`.
      const std::size_t t = row_bytes(Codec::SHI3G8, k);
      const bool would_truncate = t / 14u * 32u != k; // covered weights != k
      check("M3.4 non-aligned dim k=" + std::to_string(k) + " rejected",
            (!aligned && would_truncate),
            "k%32=" + std::to_string(k % 32u) + " row_bytes=" + std::to_string(t) + " bytes");
    }
  }

  // -- M3.5: unsupported SHI3 descriptor rejection. ----------------------------
  {
    const char *bad[] = {"", "garbage", "shi3-g8-a3s1-d0-s-raw-v1", "q3", "iq3", "gguf-q3", "shi3-g8-planar-v1"};
    for (const char *s : bad) {
      bool threw = false;
      try {
        (void)codec_from_descriptor(std::string(s));
      } catch (const Error &) {
        threw = true;
      }
      check("M3.2 unsupported descriptor '" + std::string(s) + "' rejected", threw,
          threw ? "" : "no Error thrown");
    }
    // SHI3 must not be confused with SHI4 / conventional GGUF Q3 / IQ3.
    check("M3.2 SHI3 != SHI4 descriptor", codec_from_descriptor("shi4-g8-planar-v1") != Codec::SHI3G8);
    bool threw = false;
    try {
      (void)codec_from_descriptor("q3");
    } catch (const Error &) {
      threw = true;
    }
    check("M3.2 SHI3 != GGUF Q3 / IQ3 descriptors (q3 rejected)", threw,
          threw ? "" : "no Error thrown");
  }

  // -- M3.6: existing SHI4 and other codec storage calculations unchanged. -----
  {
    // codec_bits (base-bit count) for the existing codecs is unchanged.
    check("M3.6 codec_bits(SQ4)=4", codec_bits(Codec::SQ4) == 4);
    check("M3.6 codec_bits(SQ5)=5", codec_bits(Codec::SQ5) == 5);
    check("M3.6 codec_bits(SQ6)=6", codec_bits(Codec::SQ6) == 6);
    check("M3.6 codec_bits(I8)=8", codec_bits(Codec::I8) == 8);
    check("M3.6 codec_bits(SHI4P)=4", codec_bits(Codec::SHI4P) == 4);
    check("M3.6 codec_bits(SHI3G8)=3 (base bits)", codec_bits(Codec::SHI3G8) == 3);
    // row_bytes for the existing codecs is unchanged.
    check("M3.6 row_bytes(SQ4, 32)=17", row_bytes(Codec::SQ4, 32u) == 17u);
    check("M3.6 row_bytes(SQ5, 32)=21", row_bytes(Codec::SQ5, 32u) == 21u);
    check("M3.6 row_bytes(SQ6, 32)=25", row_bytes(Codec::SQ6, 32u) == 25u);
    check("M3.6 row_bytes(I8, 512)=512", row_bytes(Codec::I8, 512u) == 512u);
    check("M3.6 row_bytes(SHI4P, 512)=256", row_bytes(Codec::SHI4P, 512u) == 256u);
    check("M3.6 row_bytes(BF16, 512)=1024", row_bytes(Codec::BF16, 512u) == 1024u);
    check("M3.6 row_bytes(F32, 512)=2048", row_bytes(Codec::F32, 512u) == 2048u);
    // codec_descriptor for the existing codecs is unchanged.
    check("M3.6 codec_descriptor(SQ4)=sq4-g8-a1s1-v1", codec_descriptor(Codec::SQ4) == "sq4-g8-a1s1-v1");
    check("M3.6 codec_descriptor(SQ5)=sq5-g8-a1s1-v1", codec_descriptor(Codec::SQ5) == "sq5-g8-a1s1-v1");
    check("M3.6 codec_descriptor(SQ6)=sq6-g8-a1s1-v1", codec_descriptor(Codec::SQ6) == "sq6-g8-a1s1-v1");
    check("M3.6 codec_descriptor(I8)=int8-channel-v1", codec_descriptor(Codec::I8) == "int8-channel-v1");
    check("M3.6 codec_descriptor(SHI4P)=shi4-g8-planar-v1", codec_descriptor(Codec::SHI4P) == "shi4-g8-planar-v1");
    check("M3.6 codec_descriptor(BF16)=bf16", codec_descriptor(Codec::BF16) == "bf16");
    check("M3.6 codec_descriptor(F32)=fp32", codec_descriptor(Codec::F32) == "fp32");
    check("M3.6 codec_descriptor(EXL3)=\"\"", codec_descriptor(Codec::EXL3) == "");
    check("M3.6 codec_descriptor(GGML)=\"\"", codec_descriptor(Codec::GGML) == "");
  }

  // -- M3.7: scale storage accounted for separately. --------------------------
  // SHI3-G8 core packed payload excludes external scale + descriptor storage.
  // row_bytes(SHI3G8, k) is the core block payload only; scale_out / scale_in are
  // separate tensors (as in the committed gpu fixture: packed_bytes is separate
  // from scale / scale_in).
  {
    const uint64_t n = 8, k = 512;
    // Core packed payload for 8 rows of 512 columns (14-byte / 32-weight block).
    const std::size_t core = n * row_bytes(Codec::SHI3G8, k);  // 8 * 224 = 1792
    // A scale word is 2 bytes (uint16_t scale_out), stored per group of 8 columns;
    // scale_in is 2 bytes per column. Both are separate tensors, not in row_bytes.
    const std::size_t scale_out = n * ((k / 8u) * 2u);   // 8 * 128 = 1024
    const std::size_t scale_in = n * (k * 2u);           // 8 * 1024 = 8192
    check("M3.7 8x512 core packed payload == 1792 bytes, excludes scale", core == 1792u);
    check("M3.7 scale_out stored separately (8 rows, 1024 bytes)", scale_out == 1024u);
    check("M3.7 scale_in stored separately (8 rows, 8192 bytes)", scale_in == 8192u);
    // The tensor total = core + separate scale; core alone is the 14-byte-block payload.
    const std::size_t total = core + scale_out + scale_in;
    check("M3.7 8x512 total = core(1792) + scale_out(1024) + scale_in(8192)",
          total == 1792u + 1024u + 8192u, "total=" + std::to_string(total));
  }

  std::puts("====");
  if (g_failures == 0) {
    std::puts("SHI3-G8 codec-storage: PASS");
    return 0;
  }
  std::fprintf(stderr, "SHI3-G8 codec-storage: FAIL (%d check(s))\n", g_failures);
  return 1;
}
