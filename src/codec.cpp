// Native packed-weight codec storage contract (Phase 3B.3C.1).
//
// Self-contained translation unit for the four standalone codec functions declared
// in checkpoint.hpp: codec_bits (coarse base-bit count), row_bytes (exact block-byte
// allocation), codec_from_descriptor (descriptor -> codec, throws on unsupported),
// and codec_descriptor (canonical forward descriptor). These have NO dependency on
// the Checkpoint class, so a codec-contract test can link this file alone.
//
//   - SHI4P / SQ4/5/6 use the coarse codec_bits() base-bit count for allocation.
//   - SHI3-G8 is the exception: its effective density is a fractional 3.5
//     bits/weight, so row_bytes uses exact 14-byte / 32-weight block arithmetic
//     (k / 32 * 14) decoupled from the base-bit count (codec_bits == 3). The
//     scale is stored separately and is not part of row_bytes.
#include "checkpoint.hpp"

#include <cstdint>
#include <string>

namespace sq {

int codec_bits(Codec c) {
  switch (c) {
  case Codec::SQ4: return 4;
  case Codec::SQ5: return 5;
  case Codec::SQ6: return 6;
  case Codec::SHI4P: return 4;
  case Codec::SHI3G8: return 3; // base bits; exact allocation is via row_bytes (k/32*14)
  case Codec::I8: return 8;
  default: return 0;
  }
}

std::size_t row_bytes(Codec c, uint64_t k) {
  switch (c) {
  case Codec::SQ4:
  case Codec::SQ5:
  case Codec::SQ6: return k / 32 * (4 * codec_bits(c) + 1);
  case Codec::I8: return k;
  case Codec::SHI4P: return k / 2;
  case Codec::SHI3G8: return k / 32 * 14; // 14 bytes / 32-weight block (3.5 bits/weight)
  case Codec::BF16: return k * 2;
  case Codec::F32: return k * 4;
  default: throw Error("row_bytes: unsupported codec");
  }
}

Codec codec_from_descriptor(const std::string &s) {
  if (s == "bf16") return Codec::BF16;
  if (s == "fp32") return Codec::F32;
  if (s == "int8-channel-v1" || s == "int8-channel-h512-v1" || s == "int8-channel-h256-v1" ||
      s == "int8-channel-h128-v1")
    return Codec::I8;
  if (s == "sq4-g8-a1s1-v1") return Codec::SQ4;
  if (s == "sq5-g8-a1s1-v1") return Codec::SQ5;
  if (s == "sq6-g8-a1s1-v1") return Codec::SQ6;
  if (s == "shi4-g8-planar-v1") return Codec::SHI4P;
  if (s == "shi3-g8-a3s0-d0-s-raw-v1") return Codec::SHI3G8;
  if (s == "resource") return Codec::Resource;
  throw Error("unsupported codec " + s);
}

// Canonical packed-weight descriptor for a codec ("") if the codec has no fixed descriptor
// (EXL3/GGML descriptors are runtime-parameterized). Mirrors the descriptor grammar above.
const std::string codec_descriptor(Codec c) {
  switch (c) {
  case Codec::BF16: return "bf16";
  case Codec::F32: return "fp32";
  case Codec::I8: return "int8-channel-v1";
  case Codec::SQ4: return "sq4-g8-a1s1-v1";
  case Codec::SQ5: return "sq5-g8-a1s1-v1";
  case Codec::SQ6: return "sq6-g8-a1s1-v1";
  case Codec::SHI4P: return "shi4-g8-planar-v1";
  case Codec::SHI3G8: return "shi3-g8-a3s0-d0-s-raw-v1";
  case Codec::Resource: return "resource";
  default: return "";  // EXL3 / GGML: runtime-parameterized, no fixed descriptor
  }
}

} // namespace sq
