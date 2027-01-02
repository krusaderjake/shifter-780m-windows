// Ornith (qwen35moe) tensor-descriptor -> native Shifter tensor-contract mapping.
//
// Phase 3B.4E.3B.1. Metadata-only contract: given a GGUF expert tensor
// *descriptor* (name, shape, ggml type) it derives the native Shifter expert
// path it maps to (`text.layers.{N}.moe.experts.0.{gate,up,down}`) and the
// stacked-expert byte-slice math (byte range for expert e). It NEVER reads
// tensor values, NEVER loads a model, and NEVER routes to production — it is
// pure metadata. It does NOT establish generic execution-engine compatibility;
// the native path identifies raw stacked expert projections only.
//
// The native expert path uses expert slot 0 (the stacked slot); all 256 stacked
// experts share that slot, and the stacked byte-slice math selects expert e at
// runtime. The expert byte range is relative to the *beginning of the tensor
// payload* and uses an EXCLUSIVE end: [e*expert_bytes, e*expert_bytes+expert_bytes).
//
// The stacked byte layout is derived from the authoritative ggml_ref::info and
// ggml_ref::row_bytes contracts (block-aware), not a scalar bytes-per-element
// value. This supports the actual quantized expert codecs Q2_K, IQ2_XXS, Q8_0
// as well as the BF16 source descriptor. The 256-expert dimension is trailing
// (the positive dimension after the two projection dims); a trailing 1 (the
// GGUF 4th dim) is harmless and ignored. Non-trailing expert dimensions are
// rejected rather than treated as contiguous expert slices.
#pragma once
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace ornith {

// A GGUF tensor *descriptor* — metadata only (name, shape, ggml type). No values.
struct TensorDescriptor {
  std::string name;
  std::vector<uint64_t> shape;   // row-major dims
  uint32_t type = 0;             // ggml type id (30 = bf16)
};

// The native Shifter tensor contract a qwen35moe expert descriptor maps to:
//   text.layers.{N}.moe.experts.0.{gate|up|down}
struct NativeContract {
  uint32_t layer = 0;            // block index N (from "blk.N")
  std::string projection;        // "gate" | "up" | "down"
  uint32_t expert = 0;           // native stacked expert slot (always 0)
  std::string path() const {
    return "text.layers." + std::to_string(layer) +
           ".moe.experts." + std::to_string(expert) + "." + projection;
  }
};

// Stacked-expert byte-range math, derived from the authoritative
// ggml_ref::row_bytes contract (block-aware), NOT a scalar bytes-per-element.
// Given the three *effective* dims ne[0],ne[1],ne[2] (after normalizing a
// trailing 1) and the ggml type:
//   rowBytes    = row_bytes(type, ne[0])   // bytes of one row of ne[0] weights
//   expertBytes = rowBytes * ne[1]          // bytes backing one expert slice
//   payloadBytes = expertBytes * ne[2]      // bytes of the whole tensor payload
// Expert e occupies the exclusive byte range [e*expertBytes, (e+1)*expertBytes).
// The 256-expert dim is ne[2] (the trailing positive dimension); a trailing 1
// (the GGUF 4th dim) is normalized away before this math.
struct StackedLayout {
  uint64_t ne[3] = {0, 0, 0};    // effective projection dims: (n0, n1, experts)
  uint64_t experts = 0;          // stacked expert count = ne[2] (256 for Ornith)
  uint64_t row_bytes = 0;        // row_bytes(type, ne[0])
  uint64_t expert_bytes = 0;     // row_bytes * ne[1]
  uint64_t payload_bytes = 0;    // expert_bytes * ne[2]

  // Byte range for expert e: [e*expert_bytes, (e+1)*expert_bytes). The caller
  // must supply a valid index (0 <= e < experts); the guard rejects an
  // invalid index before slicing. Returns {0,0} for an out-of-range e.
  std::pair<uint64_t, uint64_t> slice_bytes(uint64_t e) const {
    if (e >= experts || expert_bytes == 0) return {0, 0};
    const uint64_t s = e * expert_bytes;
    const uint64_t en = static_cast<uint64_t>(e + 1) * expert_bytes;
    return { s, en };
  }
};

// Maps a qwen35moe expert descriptor to its native contract + stacked layout.
// Returns false for non-expert descriptors (guarded: only qwen35moe expert
// tensors are mapped). Pure metadata: never reads tensor values.
bool map_expert(const TensorDescriptor& d, NativeContract& c, StackedLayout& layout);

// Extracts the "blk.N" layer index from a descriptor name. Returns false on
// malformed names (any non-digit, signed, or overflowing index). Reads the name
// only (metadata), never a value.
bool parse_layer(const std::string& name, uint32_t& layer);

// Metadata-only expert registration gate for the GGUF loader. Given a GGUF
// expert tensor *descriptor* and the expected native geometry, validates that
// the descriptor is a GPU expert codec (info(type).gpu) with the exact expected
// layer, projection, shape (3D or 4D-trailing-1) and payload. Unlike map_expert
// (pure metadata, no gpu check), register_expert REQUIRES info(type).gpu —
// non-GPU codecs such as BF16 (info().gpu == false) are rejected. On success it
// fills the validated byte counts (row_bytes as uint32_t, expert_bytes,
// payload_bytes). Returns false otherwise.
struct ExpertRegistration {
  uint32_t layer;        // expected block index N (from "blk.N")
  std::string projection; // "gate" | "up" | "down"
  uint64_t K;            // expected projection dim 0
  uint64_t N;            // expected projection dim 1
  uint32_t type;         // expected ggml type (GPU expert codec)
  uint32_t experts;      // expected stacked expert count (trailing dim)
  uint64_t payload_bytes; // expected payload bytes (row_bytes * N * experts)
};

bool register_expert(const TensorDescriptor& d, const ExpertRegistration& e,
                     uint32_t& out_row_bytes, uint64_t& out_expert_bytes,
                     uint64_t& out_payload_bytes);

} // namespace ornith
