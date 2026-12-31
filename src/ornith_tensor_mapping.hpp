// Ornith (qwen35moe) tensor-descriptor -> native Shifter tensor-contract mapping.
//
// Phase 3B.4C. Metadata-only contract: given a GGUF tensor *descriptor* (name,
// shape, ggml type) it derives the native Shifter expert path it maps to
// (`text.layers.{N}.moe.experts.0.{gate,up,down}`) and the stacked-expert layout
// math (flat element/byte slice for expert e). It NEVER reads tensor values,
// NEVER loads a model, and NEVER routes to production — it is pure metadata.
//
// The native expert path uses expert slot 0 (the stacked slot); all 256 stacked
// experts share that slot, and the stacked layout math selects expert e at runtime.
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

// Stacked-expert layout math for a qwen35moe stacked expert tensor such as
// the recorded descriptors: down=(512,2048,256), gate/up=(2048,512,256). The
// stacked expert count is the *trailing* 256 (not the leading dim), but the
// math derives per-expert elements as (all dims) / expert_count rather than
// assuming experts is shape[0] — so it is orientation-independent: gate/up
// (2048,512) and down (512,2048) yield the same per_expert. Expert e occupies
// flat elements [e*per, (e+1)*per) and the matching byte range.
struct StackedLayout {
  uint64_t experts = 0;          // stacked expert count (256 for Ornith)
  uint64_t per_expert = 0;       // elements per expert (all dims / experts)
  uint64_t total_elements() const { return experts * per_expert; }
  uint32_t bytes_per_elem = 0;   // e.g. 2 for bf16 (type 30)
  uint64_t payload_bytes() const { return total_elements() * bytes_per_elem; }
  std::pair<uint64_t, uint64_t> slice_elements(uint64_t e) const {
    return { e * per_expert, static_cast<uint64_t>(e + 1) * per_expert };
  }
  std::pair<uint64_t, uint64_t> slice_bytes(uint64_t e) const {
    const uint64_t s = e * per_expert * bytes_per_elem;
    const uint64_t en = static_cast<uint64_t>(e + 1) * per_expert * bytes_per_elem;
    return { s, en };
  }
};

// Maps a qwen35moe expert descriptor to its native contract + stacked layout.
// Returns false for non-expert descriptors (guarded: only qwen35moe expert
// tensors are mapped). Pure metadata: never reads tensor values.
bool map_expert(const TensorDescriptor& d, NativeContract& c, StackedLayout& layout);

} // namespace ornith
