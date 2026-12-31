// Ornith (qwen35moe) tensor-descriptor -> native Shifter tensor-contract mapping.
//
// Phase 3B.4C. Metadata-only: this file maps a GGUF expert tensor *descriptor*
// (name, shape, ggml type) to the native Shifter expert contract
// `text.layers.{N}.moe.experts.0.{gate,up,down}` and to the stacked-expert
// layout math. It NEVER reads tensor values, NEVER loads a model, and NEVER
// routes to production.
//
// Recorded Ornith descriptor (from both shards, read-only). The stacked expert
// count (256) is the TRAILING dim for every projection; the two projection dims
// differ by orientation:
//   blk.N.ffn_down_exps.weight   BF16, shape (512, 2048, 256), type 30
//   blk.N.ffn_gate_exps.weight   BF16, shape (2048, 512, 256), type 30
//   blk.N.ffn_up_exps.weight     BF16, shape (2048, 512, 256), type 30
//
#include "ornith_tensor_mapping.hpp"

namespace ornith {

namespace {

// Native expert slot is 0 (the stacked slot); all 256 stacked experts share it.
constexpr uint32_t kNativeExpertSlot = 0;
// qwen35moe stacked expert count (from qwen35moe.expert_count metadata).
constexpr uint64_t kExpertCount = 256;

// Extracts the "blk.N" layer index from a descriptor name. Returns false on
// malformed names. Reads the name only (metadata), never a value.
bool parse_layer(const std::string& name, uint32_t& layer) {
  const std::string needle = "blk.";
  const auto b = name.find(needle);
  if (b == std::string::npos) return false;
  size_t p = b + needle.size();
  std::string num;
  while (p < name.size() && name[p] != '.') {
    if (!num.empty() && (name[p] < '0' || name[p] > '9')) return false;
    num += name[p];
    ++p;
  }
  if (num.empty()) return false;
  try {
    layer = static_cast<uint32_t>(std::stoul(num));
  } catch (const std::exception&) {
    return false;
  }
  return true;
}

// Extracts the projection (gate|up|down) recorded between the "ffn_" prefix and
// the "_exps" suffix. The underscore that precedes "exps" is the delimiter; the
// projection is the identifier before it, bounded by the previous underscore.
bool parse_projection(const std::string& name, std::string& proj) {
  const auto e = name.find("_exps");
  if (e == std::string::npos) return false;
  size_t i = e;  // name[e] == '_' (delimiter before "exps")
  proj.clear();
  while (i > 0 && name[i - 1] != '_') {
    proj = name[i - 1] + proj;
    --i;
  }
  if (proj != "gate" && proj != "up" && proj != "down") return false;
  return true;
}

// ggml type -> element byte size (unquantized types only). 30 = bf16 = 2.
// Returns 0 for unknown / quantized block types (a guard, never materialized).
uint32_t ggml_bytes(uint32_t type) {
  switch (type) {
    case 0:  case 1:  return 1;   // u8, i8
    case 2:  case 3:  return 2;   // u16, i16
    case 4:  case 5:  return 4;   // u32, i32, f32
    case 10: case 11: case 12: return 8;  // u64, i64, f64
    case 30: return 2;             // bf16
    default: return 0;
  }
}

} // namespace

bool map_expert(const TensorDescriptor& d, NativeContract& c, StackedLayout& layout) {
  const uint32_t zero = kNativeExpertSlot;

  // Guards: parse name (metadata only).
  if (!parse_layer(d.name, c.layer)) return false;
  if (!parse_projection(d.name, c.projection)) return false;
  c.expert = zero;

  // Guards: descriptor must be a 3-dim stacked expert tensor.
  if (d.shape.size() != 3) return false;

  // Identify the stacked expert dim: the shape element equal to the qwen35moe
  // expert count. For the recorded descriptor (512, 2048, 256) this is the
  // TRAILING 256; the layout math is independent of which dim carries it.
  int expert_idx = -1;
  for (int i = 0; i < 3; ++i) {
    if (d.shape[i] == kExpertCount) {
      if (expert_idx >= 0) return false;  // two expert dims -> malformed
      expert_idx = i;
    }
  }
  if (expert_idx < 0) return false;  // expert count not present -> not mapped

  // Elements per expert = product of the non-expert dims.
  uint64_t per = 1;
  for (int i = 0; i < 3; ++i) {
    if (i != expert_idx) per *= static_cast<uint64_t>(d.shape[i]);
  }

  layout.experts = kExpertCount;
  layout.per_expert = per;
  const uint32_t bytes = ggml_bytes(d.type);
  if (bytes == 0) return false;  // unknown / quantized type: never materialized
  layout.bytes_per_elem = bytes;
  return true;
}

} // namespace ornith
