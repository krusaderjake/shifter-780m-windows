// Ornith (qwen35moe) tensor-descriptor -> native Shifter tensor-contract mapping.
//
// Phase 3B.4E.3B.1. Metadata-only: this file maps a GGUF expert tensor
// *descriptor* (name, shape, ggml type) to the native Shifter expert contract
// `text.layers.{N}.moe.experts.0.{gate,up,down}` and to the stacked-expert
// byte-range math. It NEVER reads tensor values, NEVER loads a model, and NEVER
// routes to production. The byte ranges are derived from the authoritative
// ggml_ref::row_bytes contract (block-aware), not a scalar bytes-per-element;
// the quantized expert codecs Q2_K / IQ2_XXS / Q8_0 as well as BF16 are
// supported, and a trailing GGUF 1 (4th dim) is normalized before the math.
//
// Recorded Ornith descriptor (from both shards, read-only). The stacked expert
// count (256) is the TRAILING dim for every projection; the two projection dims
// differ by orientation:
//   blk.N.ffn_down_exps.weight   BF16, shape (512, 2048, 256), type 30
//   blk.N.ffn_gate_exps.weight   BF16, shape (2048, 512, 256), type 30
//   blk.N.ffn_up_exps.weight     BF16, shape (2048, 512, 256), type 30
//
#include "ornith_tensor_mapping.hpp"
#include "ggml_ref.hpp"   // row_bytes, info — authoritative block-aware codec math

namespace ornith {

// Extracts the "blk.N" layer index from a descriptor name. Returns false on
// malformed names (any non-digit, signed, or overflowing index). Reads the
// name only (metadata), never a value. Public so the metadata test can drive
// the M4 guard directly; callers fall back to the same rejection via map_expert.

bool parse_layer(const std::string& name, uint32_t& layer) {
  const std::string needle = "blk.";
  const auto b = name.find(needle);
  if (b == std::string::npos) return false;
  size_t p = b + needle.size();
  std::string num;
  // Reject malformed / signed / overflowing / partially parsed layer indices.
  while (p < name.size() && name[p] != '.') {
    if (name[p] < '0' || name[p] > '9') return false;   // any non-digit rejects (incl. leading sign)
    num += name[p];
    ++p;
  }
  if (num.empty()) return false;
  // Accumulate digits into 64-bit with explicit overflow detection, so an
  // overflowing layer index is rejected instead of aborting a 32-bit
  // std::stoul (MSVC's stoul aborts when the value cannot fit unsigned long).
  unsigned long long acc = 0;
  bool over = false;
  for (size_t k = 0; k < num.size(); ++k) {
    const unsigned long long next = acc * 10 + (unsigned long long)(num[k] - '0');
    if (next < acc || next > (unsigned long long)UINT32_MAX) { over = true; break; }
    acc = next;
  }
  if (over) return false;  // reject overflowing / too-long layer index
  layer = static_cast<uint32_t>(acc);
  return true;
}
namespace {

// Native expert slot is 0 (the stacked slot); all 256 stacked experts share it.
constexpr uint32_t kNativeExpertSlot = 0;
// qwen35moe stacked expert count (from qwen35moe.expert_count metadata).
constexpr uint64_t kExpertCount = 256;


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

// Normalizes the descriptor shape to three effective dims, honoring the GGUF
// convention of a trailing 1. Returns false unless the shape is exactly 3 dims,
// or 4 dims whose 4th is explicitly 1. Preserves dimension order; never removes
// a singleton from an arbitrary (non-trailing) position.
bool normalize_shape(const std::vector<uint64_t>& shape, uint64_t out[3]) {
  if (shape.size() == 3) {
    out[0] = shape[0]; out[1] = shape[1]; out[2] = shape[2];
    return true;
  }
  if (shape.size() == 4 && shape[3] == 1) {
    out[0] = shape[0]; out[1] = shape[1]; out[2] = shape[2];
    return true;
  }
  return false;
}

} // namespace

bool map_expert(const TensorDescriptor& d, NativeContract& c, StackedLayout& layout) {
  // Guards: parse name (metadata only).
  if (!parse_layer(d.name, c.layer)) return false;
  if (!parse_projection(d.name, c.projection)) return false;
  c.expert = kNativeExpertSlot;

  // Normalize shape: exactly 3 positive dims, or 4 dims with a trailing 1.
  uint64_t ne[3];
  if (!normalize_shape(d.shape, ne)) return false;

  // Exactly three positive dims; the 256-expert dim is the trailing one (ne[2]).
  if (ne[0] == 0 || ne[1] == 0 || ne[2] == 0) return false;
  if (ne[2] != kExpertCount) return false;  // expert dim must be the trailing 256

  // Reject non-trailing / ambiguous expert dims: the expert dim is uniquely
  // ne[2]; if a leading dim also equals 256 the expert dim is ambiguous.
  if (ne[0] == kExpertCount || ne[1] == kExpertCount) return false;

  // Supported codec + block-alignment of dim 0 (row_bytes requires it).
  const ggml_ref::Info i = ggml_ref::info(d.type);
  if (!i.qk) return false;  // unsupported / unknown codec
  if (ne[0] % i.qk != 0) return false;  // dim 0 not a whole number of blocks

  // Byte ranges derived from ggml_ref::row_bytes (block-aware, not a scalar).
  const uint64_t rb = ggml_ref::row_bytes(d.type, ne[0]);
  if (rb == 0) return false;  // alignment / unknown codec guard

  // Checked arithmetic (no uint overflow): expert_bytes = rb * ne[1].
  const uint64_t eb = ne[1] * rb;
  if (eb / ne[1] != rb) return false;  // overflow guard
  const uint64_t pb = ne[2] * eb;
  if (pb / ne[2] != eb) return false;  // overflow guard

  layout.ne[0] = ne[0]; layout.ne[1] = ne[1]; layout.ne[2] = ne[2];
  layout.experts = ne[2];
  layout.row_bytes = rb;
  layout.expert_bytes = eb;
  layout.payload_bytes = pb;
  return true;
}

bool register_expert(const TensorDescriptor& d, const ExpertRegistration& e,
                     uint32_t& out_row_bytes, uint64_t& out_expert_bytes,
                     uint64_t& out_payload_bytes) {
  // Gate: only GPU-decodable expert codecs are valid; non-GPU codecs such as
  // BF16 (info().gpu == false) are rejected. This is the loader's gpu gate,
  // replacing the loader's inline !gi.gpu check.
  if (!ggml_ref::info(d.type).gpu) return false;

  // Metadata validation (geometry + payload) via the shared map_expert mapper.
  NativeContract c;
  StackedLayout lay;
  if (!map_expert(d, c, lay)) return false;

  // Exact match against the expected native geometry.
  if (c.layer != e.layer || c.projection != e.projection) return false;
  if (lay.ne[0] != e.K || lay.ne[1] != e.N) return false;
  if (lay.experts != e.experts) return false;
  if (lay.payload_bytes != e.payload_bytes) return false;

  // row_bytes stored as uint32_t (w.ggmlRowBytes); guard against overflow.
  if (lay.row_bytes > (uint64_t)UINT32_MAX) return false;
  out_row_bytes = uint32_t(lay.row_bytes);
  out_expert_bytes = lay.expert_bytes;
  out_payload_bytes = lay.payload_bytes;
  return true;
}

} // namespace ornith
