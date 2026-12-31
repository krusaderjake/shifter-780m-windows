// Native metadata-only tensor-mapping test for the Ornith (qwen35moe) expert path.
//
// Phase 3B.4C. Exercises the Ornith tensor-descriptor -> native Shifter
// tensor-contract mapping (`map_expert`) and the stacked-expert layout math
// WITHOUT any model weights, GPU, model construction, tokenizer, or
// weight/tensor-value reads. Pure metadata only: the test constructs synthetic
// TensorDescriptor structs (name, shape, ggml type) that mirror the recorded
// Ornith descriptors (BF16, type 30), per-projection orientation: down
// `(512,2048,256)` vs gate/up `(2048,512,256)`; the stacked expert dim (256)
// is trailing for all three. It asserts the derived native contract + layout.
//
// Success exit 0 (all checks pass); nonzero (any check fails). No files are
// opened for weight/tensor-value inspection.

#include "../src/ornith_tensor_mapping.hpp"
#include <cstdio>
#include <string>

using namespace ornith;

int g_failures = 0;

void check(const std::string &label, bool cond, const std::string &detail = "") {
  const char *status = cond ? "PASS" : "FAIL";
  std::printf("  [%s] %s%s\n", status, label.c_str(),
              detail.empty() ? "" : (" (" + detail + ")").c_str());
  if (!cond) ++g_failures;
}

void expectStr(const std::string &label, const std::string &got, const std::string &want) {
  check(label, got == want, got + (got == want ? "" : (" != " + want)));
}

template <class T>
void expect(const std::string &label, T got, T want) {
  bool ok = got == want;
  check(label, ok, std::to_string(got) + (ok ? "" : ("  (want " + std::to_string(want) + ")")));
}

// A synthetic qwen35moe expert descriptor — metadata only (name/shape/type).
static TensorDescriptor desc(const std::string &name, std::vector<uint64_t> shape, uint32_t type) {
  TensorDescriptor d;
  d.name = name;
  d.shape = std::move(shape);
  d.type = type;
  return d;
}

int main() {
  std::setvbuf(stdout, nullptr, _IONBF, 0);
  std::puts("ornith: metadata-only tensor-mapping test (no weights / no GPU / no model):\n");

  // Per-projection recorded Ornith expert descriptors (metadata-only). The
  // stacked expert count (256) is the TRAILING dim for all three; the two
  // projection dims differ by orientation: down=(512,2048), gate/up=(2048,512).
  const std::vector<uint64_t> kDown{512u, 2048u, 256u};   // ffn_down_exps.weight
  const std::vector<uint64_t> kGate{2048u, 512u, 256u};   // ffn_gate_exps.weight
  const std::vector<uint64_t> kUp{2048u, 512u, 256u};     // ffn_up_exps.weight
  const uint64_t kPer = 512u * 2048u;         // elements per expert (orientation-independent)
  const uint64_t kTotal = 256u * kPer;        // 268,435,456
  const uint64_t kPayload = kTotal * 2u;      // bf16 payload bytes

  // ---- Mapping contract: native path derivation.
  {
    std::puts("  Mapping - native Shifter contract path:");
    uint32_t L = 3;
    for (uint32_t ln = 0; ln < 4; ++ln) {
      NativeContract c;
      StackedLayout lay;
      bool ok = map_expert(desc("blk." + std::to_string(ln) + ".ffn_down_exps.weight", kDown, 30), c, lay);
      expect("blk." + std::to_string(ln) + " -> down map", ok, true);
      expectStr("blk." + std::to_string(ln) + " -> down path", c.path(),
                "text.layers." + std::to_string(ln) + ".moe.experts.0.down");
      expect("blk." + std::to_string(ln) + " -> down slot", c.expert, (uint32_t)0);
      expect("blk." + std::to_string(ln) + " -> down layer", c.layer, ln);
      expect("blk." + std::to_string(ln) + " -> down experts (trailing 256)", lay.experts, (uint64_t)256u);
      expect("blk." + std::to_string(ln) + " -> down per_expert", lay.per_expert, kPer);
    }
    // gate + up, same layer — transposed orientation (2048,512,256)
    {
      NativeContract c;
      StackedLayout lay;
      map_expert(desc("blk.10.ffn_gate_exps.weight", kGate, 30), c, lay);
      expectStr("gate path", c.path(), "text.layers.10.moe.experts.0.gate");
      expect("gate experts (trailing 256)", lay.experts, (uint64_t)256u);
      expect("gate per_expert (orientation-independent)", lay.per_expert, kPer);
      map_expert(desc("blk.10.ffn_up_exps.weight", kUp, 30), c, lay);
      expectStr("up path", c.path(), "text.layers.10.moe.experts.0.up");
      expect("up experts (trailing 256)", lay.experts, (uint64_t)256u);
      expect("up per_expert (orientation-independent)", lay.per_expert, kPer);
    }
  }

  // ---- Stacked layout math.
  {
    std::puts("  Stacked layout math (down 512,2048,256), bf16:");
    NativeContract c;
    StackedLayout lay;
    map_expert(desc("blk.0.ffn_down_exps.weight", kDown, 30), c, lay);
    expect("experts (trailing 256)", lay.experts, (uint64_t)256u);
    expect("per_expert = 512*2048", lay.per_expert, kPer);
    expect("total_elements", lay.total_elements(), kTotal);
    expect("payload_bytes (bf16 x2)", lay.payload_bytes(), kPayload);
    expect("bytes_per_elem bf16", lay.bytes_per_elem, (uint32_t)2u);

    auto s0 = lay.slice_elements(0);
    expect("slice_elements(0).start", s0.first, (uint64_t)0u);
    expect("slice_elements(0).end", s0.second, kPer);

    auto b0 = lay.slice_bytes(0);
    expect("slice_bytes(0).start", b0.first, (uint64_t)0u);
    expect("slice_bytes(0).end", b0.second, kPer * 2u);

    auto be = lay.slice_bytes(255u);
    expect("slice_bytes(255).start", be.first, (uint64_t)(255u * kPer * 2u));
    expect("slice_bytes(255).end", be.second, (uint64_t)(256u * kPer * 2u));

    // Contiguity / no-overlap: consecutive expert byte slices are adjacent.
    auto ba = lay.slice_bytes(42u);
    auto bb = lay.slice_bytes(43u);
    expect("adjacent slices (b.end == b.start)", ba.second, bb.first);
  }

  // ---- Guards (never-materialized): bad descriptors must map to false.
  {
    std::puts("  Guards - rejected descriptors:");
    {
      NativeContract c;
      StackedLayout lay;
      bool ok = map_expert(desc("blk.0.ffn_up_exps.weight", kUp, 42 /*quantized/unknown type*/), c, lay);
      expect("unknown ggml type rejected", ok, false);
    }
    {
      NativeContract c;
      StackedLayout lay;
      bool ok = map_expert(desc("blk.0.ffn_up_exps.weight", {512u, 2048u}, 30), c, lay);
      expect("2-dim shape rejected (no expert dim)", ok, false);
    }
    {
      NativeContract c;
      StackedLayout lay;
      bool ok = map_expert(desc("text.layers.0.moe.experts.0.down", kDown, 30), c, lay);
      expect("non-qwen35moe name rejected", ok, false);
    }
    {
      NativeContract c;
      StackedLayout lay;
      bool ok = map_expert(desc("blk.0.ffn_bogus_exps.weight", kDown, 30), c, lay);
      expect("invalid projection rejected", ok, false);
    }
  }

  // ---- Orientation contract + robustness guards (metadata-only).
  // The stacked expert dim (256) is trailing for every projection; the two
  // projection dims differ by orientation (down=(512,2048), gate/up=(2048,512)).
  // The layout math is orientation-independent: per_expert = product of the
  // non-expert dims for all three.
  {
    std::puts("  Orientation contract + robustness guards:");
    {
      NativeContract c;
      StackedLayout lay;
      map_expert(desc("blk.0.ffn_gate_exps.weight", kGate, 30), c, lay);
      expect("gate experts (trailing 256)", lay.experts, (uint64_t)256u);
      expect("gate per_expert = 2048*512", lay.per_expert, (uint64_t)(2048u * 512u));
      auto g0 = lay.slice_bytes(0);
      expect("gate slice_bytes(0).start", g0.first, (uint64_t)0u);
      expect("gate slice_bytes(0).end", g0.second, (uint64_t)(kPer * 2u));
      auto gl = lay.slice_bytes(255u);
      expect("gate slice_bytes(255).end", gl.second, (uint64_t)(256u * kPer * 2u));
    }
    {
      NativeContract c;
      StackedLayout lay;
      map_expert(desc("blk.0.ffn_up_exps.weight", kUp, 30), c, lay);
      expect("up per_expert = 512*2048", lay.per_expert, kPer);
    }
    // Ambiguous: two dims == 256 -> malformed (two expert dims), rejected.
    {
      NativeContract c;
      StackedLayout lay;
      bool ok = map_expert(desc("blk.0.ffn_down_exps.weight", {256u, 256u, 256u}, 30), c, lay);
      expect("ambiguous: two expert dims rejected", ok, false);
    }
    // Expert dim absent (no 256) -> not mapped.
    {
      NativeContract c;
      StackedLayout lay;
      bool ok = map_expert(desc("blk.0.ffn_down_exps.weight", {512u, 2048u, 128u}, 30), c, lay);
      expect("no expert dim (128) rejected", ok, false);
    }
    // Non-3-dim -> rejected.
    {
      NativeContract c;
      StackedLayout lay;
      bool ok = map_expert(desc("blk.0.ffn_down_exps.weight", {256u, 256u}, 30), c, lay);
      expect("2-dim shape rejected", ok, false);
    }
  }

  // ---- Metadata-only invariant: this test constructs descriptors from name +
  // shape + type only; it never opens a file or reads a tensor value. Asserted
  // by construction above.

  const char *status = g_failures == 0 ? "PASS" : "FAIL";
  std::printf("\nornith: %s (%d failure%s)\n", status, g_failures, g_failures == 1 ? "" : "es");
  return g_failures == 0 ? 0 : 1;
}
