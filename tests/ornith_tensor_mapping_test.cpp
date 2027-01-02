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
  // bf16 (type 30) expert bytes = row_bytes(type, n0) * n1, orientation-independent:
  //   down (512,2048): row_bytes(512)=1024, * 2048 = 2097152
  //   gate (2048,512): row_bytes(2048)=4096, * 512  = 2097152
  constexpr uint64_t kExpertBytes = (uint64_t)(2048u * 512u * 2u);  // 2,097,152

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
      expect("blk." + std::to_string(ln) + " -> down expert_bytes (bf16)", lay.expert_bytes, kExpertBytes);
    }
    // gate + up, same layer — transposed orientation (2048,512,256)
    {
      NativeContract c;
      StackedLayout lay;
      map_expert(desc("blk.10.ffn_gate_exps.weight", kGate, 30), c, lay);
      expectStr("gate path", c.path(), "text.layers.10.moe.experts.0.gate");
      expect("gate experts (trailing 256)", lay.experts, (uint64_t)256u);
      expect("gate expert_bytes (orientation-independent)", lay.expert_bytes, kExpertBytes);
      map_expert(desc("blk.10.ffn_up_exps.weight", kUp, 30), c, lay);
      expectStr("up path", c.path(), "text.layers.10.moe.experts.0.up");
      expect("up experts (trailing 256)", lay.experts, (uint64_t)256u);
      expect("up expert_bytes (orientation-independent)", lay.expert_bytes, kExpertBytes);
    }
  }

  // ---- Stacked layout math (byte ranges via ggml_ref::row_bytes), bf16.
  {
    std::puts("  Stacked layout math (down 512,2048,256), bf16:");
    NativeContract c;
    StackedLayout lay;
    map_expert(desc("blk.0.ffn_down_exps.weight", kDown, 30), c, lay);
    expect("experts (trailing 256)", lay.experts, (uint64_t)256u);
    expect("row_bytes(bf16,512)", lay.row_bytes, (uint64_t)1024u);            // 512/1*2
    expect("expert_bytes (bf16)", lay.expert_bytes, (uint64_t)(1024u*2048u));
    expect("payload_bytes (bf16)", lay.payload_bytes, (uint64_t)536870912u);

    auto b0 = lay.slice_bytes(0);
    expect("slice_bytes(0).start", b0.first, (uint64_t)0u);
    expect("slice_bytes(0).end", b0.second, lay.expert_bytes);

    auto be = lay.slice_bytes(255u);
    expect("slice_bytes(255).start", be.first, (uint64_t)(255u*lay.expert_bytes));
    expect("slice_bytes(255).end", be.second, (uint64_t)(256u*lay.expert_bytes));

    // Contiguity / no-overlap: consecutive expert byte slices are adjacent.
    auto ba = lay.slice_bytes(42u);
    auto bb = lay.slice_bytes(43u);
    expect("adjacent slices (b.end == b.start)", ba.second, bb.first);

    // Invalid expert index rejected before slicing.
    auto bo = lay.slice_bytes(256u);
    check("slice_bytes(256) rejected (out of range)", bo.first == 0u && bo.second == 0u);
  }

  // ---- Quantized expert codecs (Q2_K, IQ2_XXS, Q8_0) via ggml_ref::row_bytes.
  {
    std::puts("  Quantized expert codecs (byte ranges):");
    // down: (512,2048,256)
    {
      NativeContract c; StackedLayout lay;
      map_expert(desc("blk.0.ffn_down_exps.weight", kDown, 10 /*Q2_K*/), c, lay);
      expect("Q2_K down row_bytes(512)", lay.row_bytes, (uint64_t)168u);      // 512/256*84
      expect("Q2_K down expert_bytes", lay.expert_bytes, (uint64_t)(168u*2048u));
      expect("Q2_K down payload_bytes", lay.payload_bytes, (uint64_t)88080384u);
      // gate/up: (2048,512,256)
      NativeContract cg; StackedLayout layg;
      map_expert(desc("blk.0.ffn_gate_exps.weight", kGate, 16 /*IQ2_XXS*/), cg, layg);
      expect("IQ2_XXS gate row_bytes(2048)", layg.row_bytes, (uint64_t)528u);   // 2048/256*66
      expect("IQ2_XXS gate expert_bytes", layg.expert_bytes, (uint64_t)(528u*512u));
      expect("IQ2_XXS gate payload_bytes", layg.payload_bytes, (uint64_t)69206016u);
    }
    {
      NativeContract c; StackedLayout lay;
      map_expert(desc("blk.0.ffn_down_exps.weight", kDown, 8 /*Q8_0*/), c, lay);
      expect("Q8_0 row_bytes(512)", lay.row_bytes, (uint64_t)544u);    // 512/32*34
      expect("Q8_0 expert_bytes", lay.expert_bytes, (uint64_t)(544u*2048u));
      expect("Q8_0 payload_bytes", lay.payload_bytes, (uint64_t)285212672u);
    }
  }

  // ---- 3D vs 4D regression: identical row/expert/payload sizes + byte ranges.
  {
    std::puts("  3D vs 4D-trailing-1 regression (identical math):");
    const std::vector<uint64_t> kDown4{512u, 2048u, 256u, 1u};  // real descriptor, 4D
    const std::vector<uint64_t> kGate4{2048u, 512u, 256u, 1u};
    {
      NativeContract c3; StackedLayout l3;
      map_expert(desc("blk.0.ffn_down_exps.weight", kDown, 30), c3, l3);
      NativeContract c4; StackedLayout l4;
      map_expert(desc("blk.0.ffn_down_exps.weight", kDown4, 30), c4, l4);
      expect("3D==4D both map (down bf16)", (bool)(l3.row_bytes>0 && l4.row_bytes>0), true);
      expect("3D==4D row_bytes", l3.row_bytes, l4.row_bytes);
      expect("3D==4D expert_bytes", l3.expert_bytes, l4.expert_bytes);
      expect("3D==4D payload_bytes", l3.payload_bytes, l4.payload_bytes);
      auto b3 = l3.slice_bytes(255u), b4 = l4.slice_bytes(255u);
      check("3D==4D slice_bytes(255).start", b3.first == b4.first);
      check("3D==4D slice_bytes(255).end", b3.second == b4.second);
    }
    {
      // gate/up IQ2_XXS: 3D vs 4D identical.
      NativeContract c3; StackedLayout l3;
      map_expert(desc("blk.0.ffn_gate_exps.weight", kGate, 16), c3, l3);
      NativeContract c4; StackedLayout l4;
      map_expert(desc("blk.0.ffn_gate_exps.weight", kGate4, 16), c4, l4);
      expect("3D==4D row_bytes (gate IQ2)", l3.row_bytes, l4.row_bytes);
      expect("3D==4D expert_bytes (gate IQ2)", l3.expert_bytes, l4.expert_bytes);
      expect("3D==4D payload_bytes (gate IQ2)", l3.payload_bytes, l4.payload_bytes);
    }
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
  // The byte-range math is orientation-independent: expert_bytes =
  //   row_bytes(type, n0) * n1 yields the same value for all three.
  {
    std::puts("  Orientation contract + robustness guards:");
    {
      NativeContract c;
      StackedLayout lay;
      map_expert(desc("blk.0.ffn_gate_exps.weight", kGate, 30), c, lay);
      expect("gate experts (trailing 256)", lay.experts, (uint64_t)256u);
      expect("gate expert_bytes (bf16, orientation-independent)", lay.expert_bytes, kExpertBytes);
      auto g0 = lay.slice_bytes(0);
      expect("gate slice_bytes(0).start", g0.first, (uint64_t)0u);
      expect("gate slice_bytes(0).end", g0.second, lay.expert_bytes);
      auto gl = lay.slice_bytes(255u);
      expect("gate slice_bytes(255).end", gl.second, lay.payload_bytes);
    }
    {
      NativeContract c;
      StackedLayout lay;
      map_expert(desc("blk.0.ffn_up_exps.weight", kUp, 30), c, lay);
      expect("up expert_bytes (bf16, orientation-independent)", lay.expert_bytes, kExpertBytes);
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


  // ---- register_expert gate (metadata-only). Requires info(type).gpu (GPU expert
  // codec); rejects non-GPU codecs (BF16) and wrong native geometry. Positive:
  // down Q2_K + gate/up IQ2_XXS; negative: BF16 (gpu gate) + wrong K/layer.
  {
    std::puts("  register_expert gate (metadata-only):");
    {
      ornith::ExpertRegistration e;
      e.layer = 0; e.projection = "down"; e.K = 512u; e.N = 2048u;
      e.type = 10; e.experts = 256u;
      e.payload_bytes = (uint64_t)168u * 2048u * 256u;
      uint32_t row = 0; uint64_t eb = 0, pb = 0;
      bool ok = register_expert(desc("blk.0.ffn_down_exps.weight", kDown, 10), e, row, eb, pb);
      expect("down Q2_K registered (gpu)", ok, true);
      expect("down Q2_K row_bytes", row, (uint32_t)168u);
      expect("down Q2_K expert_bytes", eb, (uint64_t)(168u * 2048u));
      expect("down Q2_K payload_bytes", pb, (uint64_t)88080384u);
    }
    {
      ornith::ExpertRegistration e;
      e.layer = 0; e.projection = "gate"; e.K = 2048u; e.N = 512u;
      e.type = 16; e.experts = 256u;
      e.payload_bytes = (uint64_t)528u * 512u * 256u;
      uint32_t row = 0; uint64_t eb = 0, pb = 0;
      bool ok = register_expert(desc("blk.0.ffn_gate_exps.weight", kGate, 16), e, row, eb, pb);
      expect("gate IQ2_XXS registered (gpu)", ok, true);
      expect("gate IQ2_XXS row_bytes", row, (uint32_t)528u);
      expect("gate IQ2_XXS expert_bytes", eb, (uint64_t)(528u * 512u));
      expect("gate IQ2_XXS payload_bytes", pb, (uint64_t)69206016u);
    }
    {
      ornith::ExpertRegistration e;
      e.layer = 0; e.projection = "up"; e.K = 2048u; e.N = 512u;
      e.type = 16; e.experts = 256u;
      e.payload_bytes = (uint64_t)528u * 512u * 256u;
      uint32_t row = 0; uint64_t eb = 0, pb = 0;
      bool ok = register_expert(desc("blk.0.ffn_up_exps.weight", kUp, 16), e, row, eb, pb);
      expect("up IQ2_XXS registered (gpu)", ok, true);
      expect("up IQ2_XXS row_bytes", row, (uint32_t)528u);
      expect("up IQ2_XXS payload_bytes", pb, (uint64_t)69206016u);
    }
    {
      ornith::ExpertRegistration e;
      e.layer = 0; e.projection = "down"; e.K = 512u; e.N = 2048u;
      e.type = 10; e.experts = 256u;
      e.payload_bytes = (uint64_t)168u * 2048u * 256u;
      uint32_t row = 0; uint64_t eb = 0, pb = 0;
      const std::vector<uint64_t> kDown4{512u, 2048u, 256u, 1u};  // real 4D descriptor
      bool ok = register_expert(desc("blk.0.ffn_down_exps.weight", kDown4, 10), e, row, eb, pb);
      expect("down Q2_K 4D-trailing-1 registered (gpu)", ok, true);
      expect("down Q2_K 4D row_bytes", row, (uint32_t)168u);
    }
    {
      ornith::ExpertRegistration e;
      e.layer = 0; e.projection = "down"; e.K = 512u; e.N = 2048u;
      e.type = 30; e.experts = 256u;  // BF16: info().gpu == false
      e.payload_bytes = (uint64_t)1024u * 2048u * 256u;
      uint32_t row = 0; uint64_t eb = 0, pb = 0;
      bool ok = register_expert(desc("blk.0.ffn_down_exps.weight", kDown, 30), e, row, eb, pb);
      expect("down BF16 rejected (not gpu)", ok, false);
      expect("down BF16 row_bytes stays 0", row, (uint32_t)0u);
    }
    {
      ornith::ExpertRegistration e;
      e.layer = 0; e.projection = "down"; e.K = 513u; e.N = 2048u;  // wrong K
      e.type = 10; e.experts = 256u;
      e.payload_bytes = (uint64_t)168u * 2048u * 256u;
      uint32_t row = 0; uint64_t eb = 0, pb = 0;
      bool ok = register_expert(desc("blk.0.ffn_down_exps.weight", kDown, 10), e, row, eb, pb);
      expect("down Q2_K wrong K rejected", ok, false);
    }
    {
      ornith::ExpertRegistration e;
      e.layer = 1; e.projection = "down"; e.K = 512u; e.N = 2048u;  // wrong layer
      e.type = 10; e.experts = 256u;
      e.payload_bytes = (uint64_t)168u * 2048u * 256u;
      uint32_t row = 0; uint64_t eb = 0, pb = 0;
      bool ok = register_expert(desc("blk.0.ffn_down_exps.weight", kDown, 10), e, row, eb, pb);
      expect("down Q2_K wrong layer rejected", ok, false);
    }
  }

  // ---- register_expert payload reconciliation (M2): a payload_bytes that does
  // not match the descriptor's derived extent must be rejected. The mapper
  // computes payload_bytes = row_bytes(type, n0) * n1 * experts; a mismatched
  // payload is rejected, reconciling e.payload_bytes with g.bytes.
  {
    std::puts("  register_expert payload reconciliation (M2 - wrong extent):");
    {
      ornith::ExpertRegistration e;
      e.layer = 0; e.projection = "down"; e.K = 512u; e.N = 2048u;
      e.type = 10; e.experts = 256u;
      e.payload_bytes = (uint64_t)168u * 2048u * 255u;  // wrong: 255 experts, not the derived 256
      uint32_t row = 0; uint64_t eb = 0, pb = 0;
      bool ok = register_expert(desc("blk.0.ffn_down_exps.weight", kDown, 10), e, row, eb, pb);
      expect("down Q2_K wrong extent rejected (payload mismatch)", ok, false);
      expect("down Q2_K wrong extent row_bytes stays 0", row, (uint32_t)0u);
    }
  }

  // ---- parse_layer guards (M4): malformed / signed / overflowing layer indices
  // rejected. Reads only metadata (name), never a value.
  {
    std::puts("  parse_layer guards (M4 - malformed/signed/overflow):");
    uint32_t layer = 0;
    check("overflow (>UINT32_MAX) rejected", !parse_layer("blk.4294967297.ffn_down_exps.weight", layer) && layer == 0);
    check("signed (-1) rejected", !parse_layer("blk.-1.ffn_down_exps.weight", layer) && layer == 0);
    check("malformed (letter) rejected", !parse_layer("blk.a.ffn_down_exps.weight", layer) && layer == 0);
    check("empty index rejected", !parse_layer("blk..ffn_down_exps.weight", layer) && layer == 0);
    uint32_t good = 0;
    check("valid (42) parsed", parse_layer("blk.42.ffn_down_exps.weight", good) && good == 42u);
  }


  // ---- Metadata-only invariant: this test constructs descriptors from name +
  // shape + type only; it never opens a file or reads a tensor value. Asserted
  // by construction above.

  const char *status = g_failures == 0 ? "PASS" : "FAIL";
  std::printf("\nornith: %s (%d failure%s)\n", status, g_failures, g_failures == 1 ? "" : "es");
  return g_failures == 0 ? 0 : 1;
}
