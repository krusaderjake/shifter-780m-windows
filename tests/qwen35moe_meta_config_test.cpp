// Native metadata-only config test for the Ornith (qwen35moe) architecture.
//
// Phase 3B.4B. Verifies the metadata-only config entry point
// Checkpoint::load_gguf_kv() + config_from_gguf() builds the native Config from a
// synthetic qwen35moe.* GGUF metadata fixture WITHOUT any model weights, GPU,
// model construction, tokenizer, or weight/tensor-value reads.
//
//   * Case 1: construct a Checkpoint from a dummy Shifter GGUF (schema/profile/
//     model_map, NO general.architecture -> constructor takes the parse_header path
//     and does NOT auto-load a model), then load_gguf_kv(meta) +
//     config_from_gguf(64000) and assert every native Config field.
//   * Case 2: the same construction + a bad-arch fixture -> config_from_gguf must
//     reject the unsupported architecture (nonzero exit / throw).
//
// Success exit 0 (all checks pass); nonzero (any check fails); 2 if a fixture is
// missing (cannot run the metadata test).

#include "../src/checkpoint.hpp"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <string>

using namespace std::filesystem;
using namespace sq;

int g_failures = 0;

void check(const std::string &label, bool cond, const std::string &detail = "") {
  const char *status = cond ? "PASS" : "FAIL";
  std::printf("  [%s] %s%s\n", status, label.c_str(), detail.empty() ? "" : (" (" + detail + ")").c_str());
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

int main(int argc, char **argv) {
  std::setvbuf(stdout, nullptr, _IONBF, 0);
  const path exeDir = path(argv[0]).parent_path();
  const path fx = exeDir / ".." / ".." / "fixtures";
  const path dummy = (argc > 1 && argv[1] && argv[1][0]) ? path(argv[1]) : (fx / "ornith_meta_dummy.gguf");
  const path meta = (argc > 2 && argv[2] && argv[2][0]) ? path(argv[2]) : (fx / "ornith_meta_meta.gguf");
  const path bad = (argc > 3 && argv[3] && argv[3][0]) ? path(argv[3]) : (fx / "ornith_meta_bad.gguf");

  if (!exists(dummy) || !exists(meta) || !exists(bad)) {
    std::fprintf(stderr, "qwen35moe: ERROR: metadata fixture not found (need tools/pack_qwen35moe_meta.py):\n");
    std::fprintf(stderr, "   %s %s %s\n", dummy.string().c_str(), meta.string().c_str(), bad.string().c_str());
    std::fprintf(stderr, "   run: python tools/pack_qwen35moe_meta.py %s/ornith_meta_dummy.gguf "
                         "%s/ornith_meta_meta.gguf %s/ornith_meta_bad.gguf\n", fx.string().c_str(),
                         fx.string().c_str(), fx.string().c_str());
    return 2;
  }
  std::printf("qwen35moe: metadata-only config test (no weights / no GPU / no model):\n");
  std::printf("  dummy = %s\n", dummy.string().c_str());
  std::printf("  meta  = %s\n", meta.string().c_str());
  std::printf("  bad   = %s\n", bad.string().c_str());

  // Case 1: build the native Config from the qwen35moe.* metadata.
  try {
    std::puts("  Case 1 - load_gguf_kv + config_from_gguf(64000):");
    Checkpoint ck(dummy);                       // dummy -> parse_header path, no model load
    ck.load_gguf_kv(meta);                      // metadata-only KV walk, no tensor reads
    ck.config_from_gguf(64000);                 // dispatch -> config_from_qwen35moe
    const Config &k = ck.config();

    size_t nFull = std::count(k.fullAttention.begin(), k.fullAttention.end(), true);
    std::printf("    modelType=%s layers=%u hidden=%u heads=%u/%u headDim=%u vocab=%u "
                "experts=%u top-%u ff=%u/%u conv=%u swa=%u rope=%u theta=%.0f eps=%.3g "
                "fullAttn=%llu/%llu\n",
                k.modelType.c_str(), k.layers, k.hidden, k.heads, k.kvHeads, k.headDim, k.vocab, k.experts,
                k.topK, k.expertFf, k.sharedFf, k.convKernel, k.swaWindow, k.rotaryDim, double(k.ropeTheta),
                double(k.eps), (unsigned long long)nFull, (unsigned long long)k.fullAttention.size());

    expectStr("modelType", k.modelType, std::string("qwen35_moe_text"));
    expect("layers", k.layers, (uint32_t)41);
    expect("hidden", k.hidden, (uint32_t)2048);
    expect("heads", k.heads, (uint32_t)16);
    expect("kvHeads", k.kvHeads, (uint32_t)2);
    expect("headDim", k.headDim, (uint32_t)64);
    expect("vocab", k.vocab, (uint32_t)64000);
    expect("experts", k.experts, (uint32_t)256);
    expect("topK", k.topK, (uint32_t)8);
    expect("expertFf", k.expertFf, (uint32_t)4096);
    expect("sharedFf", k.sharedFf, (uint32_t)4096);
    expect("convKernel", k.convKernel, (uint32_t)4);
    expect("swaWindow", k.swaWindow, (uint32_t)512);
    expect("rotaryDim", k.rotaryDim, (uint32_t)64);
    check("ropeTheta ~1e7", std::abs(double(k.ropeTheta) - 1e7) < 1.0);
    check("eps ~1e-5 (f32)", std::abs(double(k.eps) - 1e-5) < 1e-5);
    expect("fullAttention.size", k.fullAttention.size(), (size_t)41);
    expect("fullAttention true count", nFull, (size_t)10);             // interval-4: layers 3,7,...,39
    check("fullAttention[0] linear", k.fullAttention[0] == false);
    check("fullAttention[3] full", k.fullAttention[3] == true);
  } catch (const std::exception &e) {
    std::fprintf(stderr, "ERROR: %s\n", e.what());
    return 1;
  } catch (...) {
    std::fprintf(stderr, "ERROR: unknown C++ exception\n");
    return 1;
  }

  // Case 2: an unsupported architecture must be rejected.
  {
    std::puts("  Case 2 - config_from_gguf rejects unsupported architecture:");
    Checkpoint ck(dummy);
    ck.load_gguf_kv(bad);
    bool threw = false;
    std::string err;
    try {
      ck.config_from_gguf(64000);
    } catch (const std::exception &e) {
      threw = true;
      err = e.what();
    }
    check("rejected (threw)", threw, err);
  }

  std::printf("qwen35moe: %zu check(s) failed\n", (unsigned long long)g_failures);
  return g_failures ? 1 : 0;
}
