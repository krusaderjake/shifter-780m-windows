// Native metadata-only config test for the Ornith (qwen35moe) architecture.
//
// Phase 3B.4E.2A.1. Verifies the metadata-only config entry point
// Checkpoint::load_gguf_kv() + config_from_gguf() builds the native Config from a
// synthetic qwen35moe.* GGUF metadata fixture WITHOUT any model weights, GPU,
// model construction, tokenizer, or weight/tensor-value reads.
//
//   * Case 1 (valid): block_count=41, nextn=1, interval=4 -> 40 primary, 10
//     full-attention, 30 GDN. All native Config fields asserted.
//   * Case 2: unsupported architecture -> config_from_gguf rejects it.
//   * Case 3 (invalid interval, isolated): interval=0 -> must throw.
//   * Case 4 (invalid nextn, isolated): nextn=42 >= block_count=41 -> must throw.
//   * Case 5 (invalid boundary, isolated): nextn=41 == block_count=41 -> must throw.
//   * Case 6 (invalid block_count, isolated): block_count=0 -> must throw.
//
// Each invalid case is tested independently (one invalid field per fixture) and
// asserts the parser threw. A check asserting k.layers != 40 or k.layers ==
// 0xFFFFFFFF would NOT be an acceptable rejection test -- the assertion is the
// exception, not a degenerate Config value.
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

// Assert that config_from_gguf() throws on a fixture isolating ONE invalid field.
// The assertion is the exception, not a degenerate Config value.
static void assert_throws(const path &dummy, const path &fx, const std::string &label) {
  Checkpoint ck(dummy);
  ck.load_gguf_kv(fx);
  bool threw = false;
  std::string err;
  try {
    ck.config_from_gguf(248320);
  } catch (const std::exception &e) {
    threw = true;
    err = e.what();
  }
  check(label + " -> threw", threw, err);
}

int main(int argc, char **argv) {
  std::setvbuf(stdout, nullptr, _IONBF, 0);
  const path exeDir = path(argv[0]).parent_path();
  const path fx = exeDir / ".." / ".." / "fixtures";
  const path dummy = (argc > 1 && argv[1] && argv[1][0]) ? path(argv[1]) : (fx / "ornith_meta_dummy.gguf");
  const path meta = (argc > 2 && argv[2] && argv[2][0]) ? path(argv[2]) : (fx / "ornith_meta_meta.gguf");
  const path bad = (argc > 3 && argv[3] && argv[3][0]) ? path(argv[3]) : (fx / "ornith_meta_bad.gguf");
  const path rejInterval = (argc > 4 && argv[4] && argv[4][0]) ? path(argv[4]) : (fx / "ornith_meta_reject_interval.gguf");
  const path rejNextn = (argc > 5 && argv[5] && argv[5][0]) ? path(argv[5]) : (fx / "ornith_meta_reject_nextn.gguf");
  const path rejBoundary = (argc > 6 && argv[6] && argv[6][0]) ? path(argv[6]) : (fx / "ornith_meta_reject_boundary.gguf");
  const path rejBlock0 = (argc > 7 && argv[7] && argv[7][0]) ? path(argv[7]) : (fx / "ornith_meta_reject_block0.gguf");

  if (!exists(dummy) || !exists(meta) || !exists(bad) || !exists(rejInterval) ||
      !exists(rejNextn) || !exists(rejBoundary) || !exists(rejBlock0)) {
    std::fprintf(stderr, "qwen35moe: ERROR: metadata fixture not found (need tools/pack_qwen35moe_meta.py):\n");
    std::fprintf(stderr, "   %s %s %s %s %s %s %s\n",
                 dummy.string().c_str(), meta.string().c_str(), bad.string().c_str(),
                 rejInterval.string().c_str(), rejNextn.string().c_str(),
                 rejBoundary.string().c_str(), rejBlock0.string().c_str());
    std::fprintf(stderr, "   run: python tools/pack_qwen35moe_meta.py %s/ornith_meta_dummy.gguf "
                         "%s/ornith_meta_meta.gguf %s/ornith_meta_bad.gguf %s/ornith_meta_reject_interval.gguf "
                         "%s/ornith_meta_reject_nextn.gguf %s/ornith_meta_reject_boundary.gguf "
                         "%s/ornith_meta_reject_block0.gguf\n",
                 fx.string().c_str(), fx.string().c_str(), fx.string().c_str(),
                 fx.string().c_str(), fx.string().c_str(), fx.string().c_str(), fx.string().c_str());
    return 2;
  }
  std::printf("qwen35moe: metadata-only config test (no weights / no GPU / no model):\n");
  std::printf("  dummy    = %s\n", dummy.string().c_str());
  std::printf("  meta     = %s\n", meta.string().c_str());
  std::printf("  bad      = %s\n", bad.string().c_str());
  std::printf("  rejInterval = %s\n", rejInterval.string().c_str());
  std::printf("  rejNextn   = %s\n", rejNextn.string().c_str());
  std::printf("  rejBoundary = %s\n", rejBoundary.string().c_str());
  std::printf("  rejBlock0  = %s\n", rejBlock0.string().c_str());

  // Case 1: build the native Config from the valid qwen35moe.* metadata (40
  // primary, 10 full-attention, 30 GDN).
  try {
    std::puts("  Case 1 - load_gguf_kv + config_from_gguf(248320) [valid 41/1/4]:");
    Checkpoint ck(dummy);                       // dummy -> parse_header path, no model load
    ck.load_gguf_kv(meta);                      // metadata-only KV walk, no tensor reads
    ck.config_from_gguf(248320);                 // dispatch -> config_from_qwen35moe
    const Config &k = ck.config();

    size_t nFull = std::count(k.fullAttention.begin(), k.fullAttention.end(), true);
    std::printf("    modelType=%s layers=%u hidden=%u heads=%u/%u headDim=%u vocab=%u "
                "experts=%u top-%u ff=%u/%u conv=%u rope=%u theta=%.0f eps=%.3g "
                "fullAttn=%llu/%llu\n",
                k.modelType.c_str(), k.layers, k.hidden, k.heads, k.kvHeads, k.headDim, k.vocab, k.experts,
                k.topK, k.expertFf, k.sharedFf, k.convKernel, k.rotaryDim, double(k.ropeTheta),
                double(k.eps), (unsigned long long)nFull, (unsigned long long)k.fullAttention.size());

    expectStr("modelType", k.modelType, std::string("qwen35_moe_text"));
    expect("layers", k.layers, (uint32_t)40);
    expect("hidden", k.hidden, (uint32_t)2048);
    expect("heads", k.heads, (uint32_t)16);
    expect("kvHeads", k.kvHeads, (uint32_t)2);
    expect("headDim", k.headDim, (uint32_t)256);
    expect("vocab", k.vocab, (uint32_t)248320);
    expect("experts", k.experts, (uint32_t)256);
    expect("topK", k.topK, (uint32_t)8);
    expect("expertFf", k.expertFf, (uint32_t)512);
    expect("sharedFf", k.sharedFf, (uint32_t)512);
    expect("convKernel", k.convKernel, (uint32_t)4);
    expect("rotaryDim", k.rotaryDim, (uint32_t)64);
    check("ropeTheta ~1e7", std::abs(double(k.ropeTheta) - 1e7) < 1.0);
    check("eps ~1e-5 (f32)", std::abs(double(k.eps) - 1e-5) < 1e-5);
    expect("fullAttention.size", k.fullAttention.size(), (size_t)40);
    expect("fullAttention true count", nFull, (size_t)10);             // interval-4: layers 3,7,...,39
    check("fullAttention[0] linear", k.fullAttention[0] == false);
    check("fullAttention[3] full", k.fullAttention[3] == true);
    {
      size_t nFalse = k.fullAttention.size() - nFull;
      expect("fullAttention false count", nFalse, (size_t)30);
      static const uint32_t fa[] = {3u,7u,11u,15u,19u,23u,27u,31u,35u,39u};
      std::vector<uint32_t> gotFa;
      std::vector<uint32_t> expFa(fa, fa + sizeof(fa) / sizeof(fa[0]));
      for (size_t L = 0; L < k.fullAttention.size(); ++L)
        if (k.fullAttention[L]) gotFa.push_back((uint32_t)L);
      check("fullAttention exact FA indices (3,7,11,15,19,23,27,31,35,39)", gotFa == expFa,
            std::to_string(gotFa.size()));
      expect("GDN linKeyHeads", k.linKeyHeads, (uint32_t)16);
      expect("GDN linValueHeads", k.linValueHeads, (uint32_t)32);
      expect("GDN linKeyDim", k.linKeyDim, (uint32_t)128);
      expect("GDN linValueDim", k.linValueDim, (uint32_t)128);
      expect("GDN convKernel", k.convKernel, (uint32_t)4);
    }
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
      ck.config_from_gguf(248320);
    } catch (const std::exception &e) {
      threw = true;
      err = e.what();
    }
    check("rejected (threw)", threw, err);
  }

  // Cases 3-6: each invalid field is rejected independently (one invalid field per
  // fixture). The assertion is the exception, not a degenerate Config value.
  {
    std::puts("  Cases 3-6 - independent rejection of each invalid metadata field:");
    assert_throws(dummy, rejInterval, "interval=0 (invalid full_attention_interval)");
    assert_throws(dummy, rejNextn, "nextn=42 (nextn >= block_count)");
    assert_throws(dummy, rejBoundary, "nextn=41 (nextn == block_count boundary)");
    assert_throws(dummy, rejBlock0, "block_count=0 (invalid block_count)");
  }

  std::printf("qwen35moe: %zu check(s) failed\n", (unsigned long long)g_failures);
  return g_failures ? 1 : 0;
}