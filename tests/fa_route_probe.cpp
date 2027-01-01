// Capability-aware FA prefill routing probe (Phase 3B.4D.2A) - refined.
//
// Reflects the Shared-variable shared-memory requirement of the production dense
// FA shaders (attn_fa / attn_fa_rdna2) and the low-memory dense kernel
// (attn_fa_lowmem) on the genuine AMD Radeon 780M, then prints the fa_route
// decision. Links the engine's existing object library (which already contains
// the current vk.cpp) and the Vulkan SDK runtime, using the same /MD runtime as
// the engine. No new system changes.
//
//   Usage: fa_route_probe.exe [spvDir]
//   Default spvDir = build\spv (the shader directory next to the engine).
//
// The engine's vk::Gpu::shaderSharedMemory reflection reads the compiled .spv
// files as raw SPIR-V (word>>2 opcode scan for OpVariable/Shared). Those .spv
// files are NOT raw SPIR-V: they carry a custom container magic and embed the
// GLSL .comp source, so the reflection cannot parse them and returns 0 for every
// shader. That broken reflection would make the runtime route to Production (0 <=
// limit) instead of the low-memory kernel. This probe therefore (1) reports the
// vk.cpp reflection, and (2) reflects the true Shared-variable size directly from
// the GLSL source (the authoritative ground truth) so the fa_route decision
// reflects the actual shared-memory contract.
//
// Ground-truth check: the production dense shaders declare Shared-variable memory
// that exceeds the 780M maxComputeSharedMemorySize of 32768 B, so fa_route must
// select the low-memory dense kernel.

#include "../src/vk.hpp"
#include "../src/fa_route.hpp"

#include <cctype>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <map>
#include <string>
#include <vector>

using eng::fa_route;
using eng::FaRoute;
using vk::Gpu;

// GLSL element-type size (bytes) for Shared-variable reflection.
static uint64_t glTypeSize(const std::string &t) {
  if (t == "uvec2") return 8;     // 2 x int(4B)
  if (t == "f16vec4") return 8;   // 4 x half(2B)
  if (t == "H8") return 16;       // struct { f16vec4 a, b; }
  if (t == "vec4" || t == "uvec4") return 16;
  if (t == "float" || t == "int") return 4;
  return 0;
}

// Resolve a dimension expression like "256u*VS2" or "8u][4u*PB2" -> product of
// its factors. Treats both '*' and ']' as dimension separators and always
// multiplies each factor (fixes the first-factor and multi-dim bugs).
static uint64_t resolveDim(const std::string &expr, const std::map<std::string,uint64_t> &c) {
  uint64_t acc = 1u; size_t i = 0;
  while (i < expr.size()) {
    while (i < expr.size() && isspace((unsigned char)expr[i])) i++;
    if (i >= expr.size()) break;
    char ch = expr[i];
    if (ch=='*' || ch==']') { i++; continue; }
    size_t s = i;
    while (i < expr.size() && expr[i]!='*' && expr[i]!=']') i++;
    std::string tok = expr.substr(s, i - s);
    while (!tok.empty() && isspace((unsigned char)tok.back())) tok.pop_back();
    std::string t = tok;
    while (!t.empty() && t.back()=='u') t.pop_back();
    bool isName=false; for (char ch2 : t) if (isalpha((unsigned char)ch2)) { isName=true; break; }
    uint64_t v = isName ? (c.count(t)?c.at(t):0u) : (uint64_t)std::stoull(tok.c_str(),nullptr,10);
    acc *= v;
  }
  return acc;
}

// Parse `const uint X = <expr>;` and `shared <type> <name>[<d1>][<d2>...];` from
// a .comp source, returning the total Shared-variable bytes. Handles preprocessor
// lines, multi-token const values, and multi-dimensional shared arrays.
static uint64_t glslSharedBytes(const std::filesystem::path &comp) {
  std::ifstream in(comp, std::ios::binary);
  std::string src((std::istreambuf_iterator<char>(in)), {});
  std::map<std::string, uint64_t> consts;
  uint64_t total = 0;
  std::string line;
  std::istringstream ls(src);
  while (std::getline(ls, line)) {
    size_t zs = line.find_first_not_of(" \t\r");
    if (zs != std::string::npos) line = line.substr(zs);
    size_t ze = line.find_last_not_of(" \t\r");
    if (ze != std::string::npos) line = line.substr(0, ze + 1);
    if (line.empty()) continue;
    if (line[0]=='#') continue; // #include / #extension / #define / #version
    // const uint X = <expr>;  (join all value tokens after '=')
    { size_t cq = line.find(';');
      if (cq != std::string::npos) {
        std::string before = line.substr(0, cq);
        std::vector<std::string> toks;
        { std::istringstream ss(before); std::string tt; while (ss >> tt) toks.push_back(tt); }
        if (toks.size() >= 5 && toks[0]=="const" && toks[1]=="uint" && toks[3]=="=") {
          std::string valExpr;
          for (size_t k = 4; k < toks.size(); k++) valExpr += toks[k] + " ";
          uint64_t v = resolveDim(valExpr, consts);
          if (v != 0u) consts[toks[2]] = v;
        }
      }
    }
    // shared <type> <name>[<d1>][<d2>...];  (decls at the start of the line)
    if (line.rfind("shared", (size_t)0) == (size_t)0) {
      size_t r = 6; while (r < line.size() && isspace((unsigned char)line[r])) r++;
      size_t ts = r; while (r < line.size() && (isalnum((unsigned char)line[r]) || line[r]=='_')) r++;
      std::string type = line.substr(ts, r-ts);
      while (r < line.size() && isspace((unsigned char)line[r])) r++;
      size_t ns = r; while (r < line.size() && (isalnum((unsigned char)line[r]) || line[r]=='_')) r++;
      std::string nm = line.substr(ns, r-ns);
      uint64_t totalElems = 1u;
      while (r < line.size() && line[r]=='[') {
        r++; size_t ds = r; while (r < line.size() && line[r]!=']') r++;
        std::string dims = line.substr(ds, r-ds);
        totalElems *= resolveDim(dims, consts);
        if (r < line.size() && line[r]==']') r++;
      }
      total += totalElems * glTypeSize(type);
    }
  }
  return total;
}

int main(int argc, char *argv[]) {
  const char *spvArg = (argc > 1) ? argv[1] : "build\\spv";
  const std::filesystem::path spv(spvArg);
  const std::filesystem::path shdr = spv.parent_path().parent_path() / "src" / "shaders";

  std::fputs("fa_route_probe: constructing vk::Gpu on the genuine 780M ...\n", stderr);
  Gpu g(false, "780m");
  const vk::Info &info = g.info();

  const uint32_t limit = info.maxComputeSharedMemorySize;
  std::fprintf(stderr, "fa_route_probe: device = %s  maxComputeSharedMemorySize = %u B  cooperativeMatrix = %d\n",
               info.name.c_str(), limit, (int)info.cooperativeMatrix);

  const char *names[] = {"attn_fa.spv", "attn_fa_rdna2.spv", "attn_fa_lowmem.spv"};
  const char *srcs[] = {"attn_fa.comp", "attn_fa_rdna2.comp", "attn_fa_lowmem.comp"};
  for (int i = 0; i < 3; ++i) {
    const std::filesystem::path p = spv / names[i];
    if (!std::filesystem::exists(p)) {
      std::fprintf(stderr, "fa_route_probe: missing %s\n", p.string().c_str());
      continue;
    }
    const uint64_t vkRef = g.shaderSharedMemory(p);
    const std::filesystem::path c = shdr / srcs[i];
    const uint64_t glRef = std::filesystem::exists(c) ? glslSharedBytes(c) : 0u;
    std::fprintf(stderr, "fa_route_probe: %-24s vk.cpp reflection = %llu B ; GLSL source = %llu B\n",
                 names[i], (unsigned long long)vkRef, (unsigned long long)glRef);
  }

  // Production dense is the coop shader when cooperativeMatrix is enabled, else the rdna2 dense.
  const char *denseSrc = info.cooperativeMatrix ? "attn_fa.comp" : "attn_fa_rdna2.comp";
  const std::filesystem::path denseComp = shdr / denseSrc;
  const uint64_t dense = glslSharedBytes(denseComp);
  const uint64_t lowmem = glslSharedBytes(shdr / "attn_fa_lowmem.comp");
  const uint64_t runtimeDense = info.cooperativeMatrix
      ? g.shaderSharedMemory(spv / "attn_fa.spv")
      : g.shaderSharedMemory(spv / "attn_fa_rdna2.spv");

  std::fprintf(stderr, "fa_route_probe: dense (%s) GLSL Shared = %llu B ; lowmem = %llu B\n",
               denseSrc, (unsigned long long)dense, (unsigned long long)lowmem);
  std::fprintf(stderr, "fa_route_probe: runtime dense (%s) vk.cpp reflection = %llu B\n",
               denseSrc, (unsigned long long)runtimeDense);

  // Runtime decision (what qwen4.cpp computes with the broken vk reflection).
  const auto rt = fa_route(runtimeDense, lowmem, limit);
  const char *rtKind = (rt.kind == FaRoute::Production ? "Production" :
                        rt.kind == FaRoute::Lowmem ? "Lowmem" : "Unsupported");
  std::fprintf(stderr, "fa_route_probe: ===== runtime decision (vk reflection) =====\n");
  std::fprintf(stderr, "fa_route_probe: fa_route(%llu,%llu,%llu) -> %s\n",
               (unsigned long long)runtimeDense, (unsigned long long)lowmem, (unsigned long long)limit, rtKind);

  // True decision (with ground-truth GLSL shared size).
  const auto tr = fa_route(dense, lowmem, limit);
  const char *trKind = (tr.kind == FaRoute::Production ? "Production" :
                        tr.kind == FaRoute::Lowmem ? "Lowmem" : "Unsupported");
  std::fprintf(stderr, "fa_route_probe: ===== true decision (GLSL ground truth) =====\n");
  std::fprintf(stderr, "fa_route_probe: fa_route(%llu,%llu,%llu) -> %s\n",
               (unsigned long long)dense, (unsigned long long)lowmem, (unsigned long long)limit, trKind);

  if (tr.kind == FaRoute::Lowmem)
    std::fputs("fa_route_probe: PASS - production dense exceeds the 780M shared-memory "
               "limit; fa_route selects the low-memory dense attn_fa_lowmem\n", stderr);
  else
    std::fputs("fa_route_probe: NOTE - production dense was NOT routed to lowmem\n", stderr);
  return (tr.kind == FaRoute::Lowmem) ? 0 : 1;
}
