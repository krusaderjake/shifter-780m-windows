#include <cctype>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <sstream>
#include <string>
#include <vector>

static uint64_t glTypeSize(const std::string &t) {
  if (t == "uvec2") return 8;
  if (t == "f16vec4") return 8;
  if (t == "H8") return 16;
  if (t == "vec4" || t == "uvec4") return 16;
  if (t == "float" || t == "int") return 4;
  return 0;
}

static uint64_t resolveDim(const std::string &expr, const std::map<std::string,uint64_t> &c) {
  uint64_t acc = 1u; size_t i = 0;
  while (i < expr.size()) {
    while (i < expr.size() && isspace((unsigned char)expr[i])) i++;
    if (i >= expr.size()) break;
    char ch = expr[i];
    if (ch=='*' || ch==']') { i++; continue; }   // dimension separators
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

static uint64_t glslSharedBytes(const std::filesystem::path &comp) {
  std::ifstream in(comp, std::ios::binary);
  std::string src((std::istreambuf_iterator<char>(in)), {});
  std::map<std::string,uint64_t> consts;
  uint64_t total = 0;
  std::string line;
  std::istringstream ls(src);
  while (std::getline(ls, line)) {
    size_t zs = line.find_first_not_of(" \t\r");
    if (zs != std::string::npos) line = line.substr(zs);
    size_t ze = line.find_last_not_of(" \t\r");
    if (ze != std::string::npos) line = line.substr(0, ze+1);
    if (line.empty()) continue;
    if (line[0]=='#') continue;
    // const uint X = <expr>;  (join all value tokens after '=')
    { size_t cq = line.find(';');
      if (cq != std::string::npos) {
        std::string before = line.substr(0, cq);
        std::vector<std::string> toks;
        { std::istringstream ss(before); std::string tt; while(ss>>tt) toks.push_back(tt); }
        if (toks.size()>=5 && toks[0]=="const" && toks[1]=="uint" && toks[3]=="=") {
          std::string valExpr;
          for (size_t k = 4; k < toks.size(); k++) valExpr += toks[k] + " ";
          uint64_t v = resolveDim(valExpr, consts);
          if (v!=0u) consts[toks[2]] = v;
          std::fprintf(stderr, "iso: const %-10s = %zu\n", toks[2].c_str(), v);
        }
      }
    }
    // shared <type> <name>[<d1>][<d2>...];  (decls at line start)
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
      std::fprintf(stderr, "iso: shared %-6s %-8s elems=%zu type=%zuB add=%zu\n",
                   type.c_str(), nm.c_str(), totalElems, glTypeSize(type), totalElems*glTypeSize(type));
    }
  }
  return total;
}

int main(int argc, char *argv[]) {
  std::fprintf(stderr, "iso: %s\n", argv[1]);
  uint64_t r = glslSharedBytes(argv[1]);
  std::fprintf(stderr, "iso result = %zu\n", r);
  std::fputs("iso: done\n", stderr);
  return 0;
}
