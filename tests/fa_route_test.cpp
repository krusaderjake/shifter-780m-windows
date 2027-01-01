// Deterministic capability-aware FA prefill routing decision (Phase 3B.4D.2A).
// Pure C++: no Vulkan. Exercises fa_route / fa_lowmem_geometry_ok from
// fa_route.hpp and reports the exact decision for each case.
#include "../src/fa_route.hpp"

#include <cstdint>
#include <cstdio>
#include <stdexcept>

using eng::fa_route;
using eng::fa_lowmem_geometry_ok;
using eng::FaRoute;

static int checks = 0;

static void expect(FaRoute::Kind expected, uint64_t dense, uint64_t lowmem,
                   uint64_t limit, const char *label) {
  const auto r = fa_route(dense, lowmem, limit);
  checks++;
  std::fprintf(stderr,
      "[%s] %s -> %s (dense=%llu lowmem=%llu limit=%llu)\n",
      (r.kind == expected ? "ok  " : "FAIL"), label,
      (r.kind == FaRoute::Production ? "Production" :
       r.kind == FaRoute::Lowmem ? "Lowmem" : "Unsupported"),
      (unsigned long long)dense, (unsigned long long)lowmem,
      (unsigned long long)limit);
  if (r.kind != expected)
    throw std::runtime_error("fa_route: wrong decision for " + std::string(label));
}

static void expectGeom(bool expected, uint32_t nh, uint32_t nkv, const char *label) {
  const bool got = fa_lowmem_geometry_ok(nh, nkv);  // short-circuits before modulo
  checks++;
  std::fprintf(stderr, "[%s] %s nh=%u nkv=%u -> %s\n",
      (got == expected ? "ok  " : "FAIL"), label, nh, nkv, got ? "ok" : "no");
  if (got != expected)
    throw std::runtime_error("fa_lowmem_geometry_ok: wrong for " + std::string(label));
}

int main() {
  // Routing: production dense fits / exceeds-but-lowmem-fits / neither /
  // unknown-limit / boundary conditions.
  expect(FaRoute::Production, 1000, 512, 32768, "dense fits");
  expect(FaRoute::Lowmem, 55296, 512, 32768, "dense exceeds, lowmem fits (780M)");
  expect(FaRoute::Unsupported, 55296, 40000, 32768, "both exceed");
  expect(FaRoute::Lowmem, 55295, 512, 0, "unknown limit");
  expect(FaRoute::Production, 32768, 512, 32768, "dense == limit");
  expect(FaRoute::Lowmem, 32769, 512, 32768, "dense == limit+1");

  // Tri-state: distinguish "unknown" (reflected == false) from verified "zero".
  // An unverified dense requirement must never route to Production; a verified
  // zero-byte requirement fits and routes to Production.
  {
    const auto rUnknown = fa_route(eng::SharedMem{false, 0}, 512, 32768u);
    checks++;
    std::fprintf(stderr,
        "[%s] unknown dense (reflected=false, 0 B) -> %s\n",
        (rUnknown.kind == FaRoute::Lowmem ? "ok  " : "FAIL"),
        (rUnknown.kind == FaRoute::Production ? "Production" :
         rUnknown.kind == FaRoute::Lowmem ? "Lowmem" : "Unsupported"));
    if (rUnknown.kind != FaRoute::Lowmem)
      throw std::runtime_error("fa_route: wrong decision for unknown dense");
  }
  {
    const auto rZero = fa_route(eng::SharedMem{true, 0}, 512, 32768u);
    checks++;
    std::fprintf(stderr,
        "[%s] verified zero dense (reflected=true, 0 B) -> %s\n",
        (rZero.kind == FaRoute::Production ? "ok  " : "FAIL"),
        (rZero.kind == FaRoute::Production ? "Production" :
         rZero.kind == FaRoute::Lowmem ? "Lowmem" : "Unsupported"));
    if (rZero.kind != FaRoute::Production)
      throw std::runtime_error("fa_route: wrong decision for verified zero");
  }

  // Geometry: clean GQA splits acceptable; non-divisible / zero rejected.
  expectGeom(true, 16, 2, "GQA 16/2");
  expectGeom(true, 24, 8, "GQA 24/8");
  expectGeom(true, 16, 16, "GQA 16/16");
  expectGeom(false, 16, 3, "GQA 16/3 non-divisible");
  expectGeom(false, 0, 2, "zero nh");
  expectGeom(false, 16, 0, "zero nkv");

  std::fprintf(stderr, "fa_route_test: %d checks passed\n", checks);
}
