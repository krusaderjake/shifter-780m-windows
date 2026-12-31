
#include "fa_slice.hpp"
#include <cstdio>
#include <stdexcept>

#ifdef TEST_FA_GPU
#include "vk.hpp"
#include <cstring>
#include <filesystem>
#include <random>
#include <vector>
#endif

#if !defined(__clang__) && !defined(__GNUC__)
// MSVC lacks the GCC/clang _Float16 extension. Provide a genuine IEEE 754
// binary16 (half precision) compatibility type so the GPU test still compiles
// on MSVC. Used only inside the #ifdef TEST_FA_GPU block, which requires a
// Vulkan GPU + the attn_fa.spv shader to actually run.
namespace {
struct _Float16 {
  uint16_t bits;
  _Float16() : bits(0) {}
  explicit _Float16(float v) { bits = f32_to_f16bits(v); }
  operator float() const { return f16bits_to_f32(bits); }
};
static uint16_t f32_to_f16bits(float f) {
  uint32_t x; std::memcpy(&x, &f, sizeof x);
  uint32_t sign = x & 0x80000000u;
  uint32_t exp, mant; uint16_t out;
  if (x == 0) return (uint16_t)(sign >> 15);
  sign >>= 15;
  exp = (x >> 8) & 0x7ffu;
  mant = x & 0x7fffffffu;
  if (exp < 0x0cEu) {
    const uint32_t shift = 0x0fE - exp + 7u;
    const uint32_t guard = (mant >> (shift - 1)) & 1u;
    const uint32_t round = guard + (mant >> shift ? 1u : 0u);
    mant = round << (shift - 10);
    exp = 0;
  } else if (exp <= 0x0cEu) {
    const uint32_t shift = exp - 0x0cEu + 1u;
    const uint32_t guard = (mant >> (shift - 1)) & 1u;
    const uint32_t round = guard + (mant >> shift ? 1u : 0u);
    mant = round >> 1;
    exp = round == 0 ? 1u : (uint16_t)((exp - 0x0cEu) + 1u);
  } else {
    exp = 0x1ffu; mant = 0;
  }
  out = (uint16_t)((sign >> 15) | (uint16_t)((exp << 10) | (mant & 0x3ffu)));
  return out;
}
static float f16bits_to_f32(uint16_t h) {
  const uint32_t sign = (uint32_t(h) & 0x8000u) << 16;
  const uint32_t exp = (uint32_t(h) >> 10) & 0x1fu;
  const uint32_t mant = uint32_t(h) & 0x3ffu;
  float out;
  if (exp == 0) {
    if (mant == 0) return *(const float*)&sign;
    uint32_t m = mant, shift = 0;
    while ((m << (shift + 1u)) < 0x800000u) ++shift; // align MSB to bit 23
    const uint32_t e = 125u - shift;
    const uint32_t x = sign | (e << 23u) | ((m << shift) & 0x7fffffu);
    return *(const float*)&x;
  } else if (exp == 0x1fu) {
    return *(const float*)&(sign | 0x7f800000u);
  } else {
    const uint32_t x = sign | (mant << (exp + 82u)) | ((exp - 15u) << 127u);
    return *(const float*)&x;
  }
}
} // namespace
#endif


using namespace eng;
static void check(bool ok) {
  if (!ok) throw std::runtime_error("invalid attention slice");
}

int main(int argc, char **argv) {
  constexpr uint32_t heads = 16, kv = 2, dim = heads * 256, stride = 9216;
  FaPush input{64, 128, 256, 512, 1024, heads, kv, 0, 262144, 4096, stride};
  static_assert(sizeof(FaPush) == 80);
  for (uint32_t end : {32768u, 65536u, 131071u, 131072u, 135168u, 147456u,
                       163840u, 167936u, 196608u, 229375u, 262143u, 262144u}) {
    for (input.T = 1; input.T <= 4096; ++input.T) {
      input.pos0 = end - input.T;
      check(fa_slice_step(input, nullptr) == input.T);
      check(fa_slice_step(input, "0") == input.T);
      const auto plain = fa_slice_step(input, "1");
      const auto step = fa_slice_step(input, "aligned");
      check(step && step <= plain && (input.T - 1) % step <= (input.T - 1) % plain);
      check((input.T - 1) / step <= (input.T - 1) / plain + 2);
      if (end < 131072) check(step == plain);
      uint32_t done = 0;
      while (done < input.T) {
        auto a = fa_query_tile(input, done, step);
        check(done % 16 == 0 && a.pos0 == input.pos0 + done && a.T > 0);
        check(uint64_t(a.T) * end <= (128ull << 20));
        check(a.qh == input.qh + done * dim * 2 && a.out == input.out + done * dim * 2);
        check(a.gate == input.gate + done * stride * 4);
        check(a.kcache == input.kcache && a.vcache == input.vcache && a.capacity == input.capacity);
        done += a.T;
      }
      check(done == input.T);
    }
  }
  input.T = 4096;
  input.pos0 = 262144 - input.T;
  check(fa_slice_step(input, "1") == 512 && fa_slice_step(input, "aligned") == 480);
  input.pos0 = 135168 - input.T;
  check(fa_slice_step(input, "aligned") == 672);
  input.nkv = 4;
  check(fa_slice_step(input, "aligned") == input.T);
  std::puts("PASS CPU slice geometry and bounds");
#ifndef TEST_FA_GPU
  (void)argc;
  (void)argv;
#else
  if (argc != 2) return 2;
  constexpr unsigned cap = 4096;
  vk::Gpu g;
  constexpr unsigned batch = 512, guard = 128, bytes = batch*dim*2+2*guard;
  auto q = g.alloc_host(batch*dim*2, "query");
  auto k = g.alloc_host(cap*kv*512, "key");
  auto v = g.alloc_host(cap*kv*512, "value");
  auto gate = g.alloc_host(batch*stride*4, "gate");
  auto out = g.alloc_host(bytes, "out");
  std::mt19937 rng(872951);
  std::uniform_real_distribution<float> d(-1,1);
  for (auto *b : {&q,&k,&v}) {
    auto x = static_cast<_Float16 *>(b->map);
    for (size_t i=0; i<b->size/2; ++i) x[i] = _Float16(d(rng));
  }
  for (unsigned i=0; i<batch*stride; ++i) static_cast<float *>(gate.map)[i] = d(rng);
  const auto pipe = g.pipeline(std::filesystem::path(argv[1]) / "attn_fa.spv", sizeof(FaPush), {1u, 0u});
  std::vector<char> ref(bytes);
  for (uint32_t pos : {0u, 37u, 4096u - batch}) {
    for (uint32_t n : {17u, 63u, 133u, 499u, batch}) {
      FaPush p{q.address, k.address, v.address, gate.address, out.address + guard, heads, kv, pos, cap, n, stride};
      auto launch = [&](uint32_t step) {
        std::memset(out.map, 0x55, bytes);
        for (uint32_t i = 0; i < n; i += step) {
          g.begin();
          auto a = fa_query_tile(p, i, step);
          g.dispatch(pipe, a, (a.T + 15) / 16, kv);
          g.host_barrier();
          g.submit_wait();
        }
      };
      launch(n);
      std::memcpy(ref.data(), out.map, bytes);
      for (unsigned i = 0; i < bytes; ++i)
        if (i < guard || i >= guard + n * dim * 2) check(ref[i] == 0x55);
      for (uint32_t step : {16u, 80u, 256u}) {
        launch(step);
        check(!std::memcmp(ref.data(), out.map, bytes));
      }
    }
  }
  std::puts("PASS bitwise GPU slice comparison and guard regions");
#endif
}
