// Ornith (qwen35moe) GDN dense-tensor packing transforms.
//
// Phase 3B.4E.3B.3A. Header-only, inline reimplementation of the three dense
// packing *transforms* factored out of Checkpoint::load_gguf_experts (the GDN
// section of load_layer). These are pure payload re-organizations applied to
// std::vector<float> weight buffers BEFORE the existing reg_dense / reg_vec
// dense registration in the loader. The registration itself (and the f32()
// tensor fetches) stay in the loader; only the packing transforms move here so
// the loader and a numerical test exercise the SAME functions.
//
// The transforms:
//   transpose_convolution  : tap-major reorg of the 1-D conv kernel.
//                            input [C][4] (row-major) -> output [4][C]
//                            (dest[tap*C+ch] = src[ch*4+tap]); kept BF16 in the loader.
//   swap_alpha_beta        : [beta | alpha] -> [alpha | beta] block swap of two
//                            VH*H float blocks; kept BF16 in the loader.
//   a_log_transform        : -exp(A_log) log(-x) decay (each value must be < 0);
//                            rejects nonfinite input; kept FP32 in the loader.
//
// Metadata/packing scope only: these functions NEVER read a model, NEVER
// dequantize weights, and NEVER route to production. They transform a weight
// buffer; the loader supplies the buffer.

#pragma once
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>
#include <cmath>

namespace ornith {

// Tap-major reorg of the GDN 1-D conv kernel: input [C][4] row-major ->
// output [4][C], dest[tap*C+ch] = src[ch*4+tap]. C is the row count of the
// input (the convolution length, e.g. 2*KD+VD). Same transform the loader
// used inline as `transpose4` before this module.
inline std::vector<float> transpose_convolution(const std::vector<float> &raw, uint32_t C) {
  if (raw.size() < size_t(C) * 4u)
    throw std::runtime_error("transpose_convolution: input smaller than " + std::to_string(C) + " rows x 4");
  std::vector<float> t(size_t(4u) * C);
  for (uint32_t c = 0; c < C; ++c)
    for (uint32_t j = 0; j < 4u; ++j)
      t[size_t(j) * C + c] = raw[size_t(c) * 4u + j];
  return t;
}

// Block swap of the GDN a-projection tensor: [beta | alpha] -> [alpha | beta].
// The input holds two VH*H float blocks (first = beta, second = alpha); the
// output is alpha-first, beta-second. The loader keeps this BF16.
inline std::vector<float> swap_alpha_beta(const std::vector<float> &ba, uint32_t VH, uint32_t H) {
  const size_t block = size_t(VH) * H;
  if (ba.size() < size_t(2u) * block)
    throw std::runtime_error("swap_alpha_beta: input smaller than 2 blocks of " + std::to_string(block));
  std::vector<float> out(size_t(2u) * block);
  std::memcpy(out.data(), &ba[block], block * 4);   // 2nd block (alpha) -> first
  std::memcpy(&out[block], ba.data(), block * 4);   // 1st block (beta)  -> second
  return out;
}

// GDN a-log transform: -exp(A_log) -> log(-x). Every input value must be
// finite AND strictly < 0 (i.e. -exp(A_log) in (-inf, 0)); otherwise it is
// rejected. Returns the mutated vector in place (FP32, as the loader registers).
inline void a_log_transform(std::vector<float> &a) {
  for (float &x : a) {
    if (!(x < 0.0f) || !std::isfinite(x))
      throw std::runtime_error("a_log_transform: expected -exp(A_log) finite and < 0");
    x = std::log(-x);
  }
}

// Concatenate the separate Ornith QKV and gate projections into the single GDN
// query projection [Q | K | V | Z]. Ornith stores these as two safetensor
// tensors (attn_qkv + attn_gate) with NO head permutations, so the concatenation
// is simply the qkv rows followed by the gate (Z) rows. Validates the row and
// dimension counts and rejects (throws) on any mismatch. H is the shared
// projection width (rows * H == payload).
inline std::vector<float> concat_qkv_gate(const std::vector<float> &qkv, const std::vector<float> &gate,
          uint64_t expectQkvRows, uint64_t expectGateRows, uint64_t H) {
  const size_t qkvBytes = size_t(expectQkvRows) * H, gateBytes = size_t(expectGateRows) * H;
  if (qkv.size() < qkvBytes)
    throw std::runtime_error("concat_qkv_gate: attn_qkv smaller than " + std::to_string(expectQkvRows) +
                             " rows x " + std::to_string(H));
  if (gate.size() < gateBytes)
    throw std::runtime_error("concat_qkv_gate: attn_gate smaller than " + std::to_string(expectGateRows) +
                             " rows x " + std::to_string(H));
  std::vector<float> out(qkvBytes + gateBytes);
  std::memcpy(out.data(), qkv.data(), qkvBytes * sizeof(float));
  std::memcpy(out.data() + qkvBytes, gate.data(), gateBytes * sizeof(float));
  return out;
}

// Concatenate the separate Ornith alpha and beta projections into the single
// GDN a-projection [alpha | beta]. Ornith stores these as two safetensor
// tensors (ssm_alpha + ssm_beta) with NO swap. The concatenation is simply the
// alpha rows followed by the beta rows. Validates the row and dimension counts
// and rejects (throws) on any mismatch. H is the shared projection width.
inline std::vector<float> concat_alpha_beta(const std::vector<float> &alpha, const std::vector<float> &beta,
          uint64_t expectAlphaRows, uint64_t expectBetaRows, uint64_t H) {
  const size_t alphaBytes = size_t(expectAlphaRows) * H, betaBytes = size_t(expectBetaRows) * H;
  if (alpha.size() < alphaBytes)
    throw std::runtime_error("concat_alpha_beta: ssm_alpha smaller than " + std::to_string(expectAlphaRows) +
                             " rows x " + std::to_string(H));
  if (beta.size() < betaBytes)
    throw std::runtime_error("concat_alpha_beta: ssm_beta smaller than " + std::to_string(expectBetaRows) +
                             " rows x " + std::to_string(H));
  std::vector<float> out(alphaBytes + betaBytes);
  std::memcpy(out.data(), alpha.data(), alphaBytes * sizeof(float));
  std::memcpy(out.data() + alphaBytes, beta.data(), betaBytes * sizeof(float));
  return out;
}

} // namespace ornith
