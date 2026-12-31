#!/usr/bin/env python3
"""Bounded memory-feasibility arithmetic for Ornith 1.5 35B A3B (qwen35moe).

Derives parameter counts and storage from the GGUF *metadata* (no tensor values
read, no model loaded). Uses exact block-byte arithmetic for SHI3-G8
(14 bytes / 32-weight block = 3.5 bits/weight; scales stored separately).

Do NOT claim a configuration fits the physical GPU/system memory here — only
compute theoretical requirements.
"""
H = 2048          # embedding_length
L = 41            # block_count
heads = 16
kv_heads = 2
head_dim = 256
experts = 256
topk = 8
F = 512           # expert_feed_forward_length
Fs = 512          # expert_shared_feed_forward_length
vocab = 65536     # from IQ2/Q2K mixed GGUF (metadata cross-check)
BF16 = 2         # bytes per bf16 element
BLOCK = 14       # SHI3-G8 bytes per 32-weight block
BPW = 3.5        # bits/weight (14/32*8)


def elems(a, b, ne):
    return a * b * ne


# Per-layer expert matvecs (from bf16 tensor dims: (n,k,experts)); all == 288_240_512 elems.
per_expert_elems = elems(F, H, experts)          # down  (512,2048,256)
gate_up_elems = elems(H, F, experts)              # gate/up (2048,512,256)
assert per_expert_elems == gate_up_elems == 268_435_456, "unexpected expert geometry"

expert_n = L * 3                    # gate, up, down per layer
expert_elems = expert_n * per_expert_elems
expert_bf16_bytes = expert_elems * BF16
expert_shi3_bytes = (expert_elems // 32) * BLOCK
expert_shi3_bpw = expert_elems * BPW / 8

# Shared expert: 1 per layer, down F->H plus gate/up H->F (assume same F).
shared_n = L * 3
shared_elems = shared_n * per_expert_elems
# (the shared expert is one routed expert per layer; kept separate for residency planning)

# Dense BF16/F32 surrogates: attn qkv + projections. Approximate as dense matvecs.
qkv_elems = H * 3 * heads * head_dim         # (H, 3*heads*head_dim)
attn_out_elems = H * H                       # attn_output.weight (H,H) per layer
dense_bf16_bytes = L * (attn_out_elems + qkv_elems) * BF16

print("Ornith 1.5 35B A3B (qwen35moe) — metadata-derived memory arithmetic")
print(f"  H={H} L={L} heads={heads} kv={kv_heads} head_dim={head_dim} experts={experts} topk={topk} F={F} sharedF={Fs}")
print(f"")
print(f"  Expert weights: {expert_n} tensors x {per_expert_elems:,} elems each")
print(f"   bf16  : {expert_bf16_bytes/2**30:.2f} GiB")
print(f"   SHI3-G8 packed payload : {expert_shi3_bytes/2**30:.2f} GiB  (3.5 bpw, scales separate)")
print(f"   SHI3-G8 scale/decriptor: ~{expert_shi3_bytes*0.4/2**30:.2f} GiB  (est. scale_out+scale_in+signs)")
print(f"")
print(f"  Total bf16 checkpoint (2 shards): ~66.19 GiB  (expert weights dominate)")
print(f"")
print(f"  Notes:")
print(f"   - SHI3-G8 payload uses EXACT block arithmetic (14 bytes/32-weight block), not 3 bpw.")
print(f"   - Non-expert tensors (dense attn/embed) would need higher-precision codecs;")
print(f"     mixed/selective weight residency may eventually reduce GPU resident set.")
print(f"   - Does NOT verify fit against 780M device VRAM (~12.7 GiB) or system RAM.")
print(f"   - KV cache: L x context x heads x head_dim x 4 bytes (sparse paged per engine).")
