#!/usr/bin/env python3
"""Synthetic metadata-only GGUF packer for the Ornith (qwen35moe) config path.

Phase 3B.4B. Emits GGUF files that carry *metadata only* (the KV section) and
no tensor values / no shards. Metadata-only by construction: the C++ reader
Checkpoint::load_gguf_kv() walks the KV section and config_from_gguf() builds
the native Config; neither reads tensor data nor materializes a shard.

Writes four files:
  OUT_dummy.gguf   a valid Shifter GGUF (schema/profile/model_map, NO
                   general.architecture) so Checkpoint(path) constructs a
                   Checkpoint via the parse_header path and does NOT auto-load
                   a whole model. Used only to own the Checkpoint instance.
  OUT_meta.gguf    the qwen35moe.* metadata fixture (general.architecture set,
                   all qwen35moe.* keys, zero tensors). Read by load_gguf_kv.
  OUT_bad.gguf     general.architecture = "not_supported" -> config_from_gguf
                   must reject it.

Binary GGUF (v3) layout this writer emits:
   "GGUF" (4s) | version u32 | n_tensors u64 | n_kv u64 | KV entries | tensor
   entries (none) | aligned padding | tensor data (none).

Value types: 0 u8 1 i8 2 u16 3 i16 4 u32 5 i32 6 f32 7 bool 8 str 9 arr
             10 u64 11 i64 12 f64.
"""
import json
import struct
import sys


# GGUF value types.
U8, I8, U16, I16, U32, I32, F32, BOOL, STR, ARR, U64, I64, F64 = (
    0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12)


def put_header(f, nt, nk):
    f.write(b"GGUF")
    f.write(struct.pack("<I", 3))       # version 3
    f.write(struct.pack("<QQ", nt, nk))


def put_kv(f, key, kind, value):
    kb = key.encode("utf-8")
    f.write(struct.pack("<Q", len(kb)))
    f.write(kb)
    f.write(struct.pack("<I", kind))
    if kind == STR:
        vb = value.encode("utf-8") if isinstance(value, str) else value
        f.write(struct.pack("<Q", len(vb)))
        f.write(vb)
    elif kind == ARR:
        sub, count, payload = value
        f.write(struct.pack("<I", sub))
        f.write(struct.pack("<Q", count))
        f.write(payload)
    elif kind == F32:
        f.write(struct.pack("<f", value))
    elif kind == U32:
        f.write(struct.pack("<I", int(value)))
    elif kind == F64:
        f.write(struct.pack("<d", value))
    else:
        raise ValueError("unsupported scalar kind %d" % kind)


def build_dummy_model_map(layers=41):
    """Minimal valid Shifter model_map for the qwen35 fmt (no qwen4 fields)."""
    cfg = {
        "model_type": "qwen35",
        "hidden_size": 2048,
        "num_hidden_layers": layers,
        "num_attention_heads": 16,
        "num_key_value_heads": 2,
        "head_dim": 64,
        "num_experts": 256,
        "num_experts_per_tok": 8,
        "moe_intermediate_size": 4096,
        "vocab_size": 64000,
        "rms_norm_eps": 1e-5,
        "rope_parameters": {"partial_rotary_factor": 1.0, "rope_theta": 10000.0},
        "linear_num_key_heads": 16,
        "linear_num_value_heads": 32,
        "linear_key_head_dim": 128,
        "linear_value_head_dim": 128,
        "linear_conv_kernel_dim": 4,
        "shared_expert_intermediate_size": 4096,
        "layer_types": ["full_attention" if (i + 1) % 4 == 0 else "linear_attention"
                        for i in range(layers)],
    }
    return {
        "contract": {"format_version": "ggml-qwen35-mapped-0.1",
                     "execution_profile": "protected-a8"},
        "model_components": {"text": {"config": cfg}},
        "weights": [],
        "parameters": {},
        "storage": [],
    }


def write_dummy(path):
    layers = 41
    mm = build_dummy_model_map(layers)
    model_map_json = json.dumps(mm, separators=(",", ":"))
    f = open(path, "wb")
    entries = []
    kv = lambda k, c, v: entries.append((k, c, v))
    kv("shifter.model_map", STR, model_map_json)
    kv("shifter.schema", STR, "shifter-ggml-0.1")
    kv("shifter.profile", STR, "qwen35-mapped-sq")
    put_header(f, 0, len(entries))
    for k, c, v in entries:
        put_kv(f, k, c, v)
    f.close()
    print("wrote %s: dummy Shifter GGUF, no general.architecture, no tensors" % path,
          file=sys.stderr)


def write_meta(path):
    """qwen35moe.* metadata-only fixture matching the ACTUAL Ornith tensor keys.

    Reads the real keys (not the qwen4exp-style aliases): block_count,
    embedding_length, attention.{head_count,head_count_kv,key_length},
    expert_count, expert_used_count, expert_{feed_forward,shared_feed_forward}_length,
    attention.layer_norm_rms_epsilon, rope.{dimension_count,freq_base}, ssm.*,
    and full_attention_interval (the full/linear schedule). No tensors.
    """
    f = open(path, "wb")
    entries = []       # (key, kind, value)
    def kv(key, kind, value):
        entries.append((key, kind, value))
    kv("general.architecture", STR, "qwen35moe")
    kv("general.alignment", U32, 32)
    kv("qwen35moe.block_count", U32, 41)
    kv("qwen35moe.nextn_predict_layers", U32, 1)
    kv("qwen35moe.embedding_length", U32, 2048)
    kv("qwen35moe.attention.head_count", U32, 16)
    kv("qwen35moe.attention.head_count_kv", U32, 2)
    kv("qwen35moe.attention.key_length", U32, 256)
    kv("qwen35moe.expert_count", U32, 256)
    kv("qwen35moe.expert_used_count", U32, 8)
    kv("qwen35moe.expert_feed_forward_length", U32, 512)
    kv("qwen35moe.expert_shared_feed_forward_length", U32, 512)
    kv("qwen35moe.attention.layer_norm_rms_epsilon", F32, 1e-5)
    kv("qwen35moe.rope.dimension_count", U32, 64)
    kv("qwen35moe.rope.freq_base", F64, 1e7)
    kv("qwen35moe.ssm.group_count", U32, 16)
    kv("qwen35moe.ssm.time_step_rank", U32, 32)
    kv("qwen35moe.ssm.state_size", U32, 128)
    kv("qwen35moe.ssm.inner_size", U32, 4096)
    kv("qwen35moe.ssm.conv_kernel", U32, 4)
    kv("qwen35moe.full_attention_interval", U32, 4)
    put_header(f, 0, len(entries))
    for key, kind, value in entries:
        put_kv(f, key, kind, value)
    f.close()
    print("wrote %s: qwen35moe.* metadata fixture (actual tensor keys), general.architecture set, zero tensors" % path,
          file=sys.stderr)


def write_bad(path):
    """general.architecture = unsupported -> config_from_gguf must reject."""
    f = open(path, "wb")
    put_header(f, 0, 1)
    put_kv(f, "general.architecture", STR, "not_supported")
    f.close()
    print("wrote %s: bad-arch GGUF (rejected by config_from_gguf)" % path, file=sys.stderr)


def write_meta_reject(path):
    """Degenerate qwen35moe.* fixture for parser-guard regression coverage.

      * full_attention_interval = 0  -> parser interval guard (interval > 0) leaves
        fullAttention empty (no invented default schedule).
      * nextn_predict_layers = 42 > block_count = 41 -> unsigned underflow of
        k.layers (= 41 - 42). Documents the safe degenerate output, not a crash.
    """
    f = open(path, "wb")
    entries = []
    def kv(key, kind, value):
        entries.append((key, kind, value))
    kv("general.architecture", STR, "qwen35moe")
    kv("general.alignment", U32, 32)
    kv("qwen35moe.block_count", U32, 41)
    kv("qwen35moe.nextn_predict_layers", U32, 42)
    kv("qwen35moe.embedding_length", U32, 2048)
    kv("qwen35moe.attention.head_count", U32, 16)
    kv("qwen35moe.attention.head_count_kv", U32, 2)
    kv("qwen35moe.attention.key_length", U32, 256)
    kv("qwen35moe.expert_count", U32, 256)
    kv("qwen35moe.expert_used_count", U32, 8)
    kv("qwen35moe.expert_feed_forward_length", U32, 512)
    kv("qwen35moe.expert_shared_feed_forward_length", U32, 512)
    kv("qwen35moe.attention.layer_norm_rms_epsilon", F32, 1e-5)
    kv("qwen35moe.rope.dimension_count", U32, 64)
    kv("qwen35moe.rope.freq_base", F64, 1e7)
    kv("qwen35moe.ssm.group_count", U32, 16)
    kv("qwen35moe.ssm.time_step_rank", U32, 32)
    kv("qwen35moe.ssm.state_size", U32, 128)
    kv("qwen35moe.ssm.inner_size", U32, 4096)
    kv("qwen35moe.ssm.conv_kernel", U32, 4)
    kv("qwen35moe.full_attention_interval", U32, 0)
    put_header(f, 0, len(entries))
    for key, kind, value in entries:
        put_kv(f, key, kind, value)
    f.close()
    print("wrote %s: degenerate qwen35moe.* fixture (interval 0, nextn > block_count)"
          % path, file=sys.stderr)


def main():
    if len(sys.argv) != 5:
        print("usage: pack_qwen35moe_meta.py OUT_dummy.gguf OUT_meta.gguf "
              "OUT_bad.gguf OUT_reject.gguf", file=sys.stderr)
        return 2
    write_dummy(sys.argv[1])
    write_meta(sys.argv[2])
    write_bad(sys.argv[3])
    write_meta_reject(sys.argv[4])
    return 0


if __name__ == "__main__":
    sys.exit(main())
