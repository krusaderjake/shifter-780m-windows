# Phase 3B.4D.2B.0 — Read-only technical discovery: contracts for a synthetic low-memory FA numerical test

**Status:** Discovery complete. Report only — no source changes, no new tests, no compilation, no model loading, no Git commits.
**Repo:** `krusaderjake/shifter-780m-windows`, branch `windows-port`, HEAD `e86c92a` (working tree clean, up to date with origin/windows-port).

The architect designs the test using this evidence. This document records the exact source-confirmed contracts and the unresolved questions so the test can be constructed without loading model weights.

---

## 1. Production dispatch chain (source-confirmed)

`qwen4_record_qsa_layer` in `src/qwen4.cpp` routes prefill attention at lines 1402–1410. The low-memory dense path:

```cpp
if (faLowmemRoute_) {
  FaPush fa{R("qh"), kc, vc, gateBase, R("attn_o"),
            c.heads, c.kvHeads, pos0, opt_.capacity, denseT, QW};
  gpu_.dispatch(pipe_["attn_fa_lowmem"], fa, denseT, c.heads);
  gpu_.barrier();
}
```

- **FaPush ABI** (`src/qwen4.cpp:63`), 80 bytes: `qh, kcache, vcache, gate, out_ : uint64_t`; `nh, nkv, pos0, capacity, T, gateStride : uint32_t`; `part : uint64_t = 0`; `kbPer, pad_ : uint32_t = 0`. `static_assert(sizeof(FaPush)==80)` in tests confirms the layout.
- **Specialization** `{1u, 0u}` maps to shader specialization constants `id0=OUT_FP16=1` (FP16 output into the `qhN*2` byte buffer) and `id1=KVFMT=0` (FP16 KV cache; KVROW=512). The `mk` registry maps specialization index `i` → constant `#i` (offset `i*4`), so `{1u,0u}` ⇒ constant 0=OUT_FP16, constant 1=KVFMT.
- **Workgroup** = `local_size_x=128`; `gl_WorkGroupID.x`=query token, `.y`=query head; dispatch `(denseT, c.heads, 1)`; shared memory 128*4B = 512 B.
- **Causal** `kMax = gl_WorkGroupID.x` (inclusive self-attention); cache row `k = absolute pos0 + k`.
- **GQA**: `kvh = h / (nh / nkv)`.

Shader contract source: `src/shaders/attn_fa_lowmem.comp`.

---

## 2. Is the production dispatch directly callable from a standalone test? (Item 2)

**Verdict: The production `qwen4_record_qsa_layer` dispatch is NOT directly callable from a standalone test.** It is an `eng::Model` method (not `vk::Gpu`) and requires:

1. **Full `eng::Model` object** — `faLowmemRoute_` flag (`src/model.hpp:316`), `opt_.capacity`, `c.heads`, `c.kvHeads`, the `R(...)` buffer-address macros, and `gateBase`.
2. **`Gpu::pipe_` registry** containing the `attn_fa_lowmem` pipeline (populated at construction via the `mk` helper in `src/qwen4.cpp`).
3. **Model-specific buffer addresses** — `kc`/`vc` are the model's KV cache layer addresses (`kv_layer_address + kvBytes`), not arbitrary host allocations.
4. **Config-dependent output width** `QW = (2*heads + 2*kvHeads)*256`.

**The committed tests bypass this entirely.** `ornith_fa_lowmem_test.cpp` and `ornith_fa_lowmem_audit.cpp` dispatch the *raw shader* directly:

```cpp
auto pipe = g.pipeline(spvDir / "attn_fa_lowmem.spv", sizeof(FaPush), {1u, 0u});
// ... g.alloc_host(...) for q/kv/gate/out ...
FaPush push{...};
g.begin(); g.dispatch(pipe, push, T, NH, 1); g.host_barrier(); g.submit_wait();
```

So the **synthetic test must exercise the raw-shader dispatch path** (`vk::Gpu::dispatch(pipe, push, gx, gy)`), not the production `Model` method. The production method cannot be reached without a full model; the raw-shader path is the reusable contract.

`vk::Gpu` dispatch/barrier signatures (`src/vk.hpp:220–233`):
- `void dispatch(const Pipeline &p, const void *push, uint32_t gx, uint32_t gy = 1, ...)`.
- Template overload `dispatch(const Pipeline &p, const T &push, uint32_t gx, ...)`.
- `void host_barrier();` — makes shader/transfer writes visible to host reads.

---

## 3. Reusable test infrastructure & CPU reference (Item 1)

| File | Vulkan | Purpose | Reusable pieces |
|---|---|---|---|
| `tests/fa_route_test.cpp` | **none** | Pure C++ `fa_route`/`fa_lowmem_geometry_ok` decision matrix | Self-contained oracle; no device needed |
| `tests/ornith_fa_lowmem_test.cpp` | yes | Raw-shader numerical match vs CPU two-pass softmax | `--cpu-only` mode; FP16 round-trip; `reference()` |
| `tests/ornith_fa_lowmem_audit.cpp` | yes | pos0>0 + CAP>T + nonzero gate (causal-boundary stress) | double-accumulation `reference()`, first-mismatch dump |
| `tests/fa_route_probe.cpp` | yes | Reflects `shaderSharedMemory`, routes, creates pipeline | `fa_route` runtime decision on the 780M |

**Shared, copy-paste-able primitives across the tests:**
- **FP16 round-trip** (`f32_to_f16`/`f16_to_f32`): verified copy from `src/vision.cpp`; confirmed anchors 0→0x0000, 1→0x3C00, -1→0xBC00, 0.5→0x3800, 2→0x4000, 65504→0x7BFF.
- **`FaPush`** (80 B) with `static_assert(sizeof(FaPush)==80)`.
- **GQA constants** reused in test: `NH=16, NKV=2, HDIM=256, T=8, CAP=8`, `SCALE = (1/256)*log2(e) = (1/16)*1.442695`.
- **CPU `reference()`**: independent scalar dot product (sequential sum) + causal two-pass softmax, same `SCALE`, `exp2`, and FP16 input rounding as the shader. The audit uses a double-precision accumulation variant so single-precision GPU output lands within 1 FP16 ULP.
- **`vk::Gpu` API surface used**: `enumerate_vulkan_devices()`, `gather_device_caps()`, `pipeline()`, `alloc_host()`, `begin()`, `dispatch()`, `host_barrier()`, `submit_wait()`, `shaderSharedMemory()`, `info()`.
- **Acceptance**: exit 0 if every element within 1 FP16 ULP and finite; else exit 1.

---

## 4. Resource-contract regression protection (Item 3)

`Gpu::shaderSharedMemory` (`src/vk.cpp:1158–1183`) is an **explicit, shader-identity-keyed table**, NOT runtime SPIR-V reflection:

| Shader | Shared-memory bytes | reflected |
|---|---|---|
| `attn_fa.spv` | 55296 | true |
| `attn_fa_rdna2.spv` | 50176 | true |
| `attn_fa_lowmem.spv` | 512 | true |
| unknown | 0 | **false** (never treated as verified) |

- These numbers are **independently derived** by the build-time oracle `tests/glsl_isol.cpp` (a GLSL `shared <type> <name>[d1][d2...]` dimension parser; verified 55296 / 50176 / 512 B) and are **not recomputed** at runtime.
- **Gap (unresolved-in-practice):** `glsl_isol` is **not wired as an automatic build gate** — `CMakeLists.txt` references only the `glslc` compiler, and `scripts/windows/build.ps1` requires `glslc` but never invokes `glsl_isol`. There is no compile-time link between the shader's actual Shared-variable requirement and the table. If a shader's requirement changes, the table can go stale with no automatic detection. The build-time `.spv` artifacts remain validated by `spirv-val --target-env vulkan1.3`.

---

## 5. Unresolved questions / open items

- **U1.** Does `Gpu::mk`/`pipe_` registration for `attn_fa_lowmem` happen at `Gpu` construction, or must a test register it explicitly? (The committed tests call `g.pipeline(...)` directly with the `.spv`, so they do not depend on `pipe_["attn_fa_lowmem"]`.)
- **U2.** The production `faLowmemRoute_` selection path (`src/model.hpp:316` + `qwen4.cpp` routing) is not traceable in isolation — the test should target the *shader dispatch*, which the committed tests already do.
- **U3.** No automatic regression gate exists for the `shaderSharedMemory` table vs the shader source (see §4). A future numerical test would not repair this; it is informational.

---

## 6. Conclusion

The synthetic numerical test should **dispatch the raw `attn_fa_lowmem.spv` shader** via `vk::Gpu::dispatch(pipe, FaPush, gx, gy)` with the `FaPush` 80-byte ABI, specialization `{1u,0u}`, GQA `NH=16/NKV=2/HDIM=256`, and the independent CPU two-pass-softmax reference (same FP16 rounding). The production `qwen4_record_qsa_layer` `Model` method is not directly reachable without a full model + `Gpu` + `pipe_` registry + model-specific KV buffers; that is why the committed tests use the raw-shader path.
