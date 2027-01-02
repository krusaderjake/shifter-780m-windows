# Portable CMake build for the shifter-780m native Windows port.
#
#   - Pure-Vulkan C++20 engine (default path); ROCm/HIP/HSA/CUDA intentionally
#     OUT OF SCOPE (see WITH_VULKAN_ONLY / HSA section, disabled by default).
#   - Out-of-source builds supported (`cmake -B build`).
#   - Preserves the Linux `Makefile` workflow; this file is the Windows entry.
#
# Usage (Windows target):
#   cmake -B build -DCMAKE_BUILD_TYPE=Release          # or Debug
#   cmake --build build --config Release
#   <build>/engine.exe --model <model.gguf> --ids ...
#
# Build artifacts:
#   <build>/engine(.exe)         native engine executable
#   <build>/spv/<name>.spv       compiled SPIR-V (colocated next to the exe)

cmake_minimum_required(VERSION 3.16)

project(shifter-780m LANGUAGES CXX)

# ---------------------------------------------------------------------------
# C++20 standard. Out-of-source friendly; default build type is Release.
# ---------------------------------------------------------------------------
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# On Windows the windows.h min()/max() macros are defined whenever the
# windows.h include chain is pulled in (posix_shim.hpp via vk.cpp, or
# checkpoint.hpp). /DNOMINMAX suppresses them so the genuine std::min /
# std::max template calls compile. Applied globally so every target that
# includes windows.h stays consistent with the engine target.
if(MSVC)
  add_compile_options(/DNOMINMAX)
endif()

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

# ---------------------------------------------------------------------------
# Required dependency: Vulkan SDK (headers + loader). Missing SDK -> clear
# configure-time error. This is the single hard dependency of the default path.
# ---------------------------------------------------------------------------
find_package(Vulkan REQUIRED)

# ---------------------------------------------------------------------------
# Shader compiler (shaderc `glslc`). Missing -> clear configure-time error.
# Override with -DGLSLC=/path/to/glslc to point at a specific toolchain.
# ---------------------------------------------------------------------------
find_program(GLSLC_EXECUTABLE NAMES glslc)
if(NOT GLSLC_EXECUTABLE)
  message(FATAL_ERROR
    "glslc (shaderc) is required to compile src/shaders/*.comp -> *.spv.\n"
    "Install the shaderc glslc compiler and put it on PATH, or pass "
    "-DGLSLC=/path/to/glslc.")
endif()

# ---------------------------------------------------------------------------
# Engine source list (default pure-Vulkan engine). Matches the Makefile OBJS.
#   * checkpoint.cpp / dspark.cpp / exl3_loader.cpp / vision.cpp read the model
#     with a zero-copy mapping via eng::MappedFile (src/mapped_file.hpp), which uses
#     POSIX mmap on Linux and CreateFileMapping + MapViewOfFile on Windows.
#     Phase 1B mmap port — COMPLETE (committed at a7e9f38 stable build base).
# ---------------------------------------------------------------------------
set(ENGINE_SOURCES
  ${CMAKE_SOURCE_DIR}/src/codec.cpp
  ${CMAKE_SOURCE_DIR}/src/vk.cpp
  ${CMAKE_SOURCE_DIR}/src/checkpoint.cpp
  ${CMAKE_SOURCE_DIR}/src/exl3_loader.cpp
  ${CMAKE_SOURCE_DIR}/src/ornith_tensor_mapping.cpp
  ${CMAKE_SOURCE_DIR}/src/model.cpp
  ${CMAKE_SOURCE_DIR}/src/prefill.cpp
  ${CMAKE_SOURCE_DIR}/src/inkling.cpp
  ${CMAKE_SOURCE_DIR}/src/qwen4.cpp
  ${CMAKE_SOURCE_DIR}/src/vision.cpp
  ${CMAKE_SOURCE_DIR}/src/dspark.cpp
  ${CMAKE_SOURCE_DIR}/src/spec.cpp
  ${CMAKE_SOURCE_DIR}/src/sampler.cpp
  ${CMAKE_SOURCE_DIR}/src/tool_grammar.cpp
  ${CMAKE_SOURCE_DIR}/src/serve.cpp)

# Engine object library for tests that construct an eng::Model (links model +
# checkpoint + vk + all supporting .cpp). `engine` links this plus main.cpp.
add_library(engine_objs STATIC ${ENGINE_SOURCES})
target_link_libraries(engine_objs PRIVATE Vulkan::Vulkan)
target_include_directories(engine_objs PUBLIC ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/third_party)
if(MSVC)
  target_compile_options(engine_objs PRIVATE /std:c++20 /W3 /DNOMINMAX)
elseif(CMAKE_CXX_COMPILER_ID MATCHES "Clang")
  target_compile_options(engine_objs -std=c++20 -Wall -Wextra -Wshadow
    -Wno-missing-field-initializers)
else()
  target_compile_options(engine_objs -std=c++20 -Wall -Wextra -Wshadow
    -Wno-missing-field-initializers)
endif()

# third_party include (nlohmann/json header).
include_directories(${CMAKE_SOURCE_DIR}/third_party)

# ---------------------------------------------------------------------------
# Shader compilation: src/shaders/*.comp -> <build>/spv/<name>.spv via glslc.
# Mirrors src/shaders/build.sh (glslc --target-env=vulkan1.3).
# ---------------------------------------------------------------------------
file(GLOB SHADER_COMPS CONFIGURE_DEPENDS "${CMAKE_SOURCE_DIR}/src/shaders/*.comp")
file(GLOB SHADER_GSL  CONFIGURE_DEPENDS "${CMAKE_SOURCE_DIR}/src/shaders/*.glsl")

if(NOT SHADER_COMPS)
  message(FATAL_ERROR "no .comp shaders found in src/shaders/")
endif()

set(SPV_DIR ${CMAKE_BINARY_DIR}/spv)
file(MAKE_DIRECTORY ${SPV_DIR})

set(SPV_OUTPUTS "")
foreach(comp ${SHADER_COMPS})
  get_filename_component(base "${comp}" NAME_WE)
  set(out ${SPV_DIR}/${base}.spv)
  list(APPEND SPV_OUTPUTS "${out}")
  add_custom_command(
    OUTPUT "${out}"
    COMMAND ${GLSLC_EXECUTABLE} --target-env=vulkan1.3 -O
            -I${CMAKE_SOURCE_DIR}/src/shaders "${comp}" -o "${out}"
    DEPENDS "${comp}" ${SHADER_GSL}
    COMMENT "glslc ${base}.comp -> ${base}.spv"
    VERBATIM)
endforeach()

# All SPIR-V artifacts build as one target (colocated in <build>/spv/).
add_custom_target(spv ALL DEPENDS ${SPV_OUTPUTS})

# ---------------------------------------------------------------------------
# Native engine executable.
#   Unix:  <build>/engine     Windows: <build>/engine.exe
# Colocated with <build>/spv/*.spv (runtime shader load path = next to exe).
# ---------------------------------------------------------------------------
add_executable(engine ${CMAKE_SOURCE_DIR}/src/main.cpp)

target_link_libraries(engine PRIVATE engine_objs Vulkan::Vulkan)

target_include_directories(engine PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/third_party)

target_include_directories(engine PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/third_party)

# Compiler flags + Release/Debug configuration.
#   MSVC  : /std:c++20 /W3; lacks -Wshadow (no direct port of Linux flags).
#   clang-cl / GCC : the existing Linux flags pass through unchanged.
if(MSVC)
  target_compile_options(engine PRIVATE /std:c++20 /W3 /DNOMINMAX)
elseif(CMAKE_CXX_COMPILER_ID MATCHES "Clang")
  target_compile_options(engine PRIVATE -std=c++20 -Wall -Wextra -Wshadow
    -Wno-missing-field-initializers)
else()
  target_compile_options(engine PRIVATE -std=c++20 -Wall -Wextra -Wshadow
    -Wno-missing-field-initializers)
endif()

set(CMAKE_CXX_FLAGS_RELEASE "/O2 /D_NDEBUG")
set(CMAKE_CXX_FLAGS_DEBUG "/Od /DDEBUG /Zc:strict-links /W3")
if(CMAKE_CXX_COMPILER_ID MATCHES "Clang" OR NOT MSVC)
  set(CMAKE_CXX_FLAGS_RELEASE "-O2 -DNDEBUG")
  set(CMAKE_CXX_FLAGS_DEBUG "-g")
endif()

# ---------------------------------------------------------------------------
# C++ test targets (mirrors the Makefile test-*). Each test lists the engine
# .cpp it shares (tool_grammar.o / sampler.o / vk.o), exactly as the Makefile
# links test.cpp + those objects.
# ---------------------------------------------------------------------------
# tool_grammar_test: test + tool_grammar.cpp + sampler.cpp
add_executable(grammar_test tests/tool_grammar_test.cpp src/tool_grammar.cpp src/sampler.cpp)
# sampler_test: test + sampler.cpp
add_executable(sampler_test tests/sampler_test.cpp src/sampler.cpp)
# vk_device_test: test + vk.cpp, links -lvulkan
add_executable(vk_device_test tests/vk_device_test.cpp src/vk.cpp)
target_link_libraries(vk_device_test PRIVATE Vulkan::Vulkan)
# gdn_split_test / kv_layout_test / fa_slice_test: self-contained
add_executable(gdn_split_test tests/gdn_split_test.cpp)
add_executable(kv_layout_test tests/kv_layout_test.cpp)
# fa_route_test: self-contained deterministic FA prefill routing decision test.
add_executable(fa_route_test tests/fa_route_test.cpp)
target_include_directories(fa_route_test PRIVATE ${CMAKE_SOURCE_DIR}/src)
# ornith_gdn_packing_test: self-contained numerical GDN dense-tensor packing test
# of the SAME header-only transforms the production loader calls
# (transpose_convolution, swap_alpha_beta, a_log_transform). No link dependency.
add_executable(ornith_gdn_packing_test tests/ornith_gdn_packing_test.cpp)
target_include_directories(ornith_gdn_packing_test PRIVATE ${CMAKE_SOURCE_DIR}/src)
# fa_route_probe: capability-aware FA prefill routing probe on the physical 780M
# (Phase 3B.4D.2A). Reflects shaderSharedMemory via vk::Gpu, decides fa_route,
# then creates the selected low-memory dense pipeline on the genuine device.
# Links vk.cpp + Vulkan::Vulkan, same selection mechanism as the production caller.
add_executable(fa_route_probe tests/fa_route_probe.cpp src/vk.cpp)
target_include_directories(fa_route_probe PRIVATE ${CMAKE_SOURCE_DIR}/src)
target_link_libraries(fa_route_probe PRIVATE Vulkan::Vulkan)
# gdn_route_test: self-contained deterministic GDN recurrent routing decision
# test (Phase 3B.4E.2C.4A). Host cases run pure C++ (no Vulkan); the physical
# probe links vk.cpp + Vulkan::Vulkan, reflects gdn_rec_b/gdn_rec_s via
# vk::Gpu shaderSharedMemory, and creates only the device-compatible gdn_rec_s
# pipeline on the genuine 780M.
add_executable(gdn_route_test tests/gdn_route_test.cpp src/vk.cpp)
target_include_directories(gdn_route_test PRIVATE ${CMAKE_SOURCE_DIR}/src)
target_link_libraries(gdn_route_test PRIVATE Vulkan::Vulkan)
add_executable(fa_slice_test tests/qwen36_fa_slice.cpp)
target_include_directories(fa_slice_test PRIVATE ${CMAKE_SOURCE_DIR}/src)
# fa_slice_gpu: test + vk.cpp, -DTEST_FA_GPU, -lvulkan
add_executable(fa_slice_gpu tests/qwen36_fa_slice.cpp src/vk.cpp)
target_include_directories(fa_slice_gpu PRIVATE ${CMAKE_SOURCE_DIR}/src)
target_compile_options(fa_slice_gpu PRIVATE -DTEST_FA_GPU)
target_link_libraries(fa_slice_gpu PRIVATE Vulkan::Vulkan)
# vk_diagnostic: standalone Windows-port Vulkan device diagnostic (M6).
# test-independent; compiles vk.cpp + vk_diagnostic.cpp, links -lvulkan.
add_executable(vk_diagnostic src/vk_diagnostic.cpp src/vk.cpp)
target_link_libraries(vk_diagnostic PRIVATE Vulkan::Vulkan)
# gpu_compute_smoke_test: native Windows Vulkan compute smoke test (Phase 3A.3).
# test + vk.cpp, links -lvulkan. Exercises the production vk::Gpu abstraction
# (device select, logical device, compute queue, buffer + device address, genuine
# compiled SPIR-V pipeline, compute dispatch, host-coherent readback) on the real
# AMD Radeon 780M. Builds only this target: cmake --build build --target gpu_compute_smoke_test.
add_executable(gpu_compute_smoke_test tests/gpu_compute_smoke_test.cpp src/vk.cpp)
target_link_libraries(gpu_compute_smoke_test PRIVATE Vulkan::Vulkan)
target_include_directories(gpu_compute_smoke_test PRIVATE ${CMAKE_SOURCE_DIR}/src)
if(MSVC)
  target_compile_options(gpu_compute_smoke_test PRIVATE /W3)
endif()
# ornith_fa_lowmem_test: standalone numerical test for the simple Flash-Attention
# kernel src/shaders/attn_fa_lowmem.comp (Phase 3B.4D.1B). Test + vk.cpp, links
# -lvulkan. Runs the compiled SPIR-V pipeline on the genuine AMD Radeon 780M and
# compares its output against an independent CPU two-pass-softmax reference with
# the SAME FP16 input rounding; exit 0 on exact (<=1 FP16 ULP) match.
add_executable(ornith_fa_lowmem_test tests/ornith_fa_lowmem_test.cpp src/vk.cpp)
target_link_libraries(ornith_fa_lowmem_test PRIVATE Vulkan::Vulkan)
target_include_directories(ornith_fa_lowmem_test PRIVATE ${CMAKE_SOURCE_DIR}/src)
if(MSVC)
  target_compile_options(ornith_fa_lowmem_test PRIVATE /W3)
endif()
# ornith_fa_lowmem_audit: acceptance-audit numerical test for the FA kernel
# (Phase 3B.4D.1E). Exercises nonzero starting position (pos0>0) with a KV cache
# holding more keys than the causal window (capacity>T) plus a nontrivial, distinct
# nonzero gate per (t,h,d) — the two acceptance criteria the committed FA test does
# not cover. Test + vk.cpp, links -lvulkan. exit 0 on exact (<=1 FP16 ULP) match.
add_executable(ornith_fa_lowmem_audit tests/ornith_fa_lowmem_audit.cpp src/vk.cpp)
target_link_libraries(ornith_fa_lowmem_audit PRIVATE Vulkan::Vulkan)
target_include_directories(ornith_fa_lowmem_audit PRIVATE ${CMAKE_SOURCE_DIR}/src)
if(MSVC)
  target_compile_options(ornith_fa_lowmem_audit PRIVATE /W3)
endif()
# ornith_fa_production_test: production low-memory FA numerical integration test
# (Phase 3B.4D.2B). Exercises the SAME shared dispatch helper as the production
# engine (src/qwen4.cpp, qwen4_record_qsa_layer): eng::record_fa_lowmem, via
# src/fa_lowmem_dispatch.hpp. Verifies the exact 80-byte FaPush ABI, specialization
# {1u,0u}, GQA NH=16/NKV=2, and the causal window k=0..(pos0+t). Dispatches with the
# PRODUCTION gateStride = QW = 9216 (not the 4096 NH*HDIM stride of the raw-shader
# tests). Fixtures A-D (pos0/capacity/gate scenarios). Test + vk.cpp, links -lvulkan.
# exit 0 on exact (<=1 FP16 ULP) match.
add_executable(ornith_fa_production_test tests/ornith_fa_production_test.cpp src/vk.cpp)
target_link_libraries(ornith_fa_production_test PRIVATE Vulkan::Vulkan)
target_include_directories(ornith_fa_production_test PRIVATE ${CMAKE_SOURCE_DIR}/src)
if(MSVC)
  target_compile_options(ornith_fa_production_test PRIVATE /W3)
endif()
# ornith_gdn_recurrence_test: standalone numerical test for the two GDN compute
# kernels src/shaders/gdn_rec_s4.comp (split-sequential recurrence, QWEN4=0
# generic mode) and src/shaders/gdn_norm_gate.comp (RMSNorm + SiLU gate, in
# place). Test + vk.cpp, links -lvulkan. Runs the compiled SPIR-V pipelines on
# the genuine AMD Radeon 780M and compares GPU output against an independent
# double-precision CPU reference that consumes the SAME FP32 input words;
# acceptance abs(actual-expected) <= 2e-5 + 2e-4*abs(expected), zero non-finite.
# Dispatches gdn_rec_s4 with specialization {0u,4u,128u} (QWEN4=0, SPL=4,
# local_size_x_id=2) and gdn_norm_gate with {0u}. exit 0 on full match.
add_executable(ornith_gdn_recurrence_test tests/ornith_gdn_recurrence_test.cpp src/vk.cpp)
target_link_libraries(ornith_gdn_recurrence_test PRIVATE Vulkan::Vulkan)
target_include_directories(ornith_gdn_recurrence_test PRIVATE ${CMAKE_SOURCE_DIR}/src)
if(MSVC)
  target_compile_options(ornith_gdn_recurrence_test PRIVATE /W3)
endif()
# ornith_gdn_conv_test: standalone numerical test for the single-token causal
# depthwise convolution kernel src/shaders/gdn_conv.comp (Conv A). Test + vk.cpp,
# links -lvulkan. Runs the compiled SPIR-V pipeline on the genuine AMD Radeon 780M
# and compares GPU ring_new + output against an independent double-precision CPU
# reference that consumes the SAME BF16 input words; acceptance
# abs(actual-expected) <= 2e-5 + 2e-4*abs(expected), zero non-finite, zero guard
# corruption. Single dispatch gx=64, spec {}. exit 0 on full match.
add_executable(ornith_gdn_conv_test tests/ornith_gdn_conv_test.cpp src/vk.cpp)
target_link_libraries(ornith_gdn_conv_test PRIVATE Vulkan::Vulkan)
target_include_directories(ornith_gdn_conv_test PRIVATE ${CMAKE_SOURCE_DIR}/src)
if(MSVC)
  target_compile_options(ornith_gdn_conv_test PRIVATE /W3)
endif()
# gpu_shi3_smoke_test: native Windows Vulkan SHI3-G8 mat-vec smoke test (Phase 3B.3B.2).
# test + vk.cpp, links -lvulkan. Decodes genuine SHI3-G8 packed weights on the
# AMD Radeon 780M via a compiled SPIR-V pipeline (shi3_g8.comp) and verifies the
# GPU mat-vec against the fixture's cpu_matvec reference.
add_executable(gpu_shi3_smoke_test tests/gpu_shi3_smoke_test.cpp src/vk.cpp)
target_link_libraries(gpu_shi3_smoke_test PRIVATE Vulkan::Vulkan)
target_include_directories(gpu_shi3_smoke_test PRIVATE ${CMAKE_SOURCE_DIR}/src)
if(MSVC)
  target_compile_options(gpu_shi3_smoke_test PRIVATE /W3)
endif()
# shi3_g8_dispatch_test: production dispatch test for SHI3-G8 (Phase 3B.3C.2).
# Exercises Model::probe on a synthetic GGUF probe weight; the shi3_g8 pipeline
# dispatches through the production upload/addr path. Test + model+checkpoint+vk.
add_executable(shi3_g8_dispatch_test tests/shi3_g8_dispatch_test.cpp)
target_link_libraries(shi3_g8_dispatch_test PRIVATE engine_objs Vulkan::Vulkan)
target_include_directories(shi3_g8_dispatch_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/third_party)
if(MSVC)
  target_compile_options(shi3_g8_dispatch_test PRIVATE /W3)
endif()
# shi3_g8_codec_test: native codec-storage test for SHI3-G8 (Phase 3B.3C.1).
# Self-contained codec contract: codec.cpp (codec_bits/row_bytes/codec_from_
# descriptor/codec_descriptor) — no Checkpoint class, no model weights, no GPU
# dispatch. Synthetic data only.
add_executable(shi3_g8_codec_test tests/shi3_g8_codec_test.cpp src/codec.cpp)
target_include_directories(shi3_g8_codec_test PRIVATE ${CMAKE_SOURCE_DIR}/src)
if(MSVC)
  target_compile_options(shi3_g8_codec_test PRIVATE /W3)
endif()


# qwen35moe_meta_config_test: native metadata-only config test for the Ornith
# (qwen35moe) architecture (Phase 3B.4B). Verifies load_gguf_kv + config_from_gguf
# build the native Config from a synthetic qwen35moe.* GGUF metadata fixture,
# rejecting unsupported archs; no model weights, GPU, model construction,
# tokenizer, or weight/tensor-value reads. Requires engine_objs for Checkpoint.
add_executable(qwen35moe_meta_config_test tests/qwen35moe_meta_config_test.cpp)
target_link_libraries(qwen35moe_meta_config_test PRIVATE engine_objs)
target_include_directories(qwen35moe_meta_config_test PRIVATE ${CMAKE_SOURCE_DIR}/src)
if(MSVC)
  target_compile_options(qwen35moe_meta_config_test PRIVATE /W3)
endif()


# ornith_tensor_mapping_test: native metadata-only tensor-descriptor -> native
# Shifter expert-contract + stacked layout test for the Ornith (qwen35moe) path
# (Phase 3B.4C). Exercises ornith::map_expert + StackedLayout against synthetic
# TensorDescriptors (name/shape/type only) mirroring the recorded
# blk.N.ffn_{down,gate,up}_exps.weight (BF16, shape (512,2048,256), type 30);
# NO model weights, GPU, model construction, tokenizer, or weight/tensor-value
# reads. Self-contained: does not require engine_objs.
add_executable(ornith_tensor_mapping_test
  tests/ornith_tensor_mapping_test.cpp
  src/ornith_tensor_mapping.cpp)
target_include_directories(ornith_tensor_mapping_test PRIVATE ${CMAKE_SOURCE_DIR}/src)
if(MSVC)
  target_compile_options(ornith_tensor_mapping_test PRIVATE /W3)
endif()


# vk_diag_report_test: pure C++ report + classification (no vulkan.h).
# Self-contained; compiles + unit-tests on the Mac. The Vulkan enumeration path
# (vk_diagnostic) is deferred to kruserver where the SDK exists.
add_executable(vk_diag_report_test tests/vk_diag_report_test.cpp src/vk_diag_report.cpp)
# vk_diagnostic / vk_diag_report_test warning flags. clang/GCC keep the Linux
# flags; MSVC uses /W3 (the /Wextra /Wshadow flags below are invalid cl.exe
# args and abort with D8021). /DNOMINMAX is supplied globally (add_compile_options).
if(MSVC)
  target_compile_options(vk_diagnostic PRIVATE /W3)
  target_compile_options(vk_diag_report_test PRIVATE /W3)
elseif(CMAKE_CXX_COMPILER_ID MATCHES "Clang")
  target_compile_options(vk_diagnostic PRIVATE -Wall -Wextra -Wshadow -Wno-missing-field-initializers)
  target_compile_options(vk_diag_report_test PRIVATE -Wall -Wextra -Wshadow -Wno-missing-field-initializers)
else()
  target_compile_options(vk_diagnostic PRIVATE -Wall -Wextra -Wshadow -Wno-missing-field-initializers)
  target_compile_options(vk_diag_report_test PRIVATE -Wall -Wextra -Wshadow -Wno-missing-field-initializers)
endif()

# ---------------------------------------------------------------------------
# HSA / HIP / ROCm / CUDA: explicitly OUT OF SCOPE for the Windows port.
# The default path links only -lvulkan. Do NOT enable WITH_HSA.
# ---------------------------------------------------------------------------
# if(WITH_VULKAN_ONLY ... default off; kept for parity with Makefile WITH_HSA)
