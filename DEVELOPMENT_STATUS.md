# Shifter-780M Windows Port — Development Status

> Persistent checkpoint. Update this file at every completed milestone so another
> OpenCode session can resume without repeating completed work.

## Project purpose and scope

Native Windows port of the open-source `shifter-780m` inference engine (Apache 2.0),
a pure-Vulkan, C++20 LLM engine optimized for AMD integrated GPUs / unified memory.

- **Upstream:** `busterwood/shifter-780m` — https://github.com/busterwood/shifter-780m
- **Fork (our repo):** `krusaderjake/shifter-780m-windows` — https://github.com/krusaderjake/shifter-780m-windows
- **Goal:** preserve upstream performance advantages and architecture, targeting the
  **native Windows AMD Vulkan driver**. Keep the Linux/Mesa-RADV path intact.
- **Out of scope (unless a technical requirement appears):** ROCm, HIP, CUDA, WSL.

## Environment

| Machine | Role | Notes |
|---|---|---|
| Mac (dev) | Apple MacBook Pro M3 Max, 36 GB UMA. Kruse Ornith #2 via LM Studio. | Source inspection, implementation, docs, local checks, Git. |
| `kruserver` (target) | Windows 11 Pro, AMD integrated GPU, shared UMA memory, LM Studio + OpenCode. | Native compile, shader execution, Vulkan testing, inference, benchmarks. |

## Git synchronization workflow

- **Mac repo:** `/Users/krusaderjake/Documents/shifter-780m-windows` (local SSD).
- **Windows repo:** `C:\Users\kruse\shifter-780m-windows` (separate clone).
- **GitHub fork:** primary sync mechanism. **SMB share** (`//smb780m@kruserver/780m-windows`
  → `/Volumes/780m-windows`) is for recovery / large-file transfer only — never a
  Git working copy or build dir (latency / interrupted-Git history).
- **Workflow:** develop on Mac → commit → `git push` fork → pull on Windows → compile/test
  → document → sync fixes via GitHub.

## Upstream baseline and development branch

- **Genuine baseline:** `bb0a4c4e` — *Merge commit `refs/pull/57/head` of
  busterwood/shifter-780m* (upstream ancestry: PR #77, #75, #74, #73).
- **Default branch:** `master`. **Development branch:** `windows-port` (from `bb0a4c4e`).
- **Remotes:** `origin` = fork; `upstream` = busterwood/shifter-780m.

## Completed milestones (Phase 0.1)

- **M1** Environment inspected: macOS verified, git 2.52, GitHub auth `krusaderjake`
  (repo scope) confirmed, DNS/connectivity working (no blocker this session).
- **M2** Genuine fork clone at the local-SSD path; origin=fork, upstream=busterwood;
  `windows-port` branch created from the genuine baseline; clean working tree.
- **M3** Recovered `docs/windows-port/PHASE-0-ASSESSMENT.md` from SMB; §1 technical
  claims verified against the cloned source; §5 updated to the genuine-clone state.
- **M4** Created `DEVELOPMENT_STATUS.md` and `PHASE-0.1-RECOVERY.md`.
- **M5** Committed `e55660c` and **pushed** `windows-port` to the fork (normal push).
  Local HEAD == remote `origin/windows-port` == `e55660c7442141da3c53d2cda5f0c1f004015e8b`;
  working tree clean.

## Phase 0 assessment findings (verified against source)

Pure-Vulkan C++20 engine: `Makefile` `CXXFLAGS -std=c++20`, `WITH_HSA?=0` (default off),
`ENGINE_LIBS := -lvulkan`; shaders are GLSL `*.comp` compiled by `glslc
--target-env=vulkan1.3`; Python serving engine under `shifter_serve/`; POSIX
`.sh` launch scripts under `scripts/`. **No Windows build/inference has been attempted.**

## Known platform limitations (Windows-required, unproven)

C++20 compile under MSVC/clang-cl; `glslc` availability or prebuilt SPIR-V; Vulkan
loader/entry-point resolution against the AMD Windows driver; `.bat`/PowerShell
launchers; cross-platform path handling in `shifter_serve/`.

## Outstanding hardware information (to verify on `kruserver`)

Exact AMD APU model, RDNA architecture, Vulkan feature support, driver version, and
BIOS-configured UMA frame-buffer allocation. **Do not assume a Radeon 780M** — verify.

## Roadmap

| Phase | Scope |
|---|---|
| 0 | Architecture and portability assessment |
| 0.1 | Repository recovery and local development setup |
| 1 | Native Windows build system |
| 2 | Windows Vulkan device detection and compatibility |
| 3 | Native engine compilation and shader validation |
| 4 | Model loading and basic inference |
| 5 | AMD iGPU and UMA memory optimization |
| 6 | Speculative decoding and KV cache optimization |
| 7 | OpenAI-compatible API and OpenCode integration |
| 8 | Performance benchmarks against LM Studio |

## Current milestone and next action

- **Status:** Phase 0.1 **COMPLETE** — genuine fork clone, recovered/updated assessment,
  persistent docs committed at `e55660c` and pushed to `windows-port` on the fork;
  local HEAD == remote `windows-port` == `e55660c`; working tree clean.
- **Next action (Phase 1):** once the Windows build strategy is chosen (MSVC/clang-cl
  + `glslc` vs prebuilt SPIR-V), add a Windows build entry point, `.bat`/PowerShell
  launchers, and Vulkan loader handling — validating on `kruserver` while keeping the
  Linux build intact. **Phase 2+ and unrelated refactors are not started.**
