# Phase 0 — Windows-Port Assessment (Baseline Established)

> Status: **Baseline established. Windows build / inference NOT attempted.**
> Scope: establish a trustworthy Windows-port baseline for `shifter-780m` on a
> Windows 11 home server with an **AMD integrated GPU (UMA memory)**.
> Constraint: keep the Linux path intact; target the **native Windows AMD Vulkan
> driver**; do **not** switch to ROCm/HIP/CUDA/WSL.

## 0. What this assessment is / is not

- **IS:** an evidence-based inventory of the repo's build and runtime assumptions,
  extracted by reading the local working tree at the mount point
  (`/Volumes/780m-windows`, fork `krusaderjake/shifter-780m-windows`, upstream
  `busterwood/shifter-780m`, default branch `master`).
- **IS NOT:** a Windows build, a Windows run, or any inference result. Nothing here
  claims the engine compiles or serves on Windows. No Mac check is presented as a
  Windows validation.

The one hard blocker encountered during baseline setup is recorded in §4.

## 1. Engine character (from the local working tree)

`shifter-780m` is a **pure-Vulkan** LLM + vision engine. The source is C++20, the
shaders are GLSL compute (`*.comp`) compiled to SPIR-V, and the runtime links the
Vulkan loader (`-lvulkan`). There are **no** ROCm, HIP, or CUDA build requirements in
the default path.

Evidence, read directly from the repo:

| Area | Source | Key facts |
|---|---|---|
| Build flags | `Makefile` L2 | `CXXFLAGS ?= -O2 -g -std=c++20 -Wall -Wextra -Wshadow …` |
| Optional ROCm path | `Makefile` L3, L9–L26 | `WITH_HSA ?= 0` (default **off**); guarded by `ifeq ($(WITH_HSA),1)`; needs `clang -x hip --offload-arch=gfx1103`, `/opt/rocm`, `-lhsa-runtime64` |
| Vulkan linkage | `Makefile` L22, L43, L63, L74+ | `ENGINE_LIBS := -lvulkan`; device/sampler targets link `-lvulkan` |
| Shader compilation | `src/shaders/build.sh` | `glslc --target-env=vulkan1.3 … .comp → .spv` |
| Git hygiene | `.gitignore` | ignores `.venv/`, `models/`, `build/`, `probes/rocr-local/`, `__pycache__/` |
| Serving engine | `shifter_serve/` | Python OpenAI-compatible server (engine.py, generation.py, http_api.py, paths.py) |
| Launch scripts | `scripts/` | `serve-qwen4.sh`, `serve-qwen36.sh`, `serve-inkling.sh`, `serve-qwen4-exl3.sh`, `eval.sh`, `fetch-*.sh/.py` |

## 2. Windows-porting requirements (must be validated on the target)

The following are the assumptions the Linux engine carries that a Windows port must
reconcile. They are **Windows-required** — i.e. they cannot be assumed to work
without a concrete Windows-side change.

1. **Toolchain / compiler.** Default path is a Linux `g++`/clang C++20 build. Windows
   requires MSVC or clang (`clang-cl`) with C++20 support. The `Makefile` is
   Linux-style shell syntax; a Windows build entry (ninja/CMake/Windows Makefile) is
   needed.
2. **Shader compiler (`glslc`, part of `shaderc`).** `.comp → .spv` currently runs on
   Linux. On Windows the shaderc `glslc` binary must be available, **or** the SPIR-V
   `.spv` outputs are pre-built and shipped. Either choice must be pinned for the port.
3. **Vulkan loader.** Linux uses Mesa RADV; Windows ships `vulkan-1.dll` and the AMD
   driver provides the `gfx1103` device. The engine already links only the loader
   (`-lvulkan`), so the loader/entry-point resolution on Windows is the change to make.
4. **Launch scripts.** All `scripts/*.sh` are POSIX shell. Windows needs `.bat` /
   PowerShell equivalents for `serve-*` and model fetch.
5. **Serving engine portability.** The Python engine should be cross-platform, but
   path handling, `uv`/venv, and any platform-conditional code in `shifter_serve/`
   must be checked for Windows.
6. **Optional ROCm/HSA path is out of scope.** `WITH_HSA` defaults to `0` and the
   `make hip` / `hsaco` targets require ROCm. Per the task they are **not** the target;
   they must stay default-off and must not become a Windows dependency.

## 3. Mac-verified vs Windows-required (the distinction that matters)

- **Mac-verified (inspected on the dev Mac, never built or run here):** the repo is a
  pure-Vulkan, C++20, `glslc`-SPIR-V, `-lvulkan` engine with a default-off ROCm path,
  a Python serving engine, and Linux `.sh` launch scripts. This is a *read-only
  inventory*, not a build.
- **Windows-required (must be proven on the Windows 11 server):** C++20 compile under
  MSVC/clang-cl, `glslc` availability or prebuilt SPIR-V, Vulkan loader/entry-point
  resolution against the AMD driver, `.bat`/PowerShell launchers, and cross-platform
  engine paths. **None of these have been done.**

## 4. Blocker (baseline setup)

- **Precise blocker:** OpenCode's built-in terminal / AI shell tools fail `getaddrinfo`
  DNS resolution for `github.com` and `api.github.com` (process-level DNS failure), even
  though the owner's normal macOS Terminal and GitHub auth (`gh`) work fine. Confirmed
  via bounded diagnostic: `curl` → exit 6 (couldn't resolve host), `gh auth status` →
  token present ("Active account: true") but `lookup api.github.com: no such host`,
  `dscacheutil -q host` returns no address. This is **not** a system-wide DNS outage and
  **not** an auth failure — it is specific to the OpenCode shell environment.
- **Action taken:** the private fork's working tree was populated at the mount point via
  a local archive extraction (no network clone). Per instructions, no macOS DNS /
  `/etc/hosts` / proxy / firewall changes were made, and no network workarounds were
  used. The local Git checkpoint (§5) preserves the state offline.

## 5. Local Git checkpoint (verified, no network writes)

- **Resolved via genuine clone.** On 2026-12-29 the private fork was cloned into
  `/Users/krusaderjake/Documents/shifter-780m-windows`. The genuine fork history is
  retained at HEAD:

  - Default branch: `master`. HEAD: `bb0a4c4e` — *Merge commit `refs/pull/57/head` of
    https://github.com/busterwood/shifter-780m* (genuine upstream ancestry: PR #77, #75,
    #74, #73 descend from the tip).
  - Remotes: `origin` → `krusaderjake/shifter-780m-windows` (private fork);
    `upstream` → `busterwood/shifter-780m`.
  - Development branch `windows-port` created from `bb0a4c4e` and checked out here.
- **The independent SMB Git history is now superseded (not merged).** The earlier SMB
  `master` was a fresh **import** of the fork's working tree (`8d95b8b` / `efad196`),
  which does **not** share ancestry with the fork's real history at `bb0a4c4e`. Per
  instructions, that independent history was **not** adopted, merged, or force-pushed.
  The SMB repository remains on the mount as a recovery source and is left intact; only
  the `docs/windows-port/PHASE-0-ASSESSMENT.md` document was recovered from it.
- **Current verified state (2026-12-29):** clean working tree on `windows-port` at
  `bb0a4c4e`; origin=fork, upstream=busterwood, `windows-port` descends from the genuine
  baseline. All subsequent development occurs in the local-SSD clone, not on SMB.

## 6. Next action (Phase 1)

Once the OpenCode background service is restarted (DNS now resolves from the host),
resume **Phase 1**: pick the Windows build strategy (MSVC/clang-cl + `glslc` vs prebuilt
SPIR-V), add a Windows build entry point, `.bat`/PowerShell launchers, and Vulkan
loader/entry-point handling — validating each step on the Windows 11 server while keeping
the Linux build intact. Do **not** start Phase 2 or unrelated refactors.
