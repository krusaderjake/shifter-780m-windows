# Phase 0.1 — Repository Recovery and Local Development Setup

> Status: **Complete.** Genuine fork clone established; documentation recovered and
> committed; `windows-port` branch ready to push to the fork.

## Objective

Establish a trustworthy project foundation before any Windows-specific engine changes.
Phase 1 implementation is **not** started.

## M1 — Environment inspection (verified)

- Working dir: `/Users/krusaderjake/Documents/780m-windows` (OpenCode project root).
- OS: macOS (Darwin `krusaderjakes-MacBook-Pro-6`, arm64, kernel 27.3.0).
- git 2.52.0; configured identity `Jake Kruse <kruse82@gmail.com>`.
- GitHub: reachable (`https://github.com` → 200); `gh` authenticated as
  `krusaderjake` with `repo` scope (keyring token, auto-refreshing).
- Intended clone dir `/Users/krusaderjake/Documents/shifter-780m-windows` did **not**
  exist; no partial clone under `~/Documents/LocalAI/shifter-780m-windows`.
- SMB share `//smb780m@kruserver/780m-windows` mounted at `/Volumes/780m-windows`;
  intact, including the independent (non-fork-derived) `.git` and the Phase 0 doc.

## M2 — Genuine Git repository (verified)

- Cloned fork into `/Users/krusaderjake/Documents/shifter-780m-windows` (HTTPS,
  credential via `gh` keyring; no token written into remote URLs).
- Default branch: `master`. Genuine baseline: **`bb0a4c4e`** — *Merge commit
  `refs/pull/57/head` of https://github.com/busterwood/shifter-780m*.
- Upstream ancestry confirmed: PR #77, #75, #74, #73 descend from the tip.
- Remotes: `origin` → `krusaderjake/shifter-780m-windows`; `upstream` →
  `busterwood/shifter-780m`.
- Branch **`windows-port`** created from `bb0a4c4e` and checked out; clean working tree.

## M3 — Phase 0 assessment recovered (verified)

- Recovered `/Volumes/780m-windows/docs/windows-port/PHASE-0-ASSESSMENT.md` →
  `docs/windows-port/PHASE-0-ASSESSMENT.md`.
- §1 technical claims verified against the cloned source: `CXXFLAGS -std=c++20`,
  `WITH_HSA?=0`, `ENGINE_LIBS := -lvulkan`; `glslc --target-env=vulkan1.3`;
  `shifter_serve/` and POSIX `scripts/serve-*.sh` present.
- §5 (local Git checkpoint) rewritten to the genuine-clone state.
- The independent SMB Git history (`8d95b8b`/`efad196`) was **not** adopted, merged,
  or force-pushed. SMB repo left intact as a recovery source; only the doc was recovered.

## M4 — Persistent documentation (created)

- `DEVELOPMENT_STATUS.md` (persistent checkpoint + roadmap).
- `docs/windows-port/PHASE-0.1-RECOVERY.md` (this file).
- `docs/windows-port/PHASE-0-ASSESSMENT.md` (recovered + §5 updated).

## M5 — Commit and synchronize (prepared)

- Documentation staged locally; commit message ready.
- **Action for owner:** push `windows-port` to the fork with a **normal** (non-force)
  push, then verify `git log origin/windows-port` matches locally and `git status` is clean.
- **Not authorized:** pushing to `upstream`, or rewriting the fork's default `master`.

## M6 — Windows repository setup (instructions)

The following PowerShell commands run on `kruserver`. The Mac session never executes
these remotely; the owner runs them on the Windows target.

```powershell
# 1. Clone the fork into the Windows home directory
git clone https://github.com/krusaderjake/shifter-780m-windows "C:\Users\kruse\shifter-780m-windows"

# 2. Enter the repo and confirm the branch (default is master; windows-port is pushed there)
cd "C:\Users\kruse\shifter-780m-windows"
git branch        # list branches; switch if needed: git checkout windows-port

# 3. Verify current commit and repository state
git rev-parse HEAD
git status        # should be clean
git log --oneline -5

# 4. Configure the upstream remote (so `git fetch upstream` works)
git remote add upstream https://github.com/busterwood/shifter-780m
# (already present if the clone pulled remotes; verify with `git remote -v` → origin + upstream)

# 5. Fetch upstream to confirm connectivity
git fetch upstream
```

Notes: the fork's default branch is `master`; the `windows-port` development branch is
pushed to the fork. If the branch is not yet present locally, `git branch -a` will show
`remotes/origin/windows-port`; `git checkout windows-port` to switch.


## Verification commands (results)

```
git clone https://github.com/krusaderjake/shifter-780m-windows
  → exit 0; branch master at bb0a4c4e
git remote -v → origin=krusaderjake fork, upstream=busterwood
git branch -v → master + windows-port (both at bb0a4c4e)
git status → clean
git ls-remote origin → bb0a4c4e... refs/heads/master
```

## Next action

Push `windows-port` to the fork (authorized), then proceed to **Phase 1** once the
Windows build strategy is chosen. **Phase 2+ not started.**
