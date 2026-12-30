<#
    .SYNOPSIS
        Windows build entry point for the shifter-780m native-engine port.

    .DESCRIPTION
        Configures and builds the pure-Vulkan C++20 engine using portable CMake,
        mirroring the Linux `Makefile` workflow. This script is a thin, explicit
        layer on top of `cmake`: it checks prerequisites, runs configure + build,
        and reports artifact locations. It performs NO auto-installation of
        toolchains or SDKs — if a required tool is missing it fails fast with a
        clear message and points to scripts\windows\prefight.ps1.

        Designed to run on the Windows 11 target (kruserver).

    .PARAM Config
        CMake build configuration: Release (default) or Debug.
    .PARAM OutDir
        Out-of-source build directory (default: <repo>\build).
    .PARAM JsonOutput
        Write a structured .json build result next to the build directory.
    .PARAM KeepOldResult
        Do not delete a previously generated result directory (default clean).
#>
[CmdletBinding()]
param(
    [ValidateSet("Release", "Debug")]
    [string] $Config = "Release",
    [string] $OutDir = (Join-Path (Get-Location) "build"),
    [switch] $JsonOutput,
    [switch] $KeepOldResult
)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'

# Initialize the genuine Visual Studio developer environment (MSVC toolchain).
# A BuildTools-only install has no cl/link/dumpbin/lib on PATH unless the
# developer shell is launched in-process. This is the only supported way to
# obtain the genuine compiler, SDK, and helper tools on PATH here.
$VsDevShell = "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\Common7\Tools\Launch-VsDevShell.ps1"
if (Test-Path $VsDevShell) {
    & $VsDevShell -Arch amd64 -HostArch amd64 -SkipAutomaticLocation
} else {
    Write-Host "  VS dev shell not found at: $VsDevShell" -ForegroundColor Yellow
}

# Repo root: one level up from scripts\windows\.
$RepoRoot = (Get-Location).Path | Split-Path -Parent | Split-Path -Parent
if (-not (Test-Path (Join-Path $RepoRoot "CMakeLists.txt"))) {
    Write-Error "CMakeLists.txt not found in repo root ($RepoRoot). Run from a shifter-780m checkout."
    return
}

# ---------------------------------------------------------------------------
# Helpers.
# ---------------------------------------------------------------------------
function Test-Command($Name) {
    $c = Get-Command $Name -ErrorAction SilentlyContinue
    if ($c) {
        [pscustomobject]@{ Present = $true; Path = $c.Source }
    } else {
        [pscustomobject]@{ Present = $false; Path = $null }
    }
}

# Detect a C++ compiler via the MSVC workload (vswhere) or clang-cl on PATH.
function Get-Compiler($Tool) {
    $c = Test-Command $Tool
    if ($c.Present) { return $c }
    if ($Tool -eq "msvc") {
        # Genuine MSVC discovered via the launched dev shell (cl.exe on PATH).
        $c = Test-Command "cl.exe"
        if ($c.Present) { return $c }
        # Fallback: locate the compiler via vswhere.
        $vs = Get-Command vswhere.exe -ErrorAction SilentlyContinue
        if ($vs) {
            $v = (& $vs.Path -latest -Products * -Format Value 2>$null | Out-String).Trim()
            if ($v) {
                [pscustomobject]@{ Present = $true; Path = "msvc (vswhere: $v)" }
                return
            }
        }
    }
    [pscustomobject]@{ Present = $false; Path = $null }
}

function Test-VulkanLoader() {
    # The engine resolves vulkan-1.dll via the system loader. Check the common
    # locations and the VULKAN_ROOT / LIBRARY_PATH hints. Return the first hit.
    $search = @(
        "$env:VULKAN_ROOT\lib\vulkan-1.dll",
        "$env:VULKAN_ROOT\bin\vulkan-1.dll",
        "$env:LIBRARY_PATH\vulkan-1.dll",
        (Join-Path $env:SystemRoot "System32\vulkan-1.dll"),
        (Join-Path $env:SystemRoot "SysNative\vulkan-1.dll")
    )
    foreach ($p in $search) {
        if (Test-Path $p) {
            [pscustomobject]@{ Present = $true; Path = $p }
            return
        }
    }
    [pscustomobject]@{ Present = $false; Path = $null }
}

# ---------------------------------------------------------------------------
# 1. Prerequisites. Fail fast, no auto-installs.
# ---------------------------------------------------------------------------
Write-Host ("`n== Prerequisites (" + $Config + ") ==") -ForegroundColor Cyan

$required = @("cmake", "ninja", "glslc", "clang-cl", "python")
$compilers = @("msvc", "clang-cl")
$checks = @()

foreach ($name in $required) {
    $checks += [pscustomobject]@{ Tool = $name; Result = (Test-Command $name) }
}
foreach ($name in $compilers) {
    $checks += [pscustomobject]@{ Tool = $name; Result = (Get-Compiler $name) }
}
$checks += [pscustomobject]@{ Tool = "vulkan-loader"; Result = (Test-VulkanLoader) }

foreach ($c in $checks) {
    $status = if ($c.Result.Present) { "present" } else { "missing" }
    Write-Host ("  " + $c.Tool.PadRight(14) + "  " + $status + "  " + $c.Result.Path)
}

$missing = @($checks | Where-Object { -not $_.Result.Present } | ForEach-Object { $_.Tool })
if ($missing) {
    Write-Host "`nBuild FAILED: missing required tool(s): $($missing -join ', ')" -ForegroundColor Red
    Write-Host "Run scripts\windows\prefight.ps1 to diagnose, then install the toolchain." -ForegroundColor Yellow
    exit 1
}

# ---------------------------------------------------------------------------
# 2. CMake configure.
# ---------------------------------------------------------------------------
Write-Host "`n== Configure ==" -ForegroundColor Cyan
if (-not $KeepOldResult) {
    Remove-Item -Recurse -Force $OutDir -ErrorAction SilentlyContinue
}
New-Item -ItemType Directory -Path $OutDir -Force | Out-Null

$cmakeArgs = @("-B", $OutDir, "-DCMAKE_BUILD_TYPE=$Config", "-G", "Ninja")
Write-Host ("  cmake " + ($cmakeArgs -join ' '))
cmake @cmakeArgs
if ($LASTEXITCODE -ne 0) {
    Write-Host "`nConfigure FAILED (cmake exit $LASTEXITCODE)" -ForegroundColor Red
    exit 1
}

# ---------------------------------------------------------------------------
# 3. Build engine + shaders.
# ---------------------------------------------------------------------------
Write-Host "`n== Build ($Config) ==" -ForegroundColor Cyan
$null = cmake --build $OutDir --config $Config -- -verbosity minimal
if ($LASTEXITCODE -ne 0) {
    Write-Host "`nBuild FAILED (cmake --build exit $LASTEXITCODE)" -ForegroundColor Red
    exit 1
}

# ---------------------------------------------------------------------------
# 4. Report artifacts.
# ---------------------------------------------------------------------------
Write-Host "`n== Artifacts ==" -ForegroundColor Cyan
$engine = Join-Path $OutDir "engine.exe"
if (Test-Path $engine) {
    $engSize = [int]((Get-Item $engine).Length / 1KB)
    Write-Host ("  engine   : " + $engine + " (" + $engSize + " KB)")
} else {
    Write-Host "  engine   : MISSING (build/engine.exe)" -ForegroundColor Red
}
$spvDir = Join-Path $OutDir "spv"
if (Test-Path $spvDir) {
    $spv = Get-Item $spvDir\*.spv
    Write-Host ("  shaders  : " + $spv.Count + " SPIR-V files in " + $spvDir)
    Write-Host ("  .stamp   : " + (Join-Path $spvDir ".stamp"))
} else {
    Write-Host "  shaders  : MISSING ($spvDir)" -ForegroundColor Red
}

# ---------------------------------------------------------------------------
# 5. Structured JSON result (optional).
# ---------------------------------------------------------------------------
if ($JsonOutput) {
    $result = [ordered]@{
        config = $Config
        outDir = $OutDir
        repoRoot = $RepoRoot
        prerequisites = @($checks | ForEach-Object {
            [ordered]@{ Tool = $_.Tool; Present = $_.Result.Present; Path = $_.Result.Path }
        })
        engine = if (Test-Path $engine) {
            [ordered]@{ Exists = $true; Path = $engine; SizeKB = [int]((Get-Item $engine).Length / 1KB) }
        } else {
            [ordered]@{ Exists = $false }
        }
        shaders = if (Test-Path $spvDir) {
            [ordered]@{ Count = (Get-Item $spvDir\*.spv).Count; Dir = $spvDir }
        } else {
            [ordered]@{ Count = 0; Dir = $spvDir; Exists = $false }
        }
        exitCode = $LASTEXITCODE
    }
    $jsonPath = Join-Path (Split-Path $OutDir -Parent) "build-result.json"
    $result | ConvertTo-Json -Depth 10 | Set-Content -Path $jsonPath -Encoding UTF8
    Write-Host "`nJSON result written to: $jsonPath"
}

if ($LASTEXITCODE -eq 0) {
    Write-Host "`nBuild SUCCESS: engine + $Config shaders in $OutDir" -ForegroundColor Green
} else {
    Write-Host "`nBuild result exit code: $LASTEXITCODE" -ForegroundColor Red
}
exit $LASTEXITCODE
