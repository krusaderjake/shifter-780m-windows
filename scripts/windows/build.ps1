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
    .PARAM SmokeTest
        After building the engine + shaders, also build and run the existing
        `gpu_compute_smoke_test` target against the genuine AMD Radeon 780M.
        Fail-fast (nonzero exit) if the smoke test does not PASS exactly.
    .PARAM ValidateShaders
        After building the `spv` shaders, validate every generated *.spv with
        the genuine `spirv-val` against `--target-env vulkan1.3`. Fail-fast if
        any shader fails validation.
    .PARAM VulkanSdk
        Explicit Vulkan SDK path (default: auto-discover VULKAN_SDK / %VULKAN_ROOT
        / C:\VulkanSDK\*). Needed only to locate `spirv-val` for
        -ValidateShaders when it is not resolvable on PATH.
#>
[CmdletBinding()]
param(
    [ValidateSet("Release", "Debug")]
    [string] $Config = "Release",
    [string] $OutDir = (Join-Path (Get-Location) "build"),
    [switch] $SmokeTest,
    [switch] $ValidateShaders,
    [string] $VulkanSdk,
    [switch] $JsonOutput,
    [switch] $KeepOldResult
)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'

# ---------------------------------------------------------------------------
# Helpers (defined before use; PowerShell resolves Get-* names as external
# commands unless the function is defined before the call site).
# ---------------------------------------------------------------------------

# Discover the Launch-VsDevShell.ps1 for an installed Visual Studio Build Tools
# (2022) instance. Returns the script path (amd64 dev shell) or $null.
# Fail-fast: no auto-install, no graphical IDE required.
function Get-VsDevShell() {
    # 1) Verified BuildTools path on this host.
    $known = "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\Common7\Tools\Launch-VsDevShell.ps1"
    if (Test-Path $known) { return $known }

    # 2) vswhere.exe (portable lookup) if installed.
    $vs = Get-Command vswhere.exe -ErrorAction SilentlyContinue
    if ($vs) {
        $root = (& $vs.Path -latest -Products * -Format Value 2>$null | Out-String).Trim()
        if ($root) {
            $candidate = Join-Path $root "Common7\Tools\Launch-VsDevShell.ps1"
            if (Test-Path $candidate) { return $candidate }
        }
    }

    # 3) Registry scan of installed Visual Studio/MSVC packs (32- and 64-bit).
    $uninstall = @(Get-ChildItem 'HKLM:\SOFTWARE\Microsoft\Windows\CurrentVersion\Uninstall\*' -ErrorAction SilentlyContinue,
                    Get-ChildItem 'HKLM:\SOFTWARE\WOW6432\Microsoft\Windows\CurrentVersion\Uninstall\*' -ErrorAction SilentlyContinue)
    foreach ($key in $uninstall) {
        $n = $key.GetValue('DisplayName')
        if ($n -and ($n -match 'Visual Studio 2022|Microsoft Visual C++')) {
            $p = $key.GetValue('InstallLocation')
            if ($p -and (Test-Path (Join-Path $p 'Common7\Tools\Launch-VsDevShell.ps1'))) {
                return (Join-Path $p 'Common7\Tools\Launch-VsDevShell.ps1')
            }
        }
    }
    return $null
}

# Initialize the genuine Visual Studio developer environment (MSVC toolchain).
# A BuildTools-only install has no cl/link/dumpbin/lib on PATH unless the
# developer shell is launched in-process. This is the only supported way to
# obtain the genuine compiler, SDK, and helper tools on PATH here.
#
# Discovery order (portable across installs; fails fast with a clear message):
#   1. The verified BuildTools path on this host.
#   2. vswhere.exe, if installed (portable lookup of VS installations).
#   3. Registry scan of installed VS/MSVC packs.
$VsDevShell = Get-VsDevShell
if ($VsDevShell) {
    & $VsDevShell -Arch amd64 -HostArch amd64 -SkipAutomaticLocation
} else {
    Write-Host "`nVS dev shell discovery FAILED: genuine MSVC environment unavailable." -ForegroundColor Red
    Write-Host "Install Visual Studio Build Tools 2022, then run scripts\windows\prefight.ps1." -ForegroundColor Yellow
    exit 1
}

# Repo root: derived from the script's own location (scripts\windows\build.ps1).
# Falls back to the working directory when the script is dot-sourced / piped in
# (then CWD is assumed to be <repo>\scripts\windows).
if ($PSCommandPath) {
    # build.ps1 lives at <repo>\scripts\windows\build.ps1; repo root is two
    # levels up from the script's directory.
    $scriptDir = Split-Path -Parent $PSCommandPath
    $RepoRoot = Split-Path -Parent (Split-Path -Parent $scriptDir)
} else {
    $RepoRoot = (Get-Location).Path | Split-Path -Parent | Split-Path -Parent
}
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

# Discover the installed LunarG Vulkan SDK (headers + glslc + spirv-val).
#   1) Explicit $VulkanSdk param.
#   2) VULKAN_SDK / VULKAN_ROOT env (the SDK's <SDK>\Bin is on PATH).
#   3) C:\VulkanSDK\* glob.
# Returns the SDK root (e.g. C:\VulkanSDK\1.4.370.0) or $null.
function Get-VulkanSdk() {
    if ($VulkanSdk -and (Test-Path $VulkanSdk)) { return $VulkanSdk }
    foreach ($envPath in @("$env:VULKAN_SDK", "$env:VULKAN_ROOT")) {
        if ($envPath -and (Test-Path $envPath)) { return $envPath }
    }
    $glob = Get-ChildItem -Path "C:\VulkanSDK\*" -Directory -ErrorAction SilentlyContinue
    if ($glob) { return $glob[0].FullName }
    return $null
}

# Discover the genuine `spirv-val` (used by -ValidateShaders). On PATH first
# (the SDK's <SDK>\Bin is prepended to PATH), else <SDK>\Bin\spirv-val.exe.
# Returns the path or $null.
function Get-SpirvVal() {
    $c = Test-Command "spirv-val"
    if ($c.Present) { return $c.Path }
    $sdk = Get-VulkanSdk
    if ($sdk) {
        $p = Join-Path $sdk "Bin\spirv-val.exe"
        if (Test-Path $p) { return $p }
    }
    return $null
}

# ---------------------------------------------------------------------------
# 1. Genuine Vulkan SDK discovery + PATH setup.
#    The SDK's <SDK>\Bin holds the genuine glslc / spirv-val. Prepending it to
#    the in-process PATH (not a persistent system var) lets both the prereq
#    checks and CMake's find_program resolve them. Fails fast if absent.
# ---------------------------------------------------------------------------
$sdk = Get-VulkanSdk
if ($sdk) {
    $bin = Join-Path $sdk "Bin"
    if (Test-Path $bin) {
        $env:PATH = $bin + [System.IO.Path]::PathSeparator + $env:PATH
    }
    # Inform CMake's FindVulkan of the genuine SDK root (standard mechanism; the
    # LunarG installer sets this env var). Only fill it if the caller did not.
    if (-not $env:VULKAN_SDK) {
        $env:VULKAN_SDK = $sdk
    }
}

# ---------------------------------------------------------------------------
# 1b. Prerequisites. Fail fast, no auto-installs.
# ---------------------------------------------------------------------------
Write-Host ("`n== Prerequisites (" + $Config + ") ==") -ForegroundColor Cyan

$required = @("cmake", "ninja", "glslc", "python")
if ($ValidateShaders) { $required += "spirv-val" }   # only for shader validation
$compilers = @("msvc", "clang-cl")                    # at least one genuine C++ compiler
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

$vsStatus = if ($sdk) { "present" } else { "missing" }
Write-Host ("  " + "vulkan-sdk".PadRight(14) + "  " + $vsStatus + "  " + $sdk)

$compilerPresent = @($checks | Where-Object { $_.Result.Present -and $_.Tool -in @("msvc", "clang-cl") })
if (-not $compilerPresent) {
    Write-Host "`nBuild FAILED: no genuine C++ compiler (msvc or clang-cl) found." -ForegroundColor Red
    Write-Host "Install the MSVC workload (or clang-cl), then run scripts\windows\prefight.ps1." -ForegroundColor Yellow
    exit 1
}

$missing = @($checks | Where-Object { $_.Tool -in $required -and -not $_.Result.Present } | ForEach-Object { $_.Tool })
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
# 3. Build. Default targets are the native engine + shaders only.
#    -SmokeTest additionally builds the gpu_compute_smoke_test target.
#    Fail-fast: nothing is reported as success if a requested step fails.
# ---------------------------------------------------------------------------
Write-Host "`n== Build ($Config) ==" -ForegroundColor Cyan
$targets = @("engine", "spv")
if ($SmokeTest) { $targets += "gpu_compute_smoke_test" }
$buildFailed = $false
foreach ($t in $targets) {
    Write-Host ("  building target : " + $t)
    $null = cmake --build $OutDir --config $Config --target $t
    if ($LASTEXITCODE -ne 0) {
        Write-Host ("  target '" + $t + "' failed (cmake --build exit " + $LASTEXITCODE + ")") -ForegroundColor Red
        $buildFailed = $true
    }
}
if ($buildFailed) {
    Write-Host "`nBuild FAILED (see failed target above)" -ForegroundColor Red
    exit 1
}

$success = $true

# ---------------------------------------------------------------------------
# 3b. Optional runtime verification: GPU smoke test.
# ---------------------------------------------------------------------------
if ($SmokeTest) {
    Write-Host "`n== Smoke test (gpu_compute_smoke_test) ==" -ForegroundColor Cyan
    $smokeExe = Join-Path $OutDir "gpu_compute_smoke_test.exe"
    if (Test-Path $smokeExe) {
        Write-Host ("  running  : " + $smokeExe)
        & $smokeExe
        $smokeExit = $LASTEXITCODE
        if ($smokeExit -eq 0) {
            Write-Host "  smoke    : PASS (exact numerical result on the AMD Radeon 780M)" -ForegroundColor Green
        } else {
            Write-Host ("  smoke    : FAIL (exit $smokeExit)" ) -ForegroundColor Red
            $success = $false
        }
    } else {
        Write-Host "  smoke    : target built but gpu_compute_smoke_test.exe missing" -ForegroundColor Red
        $success = $false
    }
}

# ---------------------------------------------------------------------------
# 3c. Optional shader validation: validate every generated *.spv with the
#     genuine spirv-val against --target-env vulkan1.3.
# ---------------------------------------------------------------------------
if ($ValidateShaders) {
    Write-Host "`n== Shader validation (spirv-val --target-env vulkan1.3) ==" -ForegroundColor Cyan
    $spirvVal = Get-SpirvVal
    if ($spirvVal) {
        $spvFiles = Get-Item $OutDir\spv\*.spv
        $pass = 0; $fail = 0; $failNames = [System.Collections.Generic.List[string]]::new()
        foreach ($f in $spvFiles) {
            & $spirvVal $f.FullName --target-env vulkan1.3 2>&1 | Out-Null
            if ($LASTEXITCODE -eq 0) { $pass++ } else { $fail++; $failNames.Add($f.Name) }
        }
        $total = $pass + $fail
        Write-Host ("  validated  : " + $pass + " / " + $total + " PASS")
        if ($fail) {
            Write-Host ("  invalid    : " + $fail + " -> " + ($failNames -join ', ')) -ForegroundColor Red
            $success = $false
        }
    } else {
        Write-Host "  spirv-val  : not discovered for validation" -ForegroundColor Red
        $success = $false
    }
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
    $success = $false
}
$spvDir = Join-Path $OutDir "spv"
if (Test-Path $spvDir) {
    $spv = Get-Item $spvDir\*.spv
    Write-Host ("  shaders  : " + $spv.Count + " SPIR-V files in " + $spvDir)
    Write-Host ("  .stamp   : " + (Join-Path $spvDir ".stamp"))
} else {
    Write-Host "  shaders  : MISSING ($spvDir)" -ForegroundColor Red
    $success = $false
}

# ---------------------------------------------------------------------------
# 5. Structured JSON result (optional).
# ---------------------------------------------------------------------------
if ($JsonOutput) {
    $smoke = if ($SmokeTest) {
        [ordered]@{ Ran = $true; ExitCode = $smokeExit }
    } else { [ordered]@{ Ran = $false } }
    $validation = if ($ValidateShaders) {
        [ordered]@{ Ran = $true; Pass = $pass; Total = $total }
    } else { [ordered]@{ Ran = $false } }
    $result = [ordered]@{
        config = $Config
        outDir = $OutDir
        repoRoot = $RepoRoot
        success = $success
        smokeTest = $smoke
        shaderValidation = $validation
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
        exitCode = $finalExit
    }
    $jsonPath = Join-Path (Split-Path $OutDir -Parent) "build-result.json"
    $result | ConvertTo-Json -Depth 10 | Set-Content -Path $jsonPath -Encoding UTF8
    Write-Host "`nJSON result written to: $jsonPath"
}

if ($success) {
    $msg = "`nBuild SUCCESS: engine + shaders in $OutDir"
    if ($SmokeTest) { $msg += " + GPU smoke test PASS" }
    if ($ValidateShaders) { $msg += " + shader validation PASS" }
    Write-Host $msg -ForegroundColor Green
    $finalExit = 0
} else {
    Write-Host "`nBuild FAILED: one or more requested steps failed." -ForegroundColor Red
    $finalExit = 1
}
exit $finalExit
