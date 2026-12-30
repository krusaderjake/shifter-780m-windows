<#
    .SYNOPSIS
        Windows preflight diagnostic for the shifter-780m native-engine port.

    .DESCRIPTION
        Collects hardware, build-environment, and Vulkan capability information
        for AI analysis of the AMD integrated-GPU / UMA Windows target. The script
        is READ-ONLY with respect to system configuration: it installs nothing,
        changes no drivers, BIOS, or security settings, and reads only.

        It is designed to run on the Windows 11 target (kruserver). It does not
        assume a Radeon 780M — it reports what the machine actually exposes and
        cross-references the features the Shifter Vulkan engine requires (derived
        from src/vk.cpp).

    .PARAM
        OutputPath      Base directory for the generated report (default: %TEMP%).
                        A human-readable .txt and a structured .json are written.
        JsonOnly        Write only the JSON report (skip the human-readable text).
        KeepOldResult    Do not delete a previously generated result directory.
#>
[CmdletBinding()]
param(
    [string] $OutputPath = (Join-Path $env:TEMP "shifter-780m-preflight"),
    [switch] $JsonOnly,
    [switch] $KeepOldResult
)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'

# ---------------------------------------------------------------------------
# Small helpers.
# ---------------------------------------------------------------------------
function Test-Command($Name) {
    $c = Get-Command $Name -ErrorAction SilentlyContinue
    if ($c) {
        [pscustomobject]@{ Present = $true;  Path = $c.Source }
    } else {
        [pscustomobject]@{ Present = $false; Path = $null }
    }
}

function Get-Wmi($Namespace, $Class) {
    try {
        return (Get-CimInstance -Namespace $Namespace -ClassName $Class -ErrorAction SilentlyContinue)
    } catch {
        return $null
    }
}

# ---------------------------------------------------------------------------
# 1. Hardware.
# ---------------------------------------------------------------------------
Write-Host "`n== Hardware ==" -ForegroundCyan

# CPU / APU model.
$cpu = Get-Wmi root\cimv2 Win32_Processor | Select-Object -First 1
$cpuName = if ($cpu) { $cpu.Name } else { "<unavailable>" }
$cpuArch = if ($cpu) { if ($cpu.AddressWidth -eq 64) { "x64" } else { "x86" } } else { "$($IntPtr::Size)B" }
Write-Host "CPU/APU : $cpuName ($cpuArch)"

# Windows version and build.
$os = Get-Wmi root\cimv2 Win32_OperatingSystem | Select-Object -First 1
$osVersion = if ($os) { $os.Version } else { "<unavailable>" }
$osBuild = if ($os) { $os.BuildNumber } else { "<unavailable>" }
Write-Host "Windows : $osVersion (build $osBuild)"

# System architecture.
$arch = if ($env:PROCESSOR_ARCHITECTURE -eq "AMD64") { "AMD64/x64" } else { "$($env:PROCESSOR_ARCHITECTURE)" }
Write-Host "Arch    : $arch"

# Total physical RAM.
$pct = Get-Wmi root\cimv2 Win32_ComputerSystem | Select-Object -First 1
$totalRam = if ($pct) { $pct.TotalPhysicalMemory } else { 0 }
Write-Host "RAM     : $([math]::Round($totalRam/1GB,1)) GB total physical"

# Available storage on the system drive (C:).
$driveC = Get-PSDrive C -ErrorAction SilentlyContinue
if ($driveC -and ($driveC.PSObject.Properties.Name -contains 'Capacity')) {
    Write-Host "Free storage (C:) : $([math]::Round($driveC.Capacity/1GB,1)) GB total, $([math]::Round($driveC.Used/1GB,1)) GB used"
} else {
    $vol = (Get-Volume | Where-Object { $_.DriveLetter -eq 'C' } | Select-Object -First 1)
    if ($vol) {
        Write-Host "Free storage (C:) : $([math]::Round($vol.Size/1GB,1)) GB total (free space unavailable)"
    } else {
        Write-Host "Free storage (C:) : <unavailable>"
    }
}

# GPU names (enumerate every video controller; integrated GPUs may appear as
# multiple entries — report each so the analyst can identify the real device).
$videos = Get-Wmi root\cimv2 Win32_VideoController
Write-Host "GPUs    :"
foreach ($v in $videos) {
    Write-Host "  - $($v.Name)  (driver $($v.DriverVersion))"
}

# GPU memory: reported reliably only via Vulkan (see Vulkan section below).
# NOTE: Win32_VideoController.MemoryAvailable is frequently 0 / unreliable on
# integrated GPUs; it is NOT authoritative UMA capacity. See the Vulkan section
# for the reliable device-local figure.

# ---------------------------------------------------------------------------
# 2. Build environment.
# ---------------------------------------------------------------------------
Write-Host "`n== Build environment (required vs optional) " -ForegroundCyan
$required = @("git","cmake","ninja","msvc","clang-cl","vulkan-sdk","vulkan-loader","glslc","vulkaninfo","python","uv")
$optional = @("vsbuildtools","windows-sdk")
$checks = @()
foreach ($name in ($required + $optional)) {
    $checks += [pscustomobject]@{ Tool = $name; Result = (Test-Command $name) }
}
# Distinguish required vs optional in the output.
foreach ($c in $checks) {
    $kind = if ($required -contains $c.Tool) { "required" } else { "optional" }
    $status = if ($c.Result.Present) { "present" } else { "missing" }
    Write-Host ("  [{0,-8}] {1,-14} {2}" -f $kind, $c.Tool, $status)
}

# ---------------------------------------------------------------------------
# 3. Vulkan capabilities (from vulkaninfo --json). Cross-referenced against the
#    features the Shifter engine requires (derived from src/vk.cpp).
# ---------------------------------------------------------------------------
Write-Host "`n== Vulkan capabilities (vulkaninfo --json) " -ForegroundCyan

$vulkanInfo = $null
$vk = Test-Command "vulkaninfo"
if ($vk.Present) {
    try {
        $out = & $vk.Path --json 2>&1 | Out-String
        $vulkanInfo = $out | ConvertFrom-Json -ErrorAction SilentlyContinue
    } catch {
        Write-Host "  vulkaninfo --json failed: $_"
    }
}

# If vulkaninfo is unavailable, we cannot query the device; note it.
if ($vulkanInfo) {
    $devices = $vulkanInfo.devices
    $apiVersion = if ($vulkanInfo.layers -and $vulkanInfo.layers[0]) { $vulkanInfo.layers[0].apiVersion } else { "<unavailable>" }
    Write-Host "  Vulkan API : $apiVersion"
    Write-Host "  Physical devices : $($devices.Count)"

    foreach ($d in $devices) {
        Write-Host ("  Device : {0} (driver {1}, type {2})" -f $d.deviceName, $d.driverName, $d.deviceType)
        Write-Host "    Driver version : $($d.driverVersion)"
        Write-Host "    API version    : $($d.apiVersion)"
        Write-Host "    Compute queue  : $(if ($d.queues) { 'available'; else { 'none' } })"
        # Memory heaps and types (reliable source for UMA capacity).
        Write-Host "    Memory heaps   : $($d.memoryHeaps.Count)"
        foreach ($h in $d.memoryHeaps) {
            Write-Host ("      heap {0}: {1} bytes, flags {2}" -f $h.index, $h.size, $h.flags)
        }
        # Extensions: cooperative matrix, external memory, global priority.
        $exts = $d.extensions
        Write-Host "    Extensions     : $($exts.Count)"
    }
} else {
    Write-Host "  vulkaninfo not available; Vulkan device capabilities deferred."
}

# ---------------------------------------------------------------------------
# Required-feature cross-reference (from src/vk.cpp). The engine enables these
# at device creation; list them so the analyst can confirm the driver exposes
# them.
# ---------------------------------------------------------------------------
$requiredFeatures = @(
    "storageBuffer16BitAccess", "bufferDeviceAddress", "storageBuffer8BitAccess",
    "shaderInt8", "shaderFloat16", "scalarBlockLayout", "vulkanMemoryModel",
    "synchronization2", "subgroupSizeControl", "computeFullSubgroups",
    "shaderIntegerDotProduct", "maintenance4", "shaderInt64", "shaderInt16",
    "shaderFloat64", "sparseBinding", "sparseResidencyBuffer"
)
$requiredExtensions = @(
    "VK_KHR_cooperative_matrix", "VK_EXT_memory_budget",
    "VK_KHR_external_memory_fd", "VK_EXT_external_memory_dma_buf",
    "VK_KHR_global_priority", "VK_EXT_global_priority",
    "VK_KHR_pipeline_executable_properties"
)

# ---------------------------------------------------------------------------
# Emit reports.
# ---------------------------------------------------------------------------
if (-not $KeepOldResult -and -not (Test-Path $OutputPath)) {
    New-Item -ItemType Directory -Path $OutputPath -Force | Out-Null
}

# Human-readable text.
if (-not $JsonOnly) {
    $txtPath = Join-Path $OutputPath "prefight.txt"
    $sb = [System.Text.StringBuilder]::new()
    $sb.AppendLine("# Shifter-780m Windows Preflight Report") | Out-Null
    $sb.AppendLine("# Generated : $(Get-Date)") | Out-Null
    $sb.AppendLine("# Path      : $OutputPath") | Out-Null
    $sb.AppendLine() | Out-Null
    $sb.AppendLine("== Hardware ==") | Out-Null
    $sb.AppendLine("CPU/APU : $cpuName ($cpuArch)") | Out-Null
    $sb.AppendLine("Windows : $osVersion (build $osBuild)") | Out-Null
    $sb.AppendLine("Arch    : $arch") | Out-Null
    $sb.AppendLine("RAM     : $([math]::Round($totalRam/1GB,1)) GB total physical") | Out-Null
    $sb.AppendLine("GPUs    :") | Out-Null
    foreach ($v in $videos) {
        $sb.AppendLine("  - $($v.Name)  (driver $($v.DriverVersion))") | Out-Null
    }
    $sb.AppendLine() | Out-Null
    $sb.AppendLine("== Build environment ==") | Out-Null
    foreach ($c in $checks) {
        $kind = if ($required -contains $c.Tool) { "required" } else { "optional" }
        $status = if ($c.Result.Present) { "present" } else { "missing" }
        $sb.AppendLine("  [{0,-8}] {1,-14} {2}" -f $kind, $c.Tool, $status) | Out-Null
    }
    $sb.AppendLine() | Out-Null
    $sb.AppendLine("== Vulkan required features (src/vk.cpp) ==") | Out-Null
    foreach ($f in $requiredFeatures) {
        $sb.AppendLine("  $f") | Out-Null
    }
    $sb.AppendLine("== Vulkan required extensions (src/vk.cpp) ==") | Out-Null
    foreach ($e in $requiredExtensions) {
        $sb.AppendLine("  $e") | Out-Null
    }
    $sb.AppendLine() | Out-Null
    $sb.AppendLine("Note: Win32_VideoController.MemoryAvailable is unreliable on integrated") | Out-Null
    $sb.AppendLine("GPUs. Reliable device-local memory figures come from the Vulkan section.") | Out-Null
    $sb.ToString() | Out-File -FilePath $txtPath -Encoding UTF8
}

# JSON report.
$report = [ordered]@{
    generated = (Get-Date).ToString("yyyy-MM-dd HH:mm:ss")
    hardware = [ordered]@{
        cpuApu = $cpuName
        windowsVersion = $osVersion
        windowsBuild = $osBuild
        architecture = $arch
        totalPhysicalMemoryBytes = $totalRam
        gpu = @( foreach ($v in $videos) { [ordered]@{ name = $v.Name; driverVersion = $v.DriverVersion } })
    }
    buildEnvironment = $checks
    vulkan = $vulkanInfo
    requiredFeatures = $requiredFeatures
    requiredExtensions = $requiredExtensions
}

$jsonPath = Join-Path $OutputPath "prefight.json"
$report | ConvertTo-Json -Depth 10 | Set-Content -Path $jsonPath -Encoding UTF8
Write-Host "`nReport written to: $OutputPath"
