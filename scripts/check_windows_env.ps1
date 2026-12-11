#Requires -Version 5.1
<#
.SYNOPSIS
    Windows environment health check for Isaac Sim 5.1.0 + Isaac Lab + LeggedManip_Lab.

.DESCRIPTION
    Read-only diagnostic. Verifies OS, long-path support, GPU/driver, conda env,
    Python version, key package versions, Isaac Sim install, _isaac_sim links and
    free disk space. Prints [ OK ] / [WARN] / [FAIL] per item and exits non-zero
    when a FAIL is present.

.PARAMETER IsaacSimPath
    Isaac Sim root folder. Auto-detected from <Project>\_isaac_sim when omitted.

.PARAMETER IsaacLabPath
    Isaac Lab checkout. Defaults to $env:USERPROFILE\IsaacLab.

.PARAMETER ProjectPath
    LeggedManip_Lab checkout. Defaults to the parent of this script's folder.

.PARAMETER CondaEnv
    Conda environment name to inspect. Defaults to env_isaaclab.

.EXAMPLE
    powershell -ExecutionPolicy Bypass -File scripts\check_windows_env.ps1

.EXAMPLE
    .\scripts\check_windows_env.ps1 -CondaEnv my_isaac_env -IsaacLabPath D:\IsaacLab
#>
[CmdletBinding()]
param(
    [string]$IsaacSimPath,
    [string]$IsaacLabPath,
    [string]$ProjectPath,
    [string]$CondaEnv = 'env_isaaclab',
    [string]$CondaBase
)

$script:fail = 0
$script:warn = 0
$script:ok = 0

function Write-Result {
    param(
        [ValidateSet('OK', 'WARN', 'FAIL', 'INFO')]
        [string]$Level,
        [string]$Message,
        [string]$Detail
    )
    $tag = switch ($Level) {
        'OK' { ' OK ' }
        'WARN' { 'WARN' }
        'FAIL' { 'FAIL' }
        default { 'INFO' }
    }
    $color = switch ($Level) {
        'OK' { 'Green' }
        'WARN' { 'Yellow' }
        'FAIL' { 'Red' }
        default { 'Gray' }
    }
    switch ($Level) {
        'OK' { $script:ok++ }
        'WARN' { $script:warn++ }
        'FAIL' { $script:fail++ }
    }
    Write-Host ("[$tag] {0}" -f $Message) -ForegroundColor $color
    if ($Detail) { Write-Host ("       {0}" -f $Detail) -ForegroundColor DarkGray }
}

function Write-Section {
    param([string]$Title)
    Write-Host ''
    Write-Host ("== {0} ==" -f $Title) -ForegroundColor Cyan
}

function Get-LinkTarget {
    param([string]$Path)
    if (-not (Test-Path -LiteralPath $Path)) { return $null }
    $item = Get-Item -LiteralPath $Path -Force
    if (-not $item.LinkType) { return $null }
    $target = $item.Target
    if ($target -is [array]) { $target = $target[0] }
    return $target
}

function Get-CondaBase {
    param([string]$Override)
    if ($Override -and (Test-Path -LiteralPath $Override)) { return (Resolve-Path -LiteralPath $Override).Path }
    if ($env:CONDA_ROOT -and (Test-Path -LiteralPath $env:CONDA_ROOT)) { return $env:CONDA_ROOT }
    if ($env:CONDA_EXE) {
        $b = Split-Path -Parent (Split-Path -Parent $env:CONDA_EXE)
        if (Test-Path -LiteralPath (Join-Path $b 'envs')) { return $b }
    }
    $condaCmd = Get-Command conda -ErrorAction SilentlyContinue
    if ($condaCmd) {
        try {
            $b = (& $condaCmd.Source info --base 2>$null | Select-Object -First 1)
            if ($b) {
                $b = $b.Trim()
                if (Test-Path -LiteralPath $b) { return $b }
            }
        } catch { }
    }
    $known = @(
        (Join-Path $env:USERPROFILE 'miniconda3'),
        (Join-Path $env:USERPROFILE 'anaconda3'),
        'C:\ProgramData\miniconda3',
        (Join-Path $env:LOCALAPPDATA 'miniconda3')
    )
    foreach ($p in $known) {
        if ($p -and (Test-Path -LiteralPath $p)) { return $p }
    }
    return $null
}

function Resolve-PythonExe {
    param([string]$EnvName, [string]$Base)
    $candidates = @()
    if ($env:CONDA_PREFIX -and (Split-Path -Leaf $env:CONDA_PREFIX) -eq $EnvName) {
        $candidates += (Join-Path $env:CONDA_PREFIX 'python.exe')
    }
    if ($Base) { $candidates += (Join-Path $Base "envs\$EnvName\python.exe") }
    foreach ($c in $candidates) {
        if ($c -and (Test-Path -LiteralPath $c)) { return $c }
    }
    return $null
}

# ---------------------------------------------------------------------------
# Resolve paths
# ---------------------------------------------------------------------------
if (-not $ProjectPath) {
    $ProjectPath = Split-Path -Parent (Split-Path -Parent $PSCommandPath)
}
$ProjectPath = (Resolve-Path -LiteralPath $ProjectPath).Path
if (-not $IsaacLabPath) {
    # Isaac Lab usually sits next to this repository (e.g. D:\Users\<me>\IsaacLab)
    $sibling = Join-Path (Split-Path -Parent $ProjectPath) 'IsaacLab'
    $fallback = Join-Path $env:USERPROFILE 'IsaacLab'
    if (Test-Path -LiteralPath $sibling) { $IsaacLabPath = $sibling }
    elseif (Test-Path -LiteralPath $fallback) { $IsaacLabPath = $fallback }
    else { $IsaacLabPath = $sibling }
}
if (-not $IsaacSimPath) {
    $link = Get-LinkTarget (Join-Path $ProjectPath '_isaac_sim')
    if (-not $link) { $link = Get-LinkTarget (Join-Path $IsaacLabPath '_isaac_sim') }
    if ($link) { $IsaacSimPath = $link }
    elseif (Test-Path 'D:\isaacsim') { $IsaacSimPath = 'D:\isaacsim' }
    elseif (Test-Path 'C:\isaacsim') { $IsaacSimPath = 'C:\isaacsim' }
}

Write-Host 'Isaac Sim + Isaac Lab - Windows environment check' -ForegroundColor White
Write-Host ("Project  : {0}" -f $ProjectPath) -ForegroundColor DarkGray
Write-Host ("IsaacLab : {0}" -f $IsaacLabPath) -ForegroundColor DarkGray
Write-Host ("IsaacSim : {0}" -f $IsaacSimPath) -ForegroundColor DarkGray
Write-Host ("Conda env: {0}" -f $CondaEnv) -ForegroundColor DarkGray

# ---------------------------------------------------------------------------
# 1. OS
# ---------------------------------------------------------------------------
Write-Section 'Operating system'
try {
    $os = Get-CimInstance Win32_OperatingSystem
    $build = [int](Get-ItemProperty 'HKLM:\SOFTWARE\Microsoft\Windows NT\CurrentVersion').CurrentBuildNumber
    Write-Result INFO ("{0} (build {1})" -f $os.Caption, $build)
    if ($build -ge 22000) {
        Write-Result OK 'Windows 11 detected - officially supported by Isaac Sim 5.1'
    } else {
        Write-Result WARN 'Windows 10 detected - Isaac Sim 5.1 officially requires Windows 11'
    }
} catch {
    Write-Result WARN 'Could not read OS version' $_.Exception.Message
}

# ---------------------------------------------------------------------------
# 2. Long paths + developer mode
# ---------------------------------------------------------------------------
Write-Section 'Windows settings'
try {
    $lp = (Get-ItemProperty 'HKLM:\SYSTEM\CurrentControlSet\Control\FileSystem' -Name LongPathsEnabled -ErrorAction Stop).LongPathsEnabled
    if ($lp -eq 1) {
        Write-Result OK 'Long path support enabled'
    } else {
        Write-Result WARN 'Long path support disabled - pip / USD writes can fail with WinError 206' 'Fix (admin, then reboot): Set-ItemProperty HKLM:\SYSTEM\CurrentControlSet\Control\FileSystem LongPathsEnabled 1'
    }
} catch {
    Write-Result FAIL 'Could not read LongPathsEnabled' $_.Exception.Message
}

try {
    $dev = (Get-ItemProperty 'HKLM:\SOFTWARE\Microsoft\Windows\CurrentVersion\AppModelUnlock' -Name AllowDevelopmentWithoutDevLicense -ErrorAction Stop).AllowDevelopmentWithoutDevLicense
    if ($dev -eq 1) {
        Write-Result OK 'Developer mode enabled (mklink /D works without admin)'
    } else {
        Write-Result WARN 'Developer mode disabled - mklink /D needs an admin shell (or use mklink /J junctions)'
    }
} catch {
    Write-Result WARN 'Developer mode disabled - mklink /D needs an admin shell (or use mklink /J junctions)'
}

# ---------------------------------------------------------------------------
# 3. GPU / driver
# ---------------------------------------------------------------------------
Write-Section 'GPU and driver'
$smi = Get-Command nvidia-smi -ErrorAction SilentlyContinue
if (-not $smi) {
    Write-Result FAIL 'nvidia-smi not found - no NVIDIA driver installed?' 
} else {
    try {
        $csv = & nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader 2>$null
        if ($LASTEXITCODE -ne 0 -or -not $csv) {
            Write-Result FAIL 'nvidia-smi failed - driver broken or GPU not visible'
        } else {
            foreach ($line in @($csv)) {
                $parts = $line -split '\s*,\s*'
                if ($parts.Count -lt 3) { continue }
                $gpuName = $parts[0]; $driver = $parts[1]; $mem = $parts[2]
                Write-Result INFO ("{0} | driver {1} | {2}" -f $gpuName, $driver, $mem)
                $dv = $null
                if ([version]::TryParse(($driver -replace '[^0-9\.]', ''), [ref]$dv)) {
                    if ([version]("$($dv.Major).$($dv.Minor)") -ge [version]'580.88') {
                        Write-Result OK ("Driver {0} >= 580.88" -f $driver)
                    } else {
                        Write-Result FAIL ("Driver {0} < 580.88 - update the NVIDIA production driver" -f $driver)
                    }
                }
                $memNum = 0
                if ($mem -match '(\d+)') { $memNum = [int]$Matches[1] }
                if ($memNum -ge 16000) {
                    Write-Result OK ("VRAM {0} MiB >= 16 GB" -f $memNum)
                } elseif ($memNum -gt 0) {
                    Write-Result WARN ("VRAM {0} MiB < 16 GB - large num_envs or rendering will be limited" -f $memNum)
                }
            }
        }
    } catch {
        Write-Result WARN 'Could not query nvidia-smi' $_.Exception.Message
    }
}

# ---------------------------------------------------------------------------
# 4. Python environment
# ---------------------------------------------------------------------------
Write-Section "Python environment ($CondaEnv)"
$condaBase = Get-CondaBase -Override $CondaBase
if ($condaBase) { Write-Result INFO ("conda base: {0}" -f $condaBase) }
$py = Resolve-PythonExe -EnvName $CondaEnv -Base $condaBase
if (-not $py) {
    Write-Result FAIL ("Python.exe for conda env '{0}' not found" -f $CondaEnv) 'Create it with: isaaclab.bat -c env_isaaclab (or pass -CondaBase)'
} else {
    Write-Result INFO ("interpreter: {0}" -f $py)
    try {
        $pyVer = (& $py -c "import sys;print('%d.%d.%d'%sys.version_info[:3])" 2>$null)
        $short = (& $py -c "import sys;print('%d.%d'%sys.version_info[:2])" 2>$null)
        if ($short -eq '3.11') {
            Write-Result OK ("Python {0} (Isaac Sim 5.x requires 3.11)" -f $pyVer)
        } else {
            Write-Result FAIL ("Python {0} - Isaac Sim 5.x requires Python 3.11" -f $pyVer)
        }
    } catch {
        Write-Result FAIL 'Failed to run the interpreter' $_.Exception.Message
    }

    # package inventory (single pip call)
    $installed = @{}
    try {
        & $py -m pip list --format=freeze --disable-pip-version-check 2>$null | ForEach-Object {
            if ($_ -match '^([^=]+)==(.+)$') { $installed[$Matches[1].ToLower()] = $Matches[2] }
        }
    } catch { }

    if ($installed.Count -eq 0) {
        Write-Result WARN 'pip list returned nothing - packages not installed yet?'
    } else {
        $check = @{
            'isaaclab'        = $null
            'isaaclab_rl'     = $null
            'isaaclab_tasks'  = $null
            'leggedmanip_lab' = $null
            'rsl-rl-lib'      = '5.0.1'
            'warp-lang'       = $null
            'mujoco'          = $null
        }
        foreach ($name in $check.Keys) {
            $ver = $installed[$name.ToLower()]
            if ($ver) {
                if ($check[$name] -and $ver -ne $check[$name]) {
                    Write-Result WARN ("{0} {1} (expected {2})" -f $name, $ver, $check[$name])
                } else {
                    Write-Result OK ("{0} {1}" -f $name, $ver)
                }
            } elseif ($name -eq 'mujoco') {
                Write-Result WARN ("{0} not installed - only needed for MuJoCo deployment" -f $name)
            } else {
                Write-Result FAIL ("{0} not installed" -f $name) 'Fix: pip install -e source\<pkg> or isaaclab.bat -i rsl_rl'
            }
        }

        # numpy must be < 2
        if ($installed['numpy']) {
            $np = $installed['numpy']
            if ([version]($np -replace '[^0-9\.].*$', '') -ge [version]'2.0') {
                Write-Result FAIL ("numpy {0} - Isaac Lab requires numpy < 2" -f $np)
            } else {
                Write-Result OK ("numpy {0} (< 2)" -f $np)
            }
        }

        # torch + CUDA
        if (-not $installed['torch']) {
            Write-Result FAIL 'torch not installed' 'Fix: isaaclab.bat -i (installs torch 2.7.0+cu128)'
        } else {
            $torchVer = $installed['torch']
            try {
                $cuda = (& $py -c "import torch;print(torch.cuda.is_available())" 2>$null)
                if ($cuda -eq 'True') {
                    Write-Result OK ("torch {0} (CUDA available)" -f $torchVer)
                } else {
                    Write-Result FAIL ("torch {0} - CUDA not available" -f $torchVer) 'Fix: install the cu128 wheel from download.pytorch.org'
                }
            } catch {
                Write-Result WARN ("torch {0} - import failed" -f $torchVer) $_.Exception.Message
            }
            if ($torchVer -notmatch 'cu12[0-9]') {
                Write-Result WARN ("torch {0} has no CUDA tag - probably a CPU wheel" -f $torchVer)
            }
        }
    }
}

# ---------------------------------------------------------------------------
# 5. Isaac Sim installation
# ---------------------------------------------------------------------------
Write-Section 'Isaac Sim installation'
if (-not $IsaacSimPath -or -not (Test-Path -LiteralPath $IsaacSimPath)) {
    Write-Result FAIL 'Isaac Sim directory not found' 'Set -IsaacSimPath or create the _isaac_sim link'
} else {
    $verFile = Join-Path $IsaacSimPath 'VERSION'
    if (Test-Path -LiteralPath $verFile) {
        $simVer = (Get-Content -LiteralPath $verFile -TotalCount 1).Trim()
        if ($simVer -like '5.1.*') {
            Write-Result OK ("Isaac Sim {0}" -f $simVer)
        } else {
            Write-Result WARN ("Isaac Sim {0} - Isaac Lab sim5.1 expects 5.1.x" -f $simVer)
        }
    } else {
        Write-Result WARN 'VERSION file missing - incomplete/unzipped install?' $IsaacSimPath
    }
    foreach ($bat in 'python.bat', 'isaac-sim.bat', 'post_install.bat') {
        if (Test-Path -LiteralPath (Join-Path $IsaacSimPath $bat)) {
            Write-Result OK ("found {0}" -f $bat)
        } else {
            Write-Result WARN ("missing {0}" -f $bat)
        }
    }
}

# ---------------------------------------------------------------------------
# 6. _isaac_sim links
# ---------------------------------------------------------------------------
Write-Section '_isaac_sim links'
foreach ($root in @($IsaacLabPath, $ProjectPath)) {
    if (-not (Test-Path -LiteralPath $root)) { continue }
    $linkPath = Join-Path $root '_isaac_sim'
    if (-not (Test-Path -LiteralPath $linkPath)) {
        if ($root -eq $IsaacLabPath) {
            Write-Result FAIL ("missing link: {0}" -f $linkPath) 'Fix: mklink /D _isaac_sim <isaac-sim-path>'
        } else {
            Write-Result WARN ("missing link: {0} (only needed for IDE indexing)" -f $linkPath)
        }
        continue
    }
    $item = Get-Item -LiteralPath $linkPath -Force
    $target = Get-LinkTarget $linkPath
    $type = if ($item.LinkType) { $item.LinkType.ToString() } else { 'plain directory' }
    if ($target) {
        $exists = Test-Path -LiteralPath $target
        if ($exists) {
            Write-Result OK ("{0} -> {1} ({2})" -f $linkPath, $target, $type)
        } else {
            Write-Result FAIL ("{0} -> {1} ({2}) but target does not exist" -f $linkPath, $target, $type)
        }
    } else {
        Write-Result WARN ("{0} is a plain directory, not a link" -f $linkPath)
    }
}

# ---------------------------------------------------------------------------
# 7. Disk space
# ---------------------------------------------------------------------------
Write-Section 'Disk space'
$drives = @($IsaacSimPath, $IsaacLabPath, $ProjectPath) | Where-Object { $_ -and (Test-Path -LiteralPath $_) } | ForEach-Object {
    try { (Get-Item -LiteralPath $_ -Force).PSDrive.Name } catch { $null }
} | Where-Object { $_ } | Select-Object -Unique
if (-not $drives) { $drives = @('C') }
foreach ($d in $drives) {
    try {
        $info = Get-PSDrive -Name $d -ErrorAction Stop
        $freeGb = [math]::Round($info.Free / 1GB, 1)
        if ($freeGb -ge 50) {
            Write-Result OK ("{0}: {1} GB free" -f $d, $freeGb)
        } elseif ($freeGb -ge 20) {
            Write-Result WARN ("{0}: {1} GB free - Isaac Sim assets and shader cache need more" -f $d, $freeGb)
        } else {
            Write-Result FAIL ("{0}: {1} GB free - not enough for Isaac Sim" -f $d, $freeGb)
        }
    } catch {
        Write-Result WARN ("could not read drive {0}" -f $d)
    }
}

# ---------------------------------------------------------------------------
# Summary
# ---------------------------------------------------------------------------
Write-Host ''
Write-Host ('-' * 56) -ForegroundColor DarkGray
Write-Host ("Summary: {0} OK, {1} WARN, {2} FAIL" -f $script:ok, $script:warn, $script:fail) -ForegroundColor White
if ($script:fail -gt 0) {
    Write-Host 'Environment is NOT ready - fix the FAIL items above.' -ForegroundColor Red
    exit 1
} elseif ($script:warn -gt 0) {
    Write-Host 'Environment is usable, review the WARN items.' -ForegroundColor Yellow
    exit 0
} else {
    Write-Host 'Environment looks good.' -ForegroundColor Green
    exit 0
}
