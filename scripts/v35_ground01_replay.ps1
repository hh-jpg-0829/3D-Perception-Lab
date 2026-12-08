param(
    [Parameter(Mandatory=$true)]
    [string] $OutputDirectory,
    [string] $GpuPython = $env:GPU_PYTHON
)

$ErrorActionPreference = 'Stop'
$root = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
$env:PYTHONPATH = (Resolve-Path (Join-Path $root 'src')).Path
$stable = Join-Path $root '.venv/Scripts/python.exe'
$native = Join-Path $root 'outputs/v33_envs/patchwork-141/Scripts/python.exe'
if (-not $GpuPython) { $GpuPython = $stable }
$entry = Join-Path $PSScriptRoot 'v35_ground01.py'
if (Test-Path -LiteralPath $OutputDirectory) { throw 'Choose a new output directory.' }

function Invoke-LabPython {
    param([string] $PythonExe, [string[]] $Arguments)
    & $PythonExe -u -B -W error @Arguments
    if ($LASTEXITCODE -ne 0) { throw "Evaluation failed with exit code $LASTEXITCODE" }
}

Invoke-LabPython $stable @($entry, 'freeze', '--out', $OutputDirectory)
Invoke-LabPython $stable @($entry, 'prepare', '--out', $OutputDirectory)
foreach ($caseIndex in 0..4) {
    Invoke-LabPython $native @($entry, 'geometry', '--out', $OutputDirectory, '--condition-index', $caseIndex)
    Invoke-LabPython $GpuPython @($entry, 'network', '--out', $OutputDirectory, '--condition-index', $caseIndex)
}
Invoke-LabPython $stable @($entry, 'score', '--out', $OutputDirectory)
Invoke-LabPython $stable @((Join-Path $PSScriptRoot 'v35_ground01_tables.py'), '--out', $OutputDirectory)
Invoke-LabPython $stable @((Join-Path $PSScriptRoot 'v35_ground01_recount.py'), '--out', $OutputDirectory)
Invoke-LabPython $GpuPython @((Join-Path $PSScriptRoot 'v35_ground01_timing.py'), '--out', $OutputDirectory)
