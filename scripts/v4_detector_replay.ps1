param(
    [Parameter(Mandatory)][string]$OutputDirectory,
    [string]$Store = $env:PERCEPTION_STORE,
    [string]$WslDistribution = $env:WSL_DISTRO_NAME,
    [string]$WslPython = $env:WSL_PYTHON,
    [string]$OpenPCDet = $env:WSL_OPENPCDET_ROOT,
    [string]$CudaRoot = $env:WSL_CUDA_HOME,
    [switch]$FullCrossTalk
)
$ErrorActionPreference = 'Stop'
$repo = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
if (-not $Store) { $Store = $repo }
if (-not $WslPython) { $WslPython = 'python3' }
$wslPrefix = if ($WslDistribution) { @('-d', $WslDistribution, '--') } else { @('--') }
$target = [System.IO.Path]::GetFullPath($OutputDirectory)
if (Test-Path -LiteralPath $target) { throw "Choose a new experiment directory: $target" }
function Convert-DrivePath([string]$Path) {
    if ($Path -notmatch '^([A-Za-z]):[\\/](.*)$') { throw "Local drive path required: $Path" }
    '/mnt/' + $Matches[1].ToLowerInvariant() + '/' + ($Matches[2] -replace '\\', '/')
}
$linuxRepo = Convert-DrivePath $repo
$linuxStore = Convert-DrivePath ([IO.Path]::GetFullPath($Store))
if (-not $OpenPCDet) { $OpenPCDet = "$linuxRepo/external/OpenPCDet" }
$linuxEnvironment = @('env', "PERCEPTION_STORE=$linuxStore", "OPENPCDET_ROOT=$OpenPCDet",
                      "PYTHONPATH=${OpenPCDet}:$linuxRepo/src",
                      'OPENBLAS_NUM_THREADS=1', 'OMP_NUM_THREADS=1', 'MKL_NUM_THREADS=1')
$scoringEnvironment = @('NUMBA_FORCE_CUDA_CC=12.0', 'NUMBA_NUM_THREADS=2')
if ($CudaRoot) {
    $scoringEnvironment += @("CUDA_HOME=$CudaRoot", "LD_LIBRARY_PATH=$CudaRoot/lib64:/usr/lib/wsl/lib:$CudaRoot/nvvm/lib64")
}
$linuxOut = Convert-DrivePath $target
$shared = @($wslPrefix) + $linuxEnvironment
New-Item -ItemType Directory -Path $target | Out-Null
& wsl.exe @shared $WslPython -Bu "$linuxRepo/scripts/v4_detector.py" --out "$linuxOut/run" 2>&1 |
    Tee-Object -FilePath (Join-Path $target 'inference.log')
if ($LASTEXITCODE -ne 0) { throw "Inference failed: $LASTEXITCODE" }
if ($FullCrossTalk) { & (Join-Path $PSScriptRoot 'v4_detector_full_plan.ps1') -RunRoot $target -Store $Store }
& wsl.exe @shared @scoringEnvironment $WslPython -Bu "$linuxRepo/scripts/v4_detector_score.py" --run "$linuxOut/run" --out "$linuxOut/scores" 2>&1 |
    Tee-Object -FilePath (Join-Path $target 'scoring.log')
if ($LASTEXITCODE -ne 0) { throw "Scoring failed: $LASTEXITCODE" }
& (Join-Path $repo '.venv/Scripts/python.exe') -B (Join-Path $PSScriptRoot 'v4_detector_report.py') --run (Join-Path $target 'run') --scores (Join-Path $target 'scores') --out (Join-Path $target 'tables') --training (Join-Path $Store 'data/kitti_object_val_v35/training')
if ($LASTEXITCODE -ne 0) { throw "Figure export failed: $LASTEXITCODE" }
if ($FullCrossTalk) {
    & wsl.exe @shared $WslPython -Bu "$linuxRepo/scripts/v4_detector_full.py" --root $linuxOut --cpu-workers 4 2>&1 |
        Tee-Object -FilePath (Join-Path $target 'full_inference.log')
    if ($LASTEXITCODE -ne 0) { throw "Full inference failed: $LASTEXITCODE" }
    & wsl.exe @shared @scoringEnvironment $WslPython -Bu "$linuxRepo/scripts/v4_detector_score.py" --run "$linuxOut/full_run" --out "$linuxOut/full_scores" 2>&1 |
        Tee-Object -FilePath (Join-Path $target 'full_scoring.log')
    if ($LASTEXITCODE -ne 0) { throw "Full scoring failed: $LASTEXITCODE" }
    & (Join-Path $repo '.venv/Scripts/python.exe') -B (Join-Path $PSScriptRoot 'v4_detector_full_tables.py') --root $target --old (Join-Path $Store 'outputs/v35_20261129/ap_environment/object_val/ap_r40.csv') --out (Join-Path $target 'full_tables')
    if ($LASTEXITCODE -ne 0) { throw "Full tables failed: $LASTEXITCODE" }
}
