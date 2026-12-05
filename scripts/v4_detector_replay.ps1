param([Parameter(Mandatory)][string]$OutputDirectory, [switch]$FullCrossTalk)
$ErrorActionPreference = 'Stop'
$repo = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
$target = [System.IO.Path]::GetFullPath($OutputDirectory)
if (Test-Path -LiteralPath $target) { throw "Choose a new experiment directory: $target" }
function Convert-DrivePath([string]$Path) {
    if ($Path -notmatch '^([A-Za-z]):[\\/](.*)$') { throw "Local drive path required: $Path" }
    '/mnt/' + $Matches[1].ToLowerInvariant() + '/' + ($Matches[2] -replace '\\', '/')
}
$linuxRepo = Convert-DrivePath $repo
$linuxOut = Convert-DrivePath $target
$pythonLinux = '/opt/perception34/venv/bin/python'
$shared = @('-d','PerceptionUbuntu2404','--','env','OPENBLAS_NUM_THREADS=1','OMP_NUM_THREADS=1','MKL_NUM_THREADS=1')
New-Item -ItemType Directory -Path $target | Out-Null
& wsl.exe @shared "PYTHONPATH=/opt/perception34/OpenPCDet:$linuxRepo/src" $pythonLinux -Bu "$linuxRepo/scripts/v4_detector.py" --out "$linuxOut/run" 2>&1 |
    Tee-Object -FilePath (Join-Path $target 'inference.log')
if ($LASTEXITCODE -ne 0) { throw "Inference failed: $LASTEXITCODE" }
if ($FullCrossTalk) { & (Join-Path $PSScriptRoot 'v4_detector_full_plan.ps1') -RunRoot $target }
& wsl.exe @shared 'CUDA_HOME=/opt/perception34/cuda-12.8' 'LD_LIBRARY_PATH=/opt/perception34/cuda-12.8/lib64:/usr/lib/wsl/lib:/opt/perception34/cuda-12.8/nvvm/lib64' 'NUMBA_FORCE_CUDA_CC=12.0' 'NUMBA_NUM_THREADS=2' $pythonLinux -Bu "$linuxRepo/scripts/v4_detector_score.py" --run "$linuxOut/run" --out "$linuxOut/scores" 2>&1 |
    Tee-Object -FilePath (Join-Path $target 'scoring.log')
if ($LASTEXITCODE -ne 0) { throw "Scoring failed: $LASTEXITCODE" }
& (Join-Path $repo '.venv/Scripts/python.exe') -B (Join-Path $PSScriptRoot 'v4_detector_report.py') --run (Join-Path $target 'run') --scores (Join-Path $target 'scores') --out (Join-Path $target 'tables') --training 'F:/3D-Perception-Lab/data/kitti_object_val_v35/training'
if ($LASTEXITCODE -ne 0) { throw "Figure export failed: $LASTEXITCODE" }
if ($FullCrossTalk) {
    & wsl.exe @shared "PYTHONPATH=/opt/perception34/OpenPCDet:$linuxRepo/src" $pythonLinux -Bu "$linuxRepo/scripts/v4_detector_full.py" --root $linuxOut --cpu-workers 4 2>&1 |
        Tee-Object -FilePath (Join-Path $target 'full_inference.log')
    if ($LASTEXITCODE -ne 0) { throw "Full inference failed: $LASTEXITCODE" }
    & wsl.exe @shared 'CUDA_HOME=/opt/perception34/cuda-12.8' 'LD_LIBRARY_PATH=/opt/perception34/cuda-12.8/lib64:/usr/lib/wsl/lib:/opt/perception34/cuda-12.8/nvvm/lib64' 'NUMBA_FORCE_CUDA_CC=12.0' 'NUMBA_NUM_THREADS=2' $pythonLinux -Bu "$linuxRepo/scripts/v4_detector_score.py" --run "$linuxOut/full_run" --out "$linuxOut/full_scores" 2>&1 |
        Tee-Object -FilePath (Join-Path $target 'full_scoring.log')
    if ($LASTEXITCODE -ne 0) { throw "Full scoring failed: $LASTEXITCODE" }
    & (Join-Path $repo '.venv/Scripts/python.exe') -B (Join-Path $PSScriptRoot 'v4_detector_full_tables.py') --root $target --old 'F:/3D-Perception-Lab/outputs/v35_20261129/ap_environment/object_val/ap_r40.csv' --out (Join-Path $target 'full_tables')
    if ($LASTEXITCODE -ne 0) { throw "Full tables failed: $LASTEXITCODE" }
}
