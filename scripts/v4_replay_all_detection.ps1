param([Parameter(Mandatory)][string]$OutputDirectory)
$ErrorActionPreference = 'Stop'
$repo = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
$folder = [IO.Path]::GetFullPath($OutputDirectory)
if (Test-Path -LiteralPath $folder) { throw "Choose a new output directory: $folder" }
function WslPath([string]$Path) {
    if ($Path -notmatch '^([A-Za-z]):[\\/](.*)$') { throw "Local drive path required: $Path" }
    '/mnt/' + $Matches[1].ToLowerInvariant() + '/' + ($Matches[2] -replace '\\','/')
}
function Invoke-LinuxStage([string]$Step, [string]$Script, [string[]]$Parameters) {
    $argsWsl = @('-d','PerceptionUbuntu2404','--','env',"PYTHONPATH=/opt/perception34/OpenPCDet:$linuxRepo/src",
                 'OPENBLAS_NUM_THREADS=1','OMP_NUM_THREADS=1','MKL_NUM_THREADS=1',
                 'CUDA_HOME=/opt/perception34/cuda-12.8','LD_LIBRARY_PATH=/opt/perception34/cuda-12.8/lib64:/usr/lib/wsl/lib:/opt/perception34/cuda-12.8/nvvm/lib64',
                 'NUMBA_FORCE_CUDA_CC=12.0','NUMBA_NUM_THREADS=2','/opt/perception34/venv/bin/python','-Bu',
                 "$linuxRepo/scripts/$Script") + $Parameters
    & wsl.exe @argsWsl 2>&1 | Tee-Object -FilePath (Join-Path $folder ($Step+'.log'))
    if ($LASTEXITCODE -ne 0) {throw "WSL step $Step returned $LASTEXITCODE"}
}
$linuxRepo = WslPath $repo
$linuxOut = WslPath $folder
$r2 = Join-Path $folder 'r2'
$env:PYTHONPATH = Join-Path $repo 'src'
New-Item -ItemType Directory -Path $r2 | Out-Null
Invoke-LinuxStage 'pilot_infer' 'v4_detector.py' @('--out',"$linuxOut/r2/run")
& (Join-Path $PSScriptRoot 'v4_detector_full_plan.ps1') -RunRoot $r2
Invoke-LinuxStage 'pilot_score' 'v4_detector_score.py' @('--run',"$linuxOut/r2/run",'--out',"$linuxOut/r2/scores")
Invoke-LinuxStage 'crosstalk_infer' 'v4_detector_full.py' @('--root',"$linuxOut/r2",'--cpu-workers','4')
Invoke-LinuxStage 'crosstalk_score' 'v4_detector_score.py' @('--run',"$linuxOut/r2/full_run",'--out',"$linuxOut/r2/full_scores")
Invoke-LinuxStage 'coverage_register' 'v4_detector_coverage.py' @('register','--parent',"$linuxOut/r2",'--output',"$linuxOut/detection_coverage")
Invoke-LinuxStage 'coverage_sources' 'v4_snapshot_registered_sources.py' @("$linuxOut/detection_coverage")
Invoke-LinuxStage 'coverage_infer' 'v4_detector_coverage.py' @('infer','--parent',"$linuxOut/r2",'--output',"$linuxOut/detection_coverage",'--workers','4')
Invoke-LinuxStage 'coverage_score' 'v4_detector_score.py' @('--run',"$linuxOut/detection_coverage",'--out',"$linuxOut/coverage_scores")
$winPython = Join-Path $repo '.venv/Scripts/python.exe'
& $winPython -B (Join-Path $PSScriptRoot 'v4_detector_report.py') --run "$r2/run" --scores "$r2/scores" --out "$r2/tables" --training 'F:/3D-Perception-Lab/data/kitti_object_val_v35/training'
if ($LASTEXITCODE -ne 0) { throw "Pilot figure export failed: $LASTEXITCODE" }
& $winPython -B (Join-Path $PSScriptRoot 'v4_coverage_tables.py') $folder --output "$folder/coverage_tables"
if ($LASTEXITCODE -ne 0) { throw "Full validation table export failed: $LASTEXITCODE" }
