param(
    [Parameter(Mandatory)][string]$OutputDirectory,
    [string]$Store = $env:PERCEPTION_STORE,
    [string]$WslDistribution = $env:WSL_DISTRO_NAME,
    [string]$WslPython = $env:WSL_PYTHON,
    [string]$OpenPCDet = $env:WSL_OPENPCDET_ROOT,
    [string]$CudaRoot = $env:WSL_CUDA_HOME
)
$ErrorActionPreference = 'Stop'
$repo = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
if (-not $Store) { $Store = $repo }
if (-not $WslPython) { $WslPython = 'python3' }
$wslPrefix = if ($WslDistribution) { @('-d', $WslDistribution, '--') } else { @('--') }
$folder = [IO.Path]::GetFullPath($OutputDirectory)
if (Test-Path -LiteralPath $folder) { throw "Choose a new output directory: $folder" }
function WslPath([string]$Path) {
    if ($Path -notmatch '^([A-Za-z]):[\\/](.*)$') { throw "Local drive path required: $Path" }
    '/mnt/' + $Matches[1].ToLowerInvariant() + '/' + ($Matches[2] -replace '\\','/')
}
function Invoke-LinuxStage([string]$Step, [string]$Script, [string[]]$Parameters) {
    $argsWsl = @($wslPrefix) + $linuxEnvironment + $scoringEnvironment + @($WslPython, '-Bu', "$linuxRepo/scripts/$Script") + $Parameters
    & wsl.exe @argsWsl 2>&1 | Tee-Object -FilePath (Join-Path $folder ($Step+'.log'))
    if ($LASTEXITCODE -ne 0) {throw "WSL step $Step returned $LASTEXITCODE"}
}
$linuxRepo = WslPath $repo
$linuxStore = WslPath ([IO.Path]::GetFullPath($Store))
if (-not $OpenPCDet) { $OpenPCDet = "$linuxRepo/external/OpenPCDet" }
$linuxEnvironment = @('env', "PERCEPTION_STORE=$linuxStore", "OPENPCDET_ROOT=$OpenPCDet",
                      "PYTHONPATH=${OpenPCDet}:$linuxRepo/src",
                      'OPENBLAS_NUM_THREADS=1', 'OMP_NUM_THREADS=1', 'MKL_NUM_THREADS=1')
$scoringEnvironment = @('NUMBA_FORCE_CUDA_CC=12.0', 'NUMBA_NUM_THREADS=2')
if ($CudaRoot) {
    $scoringEnvironment += @("CUDA_HOME=$CudaRoot", "LD_LIBRARY_PATH=$CudaRoot/lib64:/usr/lib/wsl/lib:$CudaRoot/nvvm/lib64")
}
$linuxOut = WslPath $folder
$r2 = Join-Path $folder 'r2'
$env:PYTHONPATH = Join-Path $repo 'src'
New-Item -ItemType Directory -Path $r2 | Out-Null
Invoke-LinuxStage 'pilot_infer' 'v4_detector.py' @('--out',"$linuxOut/r2/run")
& (Join-Path $PSScriptRoot 'v4_detector_full_plan.ps1') -RunRoot $r2 -Store $Store
Invoke-LinuxStage 'pilot_score' 'v4_detector_score.py' @('--run',"$linuxOut/r2/run",'--out',"$linuxOut/r2/scores")
Invoke-LinuxStage 'crosstalk_infer' 'v4_detector_full.py' @('--root',"$linuxOut/r2",'--cpu-workers','4')
Invoke-LinuxStage 'crosstalk_score' 'v4_detector_score.py' @('--run',"$linuxOut/r2/full_run",'--out',"$linuxOut/r2/full_scores")
Invoke-LinuxStage 'coverage_register' 'v4_detector_coverage.py' @('register','--parent',"$linuxOut/r2",'--output',"$linuxOut/detection_coverage")
Invoke-LinuxStage 'coverage_sources' 'v4_snapshot_registered_sources.py' @("$linuxOut/detection_coverage")
Invoke-LinuxStage 'coverage_infer' 'v4_detector_coverage.py' @('infer','--parent',"$linuxOut/r2",'--output',"$linuxOut/detection_coverage",'--workers','4')
Invoke-LinuxStage 'coverage_score' 'v4_detector_score.py' @('--run',"$linuxOut/detection_coverage",'--out',"$linuxOut/coverage_scores")
$winPython = Join-Path $repo '.venv/Scripts/python.exe'
& $winPython -B (Join-Path $PSScriptRoot 'v4_detector_report.py') --run "$r2/run" --scores "$r2/scores" --out "$r2/tables" --training (Join-Path $Store 'data/kitti_object_val_v35/training')
if ($LASTEXITCODE -ne 0) { throw "Pilot figure export failed: $LASTEXITCODE" }
& $winPython -B (Join-Path $PSScriptRoot 'v4_coverage_tables.py') $folder --output "$folder/coverage_tables" --training (Join-Path $Store 'data/kitti_object_val_v35/training')
if ($LASTEXITCODE -ne 0) { throw "Full validation table export failed: $LASTEXITCODE" }
