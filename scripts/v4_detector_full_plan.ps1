param([Parameter(Mandatory)][string]$RunRoot, [string]$Store = $env:PERCEPTION_STORE)
$ErrorActionPreference = 'Stop'
$repo = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
$target = Join-Path $RunRoot 'full_freeze'
if ((Test-Path -LiteralPath $target) -or (Test-Path -LiteralPath (Join-Path $RunRoot 'scores'))) {
    throw 'For a fresh replay, register this scope before any subset scoring and before creating full_freeze.'
}
New-Item -ItemType Directory -Path $target | Out-Null
if (-not $Store) { $Store = $repo }
$old = Join-Path $Store 'outputs/v35_20261129'
$configs = @('v4_detector_full.json','v4_conditions.json','v4_recovery.json') | ForEach-Object { Join-Path $repo "configs/$_" }
$paths = @($configs) + @("$old/object_infer/run/frame_ids.txt","$old/object_transfer/verified.csv","$old/object_infer/run/summary.json",(Join-Path $RunRoot 'run/freeze.json'))
$records = foreach ($path in $paths) { Get-FileHash -LiteralPath $path -Algorithm SHA256 | Select-Object Path,Hash }
$receipt = [PSCustomObject]@{utc=[DateTimeOffset]::UtcNow.ToString('o');scope='all 3769 Object val IDs, crosstalk, four defined treatment branches, plus archived Clean';weights='4c83fc0fa02575b9b3e9dec676f698e7a70bb5a795e89f91df8a96b916fa19e2';prior_ap_files_present=$false;files=$records}
$receipt | ConvertTo-Json -Depth 5 | Set-Content -LiteralPath (Join-Path $target 'receipt.json') -Encoding utf8
Copy-Item -LiteralPath $configs -Destination $target
