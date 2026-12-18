# Evaluation.ps1  (main entry: run THIS file)
# One command launches all 5 evaluation groups, in sequence.
# Requires Evaluation_filter.ps1 (worker) in the same folder (PINN_PPO\scripts).
# Each group runs at most MaxParallel Unity jobs; global concurrency <= MaxParallel.
#
# Before Unity starts:
#   - all 12 builds must exist (V20/40/60 x Track1..4)
#   - per-stage run counts on THIS PC are compared with Expected (stop unless -AllowCountMismatch)
#   - every stage passes an Evaluation_filter.ps1 -DryRun
# After all stages: the whole sequence is repeated -Passes times. Evaluation_filter.ps1 skips finished runs,
# so later passes only retry Failed/Timeout runs.
#
#   & .\Evaluation.ps1 -DryRun
#   & .\Evaluation.ps1 -MaxParallel 6
#
# Uniform-Throttle ablation (same scripts, separate input/output folders):
#   & .\Evaluation.ps1 -ResultsFolder results_Uniform -EvalResultsFolder Validation_Uniform `
#       -ConditionsPerEnv 3 -SeedsOnPC 15 -DryRun
#   -OnlyStages SameTrack            # run only selected stages (default: all 5)
[CmdletBinding()]
param(
    [ValidateRange(1,12)][int]$MaxParallel = 6,
    [string]$EvalResultsFolder = "Validation",
    [string]$BuildPattern = 'Builds\Validation_V{V}_Track{T}\Auto_pilot.exe',
    [string]$CheckpointsPerLap = "",
    [ValidateRange(1,5)][int]$Passes = 2,
    # Training results folder under the project (default = original PPO/PGPPO results)
    [string]$ResultsFolder = 'results_ReTrain_100k',
    # Expected run counts on THIS PC: SameTrack = SeedsOnPC x 9 envs x ConditionsPerEnv,
    # each cross-track stage = SeedsOnPC x 3 speeds x ConditionsPerEnv.
    # PPO+PGPPO = 10 conditions per env, Uniform = 3 (L001/L01/L1).
    [ValidateRange(1,50)][int]$ConditionsPerEnv = 10,
    [ValidateRange(1,50)][int]$SeedsOnPC = 5,
    [ValidateSet('SameTrack','T2_to_T3','T3_to_T2','T2_to_T4','T3_to_T4')][string[]]$OnlyStages =
        @('SameTrack','T2_to_T3','T3_to_T2','T2_to_T4','T3_to_T4'),
    [switch]$AllowCountMismatch,
    [switch]$DryRun
)
# NOTE: no Set-StrictMode here. It is inherited by Evaluation_filter.ps1 (child scope), which was not written
# for strict mode; a strict-mode error inside its scheduler loop would only appear after Unity jobs start.
$ErrorActionPreference = 'Stop'

$runner = Join-Path $PSScriptRoot 'Evaluation_filter.ps1'
if (-not (Test-Path -LiteralPath $runner -PathType Leaf)) { throw "Evaluation_filter.ps1 not found: $runner" }
$project = Split-Path -Parent $PSScriptRoot
$root = Join-Path $project $ResultsFolder
if (-not (Test-Path -LiteralPath $root -PathType Container)) { throw "Training results folder missing: $root" }
$root = (Resolve-Path $root).Path.TrimEnd('\')

$expSame  = $SeedsOnPC * 9 * $ConditionsPerEnv
$expCross = $SeedsOnPC * 3 * $ConditionsPerEnv
$stages = @(
    [pscustomobject]@{ Name='SameTrack'; Filter='';                   Eval=0; Tag='SameTrack'; Expected=$expSame },
    [pscustomobject]@{ Name='T2_to_T3';  Filter='^V(20|40|60)\\T2\\'; Eval=3; Tag='EvalT3';    Expected=$expCross },
    [pscustomobject]@{ Name='T3_to_T2';  Filter='^V(20|40|60)\\T3\\'; Eval=2; Tag='EvalT2';    Expected=$expCross },
    [pscustomobject]@{ Name='T2_to_T4';  Filter='^V(20|40|60)\\T2\\'; Eval=4; Tag='EvalT4';    Expected=$expCross },
    [pscustomobject]@{ Name='T3_to_T4';  Filter='^V(20|40|60)\\T3\\'; Eval=4; Tag='EvalT4';    Expected=$expCross }
)
$stages = @($stages | Where-Object { $OnlyStages -contains $_.Name })
$expTotal = ($stages | Measure-Object -Property Expected -Sum).Sum

function Get-StageArgs($stage, [bool]$dry) {
    $a = @{
        ProjectRoot = $project; ResultsRoot = $root; EvalResultsFolder = $EvalResultsFolder
        BuildPattern = $BuildPattern; MaxParallel = $MaxParallel
    }
    if ($dry) { $a.DryRun = $true }
    if ($stage.Eval -gt 0) { $a.OverrideEvalTrack = $stage.Eval; $a.Filter = $stage.Filter }
    if ($CheckpointsPerLap) { $a.CheckpointsPerLap = $CheckpointsPerLap }
    return $a
}

Write-Host "============================================================"
Write-Host "Stages: $(($stages | ForEach-Object Name) -join ', ') / expected $expTotal runs on $env:COMPUTERNAME"
Write-Host "Input  : $root"
Write-Host "Max simultaneous Unity jobs: $MaxParallel   Passes: $Passes"
Write-Host "Output : $project\$EvalResultsFolder  (Results / Logs / Work)"
Write-Host "DryRun: $DryRun"
Write-Host "============================================================"

# ---------------- 1) builds ----------------
$missingBuilds = @()
foreach ($v in 20, 40, 60) {
    foreach ($t in 1, 2, 3, 4) {
        $b = $BuildPattern.Replace('{V}', [string]$v).Replace('{T}', [string]$t)
        if (-not [System.IO.Path]::IsPathRooted($b)) { $b = Join-Path $project $b }
        if (-not (Test-Path -LiteralPath $b -PathType Leaf)) { $missingBuilds += $b }
    }
}
if ($missingBuilds.Count -gt 0) {
    $missingBuilds | ForEach-Object { Write-Host "  missing build: $_" -ForegroundColor Red }
    throw "$($missingBuilds.Count) of 12 builds missing. Nothing started."
}
Write-Host "[CHECK] 12/12 builds found" -ForegroundColor Green

# ---------------- 2) run counts on this PC ----------------
$runIds = @(Get-ChildItem -Path $root -Recurse -Filter 'checkpoint.pt' -File | ForEach-Object {
    $_.Directory.Parent.FullName.Substring($root.Length + 1)
} | Where-Object { $_ -match '^V\d+\\T\d+\\[^\\]+\\S\d+$' } | Sort-Object -Unique)

$countBad = $false
foreach ($stage in $stages) {
    $n = @($runIds | Where-Object { (-not $stage.Filter) -or ($_ -match $stage.Filter) }).Count
    $ok = ($n -eq $stage.Expected)
    if (-not $ok) { $countBad = $true }
    Write-Host ("[CHECK] {0,-10} runs on this PC: {1,4} (expected {2})" -f $stage.Name, $n, $stage.Expected) `
        -ForegroundColor $(if ($ok) { 'Green' } else { 'Yellow' })
}
if ($countBad -and -not $AllowCountMismatch) {
    throw "Run counts differ from Expected. Fix the assignment or re-run with -AllowCountMismatch."
}

# ---------------- 3) preflight DryRun of every stage ----------------
foreach ($stage in $stages) {
    Write-Host "`n[PREFLIGHT] $($stage.Name)" -ForegroundColor Cyan
    $sa = Get-StageArgs $stage $true
    & $runner @sa
}
if ($DryRun) {
    Write-Host "`nAll checks and $(@($stages).Count) DryRuns finished. No Unity jobs were launched." -ForegroundColor Green
    return
}

# ---------------- 4) run (resumable passes) ----------------
$t0 = Get-Date
for ($pass = 1; $pass -le $Passes; $pass++) {
    foreach ($stage in $stages) {
        Write-Host "`n============================================================"
        Write-Host "[RUN] pass $pass/$Passes  $($stage.Name) (expected $($stage.Expected))" -ForegroundColor Cyan
        Write-Host "============================================================"
        $sa = Get-StageArgs $stage $false
        & $runner @sa
    }
}

# ---------------- 5) final count of finished outputs ----------------
Write-Host "`n============================================================"
Write-Host ("Finished in {0:N1} h. Completed outputs (Summary.csv present):" -f ((Get-Date) - $t0).TotalHours)
$evalRoot = Join-Path (Join-Path $project $EvalResultsFolder) "Results"
foreach ($stage in $stages) {
    $dir = Join-Path $evalRoot $stage.Tag
    $n = 0
    if (Test-Path $dir) {
        $n = @(Get-ChildItem -Path $dir -Recurse -Filter 'Summary.csv' -File | Where-Object {
            $rel = $_.Directory.FullName.Substring($dir.Length + 1)
            (-not $stage.Filter) -or ($rel -match $stage.Filter)
        }).Count
    }
    Write-Host ("  {0,-10} {1,4} / {2}" -f $stage.Name, $n, $stage.Expected) `
        -ForegroundColor $(if ($n -eq $stage.Expected) { 'Green' } else { 'Yellow' })
}
Write-Host "Summary.csv presence is a quick count only; $EvalResultsFolder\Logs\$env:COMPUTERNAME\<EvalTag>\EvalStatus.csv lists Failed/Timeout runs."
Write-Host "============================================================"