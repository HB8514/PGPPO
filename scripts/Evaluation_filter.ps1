# ============================================================
# Evaluation_filter.ps1
#   Worker script: normally called by Evaluation.ps1 (runs all 5 modes). Can also be run alone.
#
# Batch inference for every trained run found under ResultsRoot on THIS machine.
#   results_ReTrain_100k\V40\T2\V40_T2_PPO\S001\CarBrain\checkpoint.pt
#   results_ReTrain_100k\V20\T2\V20_T2_G05_L001_PGPPO\S001\CarBrain\checkpoint.pt
#
# For each run:
#   1) copy the run to <EvalResultsFolder>\Work\<EvalTag>\ (original results are never modified)
#   2) mlagents-learn --resume --inference with the run's OWN configuration.yaml
#      (stochastic actions, fixed --seed, --num-envs=1, no restarts)
#   3) Unity EvaluationManager: snapshot when TOTAL laps first reaches TargetLaps (evaluation continues),
#      evaluation ALWAYS ends at EvalSteps Academy steps
#   4) success = Summary_Final.csv (+ Summary_<TargetLaps>Lap.csv if the target was reached)
#
# Outputs are separated by evaluation track, so same-track and cross-track results never overwrite each other:
#   <EvalResultsFolder>\Results\SameTrack\V20\T2\...\S001\
#   <EvalResultsFolder>\Results\EvalT3\V20\T2\...\S001\      (T2 model evaluated on T3)
#   <EvalResultsFolder>\Results\EvalT4\V20\T2\...\S001\      (unseen Track4)
#
# Resumable: runs whose outputs pass Test-EvalDone are skipped.
#
# Usage (activate the same Python env used for training first):
#   Set-ExecutionPolicy -Scope Process Bypass
#   & .\Evaluation_filter.ps1 -DryRun
#   & .\Evaluation_filter.ps1 -IncludeList pilot.txt -MaxParallel 1      # pilot
#   & .\Evaluation_filter.ps1 -MaxParallel 2                             # same track
#   & .\Evaluation_filter.ps1 -OverrideEvalTrack 3 -Filter '^V\d+\\T2\\' # T2 -> T3
#   & .\Evaluation_filter.ps1 -OverrideEvalTrack 2 -Filter '^V\d+\\T3\\' # T3 -> T2
#   & .\Evaluation_filter.ps1 -OverrideEvalTrack 4 -Filter '^V\d+\\T[23]\\'
#   (running two evaluations at the same time on one PC: give them different -BasePortStart)
# ============================================================

param(
    [string]$ProjectRoot       = "",
    [string]$EvalResultsFolder = "Validation",
    [string]$ResultsRoot       = "",                 # default: <ProjectRoot>\results_ReTrain_100k

    # {V} / {T} are replaced, e.g. Builds\Validation_V40_Track2\Auto_pilot.exe
    [string]$BuildPattern      = "Builds\Validation_V{V}_Track{T}\Auto_pilot.exe",

    [int]   $EvalSteps         = 50000,
    [int]   $TargetLaps        = 100,                # total laps across all agents (snapshot only)
    [int]   $ExpectedAgents    = 10,

    # checkpoints per lap on each EVAL track, "T1=..,T2=..,T3=..,T4=..". Empty = progress columns left blank.
    [string]$CheckpointsPerLap = "",

    [int]   $MaxParallel       = 2,
    [int]   $BasePortStart     = 5105,
    [int]   $PortStride        = 10,
    [int]   $EvalSeed          = 0,

    [ValidateSet(0,1,2,3,4)]
    [int]   $OverrideEvalTrack = 0,                  # 0 = same track as training

    [int]   $TimeoutMinutes    = 60,
    [string]$Filter            = "",                 # regex on run-id, e.g. '^V\d+\\T2\\'
    [string]$IncludeList       = "",                 # text file, one run-id per line (V20\T1\V20_T1_PPO\S001)
    [string]$PythonExe         = "python",
    [bool]  $RequireEpisodeHooks = $false,           # ORIGINAL CarAgent: episode hooks absent
    [switch]$KeepCopies,
    [switch]$DryRun
)

$ErrorActionPreference = "Stop"

if ($EvalSteps -le 0)   { throw "EvalSteps must be > 0." }
if ($TargetLaps -lt 0)  { throw "TargetLaps must be >= 0." }
if ($MaxParallel -lt 1) { throw "MaxParallel must be >= 1." }
if ($OverrideEvalTrack -gt 0 -and [string]::IsNullOrWhiteSpace($Filter) -and [string]::IsNullOrWhiteSpace($IncludeList)) {
    throw "Cross-track evaluation requires -Filter or -IncludeList (e.g. -Filter '^V\d+\\T2\\')."
}

if ([string]::IsNullOrWhiteSpace($ProjectRoot)) {
    $ProjectRoot = [System.IO.Path]::GetFullPath((Split-Path -Parent $PSScriptRoot))
}
if ([string]::IsNullOrWhiteSpace($ResultsRoot)) { $ResultsRoot = Join-Path $ProjectRoot "results_ReTrain_100k" }
$ResultsRoot = (Resolve-Path $ResultsRoot).Path.TrimEnd('\')

# ---------------- output locations, separated by evaluation track ----------------
$EvalTag         = if ($OverrideEvalTrack -gt 0) { "EvalT$OverrideEvalTrack" } else { "SameTrack" }
# Everything lives under ONE folder:  <ProjectRoot>\<EvalResultsFolder>\
#   Results\<EvalTag>\...      evaluation CSVs (kept)
#   Logs\<PC>\<EvalTag>\...    EvalStatus.csv + per-run stdout/stderr logs
#   Work\<EvalTag>\...         temporary copies of trained runs (deleted after a successful run)
$ValRoot         = Join-Path $ProjectRoot $EvalResultsFolder
$EvalResultsRoot = Join-Path $ValRoot ("Results\" + $EvalTag)
$EvalTrainerRoot = Join-Path $ValRoot ("Work\" + $EvalTag)
$LogDir          = Join-Path $ValRoot ("Logs\" + $env:COMPUTERNAME + "\" + $EvalTag)
$StatusCsv       = Join-Path $LogDir "EvalStatus.csv"
New-Item -ItemType Directory -Force -Path $LogDir | Out-Null

# ---------------- checkpoints per lap ----------------
$CkptMap = @{}
foreach ($pair in ($CheckpointsPerLap -split ',')) {
    $p = $pair.Trim()
    if ($p -match '^T?(?<t>\d)\s*=\s*(?<n>\d+)$') { $CkptMap["T" + $Matches['t']] = [int]$Matches['n'] }
    elseif ($p) { throw "Bad -CheckpointsPerLap entry: '$p' (use T1=40,T2=55,...)" }
}

# ---------------- discover runs ----------------
$runPattern  = '^V(?<v>\d+)\\T(?<t>\d+)\\(?<cond>[^\\]+)\\S(?<s>\d+)$'
$condPattern = '^V\d+_T\d+_(?:G(?<g>[^_]+)_L(?<l>[^_]+)_)?(?<m>.+)$'     # V40_T2_PPO / V20_T2_G05_L001_PGPPO

$jobs = New-Object System.Collections.ArrayList
$seen = @{}

Get-ChildItem -Path $ResultsRoot -Recurse -Filter "checkpoint.pt" -File | ForEach-Object {
    $runDir = $_.Directory.Parent                       # ...\S001 (checkpoint is in S001\CarBrain\)
    $rel    = $runDir.FullName.Substring($ResultsRoot.Length + 1)
    if ($seen.ContainsKey($rel)) { return }
    $seen[$rel] = $true

    if ($rel -notmatch $runPattern) { return }
    $v = $Matches['v']; $t = $Matches['t']; $cond = $Matches['cond']; $s = $Matches['s']
    if ($cond -notmatch $condPattern) { Write-Warning "Cannot parse condition: $rel"; return }
    $method = $Matches['m']
    $gate   = if ($Matches['g']) { $Matches['g'] } else { "0" }
    $loss   = if ($Matches['l']) { $Matches['l'] } else { "0" }

    if ($Filter -and ($rel -notmatch $Filter)) { return }
    # cross-track mode: never "override" a model onto its own training track
    if ($OverrideEvalTrack -gt 0 -and [string]$OverrideEvalTrack -eq $t) { return }

    $evalT = if ($OverrideEvalTrack -gt 0) { [string]$OverrideEvalTrack } else { [string]$t }
    $build = $BuildPattern.Replace("{V}", $v).Replace("{T}", $evalT)
    if (-not [System.IO.Path]::IsPathRooted($build)) { $build = Join-Path $ProjectRoot $build }

    [void]$jobs.Add(@{
        RunId     = $rel
        SourceRun = $runDir.FullName
        Config    = Join-Path $runDir.FullName "configuration.yaml"
        CopiedRun = Join-Path $EvalTrainerRoot $rel
        EvalOut   = Join-Path $EvalResultsRoot $rel
        Build     = $build
        V = $v; T = "T$t"; EvalTrack = "T$evalT"; Cond = $cond; Method = $method; Gate = $gate; Loss = $loss
        TrainSeed = [string][int]$s
        CkptPerLap = if ($CkptMap.ContainsKey("T$evalT")) { $CkptMap["T$evalT"] } else { 0 }
    })
}

# ---------------- optional assignment list ----------------
if (-not [string]::IsNullOrWhiteSpace($IncludeList)) {
    if (-not (Test-Path $IncludeList)) { throw "IncludeList not found: $IncludeList" }
    $inc = New-Object 'System.Collections.Generic.HashSet[string]' ([System.StringComparer]::OrdinalIgnoreCase)
    Get-Content $IncludeList | ForEach-Object { $x = $_.Trim(); if ($x) { [void]$inc.Add($x) } }
    $found = New-Object 'System.Collections.Generic.HashSet[string]' ([System.StringComparer]::OrdinalIgnoreCase)
    $kept  = New-Object System.Collections.ArrayList
    foreach ($j in $jobs) { if ($inc.Contains($j.RunId)) { [void]$kept.Add($j); [void]$found.Add($j.RunId) } }
    $jobs = $kept
    $notHere = @($inc | Where-Object { -not $found.Contains($_) })
    Write-Host "IncludeList  : $($inc.Count) assigned, $($jobs.Count) found on this PC"
    if ($notHere.Count -gt 0) {
        Write-Warning "$($notHere.Count) assigned runs not found under $ResultsRoot (first 5 below)"
        $notHere | Select-Object -First 5 | ForEach-Object { Write-Warning "  $_" }
    }
}

# ---------------- completion test ----------------
# Valid = fixed horizon reached (FinishReason MaxAcademyStepsReached, EvalAcademySteps >= EvalSteps).
# If total laps >= TargetLaps, the milestone snapshot must exist and show exactly TargetLaps laps.
function Test-EvalDone($job) {
    # Summary.csv is the final commit marker, written after all detailed final CSVs.
    $compat = Join-Path $job.EvalOut "Summary.csv"
    if (-not (Test-Path -LiteralPath $compat -PathType Leaf)) { return $false }
    $summary = Join-Path $job.EvalOut "Summary_Final.csv"
    if (-not (Test-Path -LiteralPath $summary -PathType Leaf)) { return $false }
    foreach ($f in @("LapResults_Final.csv", "AgentResults_Final.csv")) {
        if (-not (Test-Path -LiteralPath (Join-Path $job.EvalOut $f) -PathType Leaf)) { return $false }
    }
    try {
        $r = Import-Csv -LiteralPath $summary | Select-Object -First 1
        if ($null -eq $r) { return $false }
        if ($r.SnapshotType -ne "Final") { return $false }
        if ([int64]$r.EvalAcademySteps -lt $EvalSteps) { return $false }
        if ([int64]$r.MaxEvalAcademySteps -ne $EvalSteps) { return $false }
        if ([int]$r.TargetLaps -ne $TargetLaps) { return $false }
        if ([int]$r.Agents -ne $ExpectedAgents) { return $false }
        if ($r.FinishReason -ne "MaxAcademyStepsReached") { return $false }
        if ($r.EvalTrack -ne $job.EvalTrack) { return $false }
        if ($r.TrainTrack -ne $job.T) { return $false }
        if ($RequireEpisodeHooks -and $r.EpisodeHooksActive -ne "1") { return $false }

        $lap = [int]$r.LapTotal
        $reached = [int]$r.TargetReached
        if ($TargetLaps -gt 0 -and $lap -ge $TargetLaps) {
            if ($reached -ne 1 -or [int]$r.SnapshotSaved -ne 1) { return $false }
            $shot = Join-Path $job.EvalOut "Summary_$($TargetLaps)Lap.csv"
            if (-not (Test-Path -LiteralPath $shot -PathType Leaf)) { return $false }
            $s = Import-Csv -LiteralPath $shot | Select-Object -First 1
            if ($null -eq $s -or [int]$s.LapTotal -ne $TargetLaps) { return $false }
            if ($s.SnapshotType -ne "AtTargetLaps") { return $false }
            foreach ($f in @("LapResults_$($TargetLaps)Lap.csv", "AgentResults_$($TargetLaps)Lap.csv")) {
                if (-not (Test-Path -LiteralPath (Join-Path $job.EvalOut $f) -PathType Leaf)) { return $false }
            }
        }
        elseif ($reached -ne 0) { return $false }
        return $true
    }
    catch { return $false }
}

$todo    = @($jobs | Where-Object { -not (Test-EvalDone $_) })
$noBuild = @($todo | Where-Object { -not (Test-Path $_.Build) })
$noCfg   = @($todo | Where-Object { -not (Test-Path $_.Config) })

Write-Host "============================================================"
Write-Host "Machine      : $env:COMPUTERNAME"
Write-Host "Eval tag     : $EvalTag   ->  $EvalResultsRoot"
Write-Host "Runs found   : $($jobs.Count)"
Write-Host "Already done : $($jobs.Count - $todo.Count)"
Write-Host "To evaluate  : $($todo.Count)"
Write-Host "Missing build: $($noBuild.Count)   Missing config: $($noCfg.Count)"
Write-Host "FixedEvalSteps=$EvalSteps  SnapshotAtLaps=$TargetLaps  Parallel=$MaxParallel  Seed=$EvalSeed (stochastic)"
Write-Host ("CheckpointsPerLap: " + ($(if ($CkptMap.Count) { ($CkptMap.GetEnumerator() | Sort-Object Name | ForEach-Object { "$($_.Name)=$($_.Value)" }) -join ',' } else { "(not set)" })))
Write-Host "============================================================"
$noBuild | ForEach-Object { $_.Build } | Group-Object | ForEach-Object { Write-Warning ("Build not found ({0} runs): {1}" -f $_.Count, $_.Name) }
$noCfg   | ForEach-Object { Write-Warning "configuration.yaml not found: $($_.SourceRun)" }

if ($DryRun) {
    $todo | Select-Object -First 20 | ForEach-Object {
        Write-Host ("  {0}  ->  {1}" -f $_.RunId, (Split-Path $_.Build -Parent | Split-Path -Leaf))
    }
    if ($todo.Count -gt 20) { Write-Host "  ... ($($todo.Count - 20) more)" }
    return
}

$todo = @($todo | Where-Object { (Test-Path $_.Build) -and (Test-Path $_.Config) })
if ($todo.Count -eq 0) { Write-Host "Nothing to do."; return }

if (-not (Test-Path $StatusCsv)) {
    "Time,RunId,EvalTrack,Status,Minutes,Port,ExitCode" | Out-File $StatusCsv -Encoding utf8
}

# ---------------- helpers ----------------
# mlagents-learn spawns an env-worker python that owns the port and launches Unity;
# if the main python exits first, those survive as orphans.
$RunProcessNames = @("python.exe", "Auto_pilot.exe", "UnityCrashHandler64.exe")

function Get-RunDescendants([int]$RootId) {
    $all = @(Get-CimInstance Win32_Process -Property ProcessId, ParentProcessId, Name)
    $found = New-Object System.Collections.Generic.List[int]
    $frontier = @($RootId)
    while ($frontier.Count -gt 0) {
        $next = @()
        foreach ($pp in $frontier) {
            foreach ($c in $all) {
                if ($c.ParentProcessId -eq $pp -and $RunProcessNames -contains $c.Name -and -not $found.Contains([int]$c.ProcessId)) {
                    $found.Add([int]$c.ProcessId); $next += [int]$c.ProcessId
                }
            }
        }
        $frontier = $next
    }
    return $found
}

function Stop-Tree([int]$ProcessId) {
    # No taskkill: under $ErrorActionPreference = "Stop" its stderr would terminate this script.
    try {
        $kids = @(Get-RunDescendants $ProcessId)
        if (Get-Process -Id $ProcessId -ErrorAction SilentlyContinue) {
            Stop-Process -Id $ProcessId -Force -ErrorAction SilentlyContinue
        }
        foreach ($k in $kids) { Stop-Process -Id $k -Force -ErrorAction SilentlyContinue }
    } catch { }
}

function Test-PortBusy([int]$Port) {
    $c = Get-NetTCPConnection -LocalPort $Port, ($Port + 1), ($Port + 2) -ErrorAction SilentlyContinue |
         Where-Object { $_.State -eq "Listen" -or $_.State -eq "Established" }
    return ($null -ne $c)
}

function Q([string]$s) { return '"' + $s + '"' }

function Start-EvalRun($job, [int]$port) {
    if (Test-Path $job.CopiedRun) { Remove-Item $job.CopiedRun -Recurse -Force }
    if (Test-Path $job.EvalOut)   { Remove-Item $job.EvalOut   -Recurse -Force }   # only this EvalTag's folder
    New-Item -ItemType Directory -Force -Path (Split-Path $job.CopiedRun -Parent) | Out-Null
    New-Item -ItemType Directory -Force -Path $job.EvalOut | Out-Null
    Copy-Item $job.SourceRun $job.CopiedRun -Recurse -Force

    $argList = @(
        "-m", "mlagents.trainers.learn", (Q $job.Config),
        "--env=$(Q $job.Build)",
        "--run-id=$(Q $job.RunId)",
        "--results-dir=$(Q $EvalTrainerRoot)",
        "--resume", "--inference",
        "--seed=$EvalSeed",
        "--num-envs=1",
        "--base-port=$port",
        "--max-lifetime-restarts=0",
        "--env-args",                                   # everything after this goes to Unity
        "--eval-steps", $EvalSteps,
        "--eval-target-laps", $TargetLaps,
        "--checkpoints-per-lap", $job.CkptPerLap,
        "--eval-output", (Q $job.EvalOut),
        "--eval-id", (Q ("EVAL_" + $job.Cond + "_S" + $job.TrainSeed + "_on" + $job.EvalTrack)),
        "--velocity", $job.V,
        "--track", $job.EvalTrack,
        "--train-track", $job.T,
        "--eval-track", $job.EvalTrack,
        "--method", $job.Method,
        "--gate", $job.Gate,
        "--loss", $job.Loss,
        "--train-seed", $job.TrainSeed,
        "--condition", $job.Cond
    ) -join " "

    $logBase = Join-Path $LogDir ($job.RunId -replace '[\\/]', '_')
    $p = Start-Process -FilePath $PythonExe -ArgumentList $argList `
        -RedirectStandardOutput "$logBase.out.log" -RedirectStandardError "$logBase.err.log" `
        -WorkingDirectory $ProjectRoot -NoNewWindow -PassThru
    $null = $p.Handle   # cache handle so ExitCode is readable later
    return @{ Job = $job; Proc = $p; Port = $port; Start = Get-Date; SummarySeen = $null }
}

# ---------------- scheduler ----------------
$queue = New-Object System.Collections.Generic.Queue[object]
$todo | ForEach-Object { $queue.Enqueue($_) }

$freePorts = New-Object System.Collections.Generic.Queue[int]
for ($i = 0; $i -lt (2 * $MaxParallel); $i++) { $freePorts.Enqueue($BasePortStart + $i * $PortStride) }

$running = New-Object System.Collections.ArrayList
$total = $todo.Count; $finished = 0; $okCount = 0

while ($queue.Count -gt 0 -or $running.Count -gt 0) {

    foreach ($r in @($running)) {
        $summary = Join-Path $r.Job.EvalOut "Summary.csv"      # written LAST by EvaluationManager
        $done = $r.Proc.HasExited
        $status = $null

        # Summary written but python still alive -> give it 60 s, then kill
        if (-not $done -and (Test-Path $summary)) {
            if ($null -eq $r.SummarySeen) { $r.SummarySeen = Get-Date }
            elseif (((Get-Date) - $r.SummarySeen).TotalSeconds -gt 60) { Stop-Tree $r.Proc.Id; $done = $true }
        }
        if (-not $done -and ((Get-Date) - $r.Start).TotalMinutes -gt $TimeoutMinutes) {
            Stop-Tree $r.Proc.Id; $done = $true; $status = "Timeout"
        }
        if (-not $done) { continue }

        Stop-Tree $r.Proc.Id          # remove leftovers so the port and memory are really free
        Start-Sleep -Milliseconds 500

        $ok = Test-EvalDone $r.Job
        if ($null -eq $status) { $status = if ($ok) { "OK" } else { "Failed" } }
        $mins = [math]::Round(((Get-Date) - $r.Start).TotalMinutes, 1)
        $exit = try { $r.Proc.ExitCode } catch { "" }

        ("{0},{1},{2},{3},{4},{5},{6}" -f (Get-Date -Format s), $r.Job.RunId, $r.Job.EvalTrack, $status, $mins, $r.Port, $exit) |
            Out-File $StatusCsv -Append -Encoding utf8

        $finished++
        if ($ok) {
            $okCount++
            if (-not $KeepCopies) { Remove-Item $r.Job.CopiedRun -Recurse -Force -ErrorAction SilentlyContinue }
        }
        Write-Host ("[{0}/{1}] {2,-8} {3} -> {4}  ({5} min)" -f $finished, $total, $status, $r.Job.RunId, $r.Job.EvalTrack, $mins)

        $freePorts.Enqueue($r.Port)
        $running.Remove($r)
    }

    while ($queue.Count -gt 0 -and $running.Count -lt $MaxParallel -and $freePorts.Count -gt 0) {
        # pick a port nobody is listening on (a leftover process may still hold one)
        $port = $null
        for ($k = 0; $k -lt $freePorts.Count; $k++) {
            $cand = $freePorts.Dequeue()
            if (Test-PortBusy $cand) { $freePorts.Enqueue($cand) } else { $port = $cand; break }
        }
        if ($null -eq $port) { break }

        $job = $queue.Dequeue()
        Write-Host ("[START] {0} -> {1}  port={2}" -f $job.RunId, $job.EvalTrack, $port)
        [void]$running.Add((Start-EvalRun $job $port))
        Start-Sleep -Seconds 3      # stagger Unity start-ups
    }

    Start-Sleep -Seconds 5
}

Write-Host "============================================================"
Write-Host "Done on $env:COMPUTERNAME [$EvalTag] : OK $okCount / $total"
Write-Host "Status log : $StatusCsv"
Write-Host "Failed runs keep their copy + logs; re-run this script to retry them."
Write-Host "============================================================"
