param(
    [Parameter(Mandatory = $true)]
    [ValidateRange(1, 50)]
    [int]$StartSeed,

    [Parameter(Mandatory = $true)]
    [ValidateRange(1, 50)]
    [int]$EndSeed,

    [ValidateRange(1, 8)]
    [int]$MaxParallel = 2,

    [string]$ProjectRoot = "",

    [ValidateRange(1024, 65000)]
    [int]$BasePortStart = 6005,

    [ValidateRange(2, 1000)]
    [int]$PortStride = 10,

    [ValidateRange(0, 600)]
    [int]$StartStaggerSeconds = 15,

    [ValidateRange(0, 600)]
    [int]$PortCooldownSeconds = 20,

    [ValidateRange(1, 100)]
    [int]$PollSeconds = 5,

    [string]$BehaviorName = "CarBrain",

    [switch]$DryRun,
    [switch]$ResumeIncomplete,
    [switch]$ContinueOnFailure
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

# ==============================================================
# ReTrain v2 - 10 PCs x 2 parallel, 90 conditions x 50 seeds
# 9 environments x (1 PPO + 9 PGPPO) = 90 per seed
# Each PC takes 5 UNIQUE seeds = 450 jobs / PC.
# No old experiment result folders are touched.
#
# Changes (2026-10-17):
#  - Completion = CarBrain.onnx exists AND run_logs\training_status.json
#    final_checkpoint.steps >= max_steps. ML-Agents exports an ONNX and
#    exits with code 0 even when Unity crashes mid-training, so ONNX
#    alone is not proof of completion.
#  - Optimizer check uses the actual action-mapping code line.
#  - Jobs run seed-first (all 90 conditions of seed k, then seed k+1),
#    so partial progress is balanced across conditions.
# ==============================================================
if ($EndSeed -lt $StartSeed) {
    throw "EndSeed must be greater than or equal to StartSeed."
}
if ($BasePortStart + ($MaxParallel - 1) * $PortStride -gt 65535) {
    throw "Port range exceeds 65535."
}
if ([string]::IsNullOrWhiteSpace($ProjectRoot)) {
    # Put this script under <project>\scripts\ReTrain.ps1
    $ProjectRoot = Split-Path -Parent $PSScriptRoot
}
$projectPath = [System.IO.Path]::GetFullPath($ProjectRoot)
$configRoot  = Join-Path $projectPath "config_Uniform"
$buildsRoot  = Join-Path $projectPath "Builds"
$resultsRoot = Join-Path $projectPath "results_Uniform"
$logsRoot    = Join-Path $projectPath "Logs\Uniform"

foreach ($p in @($configRoot, $buildsRoot)) {
    if (-not (Test-Path -LiteralPath $p -PathType Container)) {
        throw "Required folder missing: $p"
    }
}

function Resolve-Python {
    if ($env:CONDA_PREFIX) {
        $candidate = Join-Path $env:CONDA_PREFIX "python.exe"
        if (Test-Path -LiteralPath $candidate -PathType Leaf) { return $candidate }
    }
    $cmd = Get-Command python.exe -ErrorAction SilentlyContinue
    if ($null -ne $cmd -and $cmd.Source) { return $cmd.Source }
    throw "Python not found. Run 'conda activate mlagents' before starting."
}
$pythonExe = Resolve-Python

$velocities = @(20, 40, 60)
$tracks = @(1, 2, 3)
$gateTags = @("UNIFORM")
$lossTags = @("L001", "L01", "L1")
$gateFolderMap = @{ UNIFORM = "Uniform" }
$gateValueMap = @{ UNIFORM = 5.0 }
$lossValueMap = @{ L001 = 0.01; L01 = 0.1; L1 = 1.0 }
$expectedWarmup = 100000
$diagnosticGates = @(5.0, 10.0, 15.0)

function Get-ConfigFolder([int]$Track) {
    if ($Track -eq 1) { return "Track1" }
    return "Track23"
}

function Get-MaxSteps([int]$Track) {
    if ($Track -eq 1) { return 500000.0 }
    return 700000.0
}

function Get-BuildPath([int]$Velocity, [int]$Track) {
    # New builds: Builds\V40_Track2\Auto_pilot.exe
    return Join-Path $buildsRoot "V${Velocity}_Track${Track}\Auto_pilot.exe"
}

function Get-YamlPath([int]$Velocity, [int]$Track, [string]$Gate, [string]$Loss) {
    $parent = Join-Path $configRoot "$(Get-ConfigFolder $Track)\Velocity_$Velocity"
    if ($Gate -eq "PPO") { return Join-Path $parent "PPO.yaml" }
    return Join-Path $parent "$($gateFolderMap[$Gate])\$Loss.yaml"
}

function Get-ConditionName([int]$Velocity, [int]$Track, [string]$Gate, [string]$Loss) {
    if ($Gate -eq "PPO") { return "V${Velocity}_T${Track}_PPO" }
    return "V${Velocity}_T${Track}_${Gate}_${Loss}"
}

function Read-YamlScalar([string]$YamlText, [string]$Key) {
    # The experimental keys below appear once, and are numeric scalar values.
    $pattern = '(?m)^[ \t]*' + [regex]::Escape($Key) + '[ \t]*:[ \t]*([^\r\n#]+)'
    $found = [regex]::Matches($YamlText, $pattern)
    if ($found.Count -ne 1) {
        throw "Key '$Key' must appear exactly once (found $($found.Count))."
    }
    return $found[0].Groups[1].Value.Trim().Trim([char]34).Trim([char]39)
}

function Test-Number([string]$Text, [double]$Expected, [double]$Tolerance = 0.00001) {
    $n = 0.0
    $style = [System.Globalization.NumberStyles]::Float
    $culture = [System.Globalization.CultureInfo]::InvariantCulture
    if (-not [double]::TryParse($Text, $style, $culture, [ref]$n)) { return $false }
    return ([math]::Abs($n - $Expected) -le $Tolerance)
}

function Test-RunComplete([string]$ResultPath, [double]$MaxSteps) {
    # A run is complete only if the final model exists AND ML-Agents recorded
    # a final checkpoint at or beyond max_steps.
    $onnx = Join-Path $ResultPath "$BehaviorName.onnx"
    if (-not (Test-Path -LiteralPath $onnx -PathType Leaf)) { return $false }
    if ((Get-Item -LiteralPath $onnx).Length -le 0) { return $false }
    $statusFile = Join-Path $ResultPath "run_logs\training_status.json"
    if (-not (Test-Path -LiteralPath $statusFile -PathType Leaf)) { return $false }
    try {
        $j = Get-Content -LiteralPath $statusFile -Raw | ConvertFrom-Json
        $steps = [double]$j.$BehaviorName.final_checkpoint.steps
        return ($steps -ge $MaxSteps)
    }
    catch { return $false }
}

function Get-FinalSteps([string]$ResultPath) {
    $statusFile = Join-Path $ResultPath "run_logs\training_status.json"
    if (-not (Test-Path -LiteralPath $statusFile -PathType Leaf)) { return "none" }
    try {
        $j = Get-Content -LiteralPath $statusFile -Raw | ConvertFrom-Json
        return [string]$j.$BehaviorName.final_checkpoint.steps
    }
    catch { return "unreadable" }
}

# --------------------------------------------------------------
# Build complete experiment manifest, check *ALL* files/settings
# before starting the first job.
# --------------------------------------------------------------
$jobList = New-Object System.Collections.Generic.List[object]
$issues = New-Object System.Collections.Generic.List[string]
$skipComplete = 0
$resumeJobs = 0
$partialPaths = New-Object System.Collections.Generic.List[string]
$seedNames = @()
for ($seed = $StartSeed; $seed -le $EndSeed; $seed++) {
    $seedNames += ("S{0:D3}" -f $seed)
}

$conditionIndex = 0
foreach ($v in $velocities) {
    foreach ($t in $tracks) {
        $envPath = Get-BuildPath $v $t
        if (-not (Test-Path -LiteralPath $envPath -PathType Leaf)) {
            $issues.Add("Unity EXE missing: $envPath")
        }
        $dataDir = Join-Path (Split-Path -Parent $envPath) "Auto_pilot_Data"
        if (-not (Test-Path -LiteralPath $dataDir -PathType Container)) {
            $issues.Add("Unity Data folder missing: $dataDir")
        }
        $maxStepsForEnv = Get-MaxSteps $t

        $variants = @()
        foreach ($g in $gateTags) {
            foreach ($l in $lossTags) {
                $variants += [PSCustomObject]@{ Gate = $g; Loss = $l }
            }
        }
        foreach ($variant in $variants) {
            $gate = [string]$variant.Gate
            $loss = [string]$variant.Loss
            $conditionIndex++
            $yamlPath = Get-YamlPath $v $t $gate $loss
            if (-not (Test-Path -LiteralPath $yamlPath -PathType Leaf)) {
                $issues.Add("YAML missing: $yamlPath")
                continue
            }
            try {
                $yamlText = [System.IO.File]::ReadAllText($yamlPath)
                if ($yamlText -notmatch '(?m)^\s*physics_weight_mode\s*:\s*uniform\b') { throw "YAML에 physics_weight_mode: uniform 없음" }
                $required = @{
                    physics_warmup_steps = [double]$expectedWarmup
                    physics_velocity_scale_mps = [double]$v / 3.6
                    physics_wheel_base = 3.102
                    physics_max_steer_angle_deg = 30.0
                    physics_diag_gate_1 = $diagnosticGates[0]
                    physics_diag_gate_2 = $diagnosticGates[1]
                    physics_diag_gate_3 = $diagnosticGates[2]
                    max_steps = $maxStepsForEnv
                }
                if ($gate -eq "PPO") {
                    $required.physics_loss_strength = 0.0
                }
                else {
                    $required.physics_loss_strength = [double]$lossValueMap[$loss]
                    $required.physics_feas_a_soft = [double]$gateValueMap[$gate]
                }
                foreach ($key in $required.Keys) {
                    $got = Read-YamlScalar $yamlText $key
                    $tol = if ($key -eq "physics_velocity_scale_mps") { 0.01 } else { 0.00001 }
                    if (-not (Test-Number $got $required[$key] $tol)) {
                        $issues.Add("Wrong ${key}: $got expected $($required[$key]) in $yamlPath")
                    }
                }
            }
            catch {
                $issues.Add("YAML check: $yamlPath :: $($_.Exception.Message)")
            }

            $condition = Get-ConditionName $v $t $gate $loss
            $conditionRoot = Join-Path $resultsRoot "V$v\T$t\$condition"
            foreach ($seed in ($StartSeed..$EndSeed)) {
                $seedName = "S{0:D3}" -f $seed
                $resultPath = Join-Path $conditionRoot $seedName
                $onnx = Join-Path $resultPath "$BehaviorName.onnx"
                $status = "NEW"
                if (Test-RunComplete $resultPath $maxStepsForEnv) {
                    $status = "COMPLETE"
                    $skipComplete++
                }
                if ($status -ne "COMPLETE" -and (Test-Path -LiteralPath $resultPath -PathType Container)) {
                    $status = "PARTIAL"
                    $partialPaths.Add($resultPath)
                    if ($ResumeIncomplete) {
                        # ML-Agents needs an existing checkpoint for --resume.
                        $checkpoints = @(Get-ChildItem -LiteralPath $resultPath -Recurse -File -Filter "*.pt" -ErrorAction SilentlyContinue)
                        if ($checkpoints.Count -eq 0) {
                            $issues.Add("Cannot resume (no .pt checkpoint): $resultPath")
                        }
                        else { $resumeJobs++ }
                    }
                }
                if ($status -eq "COMPLETE") { continue }
                $jobList.Add([PSCustomObject]@{
                    Label = "$condition $seedName"
                    Velocity = $v
                    Track = $t
                    Gate = $gate
                    Loss = $loss
                    Seed = $seed
                    SeedName = $seedName
                    ConditionIndex = $conditionIndex
                    Config = $yamlPath
                    Env = $envPath
                    ConditionRoot = $conditionRoot
                    ResultPath = $resultPath
                    Onnx = $onnx
                    MaxSteps = $maxStepsForEnv
                    Status = $status
                })
            }
        }
    }
}

# Seed-first order: all 90 conditions for the first seed, then the next seed.
$jobs = @($jobList | Sort-Object Seed, ConditionIndex)

if ($partialPaths.Count -gt 0 -and -not $ResumeIncomplete) {
    $issues.Add("$($partialPaths.Count) incomplete result folder(s) exist. Do not overwrite them. Use -ResumeIncomplete after checking checkpoint files, or move those folders aside.")
}

$expectedAll = ($EndSeed - $StartSeed + 1) * 3 * 3 * 3
$plannedCount = $jobs.Count + $skipComplete
if ($plannedCount -ne $expectedAll) {
    $issues.Add("Manifest count mismatch: planned=$plannedCount expected=$expectedAll")
}

Write-Host ""
Write-Host "======================================================================"
Write-Host "ReTrain - Warmup 100,000; PPO + 9 PGPPO settings"
Write-Host "======================================================================"
Write-Host "Computer     : $env:COMPUTERNAME"
Write-Host "Project      : $projectPath"
Write-Host "Python       : $pythonExe"
Write-Host "Seeds        : $($seedNames -join ', ')"
Write-Host "Environments : V20/V40/V60 x T1/T2/T3 = 9"
Write-Host "Methods      : PPO + G05/G10/G15 x L001/L01/L1 = 10"
Write-Host "Order        : seed-first (90 conditions per seed)"
Write-Host "Total planned: $expectedAll (450 per PC with 5 seeds)"
Write-Host "Complete     : $skipComplete"
Write-Host "To launch    : $($jobs.Count) (of which resume: $resumeJobs)"
Write-Host "Concurrent   : $MaxParallel"
Write-Host "Results      : $resultsRoot"
Write-Host "Ports        : $BasePortStart, $($BasePortStart + $PortStride) (for two slots)"
Write-Host "OnFailure    : $(if ($ContinueOnFailure) { 'continue' } else { 'stop new jobs' })"
Write-Host "DryRun       : $DryRun"
Write-Host "======================================================================"

if ($issues.Count -gt 0) {
    foreach ($msg in $issues) { Write-Host "[PREFLIGHT ERROR] $msg" -ForegroundColor Red }
    throw "PREFLIGHT FAILED. No learning jobs were launched."
}

New-Item -ItemType Directory -Force -Path $logsRoot | Out-Null
$computerName = if ($env:COMPUTERNAME) { $env:COMPUTERNAME } else { "UNKNOWN_PC" }
$stamp = Get-Date -Format "yyyyMMdd_HHmmss"
$manifestPath = Join-Path $logsRoot "manifest_${computerName}_${stamp}_S${StartSeed}-S${EndSeed}.csv"
$jobs | Select-Object Label, Velocity, Track, Gate, Loss, Seed, MaxSteps, Config, Env, ResultPath, Status |
    Export-Csv -LiteralPath $manifestPath -NoTypeInformation -Encoding UTF8
Write-Host "Manifest     : $manifestPath"

if ($DryRun) {
    $jobs | Select-Object -First 12 Label, Status, MaxSteps, Config | Format-Table -AutoSize
    Write-Host "[DRY RUN] No training process started." -ForegroundColor Yellow
    return
}

# Verify the actual optimizer imported by the active Python environment.
# Use redirected process output so ordinary pkg_resources warnings on stderr
# cannot be misinterpreted as PowerShell terminating errors.
$probeOut = Join-Path $logsRoot "preflight_optimizer_${computerName}_${stamp}.out.txt"
$probeErr = Join-Path $logsRoot "preflight_optimizer_${computerName}_${stamp}.err.txt"
$probeCode = 'import mlagents.trainers.ppo.optimizer_torch as m; print(m.__file__)'
$probeArgs = '-c "' + $probeCode + '"'
$probe = Start-Process -FilePath $pythonExe -ArgumentList $probeArgs `
    -WorkingDirectory $projectPath -PassThru -Wait -NoNewWindow `
    -RedirectStandardOutput $probeOut -RedirectStandardError $probeErr
if ($probe.ExitCode -ne 0) {
    throw "Python cannot import PPO optimizer. See $probeErr"
}
$optimizerPath = (Get-Content -LiteralPath $probeOut | Select-Object -Last 1).Trim()
Write-Host "Optimizer     : $optimizerPath"
$expectedSource = [System.IO.Path]::GetFullPath((Join-Path $projectPath "ml-agents-release_22\ml-agents"))
if (-not $optimizerPath.StartsWith($expectedSource, [System.StringComparison]::OrdinalIgnoreCase)) {
    throw "Optimizer not loaded from expected project source: $optimizerPath"
}
$optimizerText = [System.IO.File]::ReadAllText($optimizerPath)
# Check the actual code line that converts raw actions to environment commands.
if (-not $optimizerText.Contains("clamp(raw_action, -3.0, 3.0) / 3.0")) {
    throw "New optimizer action mapping missing (clamp(raw_action, -3.0, 3.0) / 3.0): $optimizerPath"
}

New-Item -ItemType Directory -Force -Path $resultsRoot | Out-Null
$sessionLog = Join-Path $logsRoot "session_${computerName}_${stamp}_S${StartSeed}-S${EndSeed}.csv"
function Add-Log([string]$Status, $Job = $null, [string]$Message = "", [int]$Port = 0) {
    [PSCustomObject][ordered]@{
        Time = (Get-Date).ToString("yyyy-MM-dd HH:mm:ss")
        Computer = $computerName
        Status = $Status
        Label = if ($Job) { $Job.Label } else { "" }
        Seed = if ($Job) { $Job.Seed } else { "" }
        Port = if ($Port -eq 0) { "" } else { $Port }
        Config = if ($Job) { $Job.Config } else { "" }
        Result = if ($Job) { $Job.ResultPath } else { "" }
        Message = $Message
    } | Export-Csv -LiteralPath $sessionLog -NoTypeInformation -Append -Encoding UTF8
}
Add-Log "SESSION_START" $null "Total=$expectedAll; pending=$($jobs.Count); complete=$skipComplete; parallel=$MaxParallel"

function Test-PortBusy([int]$Port) {
    return $null -ne (Get-NetTCPConnection -LocalPort $Port -ErrorAction SilentlyContinue)
}
function Stop-OwnProcessTree([int]$ProcessId) {
    try { & taskkill.exe /PID $ProcessId /T /F 2>$null | Out-Null } catch { }
}
function Get-RunningCount {
    return @($slots | Where-Object { $null -ne $_ }).Count
}

$slots = New-Object object[] $MaxParallel
$slotReadyAt = New-Object datetime[] $MaxParallel
for ($i = 0; $i -lt $MaxParallel; $i++) { $slotReadyAt[$i] = [datetime]::MinValue }
$next = 0
$success = 0
$failed = 0
$stopping = $false
$finishedNormally = $false
$lastStart = [datetime]::MinValue

try {
    while (($next -lt $jobs.Count -and -not $stopping) -or (Get-RunningCount) -gt 0) {
        for ($i = 0; $i -lt $MaxParallel; $i++) {
            $running = $slots[$i]
            if ($null -eq $running -or -not $running.Process.HasExited) { continue }
            $exitCode = $running.Process.ExitCode
            # ML-Agents exits 0 with an ONNX even after an interrupted run,
            # so completion is judged from the recorded final step count.
            $complete = Test-RunComplete $running.Job.ResultPath $running.Job.MaxSteps
            $finalSteps = Get-FinalSteps $running.Job.ResultPath
            $ok = ($exitCode -eq 0 -and $complete)
            $minutes = [math]::Round(((Get-Date) - $running.StartTime).TotalMinutes, 1)
            if ($ok) {
                $success++
                Write-Host "[DONE] $($running.Job.Label) steps=$finalSteps duration=$minutes min" -ForegroundColor Green
                Add-Log "SUCCESS" $running.Job "Minutes=$minutes; FinalSteps=$finalSteps" $running.Port
            }
            else {
                $failed++
                Stop-OwnProcessTree $running.Process.Id
                Write-Host "[FAIL] $($running.Job.Label) exit=$exitCode complete=$complete steps=$finalSteps/$($running.Job.MaxSteps) stderr=$($running.ErrorLog)" -ForegroundColor Red
                Add-Log "FAILED" $running.Job "Exit=$exitCode; Complete=$complete; FinalSteps=$finalSteps; MaxSteps=$($running.Job.MaxSteps); stderr=$($running.ErrorLog)" $running.Port
                if (-not $ContinueOnFailure) {
                    $stopping = $true
                    Write-Host "Halting NEW jobs after failure; other running jobs are allowed to finish." -ForegroundColor Yellow
                }
            }
            $slots[$i] = $null
            $slotReadyAt[$i] = (Get-Date).AddSeconds($PortCooldownSeconds)
        }

        if (-not $stopping -and $next -lt $jobs.Count -and
            (Get-Date) -ge $lastStart.AddSeconds($StartStaggerSeconds)) {
            for ($i = 0; $i -lt $MaxParallel; $i++) {
                if ($null -ne $slots[$i] -or (Get-Date) -lt $slotReadyAt[$i]) { continue }
                $port = $BasePortStart + $i * $PortStride
                if (Test-PortBusy $port) { continue }

                $job = $jobs[$next]
                New-Item -ItemType Directory -Path $job.ConditionRoot -Force | Out-Null
                if ($job.Status -eq "NEW" -and (Test-Path -LiteralPath $job.ResultPath)) {
                    throw "Result appeared while preparing launch. Refusing overwrite: $($job.ResultPath)"
                }

                $base = "V$($job.Velocity)_T$($job.Track)_$($job.Gate)_$($job.Loss)_$($job.SeedName)_$stamp"
                $stdout = Join-Path $logsRoot "$base.out.txt"
                $stderr = Join-Path $logsRoot "$base.err.txt"
                $resumeFlag = if ($job.Status -eq "PARTIAL") { " --resume" } else { "" }
                $arguments = "-m mlagents.trainers.learn `"$($job.Config)`" " +
                             "`"--env=$($job.Env)`" `"--results-dir=$($job.ConditionRoot)`" " +
                             "--run-id=$($job.SeedName) --seed=$($job.Seed) --base-port=$port$resumeFlag"

                $proc = Start-Process -FilePath $pythonExe -ArgumentList $arguments `
                    -WorkingDirectory $projectPath -NoNewWindow -PassThru `
                    -RedirectStandardOutput $stdout -RedirectStandardError $stderr
                $null = $proc.Handle
                $slots[$i] = [PSCustomObject]@{
                    Job = $job
                    Process = $proc
                    Port = $port
                    StartTime = Get-Date
                    ErrorLog = $stderr
                }
                $next++
                $lastStart = Get-Date
                Write-Host "[START] $($job.Label) slot=$i port=$port ($next/$($jobs.Count))" -ForegroundColor Cyan
                Add-Log "START" $job "resume=$($job.Status -eq 'PARTIAL'); stdout=$stdout; stderr=$stderr" $port
                break
            }
        }
        Start-Sleep -Seconds $PollSeconds
    }
    $finishedNormally = $true
}
finally {
    if (-not $finishedNormally) {
        Write-Host "Interrupted: stopping only processes launched by this script." -ForegroundColor Yellow
        for ($i = 0; $i -lt $MaxParallel; $i++) {
            if ($null -ne $slots[$i]) {
                Stop-OwnProcessTree $slots[$i].Process.Id
                Add-Log "INTERRUPTED" $slots[$i].Job "Stopped on interruption" $slots[$i].Port
            }
        }
    }
}

Add-Log "SESSION_END" $null "success=$success; failed=$failed; skippedComplete=$skipComplete; remaining=$($jobs.Count-$next)"
Write-Host ""
Write-Host "======================================================================"
Write-Host "ReTrain finished: success=$success  failed=$failed  alreadyComplete=$skipComplete"
Write-Host "NotStarted=$($jobs.Count-$next)  SessionLog=$sessionLog"
Write-Host "======================================================================"
if ($failed -gt 0 -or $stopping) { exit 1 }
exit 0
