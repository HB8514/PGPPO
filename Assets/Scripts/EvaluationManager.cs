// EvaluationManager.cs
// Evaluation ONLY. No policy / action / reward modification.
// One fixed-budget evaluation (default 50,000 Academy steps) with a mid-run snapshot
// at the moment the TOTAL completed laps (all agents) first reaches targetTotalLaps (default 100).
// The snapshot NEVER terminates the evaluation; only the Academy-step budget does.
//
// Output files (in --eval-output):
//   Summary_100Lap.csv / AgentResults_100Lap.csv / LapResults_100Lap.csv / EpisodeResults_100Lap.csv
//   Summary_Final.csv  / AgentResults_Final.csv  / LapResults_Final.csv  / EpisodeResults_Final.csv
//   Summary.csv, AgentResults.csv, LapResults.csv  (compatibility copies of Final; Summary.csv is written LAST)
//
// NO-CARAGENT-CHANGES EDITION: only the three existing ReportLapCompleted,
// ReportCenterLineEntry, ReportSideLineEntry hooks are expected.
// Episode/checkpoint data are NOT available; their numeric columns are blank (undefined).
// Optional advanced CarAgent hooks (unused in this edition):
//   OnEpisodeBegin()                      -> ReportEpisodeBegin(this)
//   right before EndEpisode() on side hit -> ReportEpisodeEnd(this, "Side")
//   any other explicit EndEpisode()       -> ReportEpisodeEnd(this, "<reason>")
//   checkpoint passed                     -> ReportCheckpointPassed(this)
//   lap completed                         -> ReportLapCompleted(this, lapTimeSeconds)
//   center line entry / side line entry   -> ReportCenterLineEntry(this) / ReportSideLineEntry(this)
// An episode that ends WITHOUT ReportEpisodeEnd (ML-Agents MaxStep interruption) is recorded as "Timeout"
// when the next ReportEpisodeBegin arrives.
using System;
using System.Collections.Generic;
using System.Globalization;
using System.IO;
using System.Linq;
using UnityEngine;
using Unity.MLAgents;

[DefaultExecutionOrder(-1000)]
public class EvaluationManager : MonoBehaviour
{
    public static EvaluationManager Instance { get; private set; }

    private const string ReasonSide = "Side";
    private const string ReasonTimeout = "Timeout";
    private const string ReasonOpen = "Open";

    [Header("Fixed-budget evaluation")]
    [SerializeField] private int evaluationAcademySteps = 50000;
    [Tooltip("Milestone snapshot only: NEVER terminates evaluation early. Set 0 to disable.")]
    [SerializeField] private int targetTotalLaps = 100;
    [SerializeField] private bool autoQuitWhenFinished = true;
    [SerializeField] private int progressLogEverySteps = 10000;
    [Tooltip("Checkpoints per lap on the EVAL track. 0 = unknown (raw checkpoint counts are still saved).")]
    [SerializeField] private int checkpointsPerLap = 0;

    [Header("Optional metadata; overridden by command-line arguments")]
    [SerializeField] private string evalId = "Eval";
    [SerializeField] private string velocity = "";
    [SerializeField] private string track = "";
    [SerializeField] private string method = "";
    [SerializeField] private string gate = "";
    [SerializeField] private string loss = "";
    [SerializeField] private string trainSeed = "";
    [SerializeField] private string condition = "";
    [SerializeField] private string trainTrack = "";
    [SerializeField] private string evalTrack = "";

    [Header("Output; --eval-output overrides this")]
    [SerializeField] private string outputDirectory = "";

    private long _startAcademyStep;
    private long _lastLoggedBucket = -1;
    private long _snapshotStep = -1;
    private bool _snapshotSaved;
    private EvalSnapshot _pendingSnapshot;      // captured exactly once at the target lap
    private bool _finished;
    private bool _episodeHooksActive;
    private int _duplicateEndReports;
    private DateTime _startedAtUtc;
    private string _resolvedOutputDirectory;

    // ------------------------------------------------------------------ data
    private sealed class AgentStats
    {
        public int Id;
        public string Name;
        public Rigidbody Body;
        public int LapTotal, CenterTotal, SideTotal, CheckpointTotal;
        public double DistanceMeters, AgentSeconds, SignedForwardMeters;
        public readonly List<double> LapTimes = new List<double>();

        // episode accounting
        public int EpisodesEnded, EndSide, EndTimeout, EndOther, EpisodesWithLap;
        public bool EpisodeOpen = false;        // first episode opens only via ReportEpisodeBegin
        public int EpisodeIndex = 0;
        public long EpStartStep;
        public double EpStartDistance;
        public int EpLaps, EpCheckpoints, EpCenter, EpSide;
    }

    private sealed class AgentSnapshot
    {
        public int Id;
        public string Name;
        public int LapTotal, CenterTotal, SideTotal, CheckpointTotal;
        public double DistanceMeters, AgentSeconds, SignedForwardMeters;
        public double[] LapTimes;
        public int EpisodesEnded, EndSide, EndTimeout, EndOther, EpisodesWithLap;
        public bool EpisodeOpen;
    }

    private sealed class LapRecord
    {
        public int AgentId;
        public string AgentName;
        public int AgentLapIndex;
        public long AcademyStep;
        public double LapTime;
    }

    private sealed class EpisodeRecord
    {
        public int AgentId;
        public string AgentName;
        public int EpisodeIndex;
        public long StartStep, EndStep;
        public string Reason;
        public int Laps, Checkpoints, Center, Side;
        public double DistanceMeters;
    }

    private sealed class EvalSnapshot
    {
        public long AcademyStep;
        public string Kind;
        public string Reason;
        public DateTime CapturedAtUtc;
        public List<AgentSnapshot> Agents;
        public List<LapRecord> Laps;
        public List<EpisodeRecord> Episodes;    // ended episodes + currently open episodes (Reason = "Open")
    }

    private struct NumericStats
    {
        public int N;
        public double Mean, SD, Median, Min, Max;
    }

    private readonly Dictionary<int, AgentStats> _agents = new Dictionary<int, AgentStats>();
    private readonly List<LapRecord> _lapRecords = new List<LapRecord>();
    private readonly List<EpisodeRecord> _episodeRecords = new List<EpisodeRecord>();

    // ------------------------------------------------------------------ lifecycle
    private void Awake()
    {
        if (Instance != null && Instance != this)
        {
            Debug.LogError("[EvaluationManager] Multiple EvaluationManagers in one scene.");
            Destroy(gameObject);
            return;
        }
        Instance = this;
    }

    private void Start()
    {
        ReadCommandLineArguments();
        if (evaluationAcademySteps <= 0 || targetTotalLaps < 0 || checkpointsPerLap < 0)
        {
            Debug.LogError("[EvaluationManager] Invalid evaluation steps / target laps / checkpoints per lap.");
            enabled = false;
            return;
        }
        if (!Academy.IsInitialized)
        {
            Debug.LogError("[EvaluationManager] ML-Agents Academy is not initialized.");
            enabled = false;
            return;
        }
        ResolveOutputDirectory();
        Directory.CreateDirectory(_resolvedOutputDirectory);
        foreach (Agent a in FindObjectsOfType<Agent>()) RegisterAgent(a);
        _startAcademyStep = Academy.Instance.StepCount;
        _startedAtUtc = DateTime.UtcNow;
        Debug.Log("[EvaluationManager] START | ID=" + evalId +
                  " | Agents=" + _agents.Count + " | FixedAcademySteps=" + evaluationAcademySteps +
                  " | SnapshotLaps=" + targetTotalLaps + " | CkptPerLap=" + checkpointsPerLap +
                  " | Output=" + _resolvedOutputDirectory);
        if (_agents.Count == 0)
            Debug.LogWarning("[EvaluationManager] Zero agents registered. Check scene and CarAgent components.");
    }

    private void FixedUpdate()
    {
        if (_finished || !Academy.IsInitialized) return;

        // Distance = integral of Rigidbody speed (teleport/reset is NOT counted). Not track progress.
        double dt = Time.fixedDeltaTime;
        foreach (AgentStats a in _agents.Values)
        {
            if (a.Body == null || dt <= 0) continue;
            Vector3 v = a.Body.velocity;
            if (float.IsNaN(v.x) || float.IsNaN(v.y) || float.IsNaN(v.z) ||
                float.IsInfinity(v.x) || float.IsInfinity(v.y) || float.IsInfinity(v.z)) continue;
            a.DistanceMeters += v.magnitude * dt;
            a.SignedForwardMeters += Vector3.Dot(v, a.Body.transform.forward) * dt;
            a.AgentSeconds += dt;
        }

        long elapsed = GetElapsedAcademySteps();
        if (progressLogEverySteps > 0 && elapsed > 0 && elapsed < evaluationAcademySteps)
        {
            long bucket = elapsed / progressLogEverySteps;
            if (bucket != _lastLoggedBucket)
            {
                _lastLoggedBucket = bucket;
                Debug.Log(string.Format("[EvaluationManager] Progress {0}/{1}, Lap={2}, Center={3}, Side={4}, Episodes={5}",
                    elapsed, evaluationAcademySteps, GetTotalLap(), GetTotalCenter(), GetTotalSide(),
                    _agents.Values.Sum(x => x.EpisodesEnded)));
            }
        }

        // Backup trigger (normally captured inside ReportLapCompleted), or retry a failed write.
        if (!_snapshotSaved && targetTotalLaps > 0 && GetTotalLap() >= targetTotalLaps)
            TryCaptureMilestone();

        // ONLY the fixed Academy-step budget ends the evaluation.
        if (elapsed >= evaluationAcademySteps)
            FinishEvaluation();
    }

    // ------------------------------------------------------------------ registration / reports
    public void RegisterAgent(Agent agent)
    {
        if (agent == null) return;
        int id = agent.GetInstanceID();
        if (_agents.ContainsKey(id)) return;

        Rigidbody body = null;
        CarAgent carAgent = agent as CarAgent;
        if (carAgent != null && carAgent.car != null)
            body = carAgent.car.GetComponent<Rigidbody>();
        if (body == null) body = agent.GetComponent<Rigidbody>();
        if (body == null) body = agent.GetComponentInChildren<Rigidbody>();
        if (body == null)
            Debug.LogWarning("[EvaluationManager] No Rigidbody found for agent " + agent.gameObject.name +
                             "; its distance-based rates will be unavailable.");
        _agents[id] = new AgentStats { Id = id, Name = agent.gameObject.name, Body = body };
    }

    public void ReportLapCompleted(Agent agent, float lapTimeSeconds)
    {
        if (_finished || agent == null) return;
        AgentStats a = GetOrCreateStats(agent);
        ++a.LapTotal;
        ++a.EpLaps;
        if (lapTimeSeconds > 0 && !float.IsNaN(lapTimeSeconds) && !float.IsInfinity(lapTimeSeconds))
        {
            a.LapTimes.Add(lapTimeSeconds);
            _lapRecords.Add(new LapRecord {
                AgentId = a.Id, AgentName = a.Name, AgentLapIndex = a.LapTotal,
                AcademyStep = GetElapsedAcademySteps(), LapTime = lapTimeSeconds
            });
        }
        // Exact milestone: immediately after the target-th lap is registered.
        if (!_snapshotSaved && targetTotalLaps > 0 && GetTotalLap() >= targetTotalLaps)
            TryCaptureMilestone();
    }

    public void ReportCenterLineEntry(Agent agent)
    {
        if (_finished || agent == null) return;
        AgentStats a = GetOrCreateStats(agent);
        ++a.CenterTotal;
        ++a.EpCenter;
    }

    public void ReportSideLineEntry(Agent agent)
    {
        if (_finished || agent == null) return;
        AgentStats a = GetOrCreateStats(agent);
        ++a.SideTotal;
        ++a.EpSide;
    }

    public void ReportCheckpointPassed(Agent agent)
    {
        if (_finished || agent == null) return;
        AgentStats a = GetOrCreateStats(agent);
        ++a.CheckpointTotal;
        ++a.EpCheckpoints;
    }

    public void ReportEpisodeBegin(Agent agent)
    {
        if (_finished || agent == null) return;
        _episodeHooksActive = true;
        AgentStats a = GetOrCreateStats(agent);
        long now = GetElapsedAcademySteps();
        // Previous episode never reported an end -> interrupted by MaxStep.
        if (a.EpisodeOpen && now > a.EpStartStep)
            CloseEpisode(a, ReasonTimeout, now);
        OpenEpisode(a, now);
    }

    public void ReportEpisodeEnd(Agent agent, string reason)
    {
        if (_finished || agent == null) return;
        _episodeHooksActive = true;
        AgentStats a = GetOrCreateStats(agent);
        if (!a.EpisodeOpen) { ++_duplicateEndReports; return; }
        string r = string.IsNullOrWhiteSpace(reason) ? "Other" : reason.Trim();
        if (string.Equals(r, "MaxStep", StringComparison.OrdinalIgnoreCase)) r = ReasonTimeout;
        CloseEpisode(a, r, GetElapsedAcademySteps());
    }

    private void OpenEpisode(AgentStats a, long now)
    {
        ++a.EpisodeIndex;
        a.EpisodeOpen = true;
        a.EpStartStep = now;
        a.EpStartDistance = a.DistanceMeters;
        a.EpLaps = a.EpCheckpoints = a.EpCenter = a.EpSide = 0;
    }

    private void CloseEpisode(AgentStats a, string reason, long endStep)
    {
        _episodeRecords.Add(MakeEpisodeRecord(a, reason, endStep));
        ++a.EpisodesEnded;
        if (reason == ReasonSide) ++a.EndSide;
        else if (reason == ReasonTimeout) ++a.EndTimeout;
        else ++a.EndOther;
        if (a.EpLaps > 0) ++a.EpisodesWithLap;
        a.EpisodeOpen = false;
    }

    private EpisodeRecord MakeEpisodeRecord(AgentStats a, string reason, long endStep)
    {
        return new EpisodeRecord {
            AgentId = a.Id, AgentName = a.Name, EpisodeIndex = a.EpisodeIndex,
            StartStep = a.EpStartStep, EndStep = endStep, Reason = reason,
            Laps = a.EpLaps, Checkpoints = a.EpCheckpoints, Center = a.EpCenter, Side = a.EpSide,
            DistanceMeters = a.DistanceMeters - a.EpStartDistance
        };
    }

    private AgentStats GetOrCreateStats(Agent agent)
    {
        AgentStats stats;
        int id = agent.GetInstanceID();
        if (!_agents.TryGetValue(id, out stats))
        {
            RegisterAgent(agent);
            stats = _agents[id];
        }
        return stats;
    }

    // ------------------------------------------------------------------ snapshots
    private void TryCaptureMilestone()
    {
        // Capture ONCE at the exact target lap; a failed write retries with the SAME snapshot.
        if (_pendingSnapshot == null)
        {
            _snapshotStep = GetElapsedAcademySteps();
            _pendingSnapshot = Capture("AtTargetLaps", "TargetLapsSnapshot");
        }
        _snapshotSaved = true;   // written into the snapshot's own Summary row
        try
        {
            WriteSnapshotFiles(_pendingSnapshot, "_" + targetTotalLaps + "Lap");
            Debug.Log("[EvaluationManager] TARGET SNAPSHOT saved | step=" + _pendingSnapshot.AcademyStep +
                      " | laps=" + _pendingSnapshot.Agents.Sum(x => x.LapTotal) +
                      " | continue to fixed budget=" + evaluationAcademySteps);
        }
        catch (Exception ex)
        {
            _snapshotSaved = false;   // retry writing the same snapshot on the next physics update
            Debug.LogError("[EvaluationManager] Target snapshot CSV write FAILED: " + ex);
        }
    }

    private EvalSnapshot Capture(string kind, string reason)
    {
        long now = GetElapsedAcademySteps();
        EvalSnapshot s = new EvalSnapshot {
            AcademyStep = now, Kind = kind, Reason = reason,
            CapturedAtUtc = DateTime.UtcNow, Agents = new List<AgentSnapshot>(),
            Laps = new List<LapRecord>(_lapRecords),
            Episodes = new List<EpisodeRecord>(_episodeRecords)
        };
        foreach (AgentStats a in _agents.Values)
        {
            s.Agents.Add(new AgentSnapshot {
                Id = a.Id, Name = a.Name, LapTotal = a.LapTotal,
                CenterTotal = a.CenterTotal, SideTotal = a.SideTotal, CheckpointTotal = a.CheckpointTotal,
                DistanceMeters = a.DistanceMeters, AgentSeconds = a.AgentSeconds,
                SignedForwardMeters = a.SignedForwardMeters, LapTimes = a.LapTimes.ToArray(),
                EpisodesEnded = a.EpisodesEnded, EndSide = a.EndSide, EndTimeout = a.EndTimeout,
                EndOther = a.EndOther, EpisodesWithLap = a.EpisodesWithLap, EpisodeOpen = a.EpisodeOpen
            });
            if (a.EpisodeOpen) s.Episodes.Add(MakeEpisodeRecord(a, ReasonOpen, now));   // not counted as ended
        }
        return s;
    }

    private void FinishEvaluation()
    {
        if (_finished) return;
        if (targetTotalLaps > 0 && GetTotalLap() >= targetTotalLaps && !_snapshotSaved)
            TryCaptureMilestone();
        _finished = true;
        EvalSnapshot s = Capture("Final", "MaxAcademyStepsReached");
        try
        {
            WriteSnapshotFiles(s, "_Final");
            // Compatibility; written LAST because the batch script treats Summary.csv as "done".
            WriteSummaryCsv(Path.Combine(_resolvedOutputDirectory, "Summary.csv"), s);
            Debug.Log("[EvaluationManager] DONE | fixed-budget step=" + s.AcademyStep +
                      " | laps=" + GetTotalLap() + " | TargetReached=" + (_snapshotStep >= 0) +
                      " | SnapshotSaved=" + _snapshotSaved + " | EpisodeHooks=" + _episodeHooksActive);
        }
        catch (Exception ex)
        {
            Debug.LogError("[EvaluationManager] FINAL CSV WRITE FAILED: " + ex);
        }

#if UNITY_EDITOR
        if (autoQuitWhenFinished) UnityEditor.EditorApplication.isPlaying = false;
#else
        if (autoQuitWhenFinished) Application.Quit(0);
#endif
    }

    // ------------------------------------------------------------------ CSV
    private void WriteSnapshotFiles(EvalSnapshot s, string suffix)
    {
        Directory.CreateDirectory(_resolvedOutputDirectory);
        WriteAgentCsv(Path.Combine(_resolvedOutputDirectory, "AgentResults" + suffix + ".csv"), s);
        WriteLapCsv(Path.Combine(_resolvedOutputDirectory, "LapResults" + suffix + ".csv"), s);
        WriteEpisodeCsv(Path.Combine(_resolvedOutputDirectory, "EpisodeResults" + suffix + ".csv"), s);
        if (suffix == "_Final")
        {
            WriteAgentCsv(Path.Combine(_resolvedOutputDirectory, "AgentResults.csv"), s);
            WriteLapCsv(Path.Combine(_resolvedOutputDirectory, "LapResults.csv"), s);
        }
        // Summary last, so its presence implies the detail files exist.
        WriteSummaryCsv(Path.Combine(_resolvedOutputDirectory, "Summary" + suffix + ".csv"), s);
    }

    private void WriteSummaryCsv(string path, EvalSnapshot s)
    {
        int laps = s.Agents.Sum(a => a.LapTotal);
        int center = s.Agents.Sum(a => a.CenterTotal);
        int side = s.Agents.Sum(a => a.SideTotal);
        int ckpt = s.Agents.Sum(a => a.CheckpointTotal);
        double distanceKm = s.Agents.Sum(a => a.DistanceMeters) / 1000.0;
        double agentHours = s.Agents.Sum(a => a.AgentSeconds) / 3600.0;
        double signedForwardKm = s.Agents.Sum(a => a.SignedForwardMeters) / 1000.0;
        NumericStats lt = CalcStats(s.Agents.SelectMany(a => a.LapTimes));
        int reached = targetTotalLaps > 0 && laps >= targetTotalLaps ? 1 : 0;

        // No episode/checkpoint callbacks in the original CarAgent: leave these metrics undefined.
        int epEnded = s.Agents.Sum(a => a.EpisodesEnded);
        int epSide = s.Agents.Sum(a => a.EndSide);
        int epTimeout = s.Agents.Sum(a => a.EndTimeout);
        int epOther = s.Agents.Sum(a => a.EndOther);
        int epWithLap = s.Agents.Sum(a => a.EpisodesWithLap);
        int epOpen = s.Agents.Count(a => a.EpisodeOpen);
        List<EpisodeRecord> ended = s.Episodes.Where(e => e.Reason != ReasonOpen).ToList();
        double meanCkptPerEp = ended.Count > 0 ? ended.Average(e => (double)e.Checkpoints) : double.NaN;

        string[] header = {
            // OLD Summary.csv schema: order and names preserved.
            "EvalId","Velocity","Track","Method","Gate","Loss","Seed","Condition",
            "EvalAcademySteps","MaxEvalAcademySteps","TargetLaps","TargetReached","FinishReason",
            "FixedDeltaTime","SimulatedSeconds","Agents",
            "LapTotal","CenterTotal","SideTotal",
            "CenterPerLap","SidePerLap","CenterPer100Laps","SidePer100Laps",
            "LapTimeN","LapTimeMean","LapTimeSD","LapTimeMedian","LapTimeMin","LapTimeMax",
            "StartedUtc","FinishedUtc",
            // Distance / speed.
            "SnapshotType","TrainTrack","EvalTrack","TargetReachedStep","SnapshotSaved",
            "DistanceTotalKm","AgentHoursTotal","MeanSpeedKmH","MeanSignedForwardSpeedKmH",
            "SidePerKm","CenterPerKm",
            // Episode (attempt) level.
            "EpisodeHooksActive","EpisodesEnded","EpisodesOpen","EndSide","EndTimeout","EndOther",
            "EpisodesWithLap","EpisodeLapRate","CheckpointTotal","CheckpointsPerLap",
            "TrackProgressLaps","MeanCheckpointsPerEndedEpisode","DuplicateEndReports"
        };
        string[] row = {
            evalId, velocity, track, method, gate, loss, trainSeed, condition,
            I(s.AcademyStep), I(evaluationAcademySteps), I(targetTotalLaps), I(reached), s.Reason,
            Fmt(Time.fixedDeltaTime), Fmt(s.AcademyStep * Time.fixedDeltaTime), I(s.Agents.Count),
            I(laps), I(center), I(side),
            Fmt(Div(center, laps)), Fmt(Div(side, laps)), Fmt(100.0 * Div(center, laps)), Fmt(100.0 * Div(side, laps)),
            I(lt.N), Fmt(lt.Mean), Fmt(lt.SD), Fmt(lt.Median), Fmt(lt.Min), Fmt(lt.Max),
            _startedAtUtc.ToString("o", CultureInfo.InvariantCulture),
            s.CapturedAtUtc.ToString("o", CultureInfo.InvariantCulture),
            s.Kind, trainTrack, evalTrack,
            _snapshotStep >= 0 ? I(_snapshotStep) : "",
            _snapshotSaved ? "1" : "0",
            Fmt(distanceKm), Fmt(agentHours), Fmt(Div(distanceKm, agentHours)),
            Fmt(Div(signedForwardKm, agentHours)), Fmt(Div(side, distanceKm)), Fmt(Div(center, distanceKm)),
            _episodeHooksActive ? "1" : "0",
            _episodeHooksActive ? I(epEnded) : "", _episodeHooksActive ? I(epOpen) : "",
            _episodeHooksActive ? I(epSide) : "", _episodeHooksActive ? I(epTimeout) : "",
            _episodeHooksActive ? I(epOther) : "", _episodeHooksActive ? I(epWithLap) : "",
            _episodeHooksActive ? Fmt(Div(epWithLap, epEnded)) : "",
            "", I(checkpointsPerLap), "", "",
            _episodeHooksActive ? I(_duplicateEndReports) : ""
        };
        WriteSingleCsv(path, header, row);
    }

    private void WriteAgentCsv(string path, EvalSnapshot s)
    {
        using (StreamWriter sw = NewWriter(path))
        {
            sw.WriteLine("EvalId,Velocity,Track,Method,Gate,Loss,Seed,Condition,AgentName,AgentInstanceId," +
                         "LapTotal,CenterTotal,SideTotal,CheckpointTotal,DistanceKm,AgentHours,MeanSpeedKmH,MeanSignedForwardSpeedKmH," +
                         "SidePerKm,CenterPerKm,CenterPer100Laps,SidePer100Laps," +
                         "EpisodesEnded,EndSide,EndTimeout,EndOther,EpisodesWithLap,EpisodeOpen," +
                         "LapTimeN,LapTimeMean,LapTimeSD,LapTimeMedian,LapTimeMin,LapTimeMax");
            foreach (AgentSnapshot a in s.Agents.OrderBy(a => a.Name).ThenBy(a => a.Id))
            {
                NumericStats lt = CalcStats(a.LapTimes);
                double km = a.DistanceMeters / 1000.0;
                double hours = a.AgentSeconds / 3600.0;
                string[] fields = {
                    evalId, velocity, track, method, gate, loss, trainSeed, condition, a.Name, I(a.Id),
                    I(a.LapTotal), I(a.CenterTotal), I(a.SideTotal), "",
                    Fmt(km), Fmt(hours), Fmt(Div(km, hours)), Fmt(Div(a.SignedForwardMeters / 1000.0, hours)),
                    Fmt(Div(a.SideTotal, km)), Fmt(Div(a.CenterTotal, km)),
                    Fmt(100.0 * Div(a.CenterTotal, a.LapTotal)), Fmt(100.0 * Div(a.SideTotal, a.LapTotal)),
                    "", "", "", "", "", "",
                    I(lt.N), Fmt(lt.Mean), Fmt(lt.SD), Fmt(lt.Median), Fmt(lt.Min), Fmt(lt.Max)
                };
                sw.WriteLine(string.Join(",", fields.Select(Csv).ToArray()));
            }
        }
    }

    private void WriteLapCsv(string path, EvalSnapshot s)
    {
        using (StreamWriter sw = NewWriter(path))
        {
            sw.WriteLine("EvalId,Velocity,Track,Method,Gate,Loss,Seed,Condition,AgentName,AgentInstanceId,AgentLapIndex,EvalAcademyStep,LapTime");
            foreach (LapRecord r in s.Laps)
            {
                string[] fields = {
                    evalId, velocity, track, method, gate, loss, trainSeed, condition, r.AgentName,
                    I(r.AgentId), I(r.AgentLapIndex), I(r.AcademyStep), Fmt(r.LapTime)
                };
                sw.WriteLine(string.Join(",", fields.Select(Csv).ToArray()));
            }
        }
    }

    private void WriteEpisodeCsv(string path, EvalSnapshot s)
    {
        using (StreamWriter sw = NewWriter(path))
        {
            sw.WriteLine("EvalId,Velocity,Track,Method,Gate,Loss,Seed,Condition,AgentName,AgentInstanceId,EpisodeIndex," +
                         "StartStep,EndStep,Reason,Laps,Checkpoints,TrackProgressLaps,Center,Side,DistanceKm");
            foreach (EpisodeRecord e in s.Episodes.OrderBy(e => e.AgentName).ThenBy(e => e.AgentId).ThenBy(e => e.EpisodeIndex))
            {
                string[] fields = {
                    evalId, velocity, track, method, gate, loss, trainSeed, condition, e.AgentName,
                    I(e.AgentId), I(e.EpisodeIndex), I(e.StartStep), I(e.EndStep), e.Reason,
                    I(e.Laps), I(e.Checkpoints),
                    checkpointsPerLap > 0 ? Fmt((double)e.Checkpoints / checkpointsPerLap) : "",
                    I(e.Center), I(e.Side), Fmt(e.DistanceMeters / 1000.0)
                };
                sw.WriteLine(string.Join(",", fields.Select(Csv).ToArray()));
            }
        }
    }

    // ------------------------------------------------------------------ helpers
    private static NumericStats CalcStats(IEnumerable<double> source)
    {
        double[] a = source.Where(x => !double.IsNaN(x) && !double.IsInfinity(x) && x > 0).OrderBy(x => x).ToArray();
        if (a.Length == 0) return new NumericStats { N = 0, Mean = double.NaN, SD = double.NaN,
                                                     Median = double.NaN, Min = double.NaN, Max = double.NaN };
        double mean = a.Average();
        double ss = a.Sum(x => (x - mean) * (x - mean));
        int mid = a.Length / 2;
        return new NumericStats {
            N = a.Length, Mean = mean, SD = a.Length > 1 ? Math.Sqrt(ss / (a.Length - 1)) : double.NaN,
            Median = a.Length % 2 == 0 ? (a[mid - 1] + a[mid]) / 2 : a[mid], Min = a[0], Max = a[a.Length - 1]
        };
    }

    private long GetElapsedAcademySteps()
    {
        if (!Academy.IsInitialized) return 0;
        return Math.Max(0L, (long)Academy.Instance.StepCount - _startAcademyStep);
    }
    private int GetTotalLap() { return _agents.Values.Sum(a => a.LapTotal); }
    private int GetTotalCenter() { return _agents.Values.Sum(a => a.CenterTotal); }
    private int GetTotalSide() { return _agents.Values.Sum(a => a.SideTotal); }
    private static double Div(double numerator, double denominator)
    {
        return denominator > 0 ? numerator / denominator : double.NaN;
    }
    private static string I(long value) { return value.ToString(CultureInfo.InvariantCulture); }
    private static string Fmt(double value)
    {
        return double.IsNaN(value) || double.IsInfinity(value) ? "" : value.ToString("0.######", CultureInfo.InvariantCulture);
    }
    private static string Csv(string value)
    {
        if (value == null) return "";
        if (value.IndexOfAny(new char[] { ',', '"', '\n', '\r' }) < 0) return value;
        return "\"" + value.Replace("\"", "\"\"") + "\"";
    }
    private static StreamWriter NewWriter(string path)
    {
        return new StreamWriter(path, false, new System.Text.UTF8Encoding(true));
    }
    private static void WriteSingleCsv(string path, string[] header, string[] row)
    {
        if (header.Length != row.Length)
            throw new InvalidOperationException("Summary header/value length mismatch: " + header.Length + "/" + row.Length);
        using (StreamWriter sw = NewWriter(path))
        {
            sw.WriteLine(string.Join(",", header));
            sw.WriteLine(string.Join(",", row.Select(Csv).ToArray()));
        }
    }

    private void ReadCommandLineArguments()
    {
        string v;
        int n;
        v = GetArg("--eval-steps");
        if (int.TryParse(v, NumberStyles.Integer, CultureInfo.InvariantCulture, out n) && n > 0) evaluationAcademySteps = n;
        v = GetArg("--eval-target-laps");
        if (int.TryParse(v, NumberStyles.Integer, CultureInfo.InvariantCulture, out n) && n >= 0) targetTotalLaps = n;
        v = GetArg("--checkpoints-per-lap");
        if (int.TryParse(v, NumberStyles.Integer, CultureInfo.InvariantCulture, out n) && n >= 0) checkpointsPerLap = n;
        v = GetArg("--eval-output"); if (!string.IsNullOrWhiteSpace(v)) outputDirectory = v;
        v = GetArg("--eval-id"); if (!string.IsNullOrWhiteSpace(v)) evalId = v;
        v = GetArg("--velocity"); if (!string.IsNullOrWhiteSpace(v)) velocity = v;
        v = GetArg("--track"); if (!string.IsNullOrWhiteSpace(v)) track = v;
        v = GetArg("--method"); if (!string.IsNullOrWhiteSpace(v)) method = v;
        v = GetArg("--gate"); if (!string.IsNullOrWhiteSpace(v)) gate = v;
        v = GetArg("--loss"); if (!string.IsNullOrWhiteSpace(v)) loss = v;
        v = GetArg("--train-seed"); if (!string.IsNullOrWhiteSpace(v)) trainSeed = v;
        v = GetArg("--seed-label"); if (string.IsNullOrWhiteSpace(trainSeed) && !string.IsNullOrWhiteSpace(v)) trainSeed = v;
        v = GetArg("--condition"); if (!string.IsNullOrWhiteSpace(v)) condition = v;
        v = GetArg("--train-track"); if (!string.IsNullOrWhiteSpace(v)) trainTrack = v;
        v = GetArg("--eval-track"); if (!string.IsNullOrWhiteSpace(v)) evalTrack = v;
        if (string.IsNullOrWhiteSpace(evalTrack)) evalTrack = track;
        if (string.IsNullOrWhiteSpace(trainTrack)) trainTrack = track;
    }

    private static string GetArg(string key)
    {
        string[] args = Environment.GetCommandLineArgs();
        for (int i = 0; i < args.Length; i++)
        {
            if (string.Equals(args[i], key, StringComparison.OrdinalIgnoreCase))
                return i + 1 < args.Length ? args[i + 1] : "";
            string prefix = key + "=";
            if (args[i].StartsWith(prefix, StringComparison.OrdinalIgnoreCase))
                return args[i].Substring(prefix.Length);
        }
        return "";
    }

    private void ResolveOutputDirectory()
    {
        if (!string.IsNullOrWhiteSpace(outputDirectory))
        {
            _resolvedOutputDirectory = Path.GetFullPath(outputDirectory);
            return;
        }
        string name = string.IsNullOrWhiteSpace(evalId) ? "Eval" : evalId;
        foreach (char c in Path.GetInvalidFileNameChars()) name = name.Replace(c, '_');
        _resolvedOutputDirectory = Path.Combine(Application.persistentDataPath, "EvalResults",
            name + "_" + DateTime.UtcNow.ToString("yyyyMMdd_HHmmss_fff", CultureInfo.InvariantCulture));
        Debug.LogWarning("[EvaluationManager] No --eval-output specified; using " + _resolvedOutputDirectory);
    }

    private void OnDestroy()
    {
        if (Instance == this) Instance = null;
    }
}
