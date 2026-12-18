using UnityEngine;
using Unity.MLAgents;
using Unity.MLAgents.Sensors;
using Unity.MLAgents.Actuators;
using System.Collections.Generic;

public class CarAgent : Agent
{
    [Header("References")]
    public PrometeoCarController car;
    public Transform spawnPoint;

    private Rigidbody rb;

    [Header("Vehicle Observation")]
    [Tooltip("전진 속도 정규화 기준 (m/s). Prometeo maxSpeed=40 km/h → 40/3.6.")]
    public float velocityObservationScaleMps = 60f / 3.6f;
    [Tooltip("후진 속도 정규화 기준 (m/s). Prometeo maxReverseSpeed=30 km/h → 30/3.6.")]
    public float reverseVelocityObservationScaleMps = 30f / 3.6f;
    public float yawRateNorm = 5f;

    private float lastSteerAction = 0f;
    private float lastThrottleAction = 0f;

    [SerializeField] private float lastAppliedThrottleDebug = 0f;

    private float VelocityScaleMps => Mathf.Max(velocityObservationScaleMps, 1e-3f);
    private float ReverseVelocityScaleMps => Mathf.Max(reverseVelocityObservationScaleMps, 1e-3f);

    [Header("Rewards / Penalties")]
    public float timePenalty = -0.001f;
    public float forwardRewardScale = 0.1f;
    public float backwardPenaltyScale = -0.5f;

    public float idlePenalty = -0.002f;
    public float idleEndPenalty = -1.0f;
    private int idleSteps = 0;
    public int maxIdleSteps = 300;
    // 체크포인트 타임아웃: 체크포인트 통과 후 다음 체크포인트를
    // maxStepsBetweenCheckpoints 스텝 내에 통과하지 못하면 에피소드 종료.
    private int stepsSinceCheckpoint = 0;
    public int maxStepsBetweenCheckpoints = 1000;

    public float fallPenalty = -1.0f;

    [Header("Line Rewards / Penalties")]
    public float carCenterReward = 0.5f;
    public float sideLinePenalty = -5f;
    public float centerLinePenalty = -1f;

    // 역주행 방지: 도로에 RVCarCenter 태그 콜라이더를 깔아 역방향 진행 시 밟히게 함.
    public float reverseDirectionPenalty = -5f;

    private HashSet<int> visitedCarCenters = new HashSet<int>();

    [Header("Checkpoint Order Reward")]
    public int maxCheckpointIndex = 38;
    public float checkpointReward = 10.0f;
    public float lapReward = 20.0f;
    public float wrongCheckpointPenalty = -10.0f;

    private int expectedCheckpointIndex = 1;

    [Header("Evaluation Stats")]
    private float lapStartTime = 0f;

    [Header("Cumulative Stat Settings")]
    // 5개 구간으로 나눠서 충돌/완주 누적값을 기록한다.
    // 각 구간 그래프는 "전체 누적값"을 그 구간에서만 그린다.
    // 구간 내 증가분 = (구간 마지막 값) - (구간 첫 값).
    public int totalTrainingStep = 700000;
    public int numWindows = 7;   // 0-100k, 100k-200k, ..., 400k-500k

    // TensorBoard x축(trainer step) 환산용 나눗수.
    // Take Actions Between Decisions=true이면 OnActionReceived가 매 FixedUpdate
    // 호출되지만, 경험 수집(trainer step)은 Decision Period마다 1번이다.
    // 에이전트 수는 분자/분모에서 약분되므로 나눠야 하는 값은 Decision Period.
    // Inspector의 Decision Requester > Decision Period와 동일하게 설정할 것.
    public int decisionPeriod = 5;

    [Header("Driving / Safety Diagnostics")]
    [Tooltip("Record driving/safety stats every N Academy steps; keep the same value in all builds.")]
    public int drivingStatsIntervalAcademySteps = 1000;
    [Tooltip("구간별 1km당 접촉률을 기록할 최소 이동거리(m). 모든 빌드에서 동일하게 유지.")]
    public float minIntervalDistanceForRateMeters = 50f;

    // All-agent shared counters, consistent with existing Car/* counters.
    private static double _distanceTotalMeters = 0.0;
    private static double _agentSecondsTotal = 0.0;
    private static double _positiveThrottleSeconds = 0.0;
    private static double _positiveMotorTorqueSeconds = 0.0;
    private static double _absMotorTorqueTimeIntegral = 0.0;

    // Snapshot of the previous log interval (not reset on individual episodes).
    private static double _distanceAtLastDrivingLog = 0.0;
    private static double _agentSecondsAtLastDrivingLog = 0.0;
    private static double _positiveThrottleSecondsAtLastLog = 0.0;
    private static double _positiveMotorTorqueSecondsAtLastLog = 0.0;
    private static double _absMotorTorqueIntegralAtLastLog = 0.0;
    private static int _centerHitsAtLastDrivingLog = 0;
    private static int _sideHitsAtLastDrivingLog = 0;
    private static long _lastDrivingLogAcademyStep = 0;

    private static int totalCenterLineHits = 0;
    private static int totalSideLineHits = 0;
    private static int totalLapCompleted = 0;
    // 올바른 순서로 통과한 체크포인트 누적 수 (모든 에이전트 공유).
    // 완주수의 바닥효과(어려운 트랙에서 0~수 회에 몰림) 대안 지표:
    // 완주 1회 = 체크포인트 38회라 해상도가 훨씬 높고, 0바퀴 seed도
    // "어디까지 갔는가"를 정량화할 수 있다.
    private static int totalCheckpointPassed = 0;

    // 전체 에이전트의 OnActionReceived 누적 호출 수(모든 차 공유, static).
    private static int _totalActionCalls = 0;

    // 5개 구간 stat 이름 캐싱 (호출 시 GC 0).
    private string[] _centerLineWindowStats;
    private string[] _sideLineWindowStats;
    private string[] _lapWindowStats;
    private string[] _checkpointWindowStats;
    private int _windowSizeStep;

    [Header("Residual Logging (분석 전용)")]
    // 주의: 학습 빌드에서는 반드시 false로 둘 것. 분석용 씬(차 1대)에서만 켠다.
    // 분석 절차: 학습된 .onnx를 Behavior Parameters > Model에 할당,
    // Behavior Type = Inference Only, 이 플래그 true → Play → CSV 생성
    // → analyze_residual.py로 분석.
    public bool enableResidualLog = false;
    public string residualLogDir = "ResidualLogs";

    [Tooltip("목표 decision 수. rows/decisionPeriod가 이 값에 도달하면 콘솔에 " +
             "'그만 돌려도 됨' 알림을 띄운다. 실제 필요량은 analyze_residual.py의 " +
             "bin별 샘플 수 경고로 사후 확인할 것 — 이 카운터는 대략적인 기준선일 뿐.")]
    public int residualLogTargetDecisions = 10000;
    [Tooltip("진행 상황을 콘솔에 찍는 주기 (row 수 기준).")]
    public int residualLogProgressInterval = 2000;

    private System.IO.StreamWriter _logWriter;
    private int _episodeId = 0;
    private int _residualRowCount = 0;
    private bool _residualTargetReached = false;
    private bool _residualIOErrorWarned = false;

    [Header("Debug")]
    public bool enableDebugLog = false;

    [RuntimeInitializeOnLoadMethod(RuntimeInitializeLoadType.SubsystemRegistration)]
    private static void ResetStaticStats()
    {
        totalCenterLineHits = 0;
        totalSideLineHits = 0;
        totalLapCompleted = 0;
        totalCheckpointPassed = 0;
        _totalActionCalls = 0;
        _distanceTotalMeters = 0.0;
        _agentSecondsTotal = 0.0;
        _positiveThrottleSeconds = 0.0;
        _positiveMotorTorqueSeconds = 0.0;
        _absMotorTorqueTimeIntegral = 0.0;
        _distanceAtLastDrivingLog = 0.0;
        _agentSecondsAtLastDrivingLog = 0.0;
        _positiveThrottleSecondsAtLastLog = 0.0;
        _positiveMotorTorqueSecondsAtLastLog = 0.0;
        _absMotorTorqueIntegralAtLastLog = 0.0;
        _centerHitsAtLastDrivingLog = 0;
        _sideHitsAtLastDrivingLog = 0;
        _lastDrivingLogAcademyStep = 0;
    }

    public override void Initialize()
    {
        if (car == null)
            car = GetComponent<PrometeoCarController>();

        if (car != null)
        {
            rb = car.GetComponent<Rigidbody>();
            car.agentControlEnabled = true;
        }

        int windows = Mathf.Max(numWindows, 1);
        _windowSizeStep = Mathf.Max(totalTrainingStep / windows, 1);

        _centerLineWindowStats = new string[windows];
        _sideLineWindowStats = new string[windows];
        _lapWindowStats = new string[windows];
        _checkpointWindowStats = new string[windows];

        for (int i = 0; i < windows; i++)
        {
            int startK = (i * _windowSizeStep) / 1000;
            int endK = ((i + 1) * _windowSizeStep) / 1000;
            _centerLineWindowStats[i] = $"Car/CenterLineHit_{startK}k_{endK}k";
            _sideLineWindowStats[i] = $"Car/SideLineHit_{startK}k_{endK}k";
            _lapWindowStats[i] = $"Car/LapCompleted_{startK}k_{endK}k";
            _checkpointWindowStats[i] = $"Car/CheckpointPassed_{startK}k_{endK}k";
        }

        if (enableResidualLog)
        {
            System.IO.Directory.CreateDirectory(residualLogDir);
            string path = System.IO.Path.Combine(
                residualLogDir, $"residual_{GetInstanceID()}.csv");
            // FileShare.Read: 다른 프로세스(엑셀/에디터/인덱서 등)가 이 파일을
            // "읽기"로 여는 것을 허용한다. 기본 StreamWriter(path, false)는 공유를
            // 막아서, 파일을 열어보려는 순간 Lock violation(IOException)이 나고
            // 그로 인해 이후 로깅 로직 전체가 중단된다.
            var fs = new System.IO.FileStream(
                path,
                System.IO.FileMode.Create,
                System.IO.FileAccess.Write,
                System.IO.FileShare.Read);
            _logWriter = new System.IO.StreamWriter(fs);
            _logWriter.AutoFlush = true;
            // step = Academy.StepCount. DecisionRequester가 decision을 요청하는
            // 기준(AcademyStepCount % DecisionPeriod == DecisionStep)과 동일하므로
            // 분석 시 decision 경계 정렬에 이 컬럼을 사용한다.
            _logWriter.WriteLine("step,calls,episode,time,vx,vlat,yaw,steer,throttle");
            Debug.LogWarning(
                $"[CarAgent] Residual logging ENABLED → {path}. " +
                "학습 빌드라면 즉시 끌 것. " +
                "(주의: Play 중 이 CSV를 엑셀로 열면 여전히 쓰기가 막힐 수 있음. " +
                "확인은 Play 종료 후 또는 텍스트 에디터로 할 것.)");
        }

        RecordCumulativeStats();
    }

    public override void OnEpisodeBegin()
    {
        if (car == null || rb == null) return;

        if (spawnPoint != null)
        {
            car.transform.position = spawnPoint.position;
            car.transform.rotation = spawnPoint.rotation;
        }
        else
        {
            car.transform.localPosition = Vector3.zero;
            car.transform.localRotation = Quaternion.identity;
        }

        rb.velocity = Vector3.zero;
        rb.angularVelocity = Vector3.zero;

        car.ResetAgentActuators();

        idleSteps = 0;
        stepsSinceCheckpoint = 0;

        lastSteerAction = 0f;
        lastThrottleAction = 0f;
        lastAppliedThrottleDebug = 0f;

        expectedCheckpointIndex = 1;
        visitedCarCenters.Clear();

        lapStartTime = Time.time;

        _episodeId++;

        RecordCumulativeStats();
    }

    private void FixedUpdate()
    {
        if (car == null || rb == null || !Academy.IsInitialized)
            return;

        // FixedUpdate integrates simulated travel. Episode reset teleports the
        // car but sets velocity to 0; this does not add teleport displacement.
        double dt = Time.fixedDeltaTime;
        if (dt <= 0.0)
            return;

        float speedMps = rb.velocity.magnitude;
        if (float.IsNaN(speedMps) || float.IsInfinity(speedMps))
            return;

        _distanceTotalMeters += (double)speedMps * dt;
        _agentSecondsTotal += dt;

        // Commanded throttle is different from applied motor torque:
        // a positive throttle at the max-speed limit can result in zero torque.
        if (lastThrottleAction > 0f)
            _positiveThrottleSeconds += dt;

        float torque = car.LastAppliedMotorTorque;
        if (!float.IsNaN(torque) && !float.IsInfinity(torque))
        {
            if (torque > 0f)
                _positiveMotorTorqueSeconds += dt;
            _absMotorTorqueTimeIntegral += System.Math.Abs((double)torque) * dt;
        }

        // Once per shared Academy-step interval, regardless of the number
        // of cars in the scene. All counters use the same aggregate exposure.
        long academyStep = Academy.Instance.StepCount;
        int interval = Mathf.Max(1, drivingStatsIntervalAcademySteps);
        if (academyStep - _lastDrivingLogAcademyStep >= interval)
            PublishDrivingStats(academyStep);
    }

    private void PublishDrivingStats(long academyStep)
    {
        // The first publisher in a multi-agent scene writes the shared totals.
        // Publish only after enough distance has accumulated to avoid bogus
        // zero-risk rates caused by dividing by (near) zero exposure.
        double intervalDistance = _distanceTotalMeters - _distanceAtLastDrivingLog;
        double intervalAgentSeconds = _agentSecondsTotal - _agentSecondsAtLastDrivingLog;
        int intervalCenter = totalCenterLineHits - _centerHitsAtLastDrivingLog;
        int intervalSide = totalSideLineHits - _sideHitsAtLastDrivingLog;

        // 누적값(MostRecent): 사후 분석에서 임의 구간의 정확한 비율을 계산하는 기준.
        AddMostRecentStat("Driving/DistanceTotalKm", (float)(_distanceTotalMeters / 1000.0));
        AddMostRecentStat("Driving/AgentHoursTotal", (float)(_agentSecondsTotal / 3600.0));
        AddMostRecentStat("Driving/PositiveThrottleHoursTotal", (float)(_positiveThrottleSeconds / 3600.0));
        AddMostRecentStat("Driving/PositiveTorqueHoursTotal", (float)(_positiveMotorTorqueSeconds / 3600.0));

        // 구간값(Average): 한 summary 주기 안에 여러 번 기록되므로 MostRecent면
        // 마지막 구간만 남는다. Average로 summary 주기 내 구간들을 평균한다.
        if (intervalAgentSeconds > 0.0)
        {
            // Distance / elapsed agent-time == average speed magnitude.
            AddAverageStat("Driving/MeanSpeedKmH",
                (float)(3.6 * intervalDistance / intervalAgentSeconds));
            AddAverageStat("Driving/CommandedPositiveThrottleRate",
                (float)((_positiveThrottleSeconds - _positiveThrottleSecondsAtLastLog)
                    / intervalAgentSeconds));
            AddAverageStat("Driving/PositiveAppliedMotorTorqueRate",
                (float)((_positiveMotorTorqueSeconds - _positiveMotorTorqueSecondsAtLastLog)
                    / intervalAgentSeconds));
            AddAverageStat("Driving/MeanAbsAppliedMotorTorqueNm",
                (float)((_absMotorTorqueTimeIntegral - _absMotorTorqueIntegralAtLastLog)
                    / intervalAgentSeconds));
        }

        // 이동거리가 너무 짧은 구간은 1회 접촉만으로 비율이 폭증하므로 제외한다.
        // 논문용 비율은 누적 거리·누적 접촉으로 사후 계산하는 것을 기준으로 한다.
        if (intervalDistance >= minIntervalDistanceForRateMeters)
        {
            AddAverageStat("Safety/SideHitsPerKm",
                (float)(1000.0 * intervalSide / intervalDistance));
            AddAverageStat("Safety/CenterHitsPerKm",
                (float)(1000.0 * intervalCenter / intervalDistance));
        }
        if (_distanceTotalMeters >= 1.0)
        {
            AddMostRecentStat("Safety/SideHitsPerKmCumulative",
                (float)(1000.0 * totalSideLineHits / _distanceTotalMeters));
            AddMostRecentStat("Safety/CenterHitsPerKmCumulative",
                (float)(1000.0 * totalCenterLineHits / _distanceTotalMeters));
        }

        _distanceAtLastDrivingLog = _distanceTotalMeters;
        _agentSecondsAtLastDrivingLog = _agentSecondsTotal;
        _positiveThrottleSecondsAtLastLog = _positiveThrottleSeconds;
        _positiveMotorTorqueSecondsAtLastLog = _positiveMotorTorqueSeconds;
        _absMotorTorqueIntegralAtLastLog = _absMotorTorqueTimeIntegral;
        _centerHitsAtLastDrivingLog = totalCenterLineHits;
        _sideHitsAtLastDrivingLog = totalSideLineHits;
        _lastDrivingLogAcademyStep = academyStep;
    }

    private int GetCurrentTrainerStep()
    {
        // 전체 OnActionReceived 호출 수를 Decision Period로 나눠 trainer step에 맞춤.
        // Take Actions Between Decisions=true면 매 FixedUpdate마다 호출되지만
        // 경험 수집은 Decision Period마다 1번이라 그만큼 나눠야 함.
        int divisor = Mathf.Max(decisionPeriod, 1);
        return _totalActionCalls / divisor;
    }

    private int GetCurrentWindowIndex()
    {
        int step = GetCurrentTrainerStep();
        if (_windowSizeStep <= 0)
            return 0;

        int idx = step / _windowSizeStep;

        int lastIdx = (_centerLineWindowStats != null)
            ? _centerLineWindowStats.Length - 1
            : 0;

        return Mathf.Clamp(idx, 0, lastIdx);
    }

    private void AddAverageStat(string statName, float value)
    {
        Academy.Instance.StatsRecorder.Add(statName, value, StatAggregationMethod.Average);
    }

    private void AddMostRecentStat(string statName, float value)
    {
        Academy.Instance.StatsRecorder.Add(statName, value, StatAggregationMethod.MostRecent);
    }

    private void RecordCumulativeStats()
    {
        AddMostRecentStat("Car/CenterLineHitTotal", totalCenterLineHits);
        AddMostRecentStat("Car/SideLineHitTotal", totalSideLineHits);
        AddMostRecentStat("Car/LapCompletedTotal", totalLapCompleted);
        AddMostRecentStat("Car/CheckpointPassedTotal", totalCheckpointPassed);

        if (_centerLineWindowStats == null
            || _sideLineWindowStats == null
            || _lapWindowStats == null
            || _checkpointWindowStats == null)
            return;

        int w = GetCurrentWindowIndex();
        AddMostRecentStat(_centerLineWindowStats[w], totalCenterLineHits);
        AddMostRecentStat(_sideLineWindowStats[w], totalSideLineHits);
        AddMostRecentStat(_lapWindowStats[w], totalLapCompleted);
        AddMostRecentStat(_checkpointWindowStats[w], totalCheckpointPassed);
    }

    private void RegisterCenterLineHit()
    {
        totalCenterLineHits++;
        EvaluationManager.Instance?.ReportCenterLineEntry(this);
        RecordCumulativeStats();
    }

    private void RegisterSideLineHit()
    {
        totalSideLineHits++;
        EvaluationManager.Instance?.ReportSideLineEntry(this);
        RecordCumulativeStats();
    }

    private void RegisterLapCompleted(float lapTime)
    {
        totalLapCompleted++;
        AddAverageStat("Car/LapTime", lapTime);
        EvaluationManager.Instance?.ReportLapCompleted(this, lapTime);
        RecordCumulativeStats();
    }

    private void EndEpisodeWithLog(string reason)
    {
        RecordCumulativeStats();

        if (enableDebugLog)
            Debug.Log($"[CarAgent] EndEpisode: {reason}");

        EndEpisode();
    }

    
    public override void CollectObservations(VectorSensor sensor)
    {
        if (car == null || rb == null)
        {
            for (int i = 0; i < 5; i++)
                sensor.AddObservation(0f);

            return;
        }

        // 1. Vehicle state in local coordinates
        Vector3 localVelocity =
            car.transform.InverseTransformDirection(rb.velocity);

        float forwardVelocity = localVelocity.z;
        float lateralVelocity = localVelocity.x;
        float yawRate =
            Vector3.Dot(rb.angularVelocity, car.transform.up);

        // 2. Same normalization used during training
        float obsForward = Mathf.Clamp(
            forwardVelocity / VelocityScaleMps, -1f, 1f);

        float obsLateral = Mathf.Clamp(
            lateralVelocity / VelocityScaleMps, -1f, 1f);

        float obsYaw = Mathf.Clamp(
            yawRate / yawRateNorm, -1f, 1f);

        // 3. Original five-dimensional vector observation
        sensor.AddObservation(obsForward);
        sensor.AddObservation(obsLateral);
        sensor.AddObservation(obsYaw);
        sensor.AddObservation(lastSteerAction);
        sensor.AddObservation(lastThrottleAction);

        // 4. Optional observation capture for analysis
        // Does not change the agent's observations or actions.
        DecisionObservationCapture observationCapture =
            GetComponent<DecisionObservationCapture>();

        if (observationCapture != null &&
            observationCapture.isActiveAndEnabled &&
            observationCapture.captureEnabled)
        {
            observationCapture.Capture(
                _episodeId,
                forwardVelocity,
                lateralVelocity,
                yawRate,
                obsForward,
                obsLateral,
                obsYaw,
                lastSteerAction,
                lastThrottleAction,
                VelocityScaleMps,
                yawRateNorm
            );
        }
    }


    public override void OnActionReceived(ActionBuffers actions)
    {
        if (car == null || rb == null) return;

        // 모든 에이전트 공유 카운터. trainer step 환산용(GetCurrentTrainerStep 참고).
        _totalActionCalls++;

        float steer = Mathf.Clamp(actions.ContinuousActions[0], -1f, 1f);
        float throttle = Mathf.Clamp(actions.ContinuousActions[1], -1f, 1f);

        lastSteerAction = steer;

        car.SetSteeringNormalized(steer);

        car.SetThrottleNormalized(throttle);

        lastThrottleAction = throttle;
        lastAppliedThrottleDebug = car.LastAppliedThrottle;

        if (enableResidualLog && _logWriter != null)
        {
            // raw 물리량 (관측처럼 클램프하지 않음 → 포화 왜곡 없이 분석 가능)
            Vector3 lv = car.transform.InverseTransformDirection(rb.velocity);
            float yawRaw = Vector3.Dot(rb.angularVelocity, car.transform.up);

            bool wrote = false;
            try
            {
                _logWriter.WriteLine(
                    $"{Academy.Instance.StepCount},{_totalActionCalls},{_episodeId}," +
                    $"{Time.fixedTime:F4},{lv.z:F5},{lv.x:F5},{yawRaw:F5}," +
                    $"{steer:F5},{throttle:F5}");
                wrote = true;
            }
            catch (System.IO.IOException e)
            {
                // 파일이 다른 프로세스에 잠겨 flush가 실패한 경우 등.
                // 예외를 삼키지 않고 1회만 경고한다(매 프레임 콘솔 도배 방지).
                if (!_residualIOErrorWarned)
                {
                    _residualIOErrorWarned = true;
                    Debug.LogError(
                        "[CarAgent][ResidualLog] 파일 쓰기 실패(IOException): "
                        + e.Message
                        + " — 이 CSV를 다른 프로그램(엑셀 등)이 열고 있지 않은지 확인할 것. "
                        + "이후 이 경고는 반복 출력하지 않으나, 데이터에 누락 구간이 생겼을 수 있음.");
                }
            }

            // 쓰기에 성공한 행만 카운트한다(누락 행을 세면 approx decisions가 과대평가됨).
            if (wrote)
            {
                _residualRowCount++;

                // decisionPeriod로 나눈 값은 "phase 정렬 전" 대략치일 뿐이다.
                // 정확한 decision 수는 analyze_residual.py가 phase 탐색 후에만 안다.
                // 이건 어디까지나 "그만 돌려도 될 대략적인 시점"을 알리는 러프한 기준선.
                int approxDecisions = _residualRowCount / Mathf.Max(decisionPeriod, 1);

                if (_residualRowCount % residualLogProgressInterval == 0)
                {
                    Debug.Log(
                        $"[CarAgent][ResidualLog] rows={_residualRowCount}, "
                        + $"approx decisions={approxDecisions} / target={residualLogTargetDecisions}");
                }

                if (!_residualTargetReached && approxDecisions >= residualLogTargetDecisions)
                {
                    _residualTargetReached = true;
                    Debug.LogWarning(
                        $"[CarAgent][ResidualLog] 목표 도달: 대략 {approxDecisions} decision 수집됨. "
                        + "이제 멈춰도 됨. 단, 이건 러프한 기준선일 뿐 — "
                        + "정확한 충분성은 analyze_residual.py 실행 후 뜨는 "
                        + "bin별 샘플 수 경고로 최종 확인할 것 (특정 bin만 부족하면 "
                        + "더 돌려야 할 수 있음).");
                }
            }
        }

        float speedMag = rb.velocity.magnitude;

        float forwardSpeed = Vector3.Dot(rb.velocity, car.transform.forward);

        AddReward(timePenalty);

        if (forwardSpeed > 0.1f)
        {
            float normForward = Mathf.Clamp01(forwardSpeed / VelocityScaleMps);
            AddReward(forwardRewardScale * normForward);
        }

        if (speedMag < 0.2f)
        {
            AddReward(idlePenalty);
            idleSteps++;
        }
        else
        {
            idleSteps = 0;
        }

        if (idleSteps > maxIdleSteps)
        {
            AddReward(idleEndPenalty);
            EndEpisodeWithLog("IdleStepsExceeded");
            return;
        }

        stepsSinceCheckpoint++;
        if (stepsSinceCheckpoint > maxStepsBetweenCheckpoints)
        {
            EndEpisodeWithLog("CheckpointTimeout");
            return;
        }

        if (forwardSpeed < -0.1f)
        {
            float normBackward = Mathf.Clamp01(Mathf.Abs(forwardSpeed) / ReverseVelocityScaleMps);
            AddReward(backwardPenaltyScale * normBackward);
        }

        if (car.transform.position.y < -5f)
        {
            AddReward(fallPenalty);
            EndEpisodeWithLog("FellOffTrack");
            return;
        }
    }

    private void OnCollisionEnter(Collision collision)
    {
        // SideLine은 Non-Trigger이므로 여기(OnCollisionEnter)에서만 처리.
        if (collision.collider.CompareTag("SideLine"))
        {
            RegisterSideLineHit();
            AddReward(sideLinePenalty);
            EndEpisodeWithLog("SideLineCollision");
            return;
        }
    }

    private void OnTriggerEnter(Collider other)
    {
        if (other.CompareTag("CarCenter"))
        {
            RewardCarCenterOnce(other);
        }

        // 역주행 방지: RVCarCenter 밟으면 감점(에피소드 종료 없음).
        if (other.CompareTag("RVCarCenter"))
        {
            AddReward(reverseDirectionPenalty);
        }

        if (other.CompareTag("CenterLine"))
        {
            RegisterCenterLineHit();
            AddReward(centerLinePenalty);
        }

        int checkpointNumber = GetCheckpointNumberFromTag(other);

        if (checkpointNumber == 0)
            return;

        if (checkpointNumber == expectedCheckpointIndex)
        {
            AddReward(checkpointReward);
            idleSteps = 0;
            stepsSinceCheckpoint = 0;
            totalCheckpointPassed++;
            RecordCumulativeStats();

            if (enableDebugLog)
            {
                Debug.Log(
                    $"[CarAgent] Checkpoint {checkpointNumber}/{maxCheckpointIndex} passed. " +
                    $"CumulativeReward={GetCumulativeReward():F2}"
                );
            }

            expectedCheckpointIndex++;

            if (expectedCheckpointIndex > maxCheckpointIndex)
            {
                expectedCheckpointIndex = 1;

                float lapTime = Time.time - lapStartTime;
                lapStartTime = Time.time;

                AddReward(lapReward);
                RegisterLapCompleted(lapTime);

                if (enableDebugLog)
                {
                    Debug.Log(
                        $"[CarAgent] Lap completed. " +
                        $"LapTime={lapTime:F2}, " +
                        $"TotalLapCompleted={totalLapCompleted}, " +
                        $"CumulativeReward={GetCumulativeReward():F2}"
                    );
                }
            }

            return;
        }

        AddReward(wrongCheckpointPenalty);

        if (enableDebugLog)
        {
            Debug.Log(
                $"[CarAgent] Wrong checkpoint. " +
                $"Expected={expectedCheckpointIndex}, Got={checkpointNumber}, " +
                $"CumulativeReward={GetCumulativeReward():F2}"
            );
        }

        if (enableDebugLog)
            EndEpisodeWithLog($"WrongCheckpoint Expected={expectedCheckpointIndex} Got={checkpointNumber}");
        else
            EndEpisodeWithLog("WrongCheckpoint");

        return;
    }

    private void RewardCarCenterOnce(Collider other)
    {
        int id = other.GetInstanceID();

        if (visitedCarCenters.Contains(id))
            return;

        visitedCarCenters.Add(id);
        AddReward(carCenterReward);
    }

    private int GetCheckpointNumberFromTag(Collider other)
    {
        string tagName = other.tag;
        const string prefix = "Checkpoint";

        if (!tagName.StartsWith(prefix, System.StringComparison.Ordinal))
            return 0;

        if (!int.TryParse(tagName.Substring(prefix.Length), out int checkpointNumber))
            return 0;

        if (checkpointNumber < 1 || checkpointNumber > maxCheckpointIndex)
            return 0;

        return checkpointNumber;
    }

    private void CloseResidualLog()
    {
        if (_logWriter != null)
        {
            try
            {
                _logWriter.Close();
            }
            catch (System.IO.IOException e)
            {
                Debug.LogWarning(
                    "[CarAgent][ResidualLog] 파일 닫기 중 IOException: " + e.Message);
            }
            finally
            {
                _logWriter = null;
            }
        }
    }

    private void OnDestroy()
    {
        CloseResidualLog();
    }

    private void OnApplicationQuit()
    {
        CloseResidualLog();
    }

    public override void Heuristic(in ActionBuffers actionsOut)
    {
        var ca = actionsOut.ContinuousActions;
        ca[0] = Input.GetAxis("Horizontal");
        ca[1] = Input.GetAxis("Vertical");
    }
}