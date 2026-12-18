
using System;
using System.Globalization;
using System.IO;
using System.Text;
using Unity.MLAgents;
using Unity.MLAgents.Sensors;
using UnityEngine;

/// <summary>
/// Observation logger for same-observation policy comparison.
/// Attach to the same GameObject as CarAgent.
///
/// This component does not add observations to the ML-Agents policy.
/// It records camera images and the 5D vector from CollectObservations().
/// </summary>
public sealed class DecisionObservationCapture : MonoBehaviour
{
    [Header("Observation dataset (analysis builds only)")]
    [Tooltip("OFF for regular training and evaluation.")]
    public bool captureEnabled = false;

    [Tooltip("Example: V20_T1")]
    public string datasetId = "V20_T1";

    [Tooltip("Policy used to collect observations.")]
    public string rolloutPolicyId = "PPO_S001";

    [Min(1)]
    public int maxSamples = 30;

    [Min(1)]
    public int captureEveryNDecisions = 1;

    [Tooltip("Relative to Application.persistentDataPath.")]
    public string outputFolder = "PolicyObservationDatasets";

    private StreamWriter _csv;
    private Texture2D _texture;
    private CameraSensorComponent _sourceCameraSensor;

    private int _decisionsSeen;
    private int _samplesSaved;

    private string _sessionDirectory;
    private bool _errorReported;

    public void Capture(
        int episodeId,
        float forwardMps,
        float lateralMps,
        float yawRateRadS,
        float obsForward,
        float obsLateral,
        float obsYaw,
        float obsPreviousSteer,
        float obsPreviousThrottle,
        float velocityScaleMps,
        float yawRateNorm)
    {
        if (!captureEnabled ||
            !isActiveAndEnabled ||
            _errorReported)
        {
            return;
        }

        _decisionsSeen++;

        if ((_decisionsSeen - 1) %
            Mathf.Max(1, captureEveryNDecisions) != 0)
        {
            return;
        }

        if (_samplesSaved >= Mathf.Max(1, maxSamples))
        {
            return;
        }

        try
        {
            if (_csv == null)
            {
                InitializeCapture();
            }

            long academyStep = Academy.Instance.StepCount;

            string imageName = string.Format(
                CultureInfo.InvariantCulture,
                "ep{0:D5}_d{1:D7}_step{2:D10}.png",
                episodeId,
                _decisionsSeen,
                academyStep
            );

            string imageRelative = "images/" + imageName;

            string imageAbsolute = Path.Combine(
                _sessionDirectory,
                "images",
                imageName
            );

            // Capture using the same rendering method
            // employed by the ML-Agents CameraSensor.
            CameraSensor.ObservationToTexture(
                _sourceCameraSensor.Camera,
                _texture,
                _sourceCameraSensor.Width,
                _sourceCameraSensor.Height
            );

            byte[] png = _texture.EncodeToPNG();

            File.WriteAllBytes(imageAbsolute, png);

            Transform tr = transform;

            string[] columns =
            {
                imageRelative,

                episodeId.ToString(
                    CultureInfo.InvariantCulture),

                _decisionsSeen.ToString(
                    CultureInfo.InvariantCulture),

                academyStep.ToString(
                    CultureInfo.InvariantCulture),

                F(Time.fixedTime),

                F(tr.position.x),
                F(tr.position.y),
                F(tr.position.z),

                F(forwardMps),
                F(lateralMps),
                F(yawRateRadS),

                F(obsForward),
                F(obsLateral),
                F(obsYaw),
                F(obsPreviousSteer),
                F(obsPreviousThrottle),

                F(velocityScaleMps),
                F(yawRateNorm)
            };

            _csv.WriteLine(string.Join(",", columns));

            _samplesSaved++;

            if (_samplesSaved >= Mathf.Max(1, maxSamples))
            {
                Debug.LogWarning(
                    "[ObservationCapture] Finished: " +
                    _samplesSaved +
                    " observation pairs. Folder: " +
                    _sessionDirectory
                );

                captureEnabled = false;
                CloseFiles();
            }
        }
        catch (Exception ex)
        {
            if (!_errorReported)
            {
                Debug.LogError(
                    "[ObservationCapture] Capture disabled: " +
                    ex
                );
            }

            _errorReported = true;
            captureEnabled = false;

            CloseFiles();
        }
    }

    private void InitializeCapture()
    {
        CameraSensorComponent[] cameras =
            GetComponentsInChildren<CameraSensorComponent>(true);

        if (cameras.Length != 1 || cameras[0].Camera == null)
        {
            throw new InvalidOperationException(
                "Exactly one CameraSensorComponent is required. " +
                "Found: " + cameras.Length
            );
        }

        _sourceCameraSensor = cameras[0];

        if (_sourceCameraSensor.Width != 84 ||
            _sourceCameraSensor.Height != 84 ||
            !_sourceCameraSensor.Grayscale ||
            _sourceCameraSensor.ObservationStacks != 1)
        {
            throw new InvalidOperationException(
                "Expected 84x84 grayscale camera, " +
                "ObservationStacks=1."
            );
        }

        _texture = new Texture2D(
            _sourceCameraSensor.Width,
            _sourceCameraSensor.Height,
            TextureFormat.RGB24,
            false
        );

        string safeDataset = SafeName(datasetId);
        string safePolicy = SafeName(rolloutPolicyId);

        string sessionName =
            DateTime.Now.ToString(
                "yyyyMMdd_HHmmss",
                CultureInfo.InvariantCulture
            ) + "_" + GetInstanceID();

        // Find Unity project root automatically.
        // Works in Editor and in builds located inside the project.
        DirectoryInfo projectDir =
            new DirectoryInfo(Application.dataPath);

        while (projectDir != null &&
               !Directory.Exists(
                   Path.Combine(
                       projectDir.FullName,
                       "results",
                       "results_Train")))
        {
            projectDir = projectDir.Parent;
        }

        if (projectDir == null)
        {
            throw new DirectoryNotFoundException(
                "Cannot find project results/results_Train folder."
            );
        }

        // Dataset ID example: V20_T1
        string[] datasetParts = datasetId.Split('_');

        if (datasetParts.Length != 2 ||
            !System.Text.RegularExpressions.Regex.IsMatch(
                datasetParts[0], @"^V(20|40|60)$") ||
            !System.Text.RegularExpressions.Regex.IsMatch(
                datasetParts[1], @"^T[123]$"))
        {
            throw new ArgumentException(
                "Invalid Dataset ID. Expected V20_T1, V40_T2, etc."
            );
        }

        _sessionDirectory = Path.Combine(
            projectDir.FullName,
            "results",
            SafeName(outputFolder),
            datasetParts[0],
            datasetParts[1],
            "observations",
            SafeName(rolloutPolicyId),
            sessionName
        );

        Directory.CreateDirectory(
            Path.Combine(_sessionDirectory, "images")
        );

        var stream = new FileStream(
            Path.Combine(
                _sessionDirectory,
                "observations.csv"
            ),
            FileMode.CreateNew,
            FileAccess.Write,
            FileShare.Read
        );

        _csv = new StreamWriter(
            stream,
            new UTF8Encoding(false)
        );

        _csv.AutoFlush = true;

        _csv.WriteLine(
            "image,episode,decision,academy_step,fixed_time," +
            "pos_x,pos_y,pos_z," +
            "forward_mps,lateral_mps,yaw_rate_rad_s," +
            "obs_vx,obs_vy,obs_yaw," +
            "obs_prev_steer,obs_prev_throttle," +
            "velocity_scale_mps,yaw_rate_norm"
        );

        string metadata =
            "dataset_id=" + datasetId + "\n" +
            "rollout_policy_id=" + rolloutPolicyId + "\n" +
            "scene=" +
            UnityEngine.SceneManagement.SceneManager
                .GetActiveScene().name + "\n" +
            "sensor=" +
            _sourceCameraSensor.SensorName + "\n" +
            "camera_resolution=84x84\n" +
            "sensor_grayscale=true\n" +
            "stored_image=RGB PNG\n" +
            "grayscale_conversion=mean(R,G,B)/255\n" +
            "capture_at=CarAgent.CollectObservations\n" +
            "image_render=CameraSensor.ObservationToTexture\n" +
            "output_root=" +
            Path.Combine(
                projectDir.FullName,
                "results",
                SafeName(outputFolder)
            ) + "\n";

        File.WriteAllText(
            Path.Combine(
                _sessionDirectory,
                "metadata.txt"
            ),
            metadata,
            new UTF8Encoding(false)
        );

        Debug.Log(
            "[ObservationCapture] Saving observations to: " +
            _sessionDirectory
        );
    }

    private static string F(float value)
    {
        return value.ToString(
            "R",
            CultureInfo.InvariantCulture
        );
    }

    private static string SafeName(string value)
    {
        if (string.IsNullOrWhiteSpace(value))
        {
            return "unnamed";
        }

        foreach (char c in Path.GetInvalidFileNameChars())
        {
            value = value.Replace(c, '_');
        }

        return value
            .Replace('/', '_')
            .Replace('\\', '_')
            .Replace(',', '_')
            .Trim();
    }

    private void CloseFiles()
    {
        if (_csv != null)
        {
            _csv.Flush();
            _csv.Dispose();
            _csv = null;
        }
    }

    private void OnDisable()
    {
        CloseFiles();

        if (_texture != null)
        {
            Destroy(_texture);
            _texture = null;
        }
    }

    private void OnDestroy()
    {
        CloseFiles();
    }
    private void Awake()
{
    string[] args = Environment.GetCommandLineArgs();

    for (int i = 0; i < args.Length; i++)
    {
        if (i + 1 >= args.Length)
            break;

        switch (args[i])
        {
            case "-datasetId":
                datasetId = args[++i];
                break;

            case "-rolloutPolicyId":
                rolloutPolicyId = args[++i];
                break;

            case "-maxSamples":
                if (int.TryParse(args[++i], out int count)
                    && count > 0)
                {
                    maxSamples = count;
                }
                else
                {
                    Debug.LogError(
                        "[ObservationCapture] Invalid maxSamples");
                    captureEnabled = false;
                }
                break;
        }
    }

    Debug.Log(
        "[ObservationCapture] Dataset=" + datasetId +
        ", Policy=" + rolloutPolicyId +
        ", MaxSamples=" + maxSamples
    );
}

}
