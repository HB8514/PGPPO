
"""
Automated Policy Observation Collection

Unity ML-Agents release_22
PPO / PGPPO / Uniform

- 9 environments
- 10 representative seeds
- 3 policies
- 2,000 observations per run
- 5 parallel Unity workers
- Deterministic ONNX inference
"""

import argparse
import csv
import hashlib
import json
import sys
import threading

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import onnxruntime as ort

from mlagents_envs.environment import UnityEnvironment
from mlagents_envs.base_env import ActionTuple
from mlagents_envs.side_channel.stats_side_channel import StatsSideChannel

# ==========================================
# EXPERIMENT SETTINGS
# ==========================================

SEEDS = (
    1, 6, 11, 16, 21,
    26, 31, 36, 41, 46
)

VELOCITIES = (20, 40, 60)
TRACKS = (1, 2, 3)

METHODS = ("PPO", "PGPPO", "UNIFORM")

UNIFORM_LAMBDA = {
    (20, 1): "001",
    (20, 2): "001",
    (20, 3): "001",
    (40, 1): "001",
    (40, 2): "01",
    (40, 3): "001",
    (60, 1): "001",
    (60, 2): "01",
    (60, 3): "01",
}


# ==========================================
# JOB DEFINITION
# ==========================================

@dataclass(frozen=True)
class Job:

    v: int
    t: int
    method: str
    seed: int

    @property
    def dataset(self):
        return f"V{self.v}_T{self.t}"

    @property
    def policy(self):
        return f"{self.method}_S{self.seed:03d}"

    @property
    def condition(self):

        base = self.dataset

        if self.method == "PPO":
            return f"{base}_PPO"

        if self.method == "PGPPO":
            return f"{base}_G05_L1_PIPPO"

        lam = UNIFORM_LAMBDA[(self.v, self.t)]

        return f"{base}_UNIFORM_L{lam}"


# ==========================================
# UNITY BUILD DISCOVERY
# ==========================================

def find_build(root: Path, job: Job) -> Path:

    build_dir = (
        root
        / "Builds"
        / "Build_policy_observation"
        / f"V{job.v}_Track{job.t}"
    )

    if not build_dir.is_dir():
        raise FileNotFoundError(
            f"Build directory missing: {build_dir}"
        )

    exes = [
        p for p in build_dir.glob("*.exe")
        if "crashhandler" not in p.name.lower()
    ]

    if len(exes) != 1:
        raise RuntimeError(
            f"Expected one Unity EXE in {build_dir}, "
            f"found {len(exes)}"
        )

    exe = exes[0]

    data_dir = build_dir / (exe.stem + "_Data")

    if not data_dir.is_dir():
        raise FileNotFoundError(
            f"Unity Data directory missing: {data_dir}"
        )

    return exe


# ==========================================
# ONNX MODEL DISCOVERY
# ==========================================

def find_model(root: Path, job: Job) -> Path:

    relative = (
        Path(f"V{job.v}")
        / f"T{job.t}"
        / job.condition
        / f"S{job.seed:03d}"
        / "CarBrain.onnx"
    )

    bases = [
        root / "results"
        / "results_policy_observation" / "models",

        root / "results" / "results_Train",

        root / "results" / "results_Uniform",
    ]

    paths = [
        base / relative
        for base in bases
        if (base / relative).is_file()
    ]

    # Alternative PGPPO directory naming
    if not paths and job.method == "PGPPO":

        alt_condition = job.condition.replace(
            "_PIPPO", "_PGPPO"
        )

        alt_relative = (
            Path(f"V{job.v}")
            / f"T{job.t}"
            / alt_condition
            / f"S{job.seed:03d}"
            / "CarBrain.onnx"
        )

        paths = [
            base / alt_relative
            for base in bases
            if (base / alt_relative).is_file()
        ]

    if not paths:
        raise FileNotFoundError(
            f"ONNX not found: "
            f"{job.dataset} / {job.policy}"
        )

    return paths[0]


# ==========================================
# OUTPUT DIRECTORY
# ==========================================

def output_parent(root: Path, job: Job) -> Path:

    return (
        root
        / "results"
        / "results_policy_observation"
        / f"V{job.v}"
        / f"T{job.t}"
        / "observations"
        / job.policy
    )


# ==========================================
# UTILITY FUNCTIONS
# ==========================================

def file_count(csv_path: Path):

    if not csv_path.is_file():
        return 0

    with csv_path.open(
        "r",
        encoding="utf-8-sig",
        newline=""
    ) as f:

        return max(
            0,
            sum(1 for _ in f) - 1
        )


def sha256_file(path: Path):

    digest = hashlib.sha256()

    with path.open("rb") as f:

        for chunk in iter(
            lambda: f.read(1024 * 1024),
            b""
        ):
            digest.update(chunk)

    return digest.hexdigest()


# ==========================================
# COMPLETED JOB CHECK
# ==========================================

def find_complete(
    parent: Path,
    samples: int,
    model_hash: str
):

    if not parent.is_dir():
        return None

    for folder in sorted(
        parent.iterdir(),
        reverse=True
    ):

        if not folder.is_dir():
            continue

        csv_path = folder / "observations.csv"
        manifest = folder / "policy_inference.json"

        if not manifest.is_file():
            continue

        try:
            metadata = json.loads(
                manifest.read_text(
                    encoding="utf-8"
                )
            )
        except (ValueError, OSError):
            continue

        if metadata.get("model_sha256") != model_hash:
            continue

        if metadata.get("samples") != samples:
            continue

        if file_count(csv_path) != samples:
            continue

        images_dir = folder / "images"

        if not images_dir.is_dir():
            continue

        image_count = len(
            list(images_dir.glob("*.png"))
        )

        if image_count == samples:
            return folder

    return None


# ==========================================
# ONNX INFERENCE
# ==========================================



def infer_onnx(session, observations):

    camera = None
    vector = None

    for item in observations:

        arr = np.asarray(
            item,
            dtype=np.float32
        )

        # Camera Observation
        if arr.ndim == 4:

            # NCHW: [batch, 1, 84, 84]
            # Unity ML-Agents already returns this format.
            if arr.shape[1:] == (1, 84, 84):
                camera = np.ascontiguousarray(arr)

            # NHWC: [batch, 84, 84, 1]
            elif arr.shape[1:] == (84, 84, 1):
                camera = np.ascontiguousarray(
                    arr.transpose(0, 3, 1, 2)
                )

        # Vector Observation
        elif arr.ndim == 2 and arr.shape[1] == 5:
            vector = np.ascontiguousarray(arr)

    if camera is None or vector is None:

        shapes = [
            np.asarray(x).shape
            for x in observations
        ]

        raise ValueError(
            f"Unexpected observations: {shapes}"
        )

    if camera.shape[0] != vector.shape[0]:
        raise ValueError(
            "Camera and Vector batch sizes do not match"
        )

    if not np.isfinite(camera).all():
        raise ValueError("Invalid camera observations")

    if not np.isfinite(vector).all():
        raise ValueError("Invalid vector observations")

    # Deterministic ONNX policy inference
    actions = session.run(
        ["deterministic_continuous_actions"],
        {
            "obs_0": camera,
            "obs_1": vector
        }
    )[0]

    expected_shape = (vector.shape[0], 2)

    if actions.shape != expected_shape:
        raise ValueError(
            f"Invalid action shape: {actions.shape}"
        )

    if not np.isfinite(actions).all():
        raise ValueError("Non-finite action detected")

    # Steering and Throttle
    return np.clip(
        actions,
        -1.0,
        1.0
    ).astype(np.float32)



# ==========================================
# SINGLE COLLECTION RUN
# ==========================================

def run_one(
    root: Path,
    job: Job,
    build: Path,
    model: Path,
    samples: int,
    worker: int,
    base_port: int,
    max_steps: int,
    force: bool
):

    parent = output_parent(root, job)

    model_hash = sha256_file(model)

    # Skip an already completed job
    if not force:

        complete = find_complete(
            parent,
            samples,
            model_hash
        )

        if complete is not None:

            print(
                f"[SKIP] {job.dataset} "
                f"{job.policy}: {complete}",
                flush=True
            )

            return "SKIP"

    if parent.is_dir():

        before = {
            p.name
            for p in parent.iterdir()
            if p.is_dir()
        }

    else:
        before = set()

    # ONNX Runtime configuration
    options = ort.SessionOptions()

    options.intra_op_num_threads = 1
    options.inter_op_num_threads = 1

    session = ort.InferenceSession(
        str(model),
        sess_options=options,
        providers=["CPUExecutionProvider"]
    )

    # Unity command-line arguments
    unity_args = [
        "-datasetId", job.dataset,
        "-rolloutPolicyId", job.policy,
        "-maxSamples", str(samples),
        "-screen-width", "320",
        "-screen-height", "240",
    ]

    env = None

    print(
        f"[START W{worker}] "
        f"{job.dataset} {job.policy}",
        flush=True
    )

    try:
        stats_channel = StatsSideChannel()

        env = UnityEnvironment(
            file_name=str(build),
            worker_id=worker,
            base_port=base_port,
            timeout_wait=120,
            no_graphics=False,
            additional_args=unity_args,
            side_channels=[stats_channel],
            seed=job.seed,
        )

        env.reset()

        behavior_names = list(
            env.behavior_specs.keys()
        )

        matches = [
            n for n in behavior_names
            if n.split("?")[0] == "CarBrain"
        ]

        if len(matches) != 1:
            raise RuntimeError(
                f"CarBrain behavior not found: "
                f"{behavior_names}"
            )

        behavior_name = matches[0]

        spec = env.behavior_specs[behavior_name]

        if spec.action_spec.continuous_size != 2:
            raise RuntimeError(
                "Expected 2 continuous actions"
            )

        first_data = False

        for step in range(max_steps):

            decision_steps, terminal_steps = (
                env.get_steps(behavior_name)
            )

            # Inference only for agents requesting decisions
            if len(decision_steps) > 0:

                actions = infer_onnx(
                    session,
                    decision_steps.obs
                )

                env.set_actions(
                    behavior_name,
                    ActionTuple(
                        continuous=actions
                    )
                )

            env.step()
            # Prevent unused Unity stats from accumulating in memory.
            if step % 100 == 0:
                stats_channel.get_and_reset_stats()
            # Check Unity observation files periodically
            if step % 25 == 0:

                if parent.is_dir():

                    sessions = [
                        p for p in parent.iterdir()
                        if p.is_dir()
                        and p.name not in before
                    ]

                else:
                    sessions = []

                if len(sessions) > 1:
                    raise RuntimeError(
                        "Multiple new observation sessions"
                    )

                if sessions:

                    first_data = True

                    dataset_folder = sessions[0]

                    csv_path = (
                        dataset_folder
                        / "observations.csv"
                    )

                    count = file_count(csv_path)

                    if count >= samples:

                        image_dir = (
                            dataset_folder / "images"
                        )

                        image_count = len(
                            list(image_dir.glob("*.png"))
                        )

                        if (
                            count != samples
                            or image_count != samples
                        ):
                            raise RuntimeError(
                                "CSV / PNG count mismatch: "
                                f"{count} / {image_count}"
                            )

                        provenance = {
                            "dataset": job.dataset,
                            "policy": job.policy,
                            "model_path": str(model),
                            "model_sha256": model_hash,
                            "unity_exe": str(build),
                            "action_output":
                                "deterministic_continuous_actions",
                            "samples": samples,
                            "worker_id": worker,
                            "base_port": base_port,
                        }

                        output_json = (
                            dataset_folder
                            / "policy_inference.json"
                        )

                        output_json.write_text(
                            json.dumps(
                                provenance,
                                indent=2,
                                ensure_ascii=False
                            ),
                            encoding="utf-8"
                        )

                        print(
                            f"[DONE W{worker}] "
                            f"{job.dataset} "
                            f"{job.policy}: "
                            f"{count} samples",
                            flush=True
                        )

                        return "DONE"

            if step == 150 and not first_data:
                raise RuntimeError(
                    "No observation session created. "
                    "Check Capture Enabled and Unity Build."
                )

        raise TimeoutError(
            f"Exceeded {max_steps} steps "
            f"before collecting {samples} samples"
        )

    finally:

        if env is not None:
            env.close()


# ==========================================
# GENERATE EXPERIMENT JOBS
# ==========================================

def make_jobs():

    return [
        Job(v, t, method, seed)

        for v in VELOCITIES
        for t in TRACKS
        for method in METHODS
        for seed in SEEDS
    ]


# ==========================================
# MAIN
# ==========================================

def main():

    parser = argparse.ArgumentParser(
        description="Automated Policy Observation Collection"
    )

    parser.add_argument(
        "--root",
        type=Path,
        required=True
    )

    parser.add_argument(
        "--workers",
        type=int,
        default=1
    )

    parser.add_argument(
        "--samples",
        type=int,
        default=2000
    )

    parser.add_argument(
        "--smoke",
        action="store_true"
    )

    parser.add_argument(
        "--pilot-five",
        action="store_true"
    )

    parser.add_argument(
        "--force",
        action="store_true"
    )

    parser.add_argument(
        "--base-port",
        type=int,
        default=6200
    )

    parser.add_argument(
        "--max-steps",
        type=int,
        default=50000
    )

    parser.add_argument(
        "--pilot-methods",
        action="store_true"
    )

    parser.add_argument(
        "--pilot-builds",
        action="store_true"
    )

    args = parser.parse_args()

    root = args.root.resolve()

    if not (
        root / "results" / "results_Train"
    ).is_dir():

        parser.error(
            "Project root must contain results/results_Train"
        )

    if not 1 <= args.workers <= 5:
        parser.error(
            "--workers must be between 1 and 5"
        )

    if args.samples < 1:
        parser.error(
            "--samples must be positive"
        )

    if sum([
        args.smoke,
        args.pilot_five,
        args.pilot_methods,
        args.pilot_builds
    ]) > 1:
        parser.error(
            "Choose only one pilot/test option"
        )



    # Select experiment jobs
    if args.smoke:
        jobs = [
            Job(20, 1, "PPO", 1)
        ]

    elif args.pilot_five:
        jobs = [
            Job(20, 1, "PPO", seed)
            for seed in SEEDS[:5]
        ]

    elif args.pilot_methods:
        jobs = [
            Job(20, 1, method, 1)
            for method in METHODS
        ]

    elif args.pilot_builds:
        jobs = [
            Job(v, t, "PGPPO", 1)
            for v in VELOCITIES
            for t in TRACKS
        ]

    else:
        jobs = make_jobs()

    # Precheck all files


   
    # Precheck all files
    specs = [
        (
            job,
            find_build(root, job),
            find_model(root, job)
        )
        for job in jobs
    ]

    print(
        f"PRECHECK PASSED: "
        f"jobs={len(specs)}, "
        f"samples/job={args.samples}, "
        f"workers={args.workers}",
        flush=True
    )

    stop_event = threading.Event()

    # Dedicated worker with unique Unity port
    def worker_loop(slot):

        results = []

        assigned = specs[
            slot::args.workers
        ]

        for job, build, model in assigned:

            if stop_event.is_set():
                break

            try:

                result = run_one(
                    root=root,
                    job=job,
                    build=build,
                    model=model,
                    samples=args.samples,
                    worker=slot,
                    base_port=args.base_port,
                    max_steps=args.max_steps,
                    force=args.force
                )

                results.append(
                    (job, result, "")
                )

            except Exception as exc:

                print(
                    f"[FAILED W{slot}] "
                    f"{job.dataset} "
                    f"{job.policy}: {exc}",
                    flush=True
                )

                results.append(
                    (job, "FAILED", str(exc))
                )

                stop_event.set()

        return results

    # Run parallel Unity workers
    with ThreadPoolExecutor(
        max_workers=args.workers
    ) as executor:

        futures = [
            executor.submit(worker_loop, slot)
            for slot in range(args.workers)
        ]

        all_results = [
            item
            for future in futures
            for item in future.result()
        ]

    # Save collection status
    output = (
        root
        / "results"
        / "results_policy_observation"
        / "collection_status.csv"
    )

    output.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with output.open(
        "w",
        newline="",
        encoding="utf-8-sig"
    ) as f:

        writer = csv.writer(f)

        writer.writerow([
            "dataset",
            "policy",
            "status",
            "error",
        ])

        for job, status, error in all_results:

            writer.writerow([
                job.dataset,
                job.policy,
                status,
                error,
            ])

    failed = sum(
        status == "FAILED"
        for _, status, _ in all_results
    )

    print(
        f"FINISHED: "
        f"{len(all_results) - failed} successful/skipped; "
        f"{failed} failed. "
        f"Status: {output}",
        flush=True
    )

    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
