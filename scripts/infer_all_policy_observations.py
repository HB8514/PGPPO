
import argparse
import csv
import hashlib
import json
import shutil
from pathlib import Path

import numpy as np
import onnxruntime as ort
from PIL import Image
from numpy.lib.format import open_memmap

SEEDS = tuple(range(1, 51))
COLLECTOR_SEEDS = (1, 6, 11, 16, 21, 26, 31, 36, 41, 46)
METHODS = ("PPO", "PGPPO", "UNIFORM")

UNIFORM_LAMBDA = {
    (20, 1): "001", (20, 2): "001", (20, 3): "001",
    (40, 1): "001", (40, 2): "01",  (40, 3): "001",
    (60, 1): "001", (60, 2): "01",  (60, 3): "01",
}

VECTOR_COLUMNS = (
    "obs_vx", "obs_vy", "obs_yaw",
    "obs_prev_steer", "obs_prev_throttle"
)


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for part in iter(lambda: f.read(1024 * 1024), b""):
            h.update(part)
    return h.hexdigest()


def model_for(model_root, v, t, method, seed):
    base = f"V{v}_T{t}"

    if method == "PPO":
        names = [f"{base}_PPO"]
    elif method == "PGPPO":
        names = [
            f"{base}_G05_L1_PIPPO",
            f"{base}_G05_L1_PGPPO"
        ]
    else:
        names = [
            f"{base}_UNIFORM_L{UNIFORM_LAMBDA[(v, t)]}"
        ]

    found = [
        model_root / f"V{v}" / f"T{t}" /
        name / f"S{seed:03d}" / "CarBrain.onnx"
        for name in names
    ]

    found = [p for p in found if p.is_file()]

    if len(found) != 1:
        raise RuntimeError(
            f"Model must be unique: {base} "
            f"{method} S{seed:03d}: {found}"
        )

    return found[0]


def sessions_for(data_root, v, t, method, seed):
    parent = (
        data_root / f"V{v}" / f"T{t}" /
        "observations" / f"{method}_S{seed:03d}"
    )

    if not parent.is_dir():
        raise FileNotFoundError(
            f"Missing collection folder: {parent}"
        )

    valid = []

    for manifest_path in sorted(
        parent.glob("*/policy_inference.json"),
        reverse=True
    ):
        folder = manifest_path.parent

        manifest = json.loads(
            manifest_path.read_text(encoding="utf-8")
        )

        if (
            manifest.get("dataset") != f"V{v}_T{t}"
            or manifest.get("policy") != f"{method}_S{seed:03d}"
            or manifest.get("samples") != 2000
        ):
            continue

        csv_path = folder / "observations.csv"

        if not csv_path.is_file():
            continue

        with csv_path.open(
            newline="", encoding="utf-8-sig"
        ) as f:
            rows = list(csv.DictReader(f))

        if len(rows) != 2000:
            continue

        if not (folder / "images").is_dir():
            continue

        valid.append((folder, rows))

    if not valid:
        raise RuntimeError(
            f"No complete 2000-sample collection: {parent}"
        )

    return valid[0]


def build_observation_cache(
    data_root, v, t, cache_dir, pilot=False
):
    selected = []

    for method in METHODS:
        for seed in COLLECTOR_SEEDS:
            folder, rows = sessions_for(
                data_root, v, t, method, seed
            )
            selected.append((method, seed, folder, rows))

    if pilot:
        first = selected[0]
        selected = [
            (first[0], first[1], first[2], first[3][:100])
        ]

    total = sum(len(x[3]) for x in selected)

    assert total == (100 if pilot else 60000)

    cache_dir.mkdir(parents=True, exist_ok=True)

    camera_path = cache_dir / "camera_float32.npy"
    vector_path = cache_dir / "vector_float32.npy"
    index_path = cache_dir / "observation_index.csv"
    complete_path = cache_dir / "cache_complete.json"

    identity = [
        f"{folder.resolve()}:{len(rows)}"
        for _, _, folder, rows in selected
    ]

    if all(p.exists() for p in [
        camera_path, vector_path,
        index_path, complete_path
    ]):
        meta = json.loads(
            complete_path.read_text(encoding="utf-8")
        )

        if (
            meta.get("sessions") == identity
            and meta.get("count") == total
        ):
            print(
                f"[CACHE] Reusing {total} observations "
                f"for V{v}_T{t}",
                flush=True
            )
            return (
                camera_path, vector_path, index_path, total
            )

    free = shutil.disk_usage(cache_dir).free
    required = total * 84 * 84 * 4 + 200_000_000

    if free < required:
        raise RuntimeError(
            "Insufficient free disk space for cache"
        )

    for p in [
        complete_path, camera_path,
        vector_path, index_path
    ]:
        if p.exists():
            p.unlink()

    camera = open_memmap(
        camera_path,
        mode="w+",
        dtype="float32",
        shape=(total, 1, 84, 84)
    )

    vector = open_memmap(
        vector_path,
        mode="w+",
        dtype="float32",
        shape=(total, 5)
    )

    offset = 0

    with index_path.open(
        "w", encoding="utf-8-sig", newline=""
    ) as f:
        writer = csv.writer(f)

        writer.writerow([
            "obs_index", "source_policy", "source_seed",
            "session", "image", "episode", "decision",
            "academy_step", "fixed_time", "forward_mps",
            "lateral_mps", "yaw_rate_rad_s",
            "pos_x", "pos_y", "pos_z",
            *VECTOR_COLUMNS
        ])

        for method, seed, folder, rows in selected:
            for row in rows:
                path = folder / row["image"]

                if not path.is_file():
                    raise FileNotFoundError(path)

                with Image.open(path) as im:
                    rgb = np.asarray(
                        im.convert("RGB"),
                        dtype=np.float32
                    )

                if rgb.shape != (84, 84, 3):
                    raise ValueError(
                        f"Invalid image: {path}"
                    )

                camera[offset, 0] = (
                    rgb.mean(axis=2) / 255.0
                )

                vector[offset] = [
                    float(row[k])
                    for k in VECTOR_COLUMNS
                ]

                if (
                    not np.isfinite(camera[offset]).all()
                    or not np.isfinite(vector[offset]).all()
                ):
                    raise ValueError(
                        f"Invalid observation: {path}"
                    )

                fields = [
                    "episode", "decision", "academy_step",
                    "fixed_time", "forward_mps",
                    "lateral_mps", "yaw_rate_rad_s",
                    "pos_x", "pos_y", "pos_z"
                ]

                writer.writerow([
                    offset, method, seed, folder.name,
                    str(path.resolve()),
                    *(row.get(k, "") for k in fields),
                    *(row[k] for k in VECTOR_COLUMNS)
                ])

                offset += 1

            print(
                f"[CACHE] V{v}_T{t} "
                f"{method}_S{seed:03d}: "
                f"{offset}/{total}",
                flush=True
            )

    camera.flush()
    vector.flush()
    del camera, vector

    complete_path.write_text(
        json.dumps({
            "count": total,
            "sessions": identity
        }, indent=2),
        encoding="utf-8"
    )

    return camera_path, vector_path, index_path, total


def evaluate_model(
    model_path, camera, vector, out_dir,
    method, seed, batch, env_name,
    index_path, index_hash, force
):
    out_dir.mkdir(parents=True, exist_ok=True)

    output_path = out_dir / "actions_applied.npy"
    raw_path = out_dir / "actions_raw.npy"
    info_path = out_dir / "inference_metadata.json"

    model_hash = digest(model_path)
    total = camera.shape[0]

    if (
        not force
        and info_path.is_file()
        and output_path.is_file()
        and raw_path.is_file()
    ):
        info = json.loads(
            info_path.read_text(encoding="utf-8")
        )

        if (
            info.get("model_sha256") == model_hash
            and info.get("observations") == total
            and info.get("observation_index") == str(index_path)
            and info.get("observation_index_sha256")
                == index_hash
        ):
            print(
                f"[SKIP] {env_name} "
                f"{method} S{seed:03d}",
                flush=True
            )
            return info

    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    options.inter_op_num_threads = 1

    session = ort.InferenceSession(
        str(model_path),
        sess_options=options,
        providers=["CPUExecutionProvider"]
    )

    inputs = {
        x.name: x.shape
        for x in session.get_inputs()
    }

    if set(inputs) != {"obs_0", "obs_1"}:
        raise RuntimeError(
            f"Unexpected ONNX inputs: {inputs}"
        )

    output_names = [
        x.name for x in session.get_outputs()
    ]

    if "deterministic_continuous_actions" not in output_names:
        raise RuntimeError(
            "Deterministic action output missing"
        )

    temp_raw = raw_path.with_suffix(".partial.npy")
    temp_applied = output_path.with_suffix(".partial.npy")

    for p in (temp_raw, temp_applied):
        if p.exists():
            p.unlink()

    raw = open_memmap(
        temp_raw, mode="w+",
        dtype="float32", shape=(total, 2)
    )

    applied = open_memmap(
        temp_applied, mode="w+",
        dtype="float32", shape=(total, 2)
    )

    for i in range(0, total, batch):
        j = min(i + batch, total)

        x = np.asarray(
            camera[i:j], dtype=np.float32
        )

        s = np.asarray(
            vector[i:j], dtype=np.float32
        )

        result = session.run(
            ["deterministic_continuous_actions"],
            {
                "obs_0": x,
                "obs_1": s
            }
        )[0]

        if (
            result.shape != (j - i, 2)
            or not np.isfinite(result).all()
        ):
            raise RuntimeError(
                f"Invalid actions: {i}:{j}"
            )

        raw[i:j] = result
        applied[i:j] = np.clip(
            result, -1.0, 1.0
        )

    raw.flush()
    applied.flush()

    mean_steer, mean_throttle = (
        applied.mean(axis=0).tolist()
    )

    clip_fraction = float(
        np.mean(np.abs(raw) > 1.0)
    )

    del raw, applied, session

    temp_raw.replace(raw_path)
    temp_applied.replace(output_path)

    info = {
        "environment": env_name,
        "method": method,
        "seed": seed,
        "model_path": str(model_path),
        "model_sha256": model_hash,
        "observations": total,
        "observation_index": str(index_path),
        "observation_index_sha256": index_hash,
        "outputs": {
            "raw": str(raw_path),
            "applied": str(output_path)
        },
        "action_output":
            "deterministic_continuous_actions",
        "mean_steering": mean_steer,
        "mean_throttle": mean_throttle,
        "fraction_raw_action_components_outside_minus1_plus1":
            clip_fraction
    }

    info_path.write_text(
        json.dumps(
            info, indent=2, ensure_ascii=False
        ),
        encoding="utf-8"
    )

    print(
        f"[DONE] {env_name} "
        f"{method} S{seed:03d} "
        f"{total} obs",
        flush=True
    )

    return info


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--root", type=Path, required=True
    )

    parser.add_argument(
        "--env", default="all"
    )

    parser.add_argument(
        "--batch", type=int, default=128
    )

    parser.add_argument(
        "--pilot", action="store_true"
    )

    parser.add_argument(
        "--force", action="store_true"
    )

    parser.add_argument(
        "--keep-cache", action="store_true"
    )

    args = parser.parse_args()

    if args.batch < 1:
        parser.error("--batch must be positive")

    root = args.root.resolve()

    data_root = (
        root / "results" /
        "results_policy_observation"
    )

    model_root = data_root / "models"

    if not model_root.is_dir():
        parser.error(
            f"Missing model directory: {model_root}"
        )

    valid_envs = {
        f"V{v}_T{t}": (v, t)
        for v in (20, 40, 60)
        for t in (1, 2, 3)
    }

    if args.env == "all":
        envs = list(valid_envs.values())
    elif args.env in valid_envs:
        envs = [valid_envs[args.env]]
    else:
        parser.error("Invalid --env")

    if args.pilot:
        envs = envs[:1]

    results_root = (
        data_root /
        ("inference_pilot" if args.pilot else "inference")
    )

    for v, t in envs:
        env_name = f"V{v}_T{t}"

        selected_seeds = (
            (1,) if args.pilot else SEEDS
        )

        model_jobs = [
            (
                method,
                seed,
                model_for(
                    model_root, v, t, method, seed
                )
            )
            for method in METHODS
            for seed in selected_seeds
        ]

        cache_root = (
            "_offline_cache_pilot"
            if args.pilot else "_offline_cache"
        )

        cache_dir = (
            data_root / cache_root / env_name
        )

        cam_path, vec_path, index_path, total = (
            build_observation_cache(
                data_root, v, t,
                cache_dir, pilot=args.pilot
            )
        )

        env_out = (
            results_root / f"V{v}" / f"T{t}"
        )

        env_out.mkdir(
            parents=True, exist_ok=True
        )

        permanent_index = (
            env_out / "observation_index.csv"
        )

        shutil.copy2(index_path, permanent_index)

        index_hash = digest(permanent_index)

        camera = np.load(
            cam_path, mmap_mode="r"
        )

        vector = np.load(
            vec_path, mmap_mode="r"
        )

        records = []

        for method, seed, path in model_jobs:
            out = (
                env_out / method / f"S{seed:03d}"
            )

            info = evaluate_model(
                path, camera, vector, out,
                method, seed, args.batch,
                env_name, permanent_index,
                index_hash, args.force
            )

            records.append(info)

        summary = env_out / "model_summary.csv"

        with summary.open(
            "w", newline="", encoding="utf-8-sig"
        ) as f:
            writer = csv.DictWriter(
                f,
                fieldnames=[
                    "environment",
                    "method",
                    "seed",
                    "observations",
                    "mean_steering",
                    "mean_throttle",
                    "model_sha256"
                ]
            )

            writer.writeheader()

            for info in records:
                writer.writerow({
                    key: info[key]
                    for key in writer.fieldnames
                })

        del camera, vector

        if not args.keep_cache:
            shutil.rmtree(cache_dir)

        print(
            f"[ENV DONE] {env_name}: "
            f"{len(records)} models / "
            f"{total} observations",
            flush=True
        )

    print(
        "ALL REQUESTED INFERENCE JOBS COMPLETE",
        flush=True
    )


if __name__ == "__main__":
    main()
