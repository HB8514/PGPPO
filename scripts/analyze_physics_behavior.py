
# -*- coding: utf-8 -*-
"""
PGPPO offline physics behavior analysis.

Uses existing observation_index.csv and actions_applied.npy.
Does not retrain models or repeat ONNX inference.

2D analysis retains all observations.
Physics statistics use forward-valid vx > 0.

IMPORTANT:
These are deterministic policy diagnostics, not a
reproduction of stochastic PPO training loss.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from scipy.stats import t as student_t


METHODS = ("PPO", "PGPPO", "UNIFORM")

ENVS = [
    (v, t)
    for v in (20, 40, 60)
    for t in (1, 2, 3)
]

SEEDS = 50

SOURCE_SEEDS = (
    1, 6, 11, 16, 21, 26, 31, 36, 41, 46
)

SPEED_EDGES = (
    0.0, 0.25, 0.50, 0.75, 1.0, np.inf
)

SPEED_NAMES = (
    "0-25%",
    "25-50%",
    "50-75%",
    "75-100%",
    "100%+"
)

CORNER_EDGES = (
    0.0, 0.5, 2.0, 4.0, np.inf
)

CORNER_NAMES = (
    "0-0.5",
    "0.5-2",
    "2-4",
    "4+"
)

REQ_EDGES = (
    0.0, 5.0, 10.0, 15.0, np.inf
)

REQ_NAMES = (
    "0-5",
    "5-10",
    "10-15",
    "15+"
)

COMPARISONS = (
    (1, 0, "PGPPO-PPO"),
    (2, 0, "UNIFORM-PPO"),
    (1, 2, "PGPPO-UNIFORM")
)


def interval_mask(values, edges, j):

    lower = edges[j]
    upper = edges[j + 1]

    if j == 0:
        return (
            (values >= lower)
            & (values <= upper)
        )

    return (
        (values > lower)
        & (values <= upper)
    )


def summarize(values):

    z = np.asarray(
        values, dtype=np.float64
    )

    z = z[np.isfinite(z)]

    n = len(z)

    if not n:
        return np.nan, np.nan, np.nan, 0

    avg = float(z.mean())

    if n == 1:
        return avg, np.nan, np.nan, n

    margin = float(
        student_t.ppf(0.975, n - 1)
        * z.std(ddof=1)
        / np.sqrt(n)
    )

    return (
        avg,
        avg - margin,
        avg + margin,
        n
    )


def emit(
    rows,
    env,
    analysis,
    group,
    metric,
    comparison,
    per_seed,
    counts,
    unique_obs=None
):

    counts = np.asarray(
        counts, dtype=np.int64
    )

    arr = np.asarray(
        per_seed, dtype=np.float64
    )

    if counts.shape != (SEEDS,):
        raise ValueError(
            "Invalid seed counts"
        )

    if arr.shape != (SEEDS,):
        raise ValueError(
            "Expected 50 seed values"
        )

    usable = (
        (counts > 0)
        & np.isfinite(arr)
    )

    m, lo, hi, n = summarize(
        arr[usable]
    )

    rows.append({
        "environment": env,
        "analysis": analysis,
        "group": group,
        "metric": metric,
        "comparison": comparison,
        "mean": m,
        "ci95_low": lo,
        "ci95_high": hi,
        "n_seeds": n,
        "n_unique_observations": (
            int(unique_obs)
            if unique_obs is not None
            else ""
        ),
        "n_seed_observation_pairs": int(
            counts[usable].sum()
        ),
        "min_samples_per_seed": (
            int(counts[usable].min())
            if n else 0
        ),
        "max_samples_per_seed": (
            int(counts[usable].max())
            if n else 0
        )
    })


def mean_on_common_mask(actions, masks):

    means = np.full(
        (3, SEEDS, 2),
        np.nan,
        dtype=np.float64
    )

    counts = np.zeros(
        SEEDS, dtype=np.int64
    )

    for seed in range(SEEDS):

        flag = masks[seed]

        count = int(
            np.count_nonzero(flag)
        )

        counts[seed] = count

        if count:
            means[:, seed, :] = actions[
                :, seed, flag, :
            ].mean(
                axis=1,
                dtype=np.float64
            )

    return means, counts


def emit_common(
    rows,
    env,
    analysis,
    group,
    means,
    counts,
    unique_obs=None
):

    for channel, metric in (
        (0, "steering"),
        (1, "throttle")
    ):

        for i, method in enumerate(METHODS):

            emit(
                rows,
                env,
                analysis,
                group,
                metric,
                method,
                means[i, :, channel],
                counts,
                unique_obs
            )

        for i, j, name in COMPARISONS:

            delta = (
                means[i, :, channel]
                - means[j, :, channel]
            )

            emit(
                rows,
                env,
                analysis,
                group,
                metric + "_delta",
                name,
                delta,
                counts,
                unique_obs
            )


def load_env(env_dir):

    index_file = (
        env_dir / "observation_index.csv"
    )

    df = pd.read_csv(
        index_file,
        encoding="utf-8-sig"
    )

    n = len(df)

    if n != 60000:
        raise ValueError(
            f"{index_file}: expected 60000 rows"
        )

    if not np.array_equal(
        df["obs_index"].to_numpy(),
        np.arange(n)
    ):
        raise ValueError(
            f"{index_file}: invalid index ordering"
        )

    required = [
        "obs_vx",
        "forward_mps",
        "yaw_rate_rad_s",
        "source_policy",
        "source_seed"
    ]

    for col in required:
        if col not in df.columns:
            raise ValueError(
                f"Missing column: {col}"
            )

    for col in (
        "obs_vx",
        "forward_mps",
        "yaw_rate_rad_s"
    ):
        if not np.isfinite(
            df[col].to_numpy(dtype=np.float64)
        ).all():
            raise ValueError(
                f"Non-finite observations: {col}"
            )

    coverage = df.groupby([
        "source_policy",
        "source_seed"
    ]).size().to_dict()

    expected = {
        (method, seed): 2000
        for method in METHODS
        for seed in SOURCE_SEEDS
    }

    if coverage != expected:
        raise ValueError(
            "Collection policy/seed coverage mismatch"
        )

    actions = np.empty(
        (3, SEEDS, n, 2),
        dtype=np.float32
    )

    for mi, method in enumerate(METHODS):

        for seed in range(1, SEEDS + 1):

            path = (
                env_dir
                / method
                / f"S{seed:03d}"
                / "actions_applied.npy"
            )

            data = np.load(
                path,
                mmap_mode="r",
                allow_pickle=False
            )

            if data.shape != (n, 2):
                raise ValueError(
                    f"Invalid shape: {path}"
                )

            if not np.isfinite(data).all():
                raise ValueError(
                    f"NaN/Inf detected: {path}"
                )

            if np.max(np.abs(data)) > 1.000001:
                raise ValueError(
                    f"Action outside [-1,1]: {path}"
                )

            actions[mi, seed - 1] = data

    return df, actions


def analyze_2d(
    rows,
    env,
    target_speed,
    df,
    actions
):

    vx = df[
        "forward_mps"
    ].to_numpy(dtype=np.float64)

    yaw = df[
        "yaw_rate_rad_s"
    ].to_numpy(dtype=np.float64)

    speed_ratio = (
        np.maximum(vx, 0.0)
        * 3.6
        / target_speed
    )

    # Observed cornering proxy.
    # Not equal to policy-specific a_req.
    q = np.abs(vx * yaw)

    used = 0

    for si, speed_name in enumerate(
        SPEED_NAMES
    ):

        speed_mask = interval_mask(
            speed_ratio,
            SPEED_EDGES,
            si
        )

        for ci, corner_name in enumerate(
            CORNER_NAMES
        ):

            corner_mask = interval_mask(
                q,
                CORNER_EDGES,
                ci
            )

            mask = (
                speed_mask & corner_mask
            )

            count = int(mask.sum())

            used += count

            if not count:
                continue

            masks = np.broadcast_to(
                mask,
                (SEEDS, len(df))
            )

            means, counts = mean_on_common_mask(
                actions,
                masks
            )

            group = (
                f"speed={speed_name}|"
                f"corner={corner_name}"
            )

            emit_common(
                rows,
                env,
                "speed_x_cornering",
                group,
                means,
                counts,
                unique_obs=count
            )

    if used != len(df):
        raise RuntimeError(
            f"{env}: 2D coverage mismatch "
            f"{used}/{len(df)}"
        )

    return used


def calculate_areq(
    actions,
    vx,
    wheelbase,
    maxsteer
):

    # ONNX outputs environment-normalized
    # steering commands in [-1,1].

    max_steer_rad = np.float32(
        np.deg2rad(maxsteer)
    )

    vx_squared = np.square(
        vx.astype(np.float32)
    )[None, None, :]

    steering = actions[..., 0]

    delta = (
        steering * max_steer_rad
    )

    areq = (
        vx_squared
        / np.float32(wheelbase)
    ) * np.abs(np.tan(delta))

    return areq


def analyze_physics(
    rows,
    diagnostics,
    per_seed_diagnostics,
    env,
    speed,
    df,
    actions,
    wheelbase,
    maxsteer,
    gate
):

    obs_vx = df[
        "obs_vx"
    ].to_numpy(dtype=np.float64)

    velocity_scale = speed / 3.6

    # Same velocity reconstruction structure
    # as the training optimizer.
    vx = obs_vx * velocity_scale

    # Training uses:
    # valid = loss_masks & (vx > 0)
    #
    # PPO loss_masks are unavailable in
    # offline inference. We retain vx > 0.
    valid = vx > 0.0

    n_valid = int(valid.sum())

    if n_valid == 0:
        raise ValueError(
            f"{env}: no forward observations"
        )

    areq = calculate_areq(
        actions,
        vx,
        wheelbase,
        maxsteer
    )

    if not np.isfinite(areq).all():
        raise ValueError(
            f"{env}: non-finite a_req"
        )

    n = len(df)

    valid_counts = np.full(
        SEEDS,
        n_valid,
        dtype=np.int64
    )

    # =========================================
    # A. Own-action required acceleration
    # =========================================

    for gi, label in enumerate(REQ_NAMES):

        for mi, method in enumerate(METHODS):

            values = np.full(
                (SEEDS, 2),
                np.nan,
                dtype=np.float64
            )

            counts = np.zeros(
                SEEDS,
                dtype=np.int64
            )

            for s in range(SEEDS):

                mask = (
                    valid
                    & interval_mask(
                        areq[mi, s],
                        REQ_EDGES,
                        gi
                    )
                )

                counts[s] = int(mask.sum())

                if counts[s]:
                    values[s] = actions[
                        mi, s, mask, :
                    ].mean(
                        axis=0,
                        dtype=np.float64
                    )

            for channel, metric in (
                (0, "steering"),
                (1, "throttle")
            ):

                emit(
                    rows,
                    env,
                    "own_action_areq",
                    label,
                    metric,
                    method,
                    values[:, channel],
                    counts
                )

    # =========================================
    # B. Own-action gate diagnostics
    # =========================================

    for mi, method in enumerate(METHODS):

        counts_low = np.zeros(
            SEEDS, dtype=np.int64
        )

        counts_high = np.zeros(
            SEEDS, dtype=np.int64
        )

        mean_low = np.full(
            (SEEDS, 2),
            np.nan
        )

        mean_high = np.full(
            (SEEDS, 2),
            np.nan
        )

        diagnostic_names = (
            "gate_rate_among_forward",
            "active_rate_among_forward",
            "positive_throttle_fraction_given_gate",
            "mean_excess_given_gate",
            "mean_physics_weight_among_forward"
        )

        diag_metrics = {
            key: np.full(
                SEEDS,
                np.nan,
                dtype=np.float64
            )
            for key in diagnostic_names
        }

        for s in range(SEEDS):

            risk = areq[mi, s]

            throttle = actions[
                mi, s, :, 1
            ]

            # Exactly the threshold relationship
            # used by physics_feas_a_soft.
            high = (
                valid & (risk > gate)
            )

            low = (
                valid & (risk <= gate)
            )

            # Actual training weight is positive
            # only for positive throttle.
            active = (
                high & (throttle > 0.0)
            )

            counts_low[s] = int(low.sum())
            counts_high[s] = int(high.sum())

            if counts_low[s]:

                mean_low[s] = actions[
                    mi, s, low, :
                ].mean(
                    axis=0,
                    dtype=np.float64
                )

            if counts_high[s]:

                mean_high[s] = actions[
                    mi, s, high, :
                ].mean(
                    axis=0,
                    dtype=np.float64
                )

            # d = max(0, a_req / gate - 1)
            excess = np.maximum(
                risk[high].astype(np.float64)
                / gate - 1.0,
                0.0
            )

            # w = d * max(0, throttle)
            # with a positive forward-valid mask.
            positive_throttle = np.clip(
                throttle[high].astype(np.float64),
                0.0,
                1.0
            )

            weight = (
                excess * positive_throttle
            )

            diag_metrics[
                "gate_rate_among_forward"
            ][s] = (
                counts_high[s] / n_valid
            )

            diag_metrics[
                "active_rate_among_forward"
            ][s] = (
                int(active.sum()) / n_valid
            )

            diag_metrics[
                "positive_throttle_fraction_given_gate"
            ][s] = (
                int(active.sum()) / counts_high[s]
                if counts_high[s] else np.nan
            )

            diag_metrics[
                "mean_excess_given_gate"
            ][s] = (
                float(excess.mean())
                if counts_high[s] else np.nan
            )

            diag_metrics[
                "mean_physics_weight_among_forward"
            ][s] = (
                float(weight.sum() / n_valid)
            )

            per_seed_diagnostics.append({
                "environment": env,
                "method": method,
                "seed": s + 1,
                "forward_valid_observations": n_valid,
                "above_gate_observations": counts_high[s],
                "positive_throttle_above_gate": int(
                    active.sum()
                ),
                **{
                    key: vals[s]
                    for key, vals in diag_metrics.items()
                }
            })

        for label, values, counts in (
            ("below_gate", mean_low, counts_low),
            ("above_gate", mean_high, counts_high)
        ):

            for channel, metric in (
                (0, "steering"),
                (1, "throttle")
            ):

                emit(
                    rows,
                    env,
                    "own_action_gate",
                    label,
                    metric,
                    method,
                    values[:, channel],
                    counts
                )

        for metric, values in diag_metrics.items():

            metric_counts = (
                counts_high
                if "given_gate" in metric
                else valid_counts
            )

            emit(
                diagnostics,
                env,
                "own_action_diagnostics",
                "ALL_FORWARD",
                metric,
                method,
                values,
                metric_counts
            )

    # =========================================
    # C. PPO-reference common gate
    # =========================================

    common = {}

    for label in (
        "below_gate",
        "above_gate"
    ):

        means = np.full(
            (3, SEEDS, 2),
            np.nan,
            dtype=np.float64
        )

        counts = np.zeros(
            SEEDS,
            dtype=np.int64
        )

        for s in range(SEEDS):

            # PPO steering determines the group.
            risk_ref = areq[0, s]

            if label == "below_gate":
                mask = (
                    valid
                    & (risk_ref <= gate)
                )
            else:
                mask = (
                    valid
                    & (risk_ref > gate)
                )

            counts[s] = int(mask.sum())

            if not counts[s]:
                continue

            # All 3 policies are evaluated on
            # identical observations.
            means[:, s, :] = actions[
                :, s, mask, :
            ].mean(
                axis=1,
                dtype=np.float64
            )

        emit_common(
            rows,
            env,
            "ppo_reference_gate",
            label,
            means,
            counts
        )

        common[label] = (
            means,
            counts
        )

    # =========================================
    # D. Gate selectivity (difference-in-differences)
    #
    # Δ_above = PGPPO - UNIFORM above gate
    # Δ_below = PGPPO - UNIFORM below gate
    #
    # Selectivity = Δ_above - Δ_below
    #
    # Computed independently for each of 50
    # paired training seeds, then 95% CI.
    # =========================================

    low_means, low_counts = common[
        "below_gate"
    ]

    high_means, high_counts = common[
        "above_gate"
    ]

    eligible = np.minimum(
        low_counts,
        high_counts
    )

    for i, j, name in COMPARISONS:

        for channel, metric in (
            (0, "steering"),
            (1, "throttle")
        ):

            diff_low = (
                low_means[i, :, channel]
                - low_means[j, :, channel]
            )

            diff_high = (
                high_means[i, :, channel]
                - high_means[j, :, channel]
            )

            change = (
                diff_high - diff_low
            )

            emit(
                rows,
                env,
                "gate_selectivity",
                "above_minus_below",
                metric + "_delta_change",
                name,
                change,
                eligible
            )

    clipped = (
        np.abs(obs_vx) >= 0.999999
    )

    return {
        "environment": env,
        "observations": n,
        "forward_valid": n_valid,
        "nonforward": n - n_valid,
        "speed_clipped_n": int(
            clipped.sum()
        ),
        "speed_clipped_pct": (
            100.0 * float(clipped.mean())
        ),
        "wheelbase_m": wheelbase,
        "max_steer_deg": maxsteer,
        "gate_mps2": gate,
        "velocity_scale_mps": velocity_scale
    }


def save_heatmap(rows, env, output):

    selected = [
        r for r in rows
        if (
            r["environment"] == env
            and r["analysis"] == "speed_x_cornering"
            and r["metric"] == "throttle_delta"
            and r["comparison"] == "PGPPO-PPO"
        )
    ]

    matrix = np.full(
        (
            len(CORNER_NAMES),
            len(SPEED_NAMES)
        ),
        np.nan
    )

    counts = np.zeros_like(
        matrix,
        dtype=int
    )

    for r in selected:

        for i, speed in enumerate(SPEED_NAMES):

            for j, corner in enumerate(
                CORNER_NAMES
            ):

                key = (
                    f"speed={speed}|"
                    f"corner={corner}"
                )

                if r["group"] == key:

                    matrix[j, i] = r["mean"]

                    counts[j, i] = int(
                        r["n_unique_observations"]
                    )

    fig, ax = plt.subplots(
        figsize=(10, 5.8)
    )

    im = ax.imshow(
        matrix,
        cmap="coolwarm",
        vmin=-0.7,
        vmax=0.7,
        aspect="auto"
    )

    for j in range(len(CORNER_NAMES)):
        for i in range(len(SPEED_NAMES)):

            if np.isfinite(matrix[j, i]):

                ax.text(
                    i,
                    j,
                    f"{matrix[j, i]:+.3f}\n"
                    f"n={counts[j, i]}",
                    ha="center",
                    va="center",
                    fontsize=8
                )

    ax.set_xticks(
        range(len(SPEED_NAMES)),
        SPEED_NAMES
    )

    ax.set_yticks(
        range(len(CORNER_NAMES)),
        CORNER_NAMES
    )

    ax.set_xlabel(
        "Forward speed / target speed"
    )

    ax.set_ylabel(
        "Observed |vx * yaw| (m/s^2)"
    )

    ax.set_title(
        f"{env}: matched PGPPO - PPO throttle"
    )

    fig.colorbar(
        im,
        ax=ax
    )

    fig.tight_layout()

    fig.savefig(
        output / f"{env}_speed_cornering.png",
        dpi=170
    )

    plt.close(fig)


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--root",
        type=Path,
        required=True
    )

    parser.add_argument(
        "--env",
        default="all"
    )

    parser.add_argument(
        "--wheelbase",
        type=float,
        default=3.102
    )

    parser.add_argument(
        "--max-steer-deg",
        type=float,
        default=30.0
    )

    parser.add_argument(
        "--gate",
        type=float,
        default=5.0
    )

    args = parser.parse_args()

    if (
        args.wheelbase <= 0
        or args.gate <= 0
        or not (0 < args.max_steer_deg < 89)
    ):
        parser.error(
            "Invalid vehicle parameters"
        )

    if args.env == "all":
        environments = ENVS
    else:
        environments = [
            item for item in ENVS
            if (
                f"V{item[0]}_T{item[1]}"
                == args.env
            )
        ]

    if not environments:
        parser.error(
            "Invalid --env"
        )

    base = (
        args.root.resolve()
        / "results"
        / "results_policy_observation"
    )

    # Keep old analysis intact.
    output = (
        base
        / "analysis"
        / "physics_behavior_v2"
    )

    output.mkdir(
        parents=True,
        exist_ok=True
    )

    rows = []
    diagnostics = []
    by_seed = []
    audit = []

    for v, t in environments:

        env = f"V{v}_T{t}"

        print(
            f"[START] {env}",
            flush=True
        )

        env_folder = (
            base
            / "inference"
            / f"V{v}"
            / f"T{t}"
        )

        df, actions = load_env(
            env_folder
        )

        used = analyze_2d(
            rows,
            env,
            v,
            df,
            actions
        )

        metadata = analyze_physics(
            rows,
            diagnostics,
            by_seed,
            env,
            v,
            df,
            actions,
            args.wheelbase,
            args.max_steer_deg,
            args.gate
        )

        metadata[
            "covered_2d_observations"
        ] = used

        audit.append(metadata)

        save_heatmap(
            rows,
            env,
            output
        )

        del actions, df

        print(
            f"[DONE] {env}: "
            f"2D {used}/60000, "
            f"forward valid="
            f"{metadata['forward_valid']}",
            flush=True
        )

    result = pd.DataFrame(rows)

    result[
        result["analysis"] == "speed_x_cornering"
    ].to_csv(
        output / "speed_cornering_2d.csv",
        index=False,
        encoding="utf-8-sig"
    )

    result[
        result["analysis"] == "own_action_areq"
    ].to_csv(
        output / "required_acceleration.csv",
        index=False,
        encoding="utf-8-sig"
    )

    result[
        result["analysis"].isin([
            "own_action_gate",
            "ppo_reference_gate"
        ])
    ].to_csv(
        output / "physics_gate_analysis.csv",
        index=False,
        encoding="utf-8-sig"
    )

    result[
        result["analysis"] == "gate_selectivity"
    ].to_csv(
        output / "gate_selectivity.csv",
        index=False,
        encoding="utf-8-sig"
    )

    pd.DataFrame(diagnostics).to_csv(
        output / "physics_diagnostics.csv",
        index=False,
        encoding="utf-8-sig"
    )

    pd.DataFrame(by_seed).to_csv(
        output / "physics_diagnostics_by_seed.csv",
        index=False,
        encoding="utf-8-sig"
    )

    pd.DataFrame(audit).to_csv(
        output / "analysis_audit.csv",
        index=False,
        encoding="utf-8-sig"
    )

    print(
        "\n=== GATE SELECTIVITY ==="
    )

    focus = result[
        (result["analysis"] == "gate_selectivity")
        & (
            result["metric"]
            == "throttle_delta_change"
        )
        & (
            result["comparison"]
            == "PGPPO-UNIFORM"
        )
    ]

    print(
        focus[[
            "environment",
            "n_seeds",
            "mean",
            "ci95_low",
            "ci95_high"
        ]].to_string(
            index=False,
            float_format=lambda z: f"{z:+.5f}"
        )
    )

    print(
        "\nNOTE: Deterministic ONNX actions, "
        "not stochastic training rollouts."
    )

    print(
        "NOTE: Training PPO loss_masks are "
        "unavailable. Forward vx > 0 is applied."
    )

    print(
        "Original observation and ONNX files "
        "are unchanged."
    )

    print("\nRESULTS:", output)
    print("ANALYSIS COMPLETE")


if __name__ == "__main__":
    main()
