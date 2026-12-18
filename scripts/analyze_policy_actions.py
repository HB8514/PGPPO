
#!/usr/bin/env python3
"""Analyze matched-observation ONNX steering/throttle from 9 Unity environments.

Requires numpy, pandas, matplotlib, scipy.
All 60,000 observations per environment are retained. Each of 50 seeds per
method is paired to the same observation index; never mistake observations
for statistically independent training runs.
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
SEEDS = range(1, 51)
ENVIRONMENTS = [(v, t) for v in (20, 40, 60) for t in (1, 2, 3)]
SOURCE_SEEDS = (1, 6, 11, 16, 21, 26, 31, 36, 41, 46)


def ci95(values):
    x = np.asarray(values, dtype=np.float64)
    x = x[np.isfinite(x)]
    if not len(x):
        return (np.nan, np.nan, np.nan)
    mu = float(x.mean())
    if len(x) == 1:
        return (mu, np.nan, np.nan)
    half = float(
        student_t.ppf(.975, len(x) - 1)
        * x.std(ddof=1)
        / np.sqrt(len(x))
    )
    return (mu, mu - half, mu + half)


def read_actions(env_dir, n):
    """Returns (3 methods, 50 seeds, n observations, 2 actions)."""
    a = np.empty((3, 50, n, 2), dtype=np.float32)

    for mi, method in enumerate(METHODS):
        for seed in SEEDS:
            f = (
                env_dir / method
                / f"S{seed:03d}"
                / "actions_applied.npy"
            )

            if not f.is_file():
                raise FileNotFoundError(f)

            arr = np.load(f, mmap_mode="r", allow_pickle=False)

            if arr.shape != (n, 2):
                raise ValueError(
                    f"{f}: expected {(n, 2)}, got {arr.shape}"
                )

            if not np.isfinite(arr).all():
                raise ValueError(f"{f}: NaN or Inf detected")

            if np.max(np.abs(arr)) > 1.00001:
                raise ValueError(
                    f"{f}: actions outside [-1,1]"
                )

            a[mi, seed - 1] = arr

    return a


def append_summary(rows, env, subset, a, mask, source="ALL"):
    """Matched-seed statistics and paired differences."""
    n = int(mask.sum())

    if n == 0:
        return

    local = a[:, :, mask, :]

    seed_means = local.mean(axis=2, dtype=np.float64)

    seed_abssteer = np.abs(
        local[:, :, :, 0]
    ).mean(axis=2, dtype=np.float64)

    for mi, method in enumerate(METHODS):
        for name, values in (
            ("steer", seed_means[mi, :, 0]),
            ("abs_steer", seed_abssteer[mi]),
            ("throttle", seed_means[mi, :, 1]),
        ):
            avg, low, high = ci95(values)

            rows.append(dict(
                env=env,
                subset=subset,
                source=source,
                metric=name,
                comparison=method,
                n_observations=n,
                n_seeds=50,
                mean=avg,
                ci95_low=low,
                ci95_high=high
            ))

    for other in (1, 2):
        label = f"{METHODS[other]}-PPO"

        for name, vals in (
            (
                "steer_delta",
                seed_means[other, :, 0]
                - seed_means[0, :, 0]
            ),
            (
                "abs_steer_delta",
                seed_abssteer[other]
                - seed_abssteer[0]
            ),
            (
                "throttle_delta",
                seed_means[other, :, 1]
                - seed_means[0, :, 1]
            ),
        ):
            avg, low, high = ci95(vals)

            rows.append(dict(
                env=env,
                subset=subset,
                source=source,
                metric=name,
                comparison=label,
                n_observations=n,
                n_seeds=50,
                mean=avg,
                ci95_low=low,
                ci95_high=high
            ))


def figure_action_means(summary, outdir):
    df = summary[
        (summary.source == "ALL")
        & (summary.subset == "ALL")
        & summary.metric.isin(("steer", "throttle"))
        & summary.comparison.isin(METHODS)
    ]

    if df.empty:
        return

    envs = [
        f"V{v}_T{t}"
        for v, t in ENVIRONMENTS
        if f"V{v}_T{t}" in set(df.env)
    ]

    x = np.arange(len(envs))

    fig, axes = plt.subplots(
        2, 1, figsize=(13, 8), sharex=True
    )

    for ai, metric in enumerate(("steer", "throttle")):
        ax = axes[ai]

        for mi, method in enumerate(METHODS):
            sub = df[
                (df.metric == metric)
                & (df.comparison == method)
            ].set_index("env").reindex(envs)

            means = sub["mean"].to_numpy(dtype=float)

            errors = np.vstack((
                means - sub["ci95_low"].to_numpy(dtype=float),
                sub["ci95_high"].to_numpy(dtype=float) - means
            ))

            ax.errorbar(
                x + (mi - 1) * .12,
                means,
                yerr=errors,
                marker="o",
                linestyle="none",
                capsize=2,
                label=method
            )

        ax.set_ylabel(
            f"Mean {metric} (95% CI across 50 seeds)"
        )
        ax.grid(alpha=.25)

    axes[0].legend(ncol=3)
    axes[-1].set_xticks(x, envs)

    fig.tight_layout()
    fig.savefig(
        outdir / "action_comparison.png",
        dpi=180
    )
    plt.close(fig)


def figure_condition(summary, outdir, col, title, filename):
    df = summary[
        (summary.source == "ALL")
        & (summary.metric == "throttle")
        & summary.comparison.isin(METHODS)
        & summary.subset.str.startswith(col)
    ]

    if df.empty:
        return

    fig, axes = plt.subplots(
        3, 3, figsize=(16, 11), sharey=True
    )

    for ax, (v, t) in zip(axes.flat, ENVIRONMENTS):
        env = f"V{v}_T{t}"

        sub = df[df.env == env]

        if sub.empty:
            ax.set_axis_off()
            continue

        cats = list(dict.fromkeys(sub.subset))

        for method in METHODS:
            q = sub[
                sub.comparison == method
            ].set_index("subset").reindex(cats)

            ax.plot(
                np.arange(len(cats)),
                q["mean"],
                marker="o",
                ms=3,
                label=method
            )

        ax.set_title(env)
        ax.set_xticks(
            np.arange(len(cats)),
            [c.removeprefix(col) for c in cats],
            rotation=35,
            ha="right",
            fontsize=8
        )
        ax.grid(alpha=.25)
        ax.set_ylabel("Mean throttle")

    axes.flat[0].legend(fontsize=8)
    fig.suptitle(title)
    fig.tight_layout()

    fig.savefig(
        outdir / filename,
        dpi=170
    )
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__)

    p.add_argument(
        "--root",
        required=True,
        type=Path
    )

    p.add_argument(
        "--env",
        default="all",
        help="all or e.g. V20_T1"
    )

    p.add_argument(
        "--output",
        default=None,
        type=Path
    )

    args = p.parse_args()

    base = (
        args.root
        / "results"
        / "results_policy_observation"
        / "inference"
    )

    output = args.output or (
        args.root
        / "results"
        / "results_policy_observation"
        / "analysis"
    )

    output.mkdir(parents=True, exist_ok=True)

    if args.env == "all":
        envs = ENVIRONMENTS
    else:
        match = next(
            (
                (v, t)
                for v, t in ENVIRONMENTS
                if f"V{v}_T{t}" == args.env
            ),
            None
        )

        if match is None:
            p.error(
                "Invalid --env; use all or V20_T1, etc."
            )

        envs = [match]

    rows = []
    seed_rows = []
    coverage = []

    for v, t in envs:
        env = f"V{v}_T{t}"
        envdir = base / f"V{v}" / f"T{t}"

        print(f"[START] {env}", flush=True)

        df = pd.read_csv(
            envdir / "observation_index.csv",
            encoding="utf-8-sig"
        )

        n = len(df)

        if n != 60000:
            raise ValueError(
                f"{env}: expected 60000 observations, got {n}"
            )

        if not np.array_equal(
            df.obs_index.to_numpy(),
            np.arange(n)
        ):
            raise ValueError(
                f"{env}: observation order is not sequential"
            )

        expected_counts = {
            (m, s): 2000
            for m in METHODS
            for s in SOURCE_SEEDS
        }

        counts = df.groupby([
            "source_policy",
            "source_seed"
        ]).size().to_dict()

        if counts != expected_counts:
            raise ValueError(
                f"{env}: source policy/seed coverage mismatch"
            )

        required = [
            "forward_mps",
            "lateral_mps",
            "yaw_rate_rad_s",
            "obs_vx",
            "obs_vy",
            "obs_yaw",
            "episode",
            "academy_step"
        ]

        if any(c not in df.columns for c in required):
            raise ValueError(
                f"{env}: missing columns from observation index"
            )

        physical = df[[
            "forward_mps",
            "lateral_mps",
            "yaw_rate_rad_s"
        ]].to_numpy(dtype=float)

        if not np.isfinite(physical).all():
            raise ValueError(
                f"{env}: non-finite vehicle observations"
            )

        a = read_actions(envdir, n)

        coverage.append({
            "environment": env,
            "observations": n,
            "models": 150,
            "action_pairs": n * 150
        })

        all_mask = np.ones(n, dtype=bool)

        append_summary(
            rows, env, "ALL", a, all_mask
        )

        # Speed condition:
        # normalized by each environment's target speed.
        speed_kmh = (
            df.forward_mps.to_numpy(dtype=float) * 3.6
        )

        speed_ratio = (
            np.maximum(speed_kmh, 0) / v
        )

        bins = [
            -np.inf,
            .25,
            .50,
            .75,
            1.00,
            np.inf
        ]

        labels = [
            "speed_0-25%",
            "speed_25-50%",
            "speed_50-75%",
            "speed_75-100%",
            "speed_100%+"
        ]

        for lower, upper, label in zip(
            bins[:-1],
            bins[1:],
            labels
        ):
            mask = (
                (speed_ratio > lower)
                & (speed_ratio <= upper)
            )

            append_summary(
                rows, env, label, a, mask
            )

        # Common observed cornering proxy.
        # This is NOT the action-derived
        # required lateral acceleration.
        speed_ms = np.abs(
            df.forward_mps.to_numpy(dtype=float)
        )

        yaw = np.abs(
            df.yaw_rate_rad_s.to_numpy(dtype=float)
        )

        observed_ay = speed_ms * yaw

        cbins = [
            -np.inf,
            .5,
            1.,
            2.,
            4.,
            np.inf
        ]

        clabels = [
            "corner_<=0.5",
            "corner_0.5-1",
            "corner_1-2",
            "corner_2-4",
            "corner_>4"
        ]

        for lower, upper, label in zip(
            cbins[:-1],
            cbins[1:],
            clabels
        ):
            mask = (
                (observed_ay > lower)
                & (observed_ay <= upper)
            )

            append_summary(
                rows, env, label, a, mask
            )

        # Separate analysis by observation source.
        for source in METHODS:
            source_mask = (
                df.source_policy.to_numpy() == source
            )

            append_summary(
                rows,
                env,
                "ALL",
                a,
                source_mask,
                source=source
            )

            for lower, upper, label in zip(
                cbins[:-1],
                cbins[1:],
                clabels
            ):
                mask = (
                    source_mask
                    & (observed_ay > lower)
                    & (observed_ay <= upper)
                )

                append_summary(
                    rows,
                    env,
                    label,
                    a,
                    mask,
                    source=source
                )

        # 50 paired training seeds.
        means = a.mean(
            axis=2,
            dtype=np.float64
        )

        steer_abs = np.abs(
            a[:, :, :, 0]
        ).mean(
            axis=2,
            dtype=np.float64
        )

        for s in range(50):
            for mi, method in enumerate(METHODS):
                seed_rows.append(dict(
                    env=env,
                    method=method,
                    seed=s + 1,
                    n_observations=n,
                    mean_steer=means[mi, s, 0],
                    mean_abs_steer=steer_abs[mi, s],
                    mean_throttle=means[mi, s, 1],
                    throttle_delta_vs_PPO=(
                        means[mi, s, 1]
                        - means[0, s, 1]
                    ),
                    steer_delta_vs_PPO=(
                        means[mi, s, 0]
                        - means[0, s, 0]
                    )
                ))

        print(
            f"[DONE] {env}: "
            f"150 models x {n:,} observations",
            flush=True
        )

        del a

    result = pd.DataFrame(rows)

    result.to_csv(
        output / "action_comparison.csv",
        index=False,
        encoding="utf-8-sig"
    )

    pd.DataFrame(seed_rows).to_csv(
        output / "seed_comparison.csv",
        index=False,
        encoding="utf-8-sig"
    )

    pd.DataFrame(coverage).to_csv(
        output / "coverage.csv",
        index=False,
        encoding="utf-8-sig"
    )

    result[
        (result.source == "ALL")
        & result.subset.str.startswith("speed_")
    ].to_csv(
        output / "speed_throttle_analysis.csv",
        index=False,
        encoding="utf-8-sig"
    )

    result[
        (result.source == "ALL")
        & result.subset.str.startswith("corner_")
    ].to_csv(
        output / "cornering_analysis.csv",
        index=False,
        encoding="utf-8-sig"
    )

    result[
        result.source != "ALL"
    ].to_csv(
        output / "source_policy_analysis.csv",
        index=False,
        encoding="utf-8-sig"
    )

    figure_action_means(
        result,
        output
    )

    figure_condition(
        result,
        output,
        "speed_",
        "Throttle by observed forward speed / target speed",
        "speed_throttle.png"
    )

    figure_condition(
        result,
        output,
        "corner_",
        "Throttle by |observed longitudinal speed x yaw rate| (m/s²)",
        "cornering_throttle.png"
    )

    print(
        "\n=== OVERALL MEANS AND PAIRED DIFFERENCES "
        "(95% seed CI) ==="
    )

    selection = result[
        (result.source == "ALL")
        & (result.subset == "ALL")
        & result.metric.isin([
            "throttle",
            "throttle_delta"
        ])
    ]

    print(
        selection[[
            "env",
            "comparison",
            "metric",
            "mean",
            "ci95_low",
            "ci95_high"
        ]].to_string(
            index=False,
            float_format=lambda x: f"{x:+.5f}"
        )
    )

    print(f"\nRESULTS: {output}")
    print(
        "ANALYSIS COMPLETE; no observations excluded"
    )


if __name__ == "__main__":
    main()
