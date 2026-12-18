# -*- coding: utf-8 -*-
"""
High-speed near-straight throttle analysis for PPO / PGPPO / UNIFORM.

Inputs (already generated):
 results/results_policy_observation/inference/Vxx/Ty/observation_index.csv
 results/results_policy_observation/inference/Vxx/Ty/METHOD/S001..S050/actions_applied.npy

All policies receive the EXACT SAME captured observations. The observed
|forward_speed * yaw_rate| measures current motion (not track curvature).
An extra strict proxy also requires PPO reference steering <= a threshold.
Do not call either a verified straight road segment without track geometry.

95% CIs use paired training seeds, not correlated observation frames.
No ONNX inference or model training occurs.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import t as student_t

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

METHODS = ("PPO", "PGPPO", "UNIFORM")
ENVIRONMENTS = tuple((v, t) for v in (20, 40, 60) for t in (1, 2, 3))
SEEDS = range(1, 51)
SOURCES = ("ALL",) + METHODS
GROUPS = (
    "HIGH_SPEED_ALL",
    "HIGH_SPEED_LOW_YAW",
    "HIGH_SPEED_STRAIGHT_STRICT",
    "HIGH_SPEED_HIGH_YAW",
    "HIGH_SPEED_CORNER_STRICT",
)
METRICS = (
    "PPO_throttle", "PGPPO_throttle", "UNIFORM_throttle",
    "PGPPO_minus_UNIFORM", "PGPPO_minus_PPO", "UNIFORM_minus_PPO",
    "PPO_abs_steer_deg", "PGPPO_abs_steer_deg", "UNIFORM_abs_steer_deg",
    "PGPPO_abs_throttle", "UNIFORM_abs_throttle",
    "PGPPO_positive_throttle_fraction", "UNIFORM_positive_throttle_fraction",
)


def ci95(values):
    x = np.asarray(values, dtype=np.float64)
    x = x[np.isfinite(x)]
    if len(x) == 0:
        return np.nan, np.nan, np.nan
    mean = float(x.mean())
    if len(x) < 2:
        return mean, np.nan, np.nan
    half = float(student_t.ppf(0.975, len(x) - 1) * x.std(ddof=1)
                 / np.sqrt(len(x)))
    return mean, mean - half, mean + half


def get_actions(env_dir, method, seed, n):
    path = env_dir / method / f"S{seed:03d}" / "actions_applied.npy"
    if not path.is_file():
        raise FileNotFoundError(path)
    a = np.load(path, mmap_mode="r", allow_pickle=False)
    if a.shape != (n, 2):
        raise ValueError(f"{path}: expected {(n, 2)}, received {a.shape}")
    if not np.isfinite(a).all() or np.any(np.abs(a) > 1.00001):
        raise ValueError(f"{path}: invalid actions (NaN/Inf/outside [-1,1])")
    return a


def calculate_metrics(a, mask, max_steer_deg):
    # a shape: (3, N, 2), same N observations for all policies.
    throttle = a[:, mask, 1]
    steer = a[:, mask, 0]
    result = {
        f"{method}_throttle": float(throttle[i].mean(dtype=np.float64))
        for i, method in enumerate(METHODS)
    }
    result.update({
        "PGPPO_minus_UNIFORM": float(np.mean(throttle[1] - throttle[2], dtype=np.float64)),
        "PGPPO_minus_PPO": float(np.mean(throttle[1] - throttle[0], dtype=np.float64)),
        "UNIFORM_minus_PPO": float(np.mean(throttle[2] - throttle[0], dtype=np.float64)),
        "PGPPO_abs_throttle": float(np.abs(throttle[1]).mean(dtype=np.float64)),
        "UNIFORM_abs_throttle": float(np.abs(throttle[2]).mean(dtype=np.float64)),
        "PGPPO_positive_throttle_fraction": float((throttle[1] > 0).mean()),
        "UNIFORM_positive_throttle_fraction": float((throttle[2] > 0).mean()),
    })
    for i, method in enumerate(METHODS):
        result[f"{method}_abs_steer_deg"] = float(
            np.abs(steer[i]).mean(dtype=np.float64) * max_steer_deg
        )
    return result


def load_index(env_dir, env, expected_n=60000):
    df = pd.read_csv(env_dir / "observation_index.csv", encoding="utf-8-sig")
    if len(df) != expected_n:
        raise ValueError(f"{env}: expected {expected_n} observations, got {len(df)}")
    required = ("obs_index", "forward_mps", "yaw_rate_rad_s",
                "source_policy", "source_seed")
    if any(c not in df.columns for c in required):
        raise ValueError(f"{env}: missing required index columns")
    if not np.array_equal(df.obs_index.to_numpy(), np.arange(len(df))):
        raise ValueError(f"{env}: obs_index order mismatch")
    if not np.isfinite(df[["forward_mps", "yaw_rate_rad_s"]].to_numpy(dtype=float)).all():
        raise ValueError(f"{env}: nonfinite recorded motion")
    return df


def analyse_environment(env_dir, env, speed_kmh, args):
    df = load_index(env_dir, env)
    vx = df.forward_mps.to_numpy(dtype=np.float64)
    yaw = df.yaw_rate_rad_s.to_numpy(dtype=np.float64)
    q = np.abs(vx * yaw)  # observed motion proxy in m/s^2
    high_speed = (vx > 0) & (vx * 3.6 >= speed_kmh * args.high_speed_frac)
    low_yaw = q <= args.straight_q_max
    high_yaw = q >= args.corner_q_min
    sources = df.source_policy.to_numpy()
    n = len(df)
    rows = []
    for seed in SEEDS:
        a = np.stack(
            [get_actions(env_dir, method, seed, n) for method in METHODS],
            axis=0,
        )
        # PPO steering is the fixed reference for grouping the SAME input states
        # for PGPPO and UNIFORM. All actions are environmental [-1,1] commands.
        ppo_abs_steer_deg = np.abs(a[0, :, 0]) * args.max_steer_deg
        group_masks = {
            "HIGH_SPEED_ALL": high_speed,
            "HIGH_SPEED_LOW_YAW": high_speed & low_yaw,
            "HIGH_SPEED_STRAIGHT_STRICT": (
                high_speed & low_yaw & (ppo_abs_steer_deg <= args.straight_steer_deg)
            ),
            "HIGH_SPEED_HIGH_YAW": high_speed & high_yaw,
            "HIGH_SPEED_CORNER_STRICT": (
                high_speed & high_yaw & (ppo_abs_steer_deg >= args.corner_steer_deg)
            ),
        }
        for source in SOURCES:
            source_mask = (np.ones(n, dtype=bool) if source == "ALL"
                           else (sources == source))
            for group, base_mask in group_masks.items():
                mask = base_mask & source_mask
                count = int(np.count_nonzero(mask))
                record = {
                    "environment": env, "seed": seed,
                    "source_policy": source, "group": group,
                    "n_observations": count,
                    "eligible_for_ci": bool(count >= args.min_obs_per_seed),
                }
                if count:
                    record.update(calculate_metrics(a, mask, args.max_steer_deg))
                else:
                    record.update({key: np.nan for key in METRICS})
                rows.append(record)
        del a
    return rows, int(high_speed.sum()), int((high_speed & low_yaw).sum())


def summarize_seed_rows(seed_df, min_obs_per_seed):
    result = []
    for (env, source, group), sub in seed_df.groupby(
        ["environment", "source_policy", "group"], sort=False
    ):
        usable = sub[sub.n_observations >= min_obs_per_seed]
        basic = {
            "environment": env, "source_policy": source, "group": group,
            "n_seeds_total": int(len(sub)),
            "n_seeds_with_any_observations": int((sub.n_observations > 0).sum()),
            "n_seeds_used": int(len(usable)),
            "sum_obs_per_seed": int(sub.n_observations.sum()),
            "min_obs_in_eligible_seed": int(usable.n_observations.min()) if len(usable) else 0,
            "max_obs_in_eligible_seed": int(usable.n_observations.max()) if len(usable) else 0,
        }
        for metric in METRICS:
            m, lo, hi = ci95(usable[metric].to_numpy(dtype=float))
            basic[f"{metric}_mean"] = m
            basic[f"{metric}_ci95_low"] = lo
            basic[f"{metric}_ci95_high"] = hi
        delta = usable.PGPPO_minus_UNIFORM.to_numpy(dtype=float)
        basic["n_positive_seed_deltas"] = int(np.sum(delta > 0))
        if len(usable) < 2:
            status = "INSUFFICIENT_SEEDS"
        elif basic["PGPPO_minus_UNIFORM_ci95_low"] > 0:
            status = "PGPPO_HIGHER"
        elif basic["PGPPO_minus_UNIFORM_ci95_high"] < 0:
            status = "PGPPO_LOWER"
        else:
            status = "NOT_RESOLVED"
        basic["pgppo_vs_uniform_ci_status"] = status
        result.append(basic)
    return pd.DataFrame(result)


def selectivity_table(seed_df, min_obs):
    """Within seed: (PGPPO - Uniform)_corner - (PGPPO - Uniform)_straight."""
    records = []
    for env in seed_df.environment.unique():
        for source in SOURCES:
            sub = seed_df[
                (seed_df.environment == env) & (seed_df.source_policy == source)
            ].set_index(["seed", "group"])
            for straight, corner, label in (
                ("HIGH_SPEED_LOW_YAW", "HIGH_SPEED_HIGH_YAW", "OBSERVED_Q"),
                ("HIGH_SPEED_STRAIGHT_STRICT", "HIGH_SPEED_CORNER_STRICT", "STRICT_PPO_STEER_AND_Q"),
            ):
                vals = []
                n_eligible = 0
                for seed in SEEDS:
                    row_s = sub.loc[(seed, straight)]
                    row_c = sub.loc[(seed, corner)]
                    if (row_s.n_observations < min_obs
                            or row_c.n_observations < min_obs):
                        continue
                    vals.append(float(
                        row_c.PGPPO_minus_UNIFORM - row_s.PGPPO_minus_UNIFORM
                    ))
                    n_eligible += 1
                m, lo, hi = ci95(vals)
                records.append({
                    "environment": env, "source_policy": source,
                    "comparison": "PGPPO-UNIFORM",
                    "straight_definition": straight,
                    "corner_definition": corner,
                    "type": label,
                    "n_seeds_used": n_eligible,
                    "corner_minus_straight_delta": m,
                    "ci95_low": lo, "ci95_high": hi,
                    "n_negative_seeds": int(np.sum(np.asarray(vals) < 0)),
                })
    return pd.DataFrame(records)


def plot_straight_summary(summary, output):
    env_order = [f"V{v}_T{t}" for v, t in ENVIRONMENTS]
    groups = ["HIGH_SPEED_LOW_YAW", "HIGH_SPEED_STRAIGHT_STRICT"]
    fig, axes = plt.subplots(2, 1, figsize=(11.5, 7.5), sharex=True)
    for ax, group in zip(axes, groups):
        sub = summary[(summary.source_policy == "ALL") & (summary.group == group)]
        d = sub.set_index("environment").reindex(env_order)
        mean = d["PGPPO_minus_UNIFORM_mean"].to_numpy(dtype=float)
        lo = d["PGPPO_minus_UNIFORM_ci95_low"].to_numpy(dtype=float)
        hi = d["PGPPO_minus_UNIFORM_ci95_high"].to_numpy(dtype=float)
        x = np.arange(len(env_order))
        valid = np.isfinite(mean) & np.isfinite(lo) & np.isfinite(hi)
        if np.any(valid):
            yerr = np.vstack((mean[valid] - lo[valid], hi[valid] - mean[valid]))
            ax.errorbar(x[valid], mean[valid], yerr=yerr,
                        fmt="o", capsize=3, label="PGPPO - Uniform, seed 95% CI")
        ax.axhline(0, linestyle="--", linewidth=1, color="gray")
        ax.set_title(group.replace("_", " "))
        ax.set_ylabel("Mean throttle difference")
        ax.grid(alpha=.25)
        for i, row in enumerate(d.itertuples()):
            if np.isfinite(mean[i]):
                ax.annotate(f"n={row.n_seeds_used}", (i, mean[i]),
                            xytext=(0, 9), textcoords="offset points",
                            ha="center", fontsize=8)
    axes[-1].set_xticks(np.arange(len(env_order)), env_order, rotation=30)
    fig.suptitle("High-speed near-straight: matched PGPPO vs Uniform")
    fig.tight_layout()
    fig.savefig(output / "high_speed_straight_pgppo_vs_uniform.png", dpi=180)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--env", default="all", help="all or V40_T2, for example")
    p.add_argument("--high-speed-frac", type=float, default=0.75,
                   help="At least this fraction of condition's nominal km/h speed")
    p.add_argument("--straight-q-max", type=float, default=0.5,
                   help="Upper bound for observed abs(vx * yaw_rate), m/s^2")
    p.add_argument("--corner-q-min", type=float, default=2.0,
                   help="Lower bound for observed abs(vx * yaw_rate), m/s^2")
    p.add_argument("--straight-steer-deg", type=float, default=3.0,
                   help="Strict straight: PPO absolute steering <= this angle")
    p.add_argument("--corner-steer-deg", type=float, default=12.0,
                   help="Strict corner: PPO absolute steering >= this angle")
    p.add_argument("--max-steer-deg", type=float, default=30.0,
                   help="Unity maximum steering angle")
    p.add_argument("--min-obs-per-seed", type=int, default=30,
                   help="Minimum selected observations in a seed to enter 95%% CI")
    args = p.parse_args()
    if not (0 < args.high_speed_frac <= 1.5):
        p.error("--high-speed-frac must be positive")
    if not (0 <= args.straight_q_max < args.corner_q_min):
        p.error("Require 0 <= straight-q-max < corner-q-min")
    if not (0 < args.straight_steer_deg < args.corner_steer_deg
            <= args.max_steer_deg < 90):
        p.error("Require 0 < straight-steer-deg < corner-steer-deg <= max-steer-deg < 90")
    if args.min_obs_per_seed < 1:
        p.error("--min-obs-per-seed must be >= 1")
    envs = ENVIRONMENTS if args.env == "all" else [
        pair for pair in ENVIRONMENTS if f"V{pair[0]}_T{pair[1]}" == args.env
    ]
    if not envs:
        p.error("--env must be all or V20_T1 ... V60_T3")
    base = args.root / "results" / "results_policy_observation"
    output = base / "analysis" / "high_speed_straight"
    output.mkdir(parents=True, exist_ok=True)
    seed_rows = []
    for v, track in envs:
        env = f"V{v}_T{track}"
        folder = base / "inference" / f"V{v}" / f"T{track}"
        print(f"[START] {env}", flush=True)
        records, n_high, n_low_yaw = analyse_environment(folder, env, v, args)
        seed_rows.extend(records)
        print(f"[DONE] {env}: 60000 observations, high-speed={n_high}, "
              f"high-speed low-yaw={n_low_yaw}; 50 seeds", flush=True)
    by_seed = pd.DataFrame(seed_rows)
    summary = summarize_seed_rows(by_seed, args.min_obs_per_seed)
    selectivity = selectivity_table(by_seed, args.min_obs_per_seed)
    by_seed.to_csv(output / "high_speed_straight_by_seed.csv", index=False,
                   encoding="utf-8-sig")
    summary.to_csv(output / "high_speed_straight_summary.csv", index=False,
                   encoding="utf-8-sig")
    selectivity.to_csv(output / "straight_vs_corner_selectivity.csv", index=False,
                       encoding="utf-8-sig")
    # For --env <one>, unavailable envs are NaN in the figure and left blank.
    plot_straight_summary(summary, output)
    focus = summary[(summary.source_policy == "ALL") &
                    (summary.group.isin(["HIGH_SPEED_LOW_YAW",
                                        "HIGH_SPEED_STRAIGHT_STRICT"]))]
    print("\n=== HIGH-SPEED NEAR-STRAIGHT / PGPPO - UNIFORM ===")
    for r in focus.itertuples():
        print(f"{r.environment:7s} | {r.group:27s} | "
              f"seed={r.n_seeds_used:2d}/50 | "
              f"PGPPO={r.PGPPO_throttle_mean:+.4f}, "
              f"UNIFORM={r.UNIFORM_throttle_mean:+.4f} | "
              f"delta={r.PGPPO_minus_UNIFORM_mean:+.4f} "
              f"95%CI=[{r.PGPPO_minus_UNIFORM_ci95_low:+.4f}, "
              f"{r.PGPPO_minus_UNIFORM_ci95_high:+.4f}] | "
              f"{r.pgppo_vs_uniform_ci_status}")
    print("\n=== MATCHED HIGH-SPEED CORNER - STRAIGHT SELECTIVITY ===")
    q = selectivity[(selectivity.source_policy == "ALL") &
                    (selectivity.type == "STRICT_PPO_STEER_AND_Q")]
    print(q[["environment", "n_seeds_used", "corner_minus_straight_delta",
             "ci95_low", "ci95_high"]].to_string(index=False))
    print("\nINTERPRETATION: PGPPO_HIGHER requires positive paired 95% CI; "
          "otherwise, high-speed straight preservation is NOT confirmed.")
    print("NOTE: observed low yaw + PPO low steer are proxies, NOT proof of "
          "actual road straightness.")
    print("NOTE: sample sets differ across seeds, but are identical across policies "
          "within each paired seed. No training or inference was performed.")
    print(f"RESULTS: {output}")
    print("ANALYSIS COMPLETE")


if __name__ == "__main__":
    main()
