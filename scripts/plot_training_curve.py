"""Plot the RSL-RL training curves of a LeggedManip_Lab run from its TensorBoard events.

Usage::

    python scripts/plot_training_curve.py --run-dir logs/rsl_rl/go2_piper_x_wbc_rough/2026-12-11_19-22-08 \
        --out-dir logs/figures

Writes ``training_curves.png`` with the interesting panels and ``training_summary.json`` with
the last value of every plotted scalar, so the numbers can be quoted without re-reading the
event file.
"""

from __future__ import annotations

import argparse
import json
import os
import re

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

# panels: (title, [tags], y-label)
PANELS = [
    (
        "task reward",
        [
            ("Episode_Reward/end_effector_position_tracking_exp", "ee position"),
            ("Episode_Reward/end_effector_orientation_tracking", "ee orientation"),
            ("Episode_Reward/track_lin_vel_xy_exp", "lin vel"),
            ("Episode_Reward/track_ang_vel_z_exp", "ang vel"),
        ],
    ),
    (
        "end-effector tracking error (episode mean)",
        [
            ("Metrics/ee_pose/position_error", "position [m]"),
            ("Metrics/ee_pose/orientation_error", "orientation [rad]"),
        ],
    ),
    (
        "budget / termination",
        [
            ("Episode_Termination/base_contact", "base contact"),
            ("Episode_Termination/bad_orientation", "bad orientation"),
            ("Episode_Termination/time_out", "time out"),
            ("Episode_Termination/terrain_out_of_bounds", "out of bounds"),
        ],
    ),
    (
        "total reward (other terms kept)",
        [
            ("Episode_Reward/joint_power", "joint power"),
            ("Episode_Reward/action_rate_l2", "action rate"),
            ("Episode_Reward/feet_long_air", "feet long air"),
        ],
    ),
    (
        "terrain curriculum",
        [("Curriculum/terrain_levels", "mean terrain level")],
    ),
    (
        "policy loss",
        [
            ("Loss/mean_noise_std", "noise std"),
            ("Loss/value_function", "value loss"),
            ("Loss/surrogate", "surrogate loss"),
        ],
    ),
]


def load(run_dir: str) -> dict[str, tuple[list[int], list[float]]]:
    acc = EventAccumulator(run_dir, size_guidance={"scalars": 0})
    acc.Reload()
    out = {}
    for tag in acc.Tags().get("scalars", []):
        events = acc.Scalars(tag)
        out[tag] = ([e.step for e in events], [e.value for e in events])
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--out-dir", default="logs/figures")
    parser.add_argument("--smooth", type=int, default=5, help="Moving-average window (0 = raw).")
    args = parser.parse_args()

    data = load(args.run_dir)
    os.makedirs(args.out_dir, exist_ok=True)
    if not data:
        raise SystemExit(f"No scalar events under {args.run_dir}")

    fig, axes = plt.subplots(2, 3, figsize=(18, 9))
    summary = {}
    for ax, (title, series) in zip(axes.flat, PANELS):
        plotted = False
        for tag, label in series:
            if tag not in data:
                continue
            steps, values = data[tag]
            if args.smooth > 1 and len(values) > args.smooth:
                k = args.smooth
                values = [sum(values[max(0, i - k + 1) : i + 1]) / len(values[max(0, i - k + 1) : i + 1]) for i in range(len(values))]
            ax.plot(steps, values, label=label, linewidth=1.2)
            summary[tag] = {"last": data[tag][1][-1], "n": len(data[tag][1])}
            plotted = True
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("iteration")
        ax.grid(alpha=0.3)
        if plotted:
            ax.legend(fontsize=8)
    fig.tight_layout()
    png = os.path.join(args.out_dir, "training_curves.png")
    fig.savefig(png, dpi=130)
    print(f"saved {png}")

    # a couple of "headline" scalars, smoothed over the whole run
    for tag in ("Train/mean_reward",):
        if tag in data:
            summary[tag] = {"last": data[tag][1][-1], "n": len(data[tag][1])}

    with open(os.path.join(args.out_dir, "training_summary.json"), "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)
    for tag, s in sorted(summary.items()):
        print(f"{tag:60s} last={s['last']:.4f}  (n={s['n']})")


if __name__ == "__main__":
    main()