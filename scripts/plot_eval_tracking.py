"""Plot the per-target results of ``eval_standing_tracking.py``.

Usage::

    python scripts/plot_eval_tracking.py logs/eval/flat.json --out logs/figures/eval_flat.png
"""

from __future__ import annotations

import argparse
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("json", type=str)
    parser.add_argument("--out", type=str, default=None)
    parser.add_argument("--title", type=str, default=None)
    args = parser.parse_args()

    with open(args.json, encoding="utf-8") as fh:
        data = json.load(fh)
    rows = data["rows"]
    summary = data["summary"]
    rows = sorted(rows, key=lambda r: r["err_cmd_mean_m"])

    fig, axes = plt.subplots(1, 2, figsize=(15, 6))

    # -- per-target bars -------------------------------------------------------------------
    ax = axes[0]
    labels = [f"{r['target'][0]:.2f},{r['target'][1]:+.2f},{r['target'][2]:.2f}" for r in rows]
    errs = [100 * r["err_cmd_mean_m"] for r in rows]
    colors = plt.cm.viridis(np.linspace(0.15, 0.85, len(rows)))
    ax.barh(range(len(rows)), errs, color=colors)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels(labels, fontsize=6)
    ax.invert_yaxis()
    ax.set_xlabel(f"mean position error [cm] (cmd frame: xy in link0, z {summary.get('z_frame', 'world')})")
    ax.set_title("per-target tracking error")
    ax.grid(axis="x", alpha=0.3)
    for i, e in enumerate(errs):
        ax.text(e + 0.5, i, f"{e:.1f}", va="center", fontsize=5)
    ax.set_xlim(0, max(errs) * 1.15 + 1)

    # -- error vs target height ------------------------------------------------------------
    ax = axes[1]
    for z in sorted({r["target"][2] for r in rows}):
        sel = [r for r in rows if r["target"][2] == z]
        ax.scatter(
            [100 * r["err_cmd_mean_m"] for r in sel],
            [r["target"][0] for r in sel],
            label=f"z={z:.2f} m",
            s=45,
            alpha=0.85,
        )
    ax.set_xlabel("mean position error [cm]")
    ax.set_ylabel("target x [m] (from link0)")
    ax.set_title("error vs target distance / height")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)

    fig.suptitle(
        f"{args.title or os.path.basename(args.json)} | terrain={summary['terrain']} z={summary.get('z_frame','world')}  "
        f"median={100 * summary['err_cmd_median_m']:.1f} cm  p90={100 * summary['err_cmd_p90_m']:.1f} cm  "
        f"|<5cm targets|={100 * summary['frac_targets_mean_lt_5cm']:.0f}%  "
        f"base drift={100 * summary['base_drift_xy_median_m']:.1f} cm  falls={summary['n_fell']}",
        fontsize=10,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.94))

    out = args.out or os.path.join("logs", "figures", os.path.splitext(os.path.basename(args.json))[0] + ".png")
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    fig.savefig(out, dpi=140)
    print(f"saved {out}")


if __name__ == "__main__":
    main()