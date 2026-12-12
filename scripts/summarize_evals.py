"""Print the standing-tracking metrics of every evaluation JSON as one table.

Usage::

    python scripts/summarize_evals.py            # all logs/eval/*.json
    python scripts/summarize_evals.py a.json b.json

Every row is read straight from the JSON written by ``scripts/eval_standing_tracking.py``, so the
table can be regenerated without re-running the simulator.
"""

from __future__ import annotations

import glob
import json
import os
import sys


def main(paths: list[str]) -> None:
    if not paths:
        paths = sorted(glob.glob(os.path.join("logs", "eval", "*.json")))
    if not paths:
        raise SystemExit("no evaluation JSON found (run scripts/eval_standing_tracking.py first)")

    header = (
        f"{'case':44s} {'median':>7s} {'p90':>7s} {'<5cm':>6s} {'<8cm':>6s} "
        f"{'drift':>7s} {'height':>7s} {'tilt':>6s} {'falls':>5s}"
    )
    print(header)
    print("-" * len(header))
    for path in paths:
        with open(path, encoding="utf-8") as fh:
            data = json.load(fh)
        s = data["summary"]
        label = s.get("checkpoint", os.path.basename(path)).replace(".pt", "")
        run = os.path.basename(os.path.dirname(s.get("checkpoint_path", "")))
        name = f"{run}/{label} [{s.get('terrain', '?')}]"
        print(
            f"{name:44s} {100 * s['err_cmd_median_m']:6.1f} {100 * s['err_cmd_p90_m']:6.1f} "
            f"{100 * s['frac_targets_mean_lt_5cm']:5.0f}% {100 * s['frac_targets_mean_lt_8cm']:5.0f}% "
            f"{100 * s['base_drift_xy_median_m']:6.1f} {s['base_height_median_m']:7.3f} "
            f"{s['tilt_max_rad']:6.2f} {s['n_fell']:5d}"
        )
    print("\ncolumns: median/p90 = end-effector position error in the mixed command frame [cm];")
    print("<5cm/<8cm = fraction of the 27 grid targets whose mean error is below the threshold;")
    print("drift = base xy displacement during the 3 s hold [cm]; height = base height [m];")
    print("tilt = max base tilt [rad]; falls = environments with base height < 0.15 m or tilt > 0.7 rad.")


if __name__ == "__main__":
    main(sys.argv[1:])