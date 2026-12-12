"""Print which configuration each Go2 + PiPER-X task id resolves to.

This is the quick way to confirm that the *default* task id runs the intended recipe: the commands in
the README use `GO2-PIPER-X-WBC`, so that id must point at the current (fixed + constrained) config and
not at the historical one in `wbc_env_cfg.py`.

Launching Isaac Sim is required because importing the task package pulls in `isaaclab`, which needs the
simulation runtime (`pxr`) even though nothing here is simulated.

Example::

    scripts\\run_env.bat scripts\\print_task_registry.py --headless
"""

from __future__ import annotations

import argparse
import sys

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="Print the config each Go2 + PiPER-X task id resolves to.")
AppLauncher.add_app_launcher_args(parser)
args_cli, _ = parser.parse_known_args()

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import gymnasium as gym  # noqa: E402

import LeggedManip_Lab.tasks  # noqa: F401,E402

IDS = [
    "GO2-PIPER-X-WBC",
    "GO2-PIPER-X-WBC-Play",
    "GO2-PIPER-X-WBC-V1-Play",
    "GO2-PIPER-X-WBC-V2",
    "GO2-PIPER-X-WBC-V2-Play",
    "GO2-PIPER-X-WBC-V3",
    "GO2-PIPER-X-WBC-V3-Play",
    "GO2-PIPER-X-STAND",
]

print()
for task_id in IDS:
    try:
        spec = gym.spec(task_id)
    except Exception as exc:  # noqa: BLE001 - a missing registration is the point of the check
        print(f"{task_id:28s} -> NOT REGISTERED ({exc})")
        continue
    env_cfg = spec.kwargs["env_cfg_entry_point"].rsplit(".", 1)[-1]
    agent_cfg = spec.kwargs["rsl_rl_cfg_entry_point"].rsplit(":", 1)[-1]
    print(f"{task_id:28s} -> {env_cfg:42s} | {agent_cfg}")

print("\nThe README trains 'GO2-PIPER-X-WBC'; its env config must be Go2PiperXWBCV3EnvCfg.")
simulation_app.close()
sys.exit(0)