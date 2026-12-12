"""Standalone (no Isaac Sim) unit test of the stateful termination term.

Under test (imported for real, from disk):
    source/LeggedManip_Lab/LeggedManip_Lab/tasks/manager_based/leggedmanip_lab/mdp/terminations.py
    class ``EndEffectorPoseTrackingOutOfTolerance``

How it works
------------
``terminations.py`` imports ``isaaclab.managers`` (which imports ``omni``) and ``.rewards``
(which imports ``isaaclab.assets`` / ``isaaclab.sensors`` -> ``carb`` / ``pxr``), so the real
modules cannot be imported without a running Isaac Sim app in this process.  This script therefore

1. installs *minimal* fake ``isaaclab`` sub-modules in ``sys.modules`` -- only the names the two
   modules need at import time, plus a faithful re-creation of ``ManagerTermBase`` whose full body
   is shown in ``isaaclab/managers/manager_base.py`` lines 61-102 (it only stores ``cfg``/``_env``
   and exposes ``num_envs``/``device``) -- and
2. loads the *real* ``rewards.py`` and ``terminations.py`` files with ``importlib`` under their
   real package names, so the class under test is the production code, not a copy.

The asset math and the command are *not* emulated: ``terminations.end_effector_position_error``
(and ``terminations.orientation_command_error``) are monkeypatched with stubs that return a tensor
this script controls, and ``env.command_manager.get_term(name).command_counter`` is a plain tensor
this script advances.  That isolates the thing under test -- the timer / reset / tolerance / warmup
logic -- from PhysX.  ``terminations._current_tolerance`` is left as the *real* helper imported from
``rewards.py`` so the shared-tolerance resolution is exercised for real.

Run with the Isaac Sim python (it only needs torch; no app, no GPU):

    D:\\Users\\13694\\miniconda3\\envs\\env_isaaclab\\python.exe scripts\\test_ee_termination_mock.py

Exit code is 0 only if every case passes.
"""

from __future__ import annotations

import ast
import hashlib
import importlib.util
import inspect
import pathlib
import sys
import types

import torch

# ---------------------------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------------------------
REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
LAB_PKG = REPO_ROOT / "source" / "LeggedManip_Lab" / "LeggedManip_Lab"
DEEPER = LAB_PKG / "tasks" / "manager_based" / "leggedmanip_lab"
MDP_DIR = DEEPER / "mdp"
V3_CFG = DEEPER / "config" / "go2_piper_x" / "wbc_v3_env_cfg.py"

TERMINATIONS_PY = MDP_DIR / "terminations.py"
REWARDS_PY = MDP_DIR / "rewards.py"

# ---------------------------------------------------------------------------------------------
# PASS / FAIL bookkeeping
# ---------------------------------------------------------------------------------------------
_RESULTS: list[tuple[str, bool, str]] = []


def check(name: str, ok: bool, detail: str = "") -> bool:
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f" - {detail}" if detail else ""))
    _RESULTS.append((name, ok, detail))
    return ok


def _sha256(path: pathlib.Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _show_float(x) -> str:
    if isinstance(x, torch.Tensor):
        return "[" + ", ".join(f"{float(v):.9f}" for v in x.flatten()) + "]"
    return f"{float(x):.9f}"


# ---------------------------------------------------------------------------------------------
# 1. Minimal isaaclab stubs  (only what rewards.py / terminations.py import)
# ---------------------------------------------------------------------------------------------
class _StubManagerTermBase:
    """Faithful copy of ``ManagerTermBase`` (manager_base.py lines 61-102) minus ``serialize``.

    Only the members that ``EndEffectorPoseTrackingOutOfTolerance`` actually depends on are kept:
    ``__init__`` stores ``cfg``/``_env``; ``num_envs``/``device`` read from ``_env``; ``reset`` and
    ``__call__`` are the ones the subclass overrides.
    """

    def __init__(self, cfg, env):
        self.cfg = cfg
        self._env = env

    @property
    def num_envs(self) -> int:
        return self._env.num_envs

    @property
    def device(self):
        return self._env.device

    @property
    def __name__(self) -> str:
        return self.__class__.__name__

    def reset(self, env_ids=None) -> None:
        pass

    def __call__(self, *args):
        raise NotImplementedError("The method '__call__' should be implemented by the subclass.")


class _StubSceneEntityCfg:
    """Stand-in for ``isaaclab.managers.SceneEntityCfg`` (only fields the term reads)."""

    def __init__(self, name: str, joint_names=None, body_names=None, **kwargs):
        self.name = name
        self.joint_names = joint_names
        self.body_names = body_names
        self.body_ids = None
        self.joint_ids = None


class _StubManagerTermBaseCfg:
    def __init__(self, func=None, params=None):
        self.func = func
        self.params = dict(params or {})


class _StubTerminationTermCfg(_StubManagerTermBaseCfg):
    def __init__(self, func=None, params=None, time_out: bool = False):
        super().__init__(func=func, params=params)
        self.time_out = time_out


class _StubRewardTermCfg(_StubManagerTermBaseCfg):
    def __init__(self, func=None, params=None, weight: float = 1.0):
        super().__init__(func=func, params=params)
        self.weight = weight


def _install_isaaclab_stubs() -> None:
    """Insert the fake modules into ``sys.modules``; no real isaaclab import is attempted."""

    def mod(name: str, package: bool = False) -> types.ModuleType:
        m = types.ModuleType(name)
        if package:
            m.__path__ = []
        sys.modules[name] = m
        parent, _, child = name.rpartition(".")
        if parent and parent in sys.modules:
            setattr(sys.modules[parent], child, m)
        return m

    mod("isaaclab", package=True)
    mod("isaaclab.managers")
    mod("isaaclab.assets")
    mod("isaaclab.sensors")
    utils = mod("isaaclab.utils", package=True)
    math_mod = mod("isaaclab.utils.math")
    mod("isaaclab.envs")
    utils.math = math_mod

    managers = sys.modules["isaaclab.managers"]
    managers.ManagerTermBase = _StubManagerTermBase
    managers.ManagerBase = object
    managers.SceneEntityCfg = _StubSceneEntityCfg
    managers.ManagerTermBaseCfg = _StubManagerTermBaseCfg
    managers.TerminationTermCfg = _StubTerminationTermCfg
    # rewards.py also imports RewardTermCfg (the alignment term is a class term too)
    managers.RewardTermCfg = _StubRewardTermCfg
    managers._StubManagerTermBase = _StubManagerTermBase  # handy for the issubclass check

    # rewards.py does ``from isaaclab.utils.math import (...)``; these are never reached because the
    # error functions are monkeypatched, so make them loud if they ever get called.
    def _unreachable(math_name: str):
        def _fn(*args, **kwargs):
            raise AssertionError(
                f"isaaclab.utils.math.{math_name} must not be called in this mock test"
            )

        return _fn

    for math_name in (
        "combine_frame_transforms",
        "quat_error_magnitude",
        "quat_mul",
        "quat_apply_inverse",
        "quat_apply",
        "compute_pose_error",
        "quat_from_euler_xyz",
        "quat_unique",
        "quat_conjugate",
        "axis_angle_from_quat",
    ):
        setattr(math_mod, math_name, _unreachable(math_name))

    sys.modules["isaaclab.assets"].Articulation = type("Articulation", (), {})
    sys.modules["isaaclab.assets"].RigidObject = type("RigidObject", (), {})
    sys.modules["isaaclab.sensors"].ContactSensor = type("ContactSensor", (), {})
    sys.modules["isaaclab.envs"].ManagerBasedRLEnv = type("ManagerBasedRLEnv", (), {})


# ---------------------------------------------------------------------------------------------
# 2. Load the REAL modules from disk under their real package names
# ---------------------------------------------------------------------------------------------
def _install_real_package_chain() -> None:
    """Create the (empty) package chain so the relative import ``from .rewards import ...`` works."""
    chain = [
        ("LeggedManip_Lab", LAB_PKG),
        ("LeggedManip_Lab.tasks", LAB_PKG / "tasks"),
        ("LeggedManip_Lab.tasks.manager_based", LAB_PKG / "tasks" / "manager_based"),
        (
            "LeggedManip_Lab.tasks.manager_based.leggedmanip_lab",
            LAB_PKG / "tasks" / "manager_based" / "leggedmanip_lab",
        ),
        ("LeggedManip_Lab.tasks.manager_based.leggedmanip_lab.mdp", MDP_DIR),
    ]
    for name, path in chain:
        mod = types.ModuleType(name)
        mod.__path__ = [str(path)]
        mod.__package__ = name
        mod.__file__ = str(path / "__init__.py")
        sys.modules[name] = mod
        parent, _, child = name.rpartition(".")
        if parent:
            setattr(sys.modules[parent], child, mod)


def _load_real_module(name: str, path: pathlib.Path) -> types.ModuleType:
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot build an import spec for {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)  # <- executes the real file
    parent, _, child = name.rpartition(".")
    setattr(sys.modules[parent], child, module)
    return module


def load_modules_under_test():
    _install_isaaclab_stubs()
    _install_real_package_chain()
    pkg = "LeggedManip_Lab.tasks.manager_based.leggedmanip_lab.mdp"
    rewards = _load_real_module(f"{pkg}.rewards", REWARDS_PY)
    terminations = _load_real_module(f"{pkg}.terminations", TERMINATIONS_PY)
    return rewards, terminations


# ---------------------------------------------------------------------------------------------
# 3. Fake env / command / asset objects (plain Python + torch)
# ---------------------------------------------------------------------------------------------
class FakeCommandTerm:
    def __init__(self, num_envs: int, device):
        self.command_counter = torch.zeros(num_envs, dtype=torch.long, device=device)


class FakeCommandManager:
    def __init__(self, num_envs: int, device):
        self.num_envs = num_envs
        self.device = device
        self.term = FakeCommandTerm(num_envs, device)

    def get_term(self, name: str) -> FakeCommandTerm:  # only the piece the term under test uses
        if name != "ee_pose":
            raise KeyError(f"unexpected command term requested: {name!r}")
        return self.term

    def get_command(self, name: str):
        raise AssertionError("get_command must not be reached: the error fn is stubbed")

    @property
    def command_counter(self) -> torch.Tensor:
        return self.term.command_counter


class FakeEnv:
    def __init__(self, num_envs: int = 4, device: str = "cpu", step_dt: float = 0.02,
                 ee_pose_tolerance=None):
        self.num_envs = num_envs
        self.device = device
        self.step_dt = step_dt
        self.common_step_counter = 0
        self.command_manager = FakeCommandManager(num_envs, device)
        if ee_pose_tolerance is not None:
            self.ee_pose_tolerance = ee_pose_tolerance


class FakeData:
    def __init__(self, num_envs: int, device):
        self.body_pos_w = torch.zeros(num_envs, 3, 3, device=device)
        self.body_quat_w = torch.zeros(num_envs, 3, 4, device=device)
        self.body_quat_w[..., 0] = 1.0


class FakeAsset:
    def __init__(self, num_envs: int, device):
        self.data = FakeData(num_envs, device)

    def find_bodies(self, name):
        return ([0], ["link0"])


# --- the controlled stand-ins for the real asset math -----------------------------------------
STATE: dict[str, torch.Tensor | None] = {"pos_error": None, "ori_error": None}
POS_CALLS: list[dict] = []
ORI_CALLS: list[dict] = []


def fake_end_effector_position_error(env, command_name, asset_cfg, link0_name="link0",
                                     ground_relative_z=False, ground_body_name=".*_foot"):
    POS_CALLS.append(
        dict(
            command_name=command_name,
            asset_cfg=asset_cfg,
            link0_name=link0_name,
            ground_relative_z=ground_relative_z,
            ground_body_name=ground_body_name,
        )
    )
    err = STATE["pos_error"]
    if err is None:
        raise AssertionError("test bug: STATE['pos_error'] was not set before the call")
    return err


def fake_orientation_command_error(env, command_name, asset_cfg):
    ORI_CALLS.append(dict(command_name=command_name, asset_cfg=asset_cfg))
    err = STATE["ori_error"]
    if err is None:
        return torch.zeros(env.num_envs, device=env.device)
    return err


# ---------------------------------------------------------------------------------------------
# 4. Test plumbing
# ---------------------------------------------------------------------------------------------
class Sim:
    """Drives the term under test one env-step at a time, in the real env's ordering.

    ``ManagerBasedRLEnv.step`` increments ``common_step_counter`` *before* calling
    ``termination_manager.compute()`` (manager_based_rl_env.py lines 202-204); mirrored here so the
    warmup case sees the same global time the real term would see.
    """

    def __init__(self, term, env: FakeEnv, params: dict):
        self.term = term
        self.env = env
        self.params = params
        self.steps = 0
        self.out = []

    def step(self, errors) -> torch.Tensor:
        if not torch.is_tensor(errors):
            errors = torch.tensor(errors, dtype=torch.float32).reshape(-1, 1)
            errors = torch.cat([errors, torch.zeros_like(errors), torch.zeros_like(errors)], dim=1)
        STATE["pos_error"] = errors
        self.env.common_step_counter += 1
        self.steps += 1
        if POS_CALLS:
            pass
        expired = self.term(self.env, **self.params)
        self.out.append(expired.clone())
        return expired

    def step_norms(self, norms) -> torch.Tensor:
        if not torch.is_tensor(norms):
            norms = torch.tensor(norms, dtype=torch.float32)
        return self.step(torch.stack([norms, torch.zeros_like(norms), torch.zeros_like(norms)], dim=1))

    def first_fire_step(self):
        for i, out in enumerate(self.out, start=1):
            if bool(out.any()):
                return i
        return None

    def fired_any(self) -> bool:
        return any(bool(out.any()) for out in self.out)


def make_term_class():
    """Fetch the class under test from the *real* module."""
    pkg = "LeggedManip_Lab.tasks.manager_based.leggedmanip_lab.mdp"
    terminations = sys.modules[f"{pkg}.terminations"]
    cls = terminations.EndEffectorPoseTrackingOutOfTolerance
    # prove where it came from
    src_file = pathlib.Path(inspect.getsourcefile(cls)).resolve()
    assert src_file == TERMINATIONS_PY.resolve(), f"class came from {src_file}, expected {TERMINATIONS_PY}"
    return cls


def make_params(**overrides) -> dict:
    params = {
        "command_name": "ee_pose",
        "tolerance": 0.25,
        "timeout_s": 0.3,
        "asset_cfg": _StubSceneEntityCfg("robot", body_names="end_effector"),
        "link0_name": "link0",
        "ground_relative_z": True,
        "ground_body_name": ".*_foot",
        "orientation_tolerance": None,
        "warmup_time_s": 0.0,
    }
    params.update(overrides)
    return params


def build(term_cls, num_envs: int = 4, step_dt: float = 0.02, tolerance_attr=None,
          params: dict | None = None, orientation_error=None):
    """Create a fake env + cfg + term instance, and point the stubs at that env."""
    STATE["pos_error"] = None
    STATE["ori_error"] = orientation_error
    POS_CALLS.clear()
    ORI_CALLS.clear()
    params = params if params is not None else make_params()
    env = FakeEnv(num_envs=num_envs, step_dt=step_dt, ee_pose_tolerance=tolerance_attr)
    cfg = _StubTerminationTermCfg(func=term_cls, params=params)
    term = term_cls(cfg=cfg, env=env)  # manager calls term_cfg.func(cfg=..., env=...) (line 418)
    return env, term, params, Sim(term, env, params)


# ---------------------------------------------------------------------------------------------
# 5. The cases
# ---------------------------------------------------------------------------------------------
def case1_inside_tolerance(term_cls) -> None:
    print("\n--- case 1: continuously inside tolerance -> never fires ---")
    env, term, params, sim = build(term_cls, num_envs=4, step_dt=0.02)
    fired = False
    for _ in range(200):  # 4 s of simulated time at dt=0.02
        out = sim.step_norms([0.0, 0.05, 0.24, 0.10])
        fired |= bool(out.any())
    check(
        "case 1: inside tolerance for 200 steps (4.0 s) -> no termination",
        not fired,
        f"timer={_show_float(term._out_of_tolerance_time)} s, "
        f"max_timer_metric={float(term.metrics['out_of_tolerance_time_max']):.6f}",
    )
    check(
        "case 1: out_of_tolerance_ratio is 0 when always inside",
        float(term.metrics["out_of_tolerance_ratio"]) == 0.0,
        f"ratio={float(term.metrics['out_of_tolerance_ratio']):.3f}",
    )


def case2_outside_until_timeout(term_cls) -> None:
    print("\n--- case 2: continuously outside -> fires at/after timeout_s ---")
    dt, timeout = 0.02, 0.3
    env, term, params, sim = build(term_cls, num_envs=2, step_dt=dt)
    for _ in range(40):  # 0.8 s, well past the 0.3 s timeout
        sim.step_norms([1.0, 1.0])
        if sim.fired_any():
            break
    fire_step = sim.first_fire_step()
    first_out = next(i for i, o in enumerate(sim.out, start=1) if bool(o.any()))
    sim_time = fire_step * dt
    before = sim.out[: first_out - 1]
    check(
        "case 2: does not fire before timeout_s",
        all(not bool(o.any()) for o in before),
        f"no fire in first {first_out - 1} steps ({(first_out - 1) * dt:.2f} s)",
    )
    check(
        "case 2: fires in [0.30, 0.36] s of continuous error",
        0.30 <= sim_time <= 0.36 + 1e-9,
        f"first fire at step {fire_step} = {sim_time:.4f} s "
        f"(timer={_show_float(term._out_of_tolerance_time)} s, expected ceil(0.3/0.02)=15 steps)",
    )
    check(
        "case 2: the returned mask is a bool tensor of shape (num_envs,)",
        sim.out[0].dtype == torch.bool and tuple(sim.out[0].shape) == (2,),
        f"dtype={sim.out[0].dtype}, shape={tuple(sim.out[0].shape)}",
    )
    check(
        "case 2: keeps firing while still outside",
        bool(sim.out[-1].all()),
        f"last output={sim.out[-1].tolist()}",
    )


def case3_brief_excursions(term_cls) -> None:
    print("\n--- case 3: brief excursions reset the timer (continuity, not cumulation) ---")
    dt, timeout = 0.02, 0.3
    env, term, params, sim = build(term_cls, num_envs=2, step_dt=dt)
    # 10 steps outside (0.20 s), 5 steps inside, x10 -> 2.0 s cumulative outside time
    for _ in range(10):
        for _ in range(10):
            sim.step_norms([1.0, 0.0])  # env1 always inside
        for _ in range(5):
            sim.step_norms([0.0, 0.0])
    check(
        "case 3: 2.0 s of cumulative out-of-tolerance time in 0.2 s bursts -> never fires",
        not sim.fired_any(),
        f"sum of bursts={10 * 10 * dt:.2f} s > timeout_s={timeout} s; "
        f"max timer seen={_show_float(term._out_of_tolerance_time)} s",
    )
    check(
        "case 3: timer is 0 whenever the end effector is back inside",
        all(bool(o.any()) is False for o in sim.out[-5:]),
        f"last 5 outputs={[bool(o.any()) for o in sim.out[-5:]]}",
    )

    # a single excursion one step short of the timeout must not fire ...
    env2, term2, params2, sim2 = build(term_cls, num_envs=1, step_dt=dt)
    for _ in range(14):
        sim2.step_norms([1.0])
    just_below = sim2.out[-1]
    for _ in range(3):
        sim2.step_norms([0.0])
    sim2.step_norms([1.0])
    check(
        "case 3: a 14-step (0.28 s) excursion does not fire, and the next step restarts at dt",
        not bool(just_below.any()) and not sim2.fired_any()
        and abs(float(term2._out_of_tolerance_time[0]) - dt) < 1e-6,
        f"output at 0.28 s={bool(just_below.any())}, timer after re-entry+1 step="
        f"{_show_float(term2._out_of_tolerance_time)} s",
    )


def case4_command_resample(term_cls) -> None:
    print("\n--- case 4: a command resample resets the timer ---")
    dt = 0.02
    env, term, params, sim = build(term_cls, num_envs=4, step_dt=dt)
    for _ in range(10):  # 0.20 s of continuous error on every env
        sim.step_norms([1.0, 1.0, 1.0, 1.0])
    before = term._out_of_tolerance_time.clone()
    check(
        "case 4: 10 out-of-tolerance steps accumulate 0.20 s on every env",
        torch.allclose(before, torch.tensor([0.2, 0.2, 0.2, 0.2]), atol=1e-5),
        f"timer before resample={_show_float(before)} s",
    )
    # the command term resamples for envs 1 and 2 only (command_manager.py line 188: counter += 1)
    env.command_manager.command_counter[[1, 2]] += 1
    out = sim.step_norms([1.0, 1.0, 1.0, 1.0])
    after = term._out_of_tolerance_time.clone()
    check(
        "case 4: the resampled envs' timers are cleared (restart at one step_dt), others keep counting",
        abs(float(after[0]) - 0.22) < 1e-5 and abs(float(after[1]) - dt) < 1e-5
        and abs(float(after[2]) - dt) < 1e-5 and abs(float(after[3]) - 0.22) < 1e-5,
        f"timer after resample={_show_float(after)} s (envs [1,2] resampled; expected 0.02)",
    )
    check(
        "case 4: the last-seen counter is updated to the new value",
        torch.equal(term._last_command_counter, env.command_manager.command_counter),
        f"stored={term._last_command_counter.tolist()} vs live={env.command_manager.command_counter.tolist()}",
    )
    # ... and a resample strictly prevents a fire that would otherwise happen on that step
    env2, term2, params2, sim2 = build(term_cls, num_envs=1, step_dt=dt)
    for _ in range(14):
        sim2.step_norms([1.0])
    env2.command_manager.command_counter[0] += 1
    out = sim2.step_norms([1.0])
    check(
        "case 4: a resample at the timeout boundary prevents the fire (new target = new attempt)",
        not bool(out.any()) and abs(float(term2._out_of_tolerance_time[0]) - dt) < 1e-6,
        f"timer after the boundary step={_show_float(term2._out_of_tolerance_time)} s, "
        f"expired={bool(out.any())}",
    )


def case5_partial_reset(term_cls) -> None:
    print("\n--- case 5: reset(env_ids=subset) only clears the listed envs ---")
    env, term, params, sim = build(term_cls, num_envs=4, step_dt=0.02)
    term._out_of_tolerance_time = torch.tensor([0.10, 0.20, 0.30, 0.40])
    term.reset(env_ids=[1, 3])
    check(
        "case 5: reset(env_ids=[1, 3]) clears only envs 1 and 3",
        torch.allclose(term._out_of_tolerance_time, torch.tensor([0.10, 0.0, 0.30, 0.0])),
        f"timers={_show_float(term._out_of_tolerance_time)} s",
    )
    term._out_of_tolerance_time = torch.tensor([0.10, 0.20, 0.30, 0.40])
    term.reset(env_ids=torch.tensor([2], dtype=torch.long))
    check(
        "case 5: reset with a tensor of ids (as the termination manager passes) clears only env 2",
        torch.allclose(term._out_of_tolerance_time, torch.tensor([0.10, 0.20, 0.0, 0.40])),
        f"timers={_show_float(term._out_of_tolerance_time)} s",
    )
    term.reset(env_ids=None)
    check(
        "case 5: reset(None) clears every env",
        torch.allclose(term._out_of_tolerance_time, torch.zeros(4)),
        f"timers={_show_float(term._out_of_tolerance_time)} s",
    )
    # the manager calls it as ``term_cfg.func.reset(env_ids=env_ids)`` (termination_manager.py:150)
    term._out_of_tolerance_time = torch.ones(4)
    term.reset(env_ids=slice(None))  # what TerminationManager.reset passes when env_ids is None
    check(
        "case 5: reset(env_ids=slice(None)) (manager's None -> slice) also clears everything",
        torch.allclose(term._out_of_tolerance_time, torch.zeros(4)),
        f"timers={_show_float(term._out_of_tolerance_time)} s",
    )


def case6_shared_tolerance_attribute(term_cls) -> None:
    print("\n--- case 6: env.ee_pose_tolerance overrides the cfg tolerance in __call__ ---")
    dt = 0.02
    # cfg tolerance 0.25; a 0.20 m error is INSIDE the cfg value.  With env.ee_pose_tolerance=0.05
    # it must be treated as outside, i.e. it must fire -> the attribute wins.
    env_a, term_a, params_a, sim_a = build(term_cls, num_envs=1, step_dt=dt, tolerance_attr=0.05)
    check(
        "case 6: __init__ does not overwrite an existing env.ee_pose_tolerance",
        abs(float(env_a.ee_pose_tolerance) - 0.05) < 1e-9,
        f"env.ee_pose_tolerance={float(env_a.ee_pose_tolerance)} while cfg tolerance={params_a['tolerance']}",
    )
    for _ in range(20):
        sim_a.step_norms([0.20])
    fire_a = sim_a.first_fire_step()
    check(
        "case 6: small env.ee_pose_tolerance (0.05) makes a 0.20 m error fire",
        fire_a is not None and 15 <= fire_a <= 18,
        f"fired at step {fire_a} (cfg tolerance 0.25 alone would have kept it inside)",
    )

    # cfg tolerance 0.25 would say OUTSIDE for a 0.5 m error; env.ee_pose_tolerance=10.0 must win.
    env_b, term_b, params_b, sim_b = build(term_cls, num_envs=1, step_dt=dt, tolerance_attr=10.0)
    for _ in range(100):
        sim_b.step_norms([0.5])
    check(
        "case 6: large env.ee_pose_tolerance (10.0) keeps a 0.5 m error inside -> never fires",
        not sim_b.fired_any(),
        f"max timer={_show_float(term_b._out_of_tolerance_time)} s, 100 steps at dt={dt}",
    )

    # and when the env has no attribute, __init__ publishes the cfg value (single source of truth)
    env_c, term_c, params_c, sim_c = build(term_cls, num_envs=2, step_dt=dt, tolerance_attr=None)
    check(
        "case 6: a fresh env gets ee_pose_tolerance initialised from the cfg tolerance",
        hasattr(env_c, "ee_pose_tolerance") and abs(float(env_c.ee_pose_tolerance) - 0.25) < 1e-9,
        f"env.ee_pose_tolerance={float(env_c.ee_pose_tolerance)}",
    )
    # runtime tightening (what the curriculum does: env.ee_pose_tolerance = 0.1) must take effect
    env_c.ee_pose_tolerance = 0.10
    for _ in range(20):
        sim_c.step_norms([0.15, 0.15])
    check(
        "case 6: tightening env.ee_pose_tolerance at runtime takes effect (0.15 m now fires)",
        sim_c.first_fire_step() is not None,
        f"fired at step {sim_c.first_fire_step()} after attribute changed to 0.10",
    )


def case7_warmup(term_cls) -> None:
    print("\n--- case 7: warmup_time_s suppresses firing until global sim time passes it ---")
    dt, timeout, warmup = 0.02, 0.3, 10.0
    env, term, params, sim = build(term_cls, num_envs=2, step_dt=dt,
                                   params=make_params(warmup_time_s=warmup))
    # gate as the real code evaluates it: (common_step_counter * step_dt) < warmup_time_s
    first_ungated_step = next(k for k in range(1, 100000) if (k * dt) >= warmup)

    for _ in range(200):  # 4.0 s, timer 4 s >> timeout, but well below the 10 s warmup
        sim.step_norms([1.0, 1.0])
    early_fire = sim.fired_any()
    early_timer = term._out_of_tolerance_time.clone()
    check(
        "case 7: no fire while common_step_counter*step_dt < warmup_time_s, even though timer > timeout_s",
        (not early_fire) and min(float(v) for v in early_timer) > timeout,
        f"after 200 steps: sim_time={200 * dt:.2f} s < warmup={warmup} s, "
        f"timer={_show_float(early_timer)} s",
    )

    while sim.steps < first_ungated_step + 5:
        sim.step_norms([1.0, 1.0])
    fire_step = sim.first_fire_step()
    check(
        "case 7: it does fire once sim time passes warmup_time_s while still out of tolerance",
        fire_step is not None and fire_step == first_ungated_step,
        f"first ungated step={first_ungated_step} ({first_ungated_step * dt:.4f} s), "
        f"fired at step={fire_step} ({fire_step * dt:.4f} s) " if fire_step else "never fired",
    )
    # a warmup of 0 disables the gate (the V3 config uses 0.0)
    env2, term2, params2, sim2 = build(term_cls, num_envs=1, step_dt=dt,
                                       params=make_params(warmup_time_s=0.0))
    for _ in range(20):
        sim2.step_norms([1.0])
    check(
        "case 7: warmup_time_s=0.0 fires immediately after timeout_s (no gate)",
        sim2.first_fire_step() is not None and 15 <= sim2.first_fire_step() <= 18,
        f"fired at step {sim2.first_fire_step()}",
    )


def case8_orientation_branch(term_cls) -> None:
    """Bonus: the optional orientation gate (terminations.py lines 160-164)."""
    print("\n--- case 8 (bonus): orientation_tolerance appends the orientation error ---")
    dt = 0.02
    env, term, params, sim = build(
        term_cls,
        num_envs=2,
        step_dt=dt,
        tolerance_attr=None,
        params=make_params(orientation_tolerance=0.1),
        orientation_error=torch.tensor([0.5, 0.05]),
    )
    for _ in range(20):
        sim.step_norms([0.0, 0.0])  # position is inside tolerance on both envs
    check(
        "case 8: env0 (ori error 0.5 > 0.1 rad) fires, env1 (0.05 rad) does not",
        all(bool(o[0]) for o in sim.out[15:]) and all(not bool(o[1]) for o in sim.out),
        f"last output={sim.out[-1].tolist()}, orientation stub calls={len(ORI_CALLS)}",
    )


def case9_signature(term_cls) -> None:
    print("\n--- case 9: manager startup signature validation (_resolve_common_term_cfg) ---")
    params_v3 = read_v3_done_term_params()
    print(f"  V3 cfg DoneTerm params (parsed from {V3_CFG.name}): {list(params_v3)}")
    for key, value in params_v3.items():
        print(f"    {key} = {value!r}")

    # Exact replication of manager_base.py lines 347-374 for a *class* term created by the
    # termination manager (termination_manager.py line 270 passes min_argc=1):
    func_static = term_cls.__call__
    min_argc = 1 + 1  # min_argc from the termination manager + 1 for 'self'
    info = manager_signature_check("ee_pose_out_of_tolerance", term_cls, params_v3, min_argc=min_argc)
    print(f"  replicated check: min_argc={min_argc}, args={info['args']}")
    print(f"  args_without_defaults={info['args_without_defaults']}")
    print(f"  args_with_defaults={info['args_with_defaults']}")
    print(f"  cfg param keys={info['term_params']}")
    print(f"  compared signature params={info['compared']}")
    print(f"  missing (in cfg, not in signature)={info['missing']}")
    print(f"  extra   (in signature, not in cfg)={info['extra']}")
    check(
        "case 9: __call__ signature covers exactly the V3 cfg params (manager check would pass)",
        info["missing"] == [] and info["extra"] == [] and info["passed"],
        f"{len(params_v3)} cfg params vs {len(info['compared'])} signature params, "
        f"missing={info['missing']}, extra={info['extra']}",
    )
    check(
        "case 9: the class is a ManagerTermBase subclass (manager issubclass check, line 348)",
        issubclass(term_cls, _StubManagerTermBase),
        f"{term_cls.__name__} MRO includes the ManagerTermBase stand-in",
    )
    # the class must also *instantiate* with the exact V3 params (no KeyError in __init__)
    params_for_init = dict(params_v3)
    params_for_init["asset_cfg"] = _StubSceneEntityCfg("robot", body_names="end_effector")
    STATE["pos_error"] = None
    env = FakeEnv(num_envs=2, ee_pose_tolerance=None)
    try:
        cfg = _StubTerminationTermCfg(func=term_cls, params=params_for_init)
        term = term_cls(cfg=cfg, env=env)
        ok, detail = True, f"term built, published env.ee_pose_tolerance={float(env.ee_pose_tolerance)}"
    except Exception as exc:  # noqa: BLE001 - report, do not crash the suite
        ok, detail = False, f"{type(exc).__name__}: {exc}"
    check("case 9: the term constructs from the exact V3 cfg params", ok, detail)


def manager_signature_check(term_name, func_cls, params: dict, min_argc: int = 2) -> dict:
    """Verbatim replication of ``ManagerBase._resolve_common_term_cfg`` signature validation."""
    term_params = list(params.keys())
    args = inspect.signature(func_cls.__call__).parameters
    args_with_defaults = [a for a in args if args[a].default is not inspect.Parameter.empty]
    args_without_defaults = [a for a in args if args[a].default is inspect.Parameter.empty]
    ordered = args_without_defaults + args_with_defaults
    passed = True
    missing: list[str] = []
    extra: list[str] = []
    compared: list[str] = []
    if len(ordered) > min_argc:
        compared = ordered[min_argc:]
        if set(compared) != set(term_params + args_with_defaults):
            passed = False
            missing = sorted(set(term_params) - set(compared))
            extra = sorted(set(compared) - set(term_params))
        else:
            missing, extra = [], []
    return dict(
        passed=passed,
        args=ordered,
        args_without_defaults=args_without_defaults,
        args_with_defaults=args_with_defaults,
        term_params=term_params,
        compared=compared,
        missing=missing,
        extra=extra,
    )


def read_v3_done_term_params() -> dict:
    """Parse the ``ee_pose_out_of_tolerance`` DoneTerm params out of the V3 cfg with ``ast``.

    Importing that config would drag in the whole isaaclab/gym stack, so the params are read
    statically instead; values that reference ``self.<attr>`` are resolved from the other literal
    assignments in the same file.
    """
    tree = ast.parse(V3_CFG.read_text(encoding="utf-8"))
    self_literals: dict[str, object] = {}
    params_node = None
    for node in ast.walk(tree):
        if not isinstance(node, ast.Assign) or len(node.targets) != 1:
            continue
        target_src = ast.unparse(node.targets[0])
        if target_src.startswith("self.") and isinstance(node.value, ast.Constant):
            self_literals[target_src] = node.value.value
        if "terminations.ee_pose_out_of_tolerance" in target_src and isinstance(node.value, ast.Call):
            for kw in node.value.keywords:
                if kw.arg == "params" and isinstance(kw.value, ast.Dict):
                    params_node = kw.value
    if params_node is None:
        raise RuntimeError(f"could not find the ee_pose_out_of_tolerance DoneTerm params in {V3_CFG}")
    params: dict[str, object] = {}
    for key_node, value_node in zip(params_node.keys, params_node.values):
        key = ast.literal_eval(key_node)
        try:
            params[key] = ast.literal_eval(value_node)
        except ValueError:
            src = ast.unparse(value_node)
            params[key] = self_literals.get(src, f"<cfg-ref {src}>")
    return params


# ---------------------------------------------------------------------------------------------
# 6. main
# ---------------------------------------------------------------------------------------------
def case11_production_timing(term_cls) -> None:
    """Bonus: the same rule at the *production* V3 numbers (real V3 timeout, real env step_dt).

    The V3 config uses ``timeout_s = 2.0`` and ``leggedmanip_lab_env_cfg.py`` sets
    ``sim.dt = 0.005`` with ``decimation = 4``, so ``step_dt = 0.02`` (env_cfg.py lines 544-547).
    """
    print("\n--- case 11 (bonus): firing step at the production V3 numbers (timeout 2.0 s, dt 0.02 s) ---")
    dt, timeout = 0.02, 2.0
    budget = int(timeout / dt)  # 100 steps == 2.0 s
    env, term, params, sim = build(term_cls, num_envs=2, step_dt=dt, tolerance_attr=None,
                                   params=make_params(timeout_s=timeout))
    for _ in range(budget + 6):
        sim.step_norms([1.0, 1.0])
    fire_step = sim.first_fire_step()
    check(
        "case 11: fires one step after the nominal timeout (float32 timer accumulator is "
        "1 ulp short of 2.0 at step 100)",
        fire_step in (budget, budget + 1),
        f"fired at step {fire_step} = {fire_step * dt if fire_step else 0:.3f} s, "
        f"nominal timeout={timeout} s = {budget} steps, timer at step {budget}="
        f"{_show_float(sim.out and term._out_of_tolerance_time)} s",
    )
    # quantified: the worst-case lateness of the >= comparison in float32, over the V3 numbers
    t = torch.zeros(1)
    n = 0
    while float(t) < timeout:
        n += 1
        t += dt
    lateness = (n * dt) - timeout
    check(
        "case 11: the float32 timer makes the fire at most one step_dt (20 ms) late - benign",
        lateness <= dt + 1e-9,
        f"fires after {n} steps = {n * dt:.4f} s, i.e. {lateness * 1000:.1f} ms after the 2.0 s timeout",
    )


def main() -> int:
    torch.set_grad_enabled(False)
    print("=" * 100)
    print("Mock (no Isaac Sim) unit test: EndEffectorPoseTrackingOutOfTolerance")
    print("=" * 100)
    rewards, terminations = load_modules_under_test()

    print(f"real rewards.py      : {rewards.__file__}")
    print(f"   sha256            : {_sha256(REWARDS_PY)}")
    print(f"real terminations.py : {terminations.__file__}")
    print(f"   sha256            : {_sha256(TERMINATIONS_PY)}")
    print(f"torch                : {torch.__version__}   python: {sys.version.split()[0]}")
    check(
        "setup: the module under test is the real file on disk (not a copy)",
        pathlib.Path(terminations.__file__).resolve() == TERMINATIONS_PY.resolve()
        and pathlib.Path(rewards.__file__).resolve() == REWARDS_PY.resolve(),
        f"{pathlib.Path(terminations.__file__).name} loaded from {pathlib.Path(terminations.__file__).parent}",
    )
    # install the controlled stubs on the real module objects
    terminations.end_effector_position_error = fake_end_effector_position_error
    terminations.orientation_command_error = fake_orientation_command_error
    check(
        "setup: the real end_effector_position_error is replaced by the controlled stub",
        terminations.end_effector_position_error is fake_end_effector_position_error,
        "timer logic isolated from the asset math",
    )
    check(
        "setup: _current_tolerance is the real helper imported from rewards.py",
        terminations._current_tolerance is rewards._current_tolerance,
        f"{terminations._current_tolerance.__module__}.{terminations._current_tolerance.__name__}",
    )

    term_cls = make_term_class()

    case1_inside_tolerance(term_cls)
    case2_outside_until_timeout(term_cls)
    case3_brief_excursions(term_cls)
    case4_command_resample(term_cls)
    case5_partial_reset(term_cls)
    case6_shared_tolerance_attribute(term_cls)
    case7_warmup(term_cls)
    case8_orientation_branch(term_cls)
    case9_signature(term_cls)

    # the class must forward the configured pose definition to the shared error function
    if POS_CALLS:
        forwarded = POS_CALLS[0]
        check(
            "case 10 (bonus): the term forwards the configured pose definition to the shared error fn",
            forwarded["command_name"] == "ee_pose"
            and forwarded["link0_name"] == "link0"
            and forwarded["ground_relative_z"] is True
            and forwarded["ground_body_name"] == ".*_foot"
            and isinstance(forwarded["asset_cfg"], _StubSceneEntityCfg),
            f"kwargs={ {k: v for k, v in forwarded.items() if k != 'asset_cfg'} }, "
            f"asset_cfg.name={forwarded['asset_cfg'].name}",
        )

    case11_production_timing(term_cls)

    print("\n" + "=" * 100)
    n_pass = sum(1 for _, ok, _ in _RESULTS if ok)
    n_fail = len(_RESULTS) - n_pass
    print(f"SUMMARY: {n_pass} passed, {n_fail} failed, {len(_RESULTS)} checks")
    if n_fail:
        print("\nFAILED checks:")
        for name, ok, detail in _RESULTS:
            if not ok:
                print(f"  [FAIL] {name}" + (f" - {detail}" if detail else ""))
    print("=" * 100)
    return 0 if n_fail == 0 else 1


if __name__ == "__main__":
    sys.exit(main())