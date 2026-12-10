# go2_piper_x

Unitree Go2 + AgileX **PiPER-X** (6-DOF, spherical wrist) for Isaac Sim / Isaac Lab.

This is a *different arm* from `../go2_piper/`, which carries the standard AgileX
PiPER. PiPER-X has a spherical wrist (J4/J5 ±90°, J6 ±170°) and a longer reach
(669 mm vs ~600 mm).

## Files

| File | Description |
|------|-------------|
| `go2_piper_x.usd` | Entry stage (default prim `/go2_piper_x`) |
| `configuration/go2_piper_x_base.usd` | Geometry/visuals (~52 MB) |
| `configuration/go2_piper_x_physics.usd` | Articulation, joints, drives |
| `configuration/go2_piper_x_robot.usd` | Robot prim tree |
| `configuration/go2_piper_x_sensor.usd` | Sensor prims |
| `go2_piper_x_articulation_cfg.py` | `GO2_PIPER_X_CFG` used by the task configs |

Articulation layout (25 bodies / 18 DOF):

```
base ──┬─ FL/FR/RL/RR_hip ─ thigh ─ calf ─ foot      (12 leg DOF)
       └─ link0 ─ link1 ─ link2 ─ link3 ─ link4 ─ link5 ─ link6 ─ end_effector
          (connector_to_arm_joint)      joint1..joint6                (6 arm DOF)
```

`link0` is the PiPER-X `base_link`; `end_effector` is the TCP frame the WBC
command/rewards track (`body_name="end_effector"`).

## Provenance / regeneration

Built from the official upstream robot descriptions:

- Go2: [unitreerobotics/unitree_ros](https://github.com/unitreerobotics/unitree_ros)
  `robots/go2_description/urdf/go2_description.urdf`
- PiPER-X: [agilexrobotics/agx_arm_urdf](https://github.com/agilexrobotics/agx_arm_urdf)
  `piper_x/urdf/piper_x_description.urdf`
- AGX gripper geometry (flange mount): same `agx_arm_urdf` repo, `agx_gripper/`

The USD is generated, not hand-edited. To rebuild:

```bash
# 1. place the upstream sources under a scratch dir
#    <src>/go2_description.urdf
#    <src>/piper_x/urdf/piper_x_description.urdf
#    <src>/piper_x/meshes/...
#    <src>/agx_gripper/meshes/...      # only gripper_base is used

python scripts/assets/build_go2_piper_x_urdf.py    --src-dir <src> --out-dir <out>
python scripts/assets/stage_go2_piper_x_meshes.py --src-dir <src> --out-dir <out>

# 2. convert with the Isaac Lab URDF importer
python scripts/tools/convert_urdf.py \
    <out>/go2_piper_x/go2_piper_x.urdf \
    <out>/go2_piper_x/go2_piper_x.usd \
    --headless --merge-joints

# 3. copy go2_piper_x.usd + configuration/ into this directory
```

`--merge-joints` folds the fixed `gripper_base` mount into `link6`. The
`connector_to_arm_joint` and `ee_gripper` joints are marked `dont_collapse` so
`link0` and `end_effector` survive as real bodies (the WBC rewards need
`end_effector`).

## Tasks

Registered from `tasks/manager_based/leggedmanip_lab/config/go2_piper_x/`:

| Task id | Description |
|---------|-------------|
| `GO2-PIPER-X-Flat` | Flat-terrain locomotion |
| `GO2-PIPER-X-Flat-Play` | Flat, evaluation settings |
| `GO2-PIPER-X-WBC` | Whole-body control (EE pose + base velocity) |
| `GO2-PIPER-X-WBC-Play` | WBC, evaluation settings |
| `GO2-PIPER-X-Stairs` | Simple staircases (3–12 cm steps), terrain curriculum |
| `GO2-PIPER-X-Stairs-Play` | Stairs, evaluation settings |
| `GO2-PIPER-X-Rough` | Mixed rough terrain (stairs, boxes, bumps, slopes) |
| `GO2-PIPER-X-Rough-Play` | Rough terrain, evaluation settings |

```bash
python scripts/rsl_rl/train.py --task GO2-PIPER-X-WBC --num_envs 4096 --headless
python scripts/rsl_rl/play.py  --task GO2-PIPER-X-WBC-Play --headless

# terrain tasks add a height scan, a terrain-relative base-height reward and a terrain curriculum
python scripts/rsl_rl/train.py --task GO2-PIPER-X-Stairs --num_envs 4096 --headless
python scripts/rsl_rl/train.py --task GO2-PIPER-X-Rough  --num_envs 4096 --headless
python scripts/check_terrain.py --task GO2-PIPER-X-Rough --num_envs 8 --headless
```

## Notes / limitations

- The gripper **fingers** are not carried into the USD (only `gripper_base`
  geometry). The arm ends at `end_effector`, which is what the env tracks. This
  matches the existing `go2_piper` asset.
- Joint limits are PiPER-X spec: J1 ±150°, J2 [0,180]°, J3 [-170,0]°,
  J4/J5 ±89°, J6 ±170°.
- The Go2 cosmetic head chain (`Head_upper`/`Head_lower`) is intentionally
  omitted so the body layout matches `go2_piper` (25 bodies).
- Pre-built PiPER-X USD bundles published by AgileX (`agx_arm_sim`) reference
  meshes that do not resolve outside their own checkout, so this asset is built
  from the URDF instead.