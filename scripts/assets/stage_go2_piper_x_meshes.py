"""Stage meshes locally and rewrite package:// URIs to relative paths.

The Isaac Sim URDF importer only resolves on-disk mesh paths, so meshes must live
beside the generated URDF before conversion.

Usage
-----
    python scripts/assets/stage_go2_piper_x_meshes.py --src-dir <checkout_dir> --out-dir <dir>

``--src-dir`` must contain:
    unitree_ros/robots/go2_description/dae/*.dae
    piper_x/meshes/{*.stl,dae/*.dae}
    agx_gripper/meshes/{*.stl,dae/*.dae}      (optional; only gripper_base is used)

Output layout (under --out-dir/go2_piper_x):
    go2_piper_x.urdf
    meshes/go2/, meshes/piper_x/, meshes/agx_gripper/
"""

import argparse
import os
import re
import shutil

_ap = argparse.ArgumentParser(description=__doc__)
_ap.add_argument("--src-dir", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "_src"),
                 help="directory containing unitree_ros/, piper_x/ and agx_gripper/")
_ap.add_argument("--out-dir", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "_out"),
                 help="directory containing go2_piper_x/go2_piper_x.urdf")
_args = _ap.parse_args()

BUILD = os.path.abspath(_args.src_dir)
STAGE = os.path.join(os.path.abspath(_args.out_dir), "go2_piper_x")
MESH = os.path.join(STAGE, "meshes")

SOURCES = (
    ("go2", os.path.join(BUILD, "unitree_ros", "robots", "go2_description", "dae")),
    ("piper_x", os.path.join(BUILD, "piper_x", "meshes")),
    ("agx_gripper", os.path.join(BUILD, "agx_gripper", "meshes")),
)

for sub, src in SOURCES:
    if not os.path.isdir(src):
        print("skip (missing):", src)
        continue
    dst = os.path.join(MESH, sub)
    if os.path.isdir(dst):
        shutil.rmtree(dst)
    shutil.copytree(src, dst)

urdf = os.path.join(STAGE, "go2_piper_x.urdf")
txt = open(urdf, encoding="utf-8").read()

txt = txt.replace("package://go2_description/dae/", "meshes/go2/")
txt = txt.replace("package://agx_arm_description/agx_arm_urdf/piper_x/meshes/", "meshes/piper_x/")
txt = txt.replace("package://agx_arm_description/agx_arm_urdf/agx_gripper/meshes/", "meshes/agx_gripper/")
open(urdf, "w", encoding="utf-8").write(txt)

left = re.findall(r'filename="([^"]*package://[^"]*)"', txt)
print("remaining package:// refs:", left)

missing = []
for m in re.findall(r'filename="([^"]+)"', txt):
    p = m.replace("\\", "/")
    full = p if os.path.isabs(p) else os.path.join(STAGE, p)
    if not os.path.exists(full):
        missing.append(p)
print("missing meshes:", missing)
print("staged mesh dirs:", sorted(os.listdir(MESH)))