"""Build merged Unitree Go2 + AgileX PiPER-X URDF for Isaac Sim -> USD conversion.

Sources (both official upstream robot descriptions):
  Go2      : unitreerobotics/unitree_ros  robots/go2_description/urdf/go2_description.urdf
  PiPER-X  : agilexrobotics/agx_arm_urdf   piper_x/urdf/piper_x_description.urdf

Output frame convention mirrors the repo's existing go2_piper asset:
  base (Go2 trunk) --connector_to_arm_joint--> link0 (PiPER-X base_link)
  link0 .. link6 (6 revolute joints named joint1..joint6)
  link6 --gripper_base_joint--> gripper_base (fixed, folded into link6)
  link6 --ee_gripper--> end_effector (TCP frame used by the WBC command/rewards)

Usage
-----
    python scripts/assets/build_go2_piper_x_urdf.py --src-dir <checkout_dir> [--out-dir <dir>]

``--src-dir`` must contain:
    go2_description.urdf
    piper_x/urdf/piper_x_description.urdf
    piper_x/meshes/...
"""

import argparse
import os
import xml.etree.ElementTree as ET

# mount height of arm base on Go2 trunk (same as repo's existing go2_piper mount)
MOUNT_Z = 0.07
# TCP offset from link6 (flange origin), derived from gripper chain:
#   0.0045 (gripper_base_joint) + 0.138 (finger travel base -> fingertip)
TCP_Z = 0.1425

PIPERX = "package://agx_arm_description/agx_arm_urdf/"

# PiPER-X link renames: base_link -> link0
RENAME = {"base_link": "link0"}

# Go2 cosmetic head chain: dropped so the body layout matches go2_piper.
GO2_DROP_LINKS = {"Head_upper", "Head_lower"}
GO2_DROP_JOINTS = {"Head_upper_joint", "Head_lower_joint"}

_ap = argparse.ArgumentParser(description=__doc__)
_ap.add_argument("--src-dir", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "_src"),
                 help="directory containing go2_description.urdf and piper_x/")
_ap.add_argument("--out-dir", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "_out"),
                 help="directory to write go2_piper_x/go2_piper_x.urdf into")
_args = _ap.parse_args()

BUILD = os.path.abspath(_args.src_dir)
GO2_URDF = os.path.join(BUILD, "go2_description.urdf")
PIPERX_URDF = os.path.join(BUILD, "piper_x", "urdf", "piper_x_description.urdf")
OUT_URDF = os.path.join(os.path.abspath(_args.out_dir), "go2_piper_x", "go2_piper_x.urdf")

world = ET.Element("robot", {"name": "go2_piper_x"})

go2 = ET.parse(GO2_URDF).getroot()
piperx = ET.parse(PIPERX_URDF).getroot()

# ---------------------------------------------------------------- Go2
# Drop the cosmetic head chain (Head_upper/Head_lower): the repo's own go2_piper
# asset does not carry it, and it only adds non-articulated clutter bodies.
for link in go2.findall("link"):
    if link.get("name") in GO2_DROP_LINKS:
        continue
    world.append(link)

for joint in go2.findall("joint"):
    if joint.get("name") in GO2_DROP_JOINTS:
        continue
    world.append(joint)

# ---------------------------------------------------------------- PiPER-X links
for link in piperx.findall("link"):
    name = link.get("name")
    if name == "world":
        continue
    link.set("name", RENAME.get(name, name))
    world.append(link)

for joint in piperx.findall("joint"):
    p = joint.find("parent").get("link")
    c = joint.find("child").get("link")
    if p == "world":
        # drop the virtual world->base_link anchor; we mount to the Go2 trunk instead
        continue
    joint.find("parent").set("link", RENAME.get(p, p))
    joint.find("child").set("link", RENAME.get(c, c))
    world.append(joint)

# ---------------------------------------------------------------- connect arm to trunk
connector = ET.SubElement(world, "joint", {"name": "connector_to_arm_joint", "type": "fixed",
                                           "dont_collapse": "true"})
ET.SubElement(connector, "origin", {"xyz": "0 0 %.4f" % MOUNT_Z, "rpy": "0 0 0"})
ET.SubElement(connector, "parent", {"link": "base"})
ET.SubElement(connector, "child", {"link": "link0"})

# ---------------------------------------------------------------- AGX gripper base + TCP
gripper_base = ET.SubElement(world, "link", {"name": "gripper_base"})
gin = ET.SubElement(gripper_base, "inertial")
ET.SubElement(gin, "origin", {"xyz": "-0.000183807162235591 8.05033155577911E-05 0.0321436689908876", "rpy": "0 0 0"})
ET.SubElement(gin, "mass", {"value": "0.45"})
ET.SubElement(gin, "inertia", {"ixx": "0.000466573035886", "ixy": "0", "ixz": "0",
                               "iyy": "0.000208671755285", "iyz": "0", "izz": "0.000443517627645"})
for tag in ("visual", "collision"):
    el = ET.SubElement(gripper_base, tag)
    ET.SubElement(el, "origin", {"xyz": "0 0 0", "rpy": "0 0 0"})
    geo = ET.SubElement(el, "geometry")
    sub = "dae" if tag == "visual" else ""
    ext = "dae" if tag == "visual" else "stl"
    path = "agx_gripper/meshes/%sgripper_base.%s" % (sub + "/" if sub else "", ext)
    ET.SubElement(geo, "mesh", {"filename": PIPERX + path})

# gripper_base is a pure fixed mount: let the importer fold it into link6 so the
# body layout matches the repo's go2_piper asset (base..link6 + end_effector = 25).
gb_joint = ET.SubElement(world, "joint", {"name": "gripper_base_joint", "type": "fixed"})
ET.SubElement(gb_joint, "origin", {"xyz": "0 0 0.0045", "rpy": "0 0 1.5707963"})
ET.SubElement(gb_joint, "parent", {"link": "link6"})
ET.SubElement(gb_joint, "child", {"link": "gripper_base"})

# TCP frame (used by the env's end-effector pose command / observations).
# Mass 0 + a tiny isotropic inertia matches the repo's go2_piper asset: the frame
# is purely kinematic, and a non-zero mass here trips PhysX's
# setMassSpaceInertiaTensor check for the merged link6 body.
end_effector = ET.SubElement(world, "link", {"name": "end_effector"})
ein = ET.SubElement(end_effector, "inertial")
ET.SubElement(ein, "origin", {"xyz": "0 0 0", "rpy": "0 0 0"})
ET.SubElement(ein, "mass", {"value": "0.0"})
ET.SubElement(ein, "inertia", {"ixx": "0.0001", "ixy": "0", "ixz": "0",
                               "iyy": "0.0001", "iyz": "0", "izz": "0.0001"})

ee_joint = ET.SubElement(world, "joint", {"name": "ee_gripper", "type": "fixed",
                                          "dont_collapse": "true"})
ET.SubElement(ee_joint, "origin", {"xyz": "0 0 %.4f" % TCP_Z, "rpy": "0 0 0"})
ET.SubElement(ee_joint, "parent", {"link": "gripper_base"})
ET.SubElement(ee_joint, "child", {"link": "end_effector"})

# ---------------------------------------------------------------- serialise
ET.indent(world, space="  ")
os.makedirs(os.path.dirname(OUT_URDF), exist_ok=True)
ET.ElementTree(world).write(OUT_URDF, encoding="utf-8", xml_declaration=True)

links = [l.get("name") for l in world.findall("link")]
joints = [(j.get("name"), j.get("type")) for j in world.findall("joint")]
print("wrote:", OUT_URDF)
print("links  :", len(links))
print("joints :", len(joints))
rev = [n for n, t in joints if t == "revolute"]
print("revolute:", rev)
print("prismatic:", [n for n, t in joints if t == "prismatic"])
print("\nmesh pkgs referenced:")
pkgs = set()
for m in world.iter("mesh"):
    fn = m.get("filename")
    pkgs.add(fn.split("/")[2])
print("  ", pkgs)