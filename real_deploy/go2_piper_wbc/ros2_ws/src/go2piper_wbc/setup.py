from glob import glob

from setuptools import find_packages, setup

package_name = "go2piper_wbc"

setup(
    name=package_name,
    version="0.1.0",
    packages=find_packages(exclude=["test"]),
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/" + package_name]),
        ("share/" + package_name, ["package.xml"]),
        ("share/" + package_name + "/launch", glob("launch/*.launch.py")),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="LeggedManip Lab",
    maintainer_email="deploy@example.invalid",
    description="Go2-Piper WBC policy, safety bridges and keyboard teleoperation.",
    license="Apache-2.0",
    entry_points={
        "console_scripts": [
            "wbc_policy = go2piper_wbc.policy_node:main",
            "piper_bridge = go2piper_wbc.piper_bridge:main",
            "go2piper_teleop = go2piper_wbc.teleop_keyboard:main",
            "fake_robot = go2piper_wbc.fake_robot:main",
            "preflight = go2piper_wbc.preflight:main",
        ],
    },
)
