#!/usr/bin/env bash
set -euo pipefail

echo "=== host ==="
date
uname -a
echo
echo "=== docker ==="
docker --version
docker info --format 'Architecture={{.Architecture}} ServerVersion={{.ServerVersion}}' 2>/dev/null || true
echo
echo "=== network ==="
ip -brief addr || true
ip route || true
echo
echo "=== CAN ==="
ip -details link show type can || true
echo
echo "=== USB CAN candidates ==="
lsusb 2>/dev/null | grep -Ei 'can|serial|ch340|ftdi|gs_usb|peak|kvaser' || echo 'no obvious USB-CAN device found by lsusb'
echo
echo "=== ROS environment (if sourced) ==="
command -v ros2 >/dev/null && ros2 topic list || echo 'ros2 not sourced on host (expected when all ROS runs in Docker)'
