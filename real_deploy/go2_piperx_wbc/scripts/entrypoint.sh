#!/usr/bin/env bash
set -euo pipefail

source /opt/ros/humble/setup.bash
source /opt/go2piperx_ws/install/setup.bash

export RMW_IMPLEMENTATION=rmw_cyclonedds_cpp
export ROS_DOMAIN_ID="${ROS_DOMAIN_ID:-0}"
export CONFIG_FILE="${CONFIG_FILE:-/opt/go2piperx/config/robot.yaml}"
export GO2PIPERX_BOOTSTRAP_CONFIG="${GO2PIPERX_BOOTSTRAP_CONFIG:-${CONFIG_FILE}}"
export GO2_OUTPUT_MODE="${GO2_OUTPUT_MODE:-readonly}"

if [[ -n "${CYCLONEDDS_URI:-}" ]]; then
  echo "[go2piperx] Using explicitly supplied CYCLONEDDS_URI"
else
  iface="${DDS_INTERFACE:-auto}"
  if [[ "${iface}" == "auto" ]]; then
    iface="$(ip -o -4 addr show | awk '$4 ~ /^192\.168\.123\./ {print $2; exit}')"
  fi
  if [[ -z "${iface}" ]]; then
    iface="$(ip route show default 2>/dev/null | awk '{print $5; exit}')"
  fi
  if [[ -z "${iface}" ]]; then
    iface="lo"
  fi
  export CYCLONEDDS_URI="<CycloneDDS><Domain><General><Interfaces><NetworkInterface name=\"${iface}\" priority=\"default\" multicast=\"default\" /></Interfaces></General></Domain></CycloneDDS>"
  echo "[go2piperx] CycloneDDS interface: ${iface}"
fi

echo "[go2piperx] ROS_DOMAIN_ID=${ROS_DOMAIN_ID} CONFIG_FILE=${CONFIG_FILE} GO2_OUTPUT_MODE=${GO2_OUTPUT_MODE}"

exec "$@"
