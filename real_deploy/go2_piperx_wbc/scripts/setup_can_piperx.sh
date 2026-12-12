#!/usr/bin/env bash
set -euo pipefail

source_iface="${1:-can0}"
target_iface="${2:-can_piperx}"

if [[ "${EUID}" -ne 0 ]]; then
  echo "Run as root: sudo $0 ${source_iface} ${target_iface}" >&2
  exit 1
fi

ip link set "${source_iface}" down 2>/dev/null || true
ip link set "${source_iface}" type can bitrate 1000000
if [[ "${source_iface}" != "${target_iface}" ]]; then
  ip link set "${source_iface}" name "${target_iface}"
fi
ip link set "${target_iface}" up
ip -details link show "${target_iface}"
echo "PiPER-X CAN ready: ${target_iface} @ 1000000 bit/s"
