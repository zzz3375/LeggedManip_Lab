#!/usr/bin/env bash
set -euo pipefail

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
deploy_dir="$(cd "${script_dir}/.." && pwd)"
image="${GO2PIPERX_IMAGE:-go2piperx-wbc:humble}"
mode="${1:-readonly}"
shift || true

config_file="${CONFIG_FILE:-${deploy_dir}/config/robot.yaml}"
container_config="/opt/go2piperx/config/robot.yaml"
dds_interface="${DDS_INTERFACE:-auto}"
ros_domain_id="${ROS_DOMAIN_ID:-0}"
start_piperx="${START_PIPERX:-true}"
start_policy="${START_POLICY:-true}"

common=(
  --rm -it
  --network host
  --ipc host
  --pid host
  --cap-add NET_ADMIN
  --env "DDS_INTERFACE=${dds_interface}"
  --env "ROS_DOMAIN_ID=${ros_domain_id}"
  --env "CONFIG_FILE=${container_config}"
  --env "GO2PIPERX_BOOTSTRAP_CONFIG=${container_config}"
  --volume "${config_file}:${container_config}:ro"
)

case "${mode}" in
  readonly|damping|policy)
    output_mode="${mode}"
    common+=(--env "GO2_OUTPUT_MODE=${output_mode}")
    docker run "${common[@]}" "${image}" \
      ros2 launch go2piperx_wbc robot.launch.py \
      "config_file:=${container_config}" \
      "go2_output_mode:=${output_mode}" \
      "start_piperx:=${start_piperx}" \
      "start_fake:=false" \
      "start_policy:=${start_policy}"
    ;;
  fake)
    common+=(--env "GO2_OUTPUT_MODE=policy")
    docker run "${common[@]}" "${image}" \
      ros2 launch go2piperx_wbc robot.launch.py \
      "config_file:=${container_config}" \
      "go2_output_mode:=policy" \
      "start_piperx:=false" \
      "start_fake:=true" \
      "start_policy:=${start_policy}" \
      "start_piperx_bridge:=false"
    ;;
  preflight)
    require_piperx="${REQUIRE_PIPERX:-true}"
    docker run "${common[@]}" "${image}" \
      ros2 run go2piperx_wbc preflight --ros-args \
      -p "config_file:=${container_config}" \
      -p "require_piperx:=${require_piperx}"
    ;;
  teleop)
    x11_args=()
    if [[ -n "${DISPLAY:-}" ]]; then
      x11_args+=(--env "DISPLAY=${DISPLAY}")
    fi
    if [[ -n "${XAUTHORITY:-}" && -f "${XAUTHORITY}" ]]; then
      x11_args+=(--volume "${XAUTHORITY}:/root/.Xauthority:ro" --env "XAUTHORITY=/root/.Xauthority")
    fi
    if [[ -d /tmp/.X11-unix ]]; then
      x11_args+=(--volume /tmp/.X11-unix:/tmp/.X11-unix:rw)
    fi
    docker run --rm -it --network host --ipc host "${common[@]:2}" "${x11_args[@]}" "${image}" \
      ros2 launch go2piperx_wbc teleop.launch.py "config_file:=${container_config}"
    ;;
  shell)
    docker run "${common[@]}" --entrypoint /bin/bash "${image}"
    ;;
  *)
    echo "Usage: $0 {readonly|damping|policy|fake|preflight|teleop|shell}" >&2
    exit 2
    ;;
esac
