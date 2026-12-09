#!/usr/bin/env bash
set -euo pipefail

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
deploy_dir="$(cd "${script_dir}/.." && pwd)"
repo_root="$(cd "${deploy_dir}/../.." && pwd)"
image="${GO2PIPER_IMAGE:-go2piper-wbc:humble}"

if [[ ! -f "${repo_root}/mujoco/deploy/policy/go2_piper/wbc/policy.onnx" ]]; then
  echo "Missing mujoco/deploy/policy/go2_piper/wbc/policy.onnx" >&2
  echo "Export/copy the deployable ONNX policy first." >&2
  exit 1
fi

build_args=(
  --file "${deploy_dir}/Dockerfile"
  --tag "${image}"
  --build-arg "ROS_DISTRO=${ROS_DISTRO:-humble}"
)
if [[ -n "${DOCKER_PLATFORM:-}" ]]; then
  build_args+=(--platform "${DOCKER_PLATFORM}")
fi

docker build "${build_args[@]}" "${repo_root}"
echo "Built ${image}"
