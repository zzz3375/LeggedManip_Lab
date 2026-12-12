#!/usr/bin/env bash
set -euo pipefail

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
deploy_dir="$(cd "${script_dir}/.." && pwd)"
repo_root="$(cd "${deploy_dir}/../.." && pwd)"
image="${GO2PIPERX_IMAGE:-go2piperx-wbc:humble}"
policy_path="${POLICY_PATH:-mujoco/deploy/policy/go2_piper_x/wbc/policy.onnx}"
if [[ "${policy_path}" != /* ]]; then
  policy_path="${repo_root}/${policy_path}"
fi
if [[ ! -f "${policy_path}" ]]; then
  echo "Missing PiPER-X policy: ${policy_path}" >&2
  echo "Export a go2_piper_x WBC checkpoint to ONNX, or set POLICY_PATH to an existing in-repo ONNX file." >&2
  exit 1
fi
if [[ "${policy_path}" != "${repo_root}/"* ]]; then
  echo "POLICY_PATH must stay inside the Docker build context: ${repo_root}" >&2
  exit 1
fi
policy_arg="${policy_path#${repo_root}/}"

build_args=(
  --file "${deploy_dir}/Dockerfile"
  --tag "${image}"
  --build-arg "ROS_DISTRO=${ROS_DISTRO:-humble}"
  --build-arg "POLICY_PATH=${policy_arg}"
)
if [[ -n "${DOCKER_PLATFORM:-}" ]]; then
  build_args+=(--platform "${DOCKER_PLATFORM}")
fi

docker build "${build_args[@]}" "${repo_root}"
echo "Built ${image}"
