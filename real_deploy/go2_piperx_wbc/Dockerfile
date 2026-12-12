# syntax=docker/dockerfile:1.7
ARG ROS_DISTRO=humble
FROM ros:${ROS_DISTRO}-ros-base-jammy

SHELL ["/bin/bash", "-o", "pipefail", "-c"]
ENV DEBIAN_FRONTEND=noninteractive
ENV PIP_NO_CACHE_DIR=1
ENV PYTHONUNBUFFERED=1
ENV PYTHONDONTWRITEBYTECODE=1
ENV RMW_IMPLEMENTATION=rmw_cyclonedds_cpp

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    ca-certificates \
    can-utils \
    cmake \
    curl \
    git \
    iproute2 \
    iputils-ping \
    libyaml-cpp-dev \
    procps \
    python3-colcon-common-extensions \
    python3-pip \
    python3-yaml \
    ros-humble-geometry-msgs \
    ros-humble-rosidl-default-generators \
    ros-humble-rosidl-default-runtime \
    ros-humble-rosidl-generator-dds-idl \
    ros-humble-rmw-cyclonedds-cpp \
    ros-humble-sensor-msgs \
    ros-humble-std-srvs \
    udev \
  && rm -rf /var/lib/apt/lists/*

RUN python3 -m pip install --upgrade pip && \
    python3 -m pip install \
      "numpy<2" \
      "scipy>=1.10,<2" \
      "PyYAML>=6,<7" \
      "onnxruntime==1.22.0" \
      "python-can==4.6.1" \
      "piper_sdk==0.6.2" \
      "pynput==1.8.2"

# Drivers are vendored under ros2_ws/src/third_party so the image is
# reproducible and does not clone mutable branches during Docker builds.
COPY real_deploy/go2_piper_wbc/ros2_ws/src /opt/go2piper_ws/src
RUN source /opt/ros/humble/setup.bash && \
    cd /opt/go2piper_ws && \
    colcon build --symlink-install \
      --base-paths /opt/go2piper_ws/src \
      --packages-select \
        unitree_go unitree_api \
        piper_msgs piper \
        go2piper_wbc_msgs go2piper_io go2piper_wbc \
      --event-handlers console_direct+

COPY mujoco/deploy/policy/go2_piper/wbc/policy.onnx /opt/go2piper/policy.onnx
COPY real_deploy/go2_piper_wbc/config /opt/go2piper/config
COPY real_deploy/go2_piper_wbc/scripts/entrypoint.sh /usr/local/bin/go2piper-entrypoint
COPY real_deploy/go2_piper_wbc/docs /opt/go2piper/docs
RUN chmod +x /usr/local/bin/go2piper-entrypoint

ENV GO2PIPER_BOOTSTRAP_CONFIG=/opt/go2piper/config/robot.yaml
ENV CONFIG_FILE=/opt/go2piper/config/robot.yaml
ENV GO2_OUTPUT_MODE=readonly
ENV DDS_INTERFACE=auto
ENV ROS_DOMAIN_ID=0

WORKDIR /opt/go2piper
ENTRYPOINT ["/usr/local/bin/go2piper-entrypoint"]
CMD ["ros2", "launch", "go2piper_wbc", "robot.launch.py", "go2_output_mode:=readonly"]
