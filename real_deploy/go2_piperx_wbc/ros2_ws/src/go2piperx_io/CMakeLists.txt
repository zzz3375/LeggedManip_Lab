cmake_minimum_required(VERSION 3.8)
project(go2piperx_io)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

if(CMAKE_COMPILER_IS_GNUCXX OR CMAKE_CXX_COMPILER_ID MATCHES "Clang")
  add_compile_options(-Wall -Wextra -Wpedantic)
endif()

find_package(ament_cmake REQUIRED)
find_package(rclcpp REQUIRED)
find_package(sensor_msgs REQUIRED)
find_package(std_msgs REQUIRED)
find_package(unitree_go REQUIRED)
find_package(go2piperx_wbc_msgs REQUIRED)

add_executable(go2_lowlevel_adapter
  src/go2_lowlevel_adapter.cpp
  ../third_party/unitree_ros2/reference/example/src/src/common/motor_crc.cpp
)
target_include_directories(go2_lowlevel_adapter PRIVATE
  include
  ../third_party/unitree_ros2/reference/example/src/include
  ../third_party/unitree_ros2/reference/example/src/include/common
)
ament_target_dependencies(go2_lowlevel_adapter
  rclcpp
  sensor_msgs
  std_msgs
  unitree_go
  go2piperx_wbc_msgs
)
install(TARGETS go2_lowlevel_adapter DESTINATION lib/${PROJECT_NAME})
ament_package()
