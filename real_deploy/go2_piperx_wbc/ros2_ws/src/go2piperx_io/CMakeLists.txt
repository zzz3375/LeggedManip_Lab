cmake_minimum_required(VERSION 3.8)
project(go2piper_io)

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
find_package(go2piper_wbc_msgs REQUIRED)

add_executable(go2_bridge
  src/go2_bridge.cpp
  src/motor_crc.cpp
)
target_include_directories(go2_bridge PRIVATE include)
ament_target_dependencies(go2_bridge
  rclcpp
  sensor_msgs
  std_msgs
  unitree_go
  go2piper_wbc_msgs
)
install(TARGETS go2_bridge DESTINATION lib/${PROJECT_NAME})
ament_package()
