# wisco_v1_description: installs what the ROS hardware stack needs from robots/wisco_v1 (leg joint table,
# motor-level description, rod linkage) so launch files resolve it with get_package_share_directory.
cmake_minimum_required(VERSION 3.8)
project(wisco_v1_description)

find_package(ament_cmake REQUIRED)

install(DIRECTORY config urdf DESTINATION share/${PROJECT_NAME})
install(FILES linkage.json linkage.py robot.urdf robot.xml DESTINATION share/${PROJECT_NAME})

ament_package()
