cmake_minimum_required(VERSION 3.20)
project(yolo26_cube_deploy LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

option(ENABLE_ROS2 "Build optional ROS 2 PoseArray/JSON publisher" ON)

if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

set(TENSORRT_ROOT "/usr/local/cuda-12.8" CACHE PATH "TensorRT SDK root (TRT 11 in CUDA 12.8 by default; TRT 10 at ~/tools/TensorRT-10.16.1)")
set(ZED_ROOT "/usr/local/zed" CACHE PATH "ZED SDK root")

find_package(OpenCV REQUIRED)
find_package(CUDAToolkit REQUIRED)
find_path(NLOHMANN_JSON_INCLUDE_DIR nlohmann/json.hpp REQUIRED)

find_path(TENSORRT_INCLUDE_DIR NvInfer.h
    HINTS "${TENSORRT_ROOT}/include" "${TENSORRT_ROOT}/include/x86_64-linux-gnu"
          "${TENSORRT_ROOT}/targets/x86_64-linux/include"
    NO_DEFAULT_PATH)
find_library(TENSORRT_NVINFER_LIBRARY nvinfer
    HINTS "${TENSORRT_ROOT}/lib" "${TENSORRT_ROOT}/lib64" NO_DEFAULT_PATH)
find_library(TENSORRT_PLUGIN_LIBRARY nvinfer_plugin
    HINTS "${TENSORRT_ROOT}/lib" "${TENSORRT_ROOT}/lib64" NO_DEFAULT_PATH)
find_library(TENSORRT_ONNXPARSER_LIBRARY nvonnxparser
    HINTS "${TENSORRT_ROOT}/lib" "${TENSORRT_ROOT}/lib64" NO_DEFAULT_PATH)
find_path(ZED_INCLUDE_DIR sl/Camera.hpp
    HINTS "${ZED_ROOT}/include" NO_DEFAULT_PATH)
find_library(ZED_SL_LIBRARY sl_zed
    HINTS "${ZED_ROOT}/lib" NO_DEFAULT_PATH)
find_library(ZED_AI_LIBRARY sl_ai
    HINTS "${ZED_ROOT}/lib" NO_DEFAULT_PATH)

if(NOT TENSORRT_INCLUDE_DIR OR NOT TENSORRT_NVINFER_LIBRARY OR NOT TENSORRT_PLUGIN_LIBRARY OR
   NOT TENSORRT_ONNXPARSER_LIBRARY)
    message(FATAL_ERROR "TensorRT C++ SDK, plugins or ONNX parser missing under ${TENSORRT_ROOT}")
endif()
if(NOT ZED_INCLUDE_DIR OR NOT ZED_SL_LIBRARY)
    message(FATAL_ERROR "ZED SDK not found under ${ZED_ROOT}")
endif()

get_filename_component(TENSORRT_LIB_DIR "${TENSORRT_NVINFER_LIBRARY}" DIRECTORY)

# 顶面判定与 XYZ 坐标现在属于默认实时链路，始终参与编译。
add_library(yolo26_deploy_core
    src/model_config.cpp
    src/tensorrt_engine.cpp
    src/yolo_seg.cpp
    src/sky_top.cpp
    src/position.cpp
)
target_include_directories(yolo26_deploy_core PUBLIC
    "${CMAKE_CURRENT_SOURCE_DIR}/include"
    "${TENSORRT_INCLUDE_DIR}"
    "${ZED_INCLUDE_DIR}"
    "${CUDAToolkit_INCLUDE_DIRS}"
)
target_link_libraries(yolo26_deploy_core PUBLIC
    ${OpenCV_LIBS}
    "${TENSORRT_NVINFER_LIBRARY}"
    "${TENSORRT_PLUGIN_LIBRARY}"
    CUDA::cudart
)
target_compile_options(yolo26_deploy_core PRIVATE -Wall -Wextra -Wpedantic -Wno-deprecated-declarations -Wno-unused-parameter)

# 检测本机 ROS 2 环境；没有 ROS 2 时仍然构建普通实时程序。
set(CUBE_ENABLE_ROS2 OFF)
if(ENABLE_ROS2)
    if(EXISTS "/opt/ros/humble/share/rclcpp/cmake/rclcppConfig.cmake")
        # Humble 依赖系统 fmt 和 ament，避免从 Conda 的 PATH 混入不匹配的库。
        list(APPEND CMAKE_PREFIX_PATH "/opt/ros/humble" "/usr")
        if(NOT DEFINED Python3_EXECUTABLE)
            set(Python3_EXECUTABLE /usr/bin/python3)
        endif()
    endif()
    find_package(rclcpp QUIET)
    find_package(geometry_msgs QUIET)
    find_package(std_msgs QUIET)
    if(rclcpp_FOUND AND geometry_msgs_FOUND AND std_msgs_FOUND)
        set(CUBE_ENABLE_ROS2 ON)
        message(STATUS "ROS 2 publisher enabled: rclcpp + geometry_msgs + std_msgs")
    else()
        message(STATUS "ROS 2 publisher disabled: rclcpp/geometry_msgs/std_msgs not found")
    endif()
endif()

add_executable(yolo26_onnx_to_engine src/onnx_to_engine.cpp)
target_include_directories(yolo26_onnx_to_engine PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/include"
    "${TENSORRT_INCLUDE_DIR}"
    "${CUDAToolkit_INCLUDE_DIRS}"
)
target_link_libraries(yolo26_onnx_to_engine PRIVATE
    "${TENSORRT_NVINFER_LIBRARY}"
    "${TENSORRT_PLUGIN_LIBRARY}"
    "${TENSORRT_ONNXPARSER_LIBRARY}"
    CUDA::cudart
)
target_compile_options(yolo26_onnx_to_engine PRIVATE
    -Wall -Wextra -Wpedantic -Wno-deprecated-declarations -Wno-unused-parameter)

add_executable(yolo26_zed_deploy src/zed_main.cpp)
target_include_directories(yolo26_zed_deploy PRIVATE
    "${NLOHMANN_JSON_INCLUDE_DIR}"
)
target_link_libraries(yolo26_zed_deploy PRIVATE
    yolo26_deploy_core
    "${ZED_SL_LIBRARY}"
    ${ZED_AI_LIBRARY}
)

if(CUBE_ENABLE_ROS2)
    target_sources(yolo26_zed_deploy PRIVATE src/ros_publisher.cpp)
    target_compile_definitions(yolo26_zed_deploy PRIVATE CUBE_ENABLE_ROS2=1)
    target_include_directories(yolo26_zed_deploy PRIVATE
        ${geometry_msgs_INCLUDE_DIRS}
        ${std_msgs_INCLUDE_DIRS}
    )
    target_link_libraries(yolo26_zed_deploy PRIVATE
        rclcpp::rclcpp
        geometry_msgs::geometry_msgs
        std_msgs::std_msgs
    )
endif()

set(RUNTIME_RPATH "${TENSORRT_LIB_DIR};${CUDAToolkit_LIBRARY_DIR};${ZED_ROOT}/lib")
if(CUBE_ENABLE_ROS2)
    list(APPEND RUNTIME_RPATH "/opt/ros/humble/lib")
endif()

set_target_properties(yolo26_deploy_core yolo26_onnx_to_engine yolo26_zed_deploy
    PROPERTIES
    BUILD_RPATH "${RUNTIME_RPATH}"
    INSTALL_RPATH "${RUNTIME_RPATH}"
)
