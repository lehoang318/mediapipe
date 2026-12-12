cmake_minimum_required(VERSION 3.16)
project(face_ds CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

option(FACE_DS_BUILD_CLI "Build the video test/demo executable" ON)

find_package(PkgConfig REQUIRED)
pkg_check_modules(GST REQUIRED IMPORTED_TARGET
  gstreamer-1.0
  gstreamer-app-1.0
  gstreamer-video-1.0)

set(DS_ROOT "/opt/nvidia/deepstream/deepstream" CACHE PATH
    "DeepStream SDK root")
find_path(DS_INCLUDE_DIR gstnvdsmeta.h
  HINTS "${DS_ROOT}/sources/includes" "${DS_ROOT}/includes"
  REQUIRED)
find_library(NVDSGST_META_LIB nvdsgst_meta
  HINTS "${DS_ROOT}/lib" "${DS_ROOT}/lib64"
  REQUIRED)
find_library(NVDS_META_LIB nvds_meta
  HINTS "${DS_ROOT}/lib" "${DS_ROOT}/lib64"
  REQUIRED)

find_path(CUDA_INCLUDE_DIR cuda_runtime.h nvrtc.h
  HINTS "/usr/local/cuda/include"
        "/usr/local/cuda/targets/x86_64-linux/include"
        "/usr/local/cuda-13.2/targets/x86_64-linux/include"
  REQUIRED)
find_library(NVRTC_LIB nvrtc
  HINTS "/usr/local/cuda/lib64"
        "/usr/local/cuda/targets/x86_64-linux/lib"
  REQUIRED)
find_library(CUDA_DRIVER_LIB cuda
  HINTS "/usr/local/cuda/lib64/stubs"
        "/usr/local/cuda/compat"
        "/usr/local/cuda/lib64"
  REQUIRED)

add_library(face_ds_preprocess SHARED src/rotated_preprocess.cpp)
target_compile_features(face_ds_preprocess PRIVATE cxx_std_17)
target_include_directories(face_ds_preprocess PRIVATE
  "${DS_INCLUDE_DIR}" "${CUDA_INCLUDE_DIR}")
target_link_libraries(face_ds_preprocess PRIVATE
  PkgConfig::GST
  "${NVRTC_LIB}"
  "${CUDA_DRIVER_LIB}")
set_target_properties(face_ds_preprocess PROPERTIES
  OUTPUT_NAME face_ds_preprocess
  BUILD_RPATH "/usr/local/cuda/lib64;${DS_ROOT}/lib"
  INSTALL_RPATH "/usr/local/cuda/lib64;${DS_ROOT}/lib")

add_library(face_ds
  src/face_processor.cpp
  src/decode.cpp
  ../src/anchors.cpp)
target_compile_features(face_ds PUBLIC cxx_std_17)
target_include_directories(face_ds
  PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/include"
  PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src" "${CMAKE_CURRENT_SOURCE_DIR}/../src"
          "${DS_INCLUDE_DIR}")
if(EXISTS "/usr/local/cuda/include")
  target_include_directories(face_ds PRIVATE "/usr/local/cuda/include")
endif()
target_compile_definitions(face_ds PRIVATE
  FACE_DS_DEFAULT_PREPROCESS_LIB="${CMAKE_CURRENT_BINARY_DIR}/libface_ds_preprocess.so")
add_dependencies(face_ds face_ds_preprocess)
target_link_libraries(face_ds PUBLIC
  PkgConfig::GST
  "${NVDSGST_META_LIB}"
  "${NVDS_META_LIB}")

set(FACE_DS_RPATH "${DS_ROOT}/lib" "${DS_ROOT}/lib/gst-plugins" "/usr/local/cuda/lib64")

if(FACE_DS_BUILD_CLI)
  add_executable(face_ds_cli tools/face_ds_cli.cpp)
  target_link_libraries(face_ds_cli PRIVATE face_ds)
  set_target_properties(face_ds_cli PROPERTIES
    BUILD_RPATH "${FACE_DS_RPATH}"
    INSTALL_RPATH "${FACE_DS_RPATH}")
endif()
