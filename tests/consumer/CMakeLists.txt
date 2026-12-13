cmake_minimum_required(VERSION 3.16)
project(face_consumers CXX)

# Consumers that build against the project-local install prefix, proving
# find_package(face_ort) / find_package(face_ds) work from an installed tree:
#
#   host (ORT):
#     cmake -S tests/consumer -B tests/consumer/build \
#       -DCMAKE_PREFIX_PATH="$PWD/build/install" -DFACE_CONSUMER_DS=OFF
#     cmake --build tests/consumer/build -j
#   container (DS):
#     cmake -S tests/consumer -B tests/consumer/build-ds \
#       -DCMAKE_PREFIX_PATH="$PWD/build/install" -DFACE_CONSUMER_ORT=OFF
#     cmake --build tests/consumer/build-ds -j
#
# The DeepStream consumer is built inside the faceframework-ds image (the
# host has no DeepStream SDK); the ONNX Runtime consumer on the host.

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

option(FACE_CONSUMER_ORT "Build the ONNX Runtime consumer" ON)
option(FACE_CONSUMER_DS "Build the DeepStream consumer" ON)

if(FACE_CONSUMER_ORT)
  find_package(face_ort REQUIRED)
  add_executable(ort_consumer ort_consumer.cpp)
  target_link_libraries(ort_consumer PRIVATE face::ort)
  # libonnxruntime/OpenCV live at fixed per-environment paths.
  set_target_properties(ort_consumer PROPERTIES
    BUILD_RPATH "${FACE_ORT_RUNTIME_DIRS}")
endif()

if(FACE_CONSUMER_DS)
  find_package(face_ds REQUIRED)
  add_executable(ds_consumer ds_consumer.cpp)
  target_link_libraries(ds_consumer PRIVATE face::ds)
  # libface_ds.so lives in the install prefix; DeepStream/GStreamer paths
  # are fixed per environment.
  set_target_properties(ds_consumer PROPERTIES
    BUILD_RPATH "${FACE_DS_RUNTIME_DIRS}")
endif()

if(NOT FACE_CONSUMER_ORT AND NOT FACE_CONSUMER_DS)
  message(FATAL_ERROR "nothing to build: enable FACE_CONSUMER_ORT/DS")
endif()
