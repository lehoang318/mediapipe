cmake_minimum_required(VERSION 3.16)
project(face_framework VERSION 1.0.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

# Backends build and install independently; neither references the other SDK.
option(FACE_BUILD_ORT "Build the ONNX Runtime backend (face::ort)" ON)
option(FACE_BUILD_TOOLS "Build the CLI tools" ON)
option(FACE_BUILD_EVAL "Build the evaluation runners (iteration 2)" OFF)
set(FACE_BUILD_GTK "AUTO" CACHE STRING
    "Build the GTK example (iteration 3): ON (require), OFF (skip), AUTO (detect)")
option(FACE_INSTALL "Install headers, libraries and package configs" ON)
option(FACE_DS_SHARED "Build and install face_ds as a shared library" ON)
set(FACE_BUILD_DS "AUTO" CACHE STRING
    "Build the DeepStream backend: ON (require), OFF (skip), AUTO (detect)")

set(HOME_LOCAL "$ENV{HOME}/.local")

# --- GTK example availability (AUTO detects GTK4; ON requires it) ---
if(FACE_BUILD_GTK STREQUAL "AUTO" OR FACE_BUILD_GTK STREQUAL "ON")
  include(FindPkgConfig)
endif()
if(FACE_BUILD_GTK STREQUAL "AUTO")
  pkg_check_modules(GTK4 gtk4)
  if(GTK4_FOUND AND FACE_BUILD_TOOLS)
    set(FACE_BUILD_GTK ON)
    message(STATUS "GTK4        : ${GTK4_VERSION} (example enabled)")
  elseif(GTK4_FOUND)
    set(FACE_BUILD_GTK OFF)
    message(STATUS
      "GTK4 found but FACE_BUILD_TOOLS=OFF; the GTK example needs the shared "
      "renderer (face_render), so it is skipped")
  else()
    set(FACE_BUILD_GTK OFF)
    message(STATUS
      "GTK4 not found; the GTK example is skipped (install libgtk-4-dev, "
      "or pass -DFACE_BUILD_GTK=ON to require it)")
  endif()
elseif(NOT FACE_BUILD_GTK STREQUAL "ON" AND NOT FACE_BUILD_GTK STREQUAL "OFF")
  message(FATAL_ERROR "FACE_BUILD_GTK must be ON, OFF or AUTO")
endif()

# --- OpenCV (ORT backend and tools) ---
if(FACE_BUILD_ORT OR FACE_BUILD_GTK)
  set(OpenCV_DIR "${HOME_LOCAL}/lib/cmake/opencv4" CACHE PATH
      "OpenCV cmake config dir")
  find_package(OpenCV REQUIRED COMPONENTS core imgproc videoio)
  message(STATUS "OpenCV      : ${OpenCV_VERSION} (${OpenCV_DIR})")
endif()

# --- ONNX Runtime GPU (CUDA build, installed at ~/.local).
# The shipped onnxruntimeConfig.cmake assumes a /usr/local layout (lib64 +
# include/onnxruntime), so locate headers and the library manually.
if(FACE_BUILD_ORT)
  set(ORT_ROOT "${HOME_LOCAL}" CACHE PATH "onnxruntime install prefix")
  find_path(ORT_INCLUDE_DIR onnxruntime_cxx_api.h
    HINTS "${ORT_ROOT}/include/onnxruntime-gpu_cuda13-1.30.0"
          "${ORT_ROOT}/include/onnxruntime"
          "${ORT_ROOT}/include"
    REQUIRED)
  find_library(ORT_LIBRARY onnxruntime
    HINTS "${ORT_ROOT}/lib" "${ORT_ROOT}/lib64"
    REQUIRED)
  message(STATUS "ORT headers : ${ORT_INCLUDE_DIR}")
  message(STATUS "ORT library : ${ORT_LIBRARY}")
  # Runtime library directories (rpath) exported to installed consumers.
  set(FACE_ORT_LIBRARY_DIRS
      "${ORT_ROOT}/lib" "${ORT_ROOT}/lib64" "${OpenCV_DIR}/../..")
  # Installed consumers link face_ort without re-finding OpenCV, so record
  # the real library files (OpenCV's CONFIG mode exposes target names).
  set(FACE_ORT_INTERFACE_LIBS "${ORT_LIBRARY}")
  foreach(_cv_target opencv_core opencv_imgproc opencv_videoio)
    if(TARGET ${_cv_target})
      get_target_property(_cv_location ${_cv_target} LOCATION)
      if(NOT _cv_location)
        get_target_property(_cv_location ${_cv_target}
                            INTERFACE_LINK_LIBRARIES)
      endif()
      if(_cv_location)
        list(APPEND FACE_ORT_INTERFACE_LIBS "${_cv_location}")
      endif()
    endif()
  endforeach()
  list(REMOVE_DUPLICATES FACE_ORT_INTERFACE_LIBS)
endif()

# --- DeepStream availability (AUTO detects the SDK; ON requires it) ---
set(FACE_BUILD_DS_RESOLVED OFF)
if(FACE_BUILD_DS STREQUAL "AUTO")
  find_path(FACE_DS_AUTO_INCLUDE gstnvdsmeta.h
    HINTS "/opt/nvidia/deepstream/deepstream/sources/includes"
          "/opt/nvidia/deepstream/deepstream/includes")
  if(FACE_DS_AUTO_INCLUDE)
    set(FACE_BUILD_DS_RESOLVED ON)
  else()
    message(STATUS
      "DeepStream SDK not found; face::ds disabled "
      "(build in the project image with container/build.sh or set -DFACE_BUILD_DS=ON)")
  endif()
elseif(FACE_BUILD_DS STREQUAL "ON")
  set(FACE_BUILD_DS_RESOLVED ON)
elseif(FACE_BUILD_DS STREQUAL "OFF")
  message(STATUS "DeepStream backend disabled by request")
else()
  message(FATAL_ERROR "FACE_BUILD_DS must be ON, OFF or AUTO")
endif()

add_subdirectory(common)
if(FACE_BUILD_ORT)
  add_subdirectory(onnxruntime)
endif()
if(FACE_BUILD_DS_RESOLVED)
  add_subdirectory(deepstream)
endif()
# eval/ configures unconditionally: face::eval_fifo (header-only) is shared
# with the CLI tools. The evaluation runners themselves are built with
# -DFACE_BUILD_EVAL=ON.
add_subdirectory(eval)
if(FACE_BUILD_TOOLS)
  add_subdirectory(tools)
endif()
if(FACE_BUILD_GTK AND
   EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/examples/gtk/CMakeLists.txt")
  add_subdirectory(examples/gtk)
endif()

# --- Package configs for installed consumers (find_package(face_ort) /
# find_package(face_ds)). Paths are recorded relative to each config file so
# the install prefix can be moved; external SDK paths (OpenCV/ORT/DeepStream)
# are absolute and environment-fixed.
if(FACE_INSTALL)
  configure_file(cmake/face_commonConfig.cmake.in
    "${CMAKE_CURRENT_BINARY_DIR}/face_commonConfig.cmake" @ONLY)
  install(FILES "${CMAKE_CURRENT_BINARY_DIR}/face_commonConfig.cmake"
    DESTINATION lib/cmake/face_common)

  if(FACE_BUILD_ORT)
    # FACE_ORT_INTERFACE_LIBS / FACE_ORT_LIBRARY_DIRS were computed with the
    # ONNX Runtime detection above (real library files, not target names).
    configure_file(cmake/face_ortConfig.cmake.in
      "${CMAKE_CURRENT_BINARY_DIR}/face_ortConfig.cmake" @ONLY)
    install(FILES "${CMAKE_CURRENT_BINARY_DIR}/face_ortConfig.cmake"
      DESTINATION lib/cmake/face_ort)
  endif()

  if(FACE_BUILD_DS_RESOLVED)
    if(FACE_DS_SHARED)
      set(FACE_DS_LIB_TYPE SHARED)
      set(FACE_DS_LIB_FILE libface_ds.so)
    else()
      set(FACE_DS_LIB_TYPE STATIC)
      set(FACE_DS_LIB_FILE libface_ds.a)
    endif()
    set(FACE_DS_LIBRARY_DIRS
        "${DS_ROOT}/lib" "${DS_ROOT}/lib/gst-plugins" "/usr/local/cuda/lib64")
    configure_file(cmake/face_dsConfig.cmake.in
      "${CMAKE_CURRENT_BINARY_DIR}/face_dsConfig.cmake" @ONLY)
    install(FILES "${CMAKE_CURRENT_BINARY_DIR}/face_dsConfig.cmake"
      DESTINATION lib/cmake/face_ds)
  endif()
endif()
