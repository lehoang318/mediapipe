# face::ds — DeepStream backend (nvinfer detector + nvdspreprocess rotation +
# nvinfer landmarker + appsink). Builds inside the DeepStream image only;
# never references the ONNX Runtime SDK.
option(FACE_DS_UNINSTALLED
  "Try the build-tree preprocessing plugin as a last-resort discovery fallback" OFF)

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

# Custom nvdspreprocess tensor-preparation plugin (NVRTC + CUDA driver API).
# Built unconditionally: the legacy rotate_landmarks=false path does not need
# it, but the shared rotated path is the default.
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

# The face_ds library itself. SHARED when FACE_DS_SHARED (the installed
# configuration: plugin discovery uses dladdr on an exported symbol), STATIC
# otherwise. The build-tree plugin path is compiled in as a last-resort
# candidate only; installed shared builds resolve the plugin next to
# libface_ds.so and never depend on the source tree.
if(FACE_DS_SHARED)
  set(face_ds_lib_type SHARED)
else()
  set(face_ds_lib_type STATIC)
endif()

add_library(face_ds ${face_ds_lib_type}
  src/face_ds.cpp
  src/decode.cpp
  src/source.cpp)
add_library(face::ds ALIAS face_ds)

target_compile_features(face_ds PUBLIC cxx_std_17)
set_target_properties(face_ds PROPERTIES POSITION_INDEPENDENT_CODE ON)
target_include_directories(face_ds PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<INSTALL_INTERFACE:include>)
target_include_directories(face_ds PRIVATE
  "${CMAKE_CURRENT_SOURCE_DIR}/src" "${DS_INCLUDE_DIR}")
if(FACE_DS_UNINSTALLED)
  # Development-only fallback: an installed build must never point back into
  # the source tree. Shared builds resolve the plugin next to libface_ds.so
  # through dladdr, so this is off by default.
  target_compile_definitions(face_ds PRIVATE
    FACE_DS_UNINSTALLED=1
    FACE_DS_DEFAULT_PREPROCESS_LIB="${CMAKE_CURRENT_BINARY_DIR}/libface_ds_preprocess.so")
endif()
if(FACE_DS_SHARED)
  target_compile_definitions(face_ds PRIVATE FACE_DS_SHARED_BUILD)
endif()
add_dependencies(face_ds face_ds_preprocess)
# The public header includes face/*.hpp -> face::common is a PUBLIC
# (interface) dependency; GStreamer/DeepStream are private implementations.
target_link_libraries(face_ds PUBLIC face::common)
target_link_libraries(face_ds PRIVATE
  PkgConfig::GST
  "${NVDSGST_META_LIB}"
  "${NVDS_META_LIB}")
if(FACE_DS_SHARED)
  target_link_libraries(face_ds PRIVATE dl)
endif()

# RPATHs for build-tree and installed binaries (the DeepStream image layout
# is fixed).
set(FACE_DS_RPATH "${DS_ROOT}/lib" "${DS_ROOT}/lib/gst-plugins"
    "/usr/local/cuda/lib64")

if(FACE_INSTALL)
  install(TARGETS face_ds
    ARCHIVE DESTINATION lib
    LIBRARY DESTINATION lib)
  install(TARGETS face_ds_preprocess
    LIBRARY DESTINATION lib/face_ds)
  install(DIRECTORY include/face_ds
    DESTINATION include
    FILES_MATCHING PATTERN "*.hpp")
endif()
