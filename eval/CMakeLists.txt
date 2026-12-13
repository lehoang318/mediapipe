# face::eval_fifo — header-only bounded FIFO collector + frame fingerprints,
# shared by the eval runners and (iteration 3) the GTK example. Tool-side
# only: nothing in common/, onnxruntime/ or deepstream/ links it, and the CLI
# tools use it for their bounded timing summaries.
#
# The interface target configures unconditionally; the runners themselves are
# built with -DFACE_BUILD_EVAL=ON (see the root CMakeLists).

add_library(face_eval_fifo INTERFACE)
add_library(face::eval_fifo ALIAS face_eval_fifo)
target_compile_features(face_eval_fifo INTERFACE cxx_std_17)
target_include_directories(face_eval_fifo INTERFACE
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<INSTALL_INTERFACE:include>)
target_link_libraries(face_eval_fifo INTERFACE face::common)

if(FACE_INSTALL)
  install(DIRECTORY include/face_eval
    DESTINATION include
    FILES_MATCHING PATTERN "*.hpp")
endif()

if(NOT FACE_BUILD_EVAL)
  return()
endif()

# The runners reuse the tool-side baseline_meta.h helpers (sha256 + JSON
# escaping); that header is tool-side and carries no build dependencies.
set(FACE_EVAL_TOOL_INCLUDE "${PROJECT_SOURCE_DIR}/tools")

if(FACE_BUILD_ORT)
  add_executable(eval_runner_ort runners/ort_main.cpp)
  target_link_libraries(eval_runner_ort PRIVATE face::ort face::eval_fifo)
  target_include_directories(eval_runner_ort PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/runners" "${FACE_EVAL_TOOL_INCLUDE}"
    "${ORT_INCLUDE_DIR}" ${OpenCV_INCLUDE_DIRS})
  set(FACE_EVAL_ORT_RPATH
      "${ORT_ROOT}/lib" "${ORT_ROOT}/lib64" "${OpenCV_DIR}/../..")
  set_target_properties(eval_runner_ort PROPERTIES
    BUILD_RPATH "${FACE_EVAL_ORT_RPATH}"
    INSTALL_RPATH "${FACE_EVAL_ORT_RPATH}")
  if(FACE_INSTALL)
    install(TARGETS eval_runner_ort RUNTIME DESTINATION bin)
  endif()
endif()

if(FACE_BUILD_DS_RESOLVED)
  # DS_INCLUDE_DIR is cached by the deepstream/ subdirectory (configured
  # before eval/); nvds_version.h ships the SDK version macros.
  add_executable(eval_runner_ds runners/ds_main.cpp)
  target_link_libraries(eval_runner_ds PRIVATE face::ds face::eval_fifo)
  target_include_directories(eval_runner_ds PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/runners" "${FACE_EVAL_TOOL_INCLUDE}"
    "${DS_INCLUDE_DIR}")
  set(FACE_EVAL_DS_RPATH
      "${DS_ROOT}/lib" "${DS_ROOT}/lib/gst-plugins" "/usr/local/cuda/lib64")
  # Installed binaries also need the install prefix's lib directory for
  # libface_ds.so (shared build); $ORIGIN/../lib covers any prefix location.
  set_target_properties(eval_runner_ds PROPERTIES
    BUILD_RPATH "${FACE_EVAL_DS_RPATH}"
    INSTALL_RPATH "${FACE_EVAL_DS_RPATH};$ORIGIN/../lib")
  if(FACE_INSTALL)
    install(TARGETS eval_runner_ds RUNTIME DESTINATION bin)
  endif()
endif()