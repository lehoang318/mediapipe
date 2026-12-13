# CLI tools and shared rendering. The Python model tools in this directory
# (download_models.py, convert_to_onnx.py, verify_parity.py) are untouched
# by CMake. Timing summaries use the bounded face::eval_fifo collector from
# eval/ (1024-record FIFOs); unbounded per-frame statistics live nowhere.

if(FACE_BUILD_ORT OR FACE_BUILD_GTK)
  # Shared annotation rendering (face::Face based). Used by the GTK example
  # (iteration 3) and any display tool; built unconditionally so it stays
  # compile-verified.
  add_library(face_render STATIC render.cpp)
  target_compile_features(face_render PUBLIC cxx_std_17)
  set_target_properties(face_render PROPERTIES POSITION_INDEPENDENT_CODE ON)
  target_include_directories(face_render PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}>)
  target_link_libraries(face_render PUBLIC face::common ${OpenCV_LIBS})
endif()

if(FACE_BUILD_ORT)
  add_executable(face_ort_cli face_ort_cli.cpp)
  target_link_libraries(face_ort_cli PRIVATE face::ort face::eval_fifo)
  target_include_directories(face_ort_cli PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}" "${ORT_INCLUDE_DIR}")
  # Let the loader find the ~/.local shared objects at run time.
  set(FACE_ORT_CLI_RPATH
      "${ORT_ROOT}/lib" "${ORT_ROOT}/lib64" "${OpenCV_DIR}/../..")
  set_target_properties(face_ort_cli PROPERTIES
    BUILD_RPATH "${FACE_ORT_CLI_RPATH}"
    INSTALL_RPATH "${FACE_ORT_CLI_RPATH}")
  if(FACE_INSTALL)
    install(TARGETS face_ort_cli RUNTIME DESTINATION bin)
  endif()
endif()

if(FACE_BUILD_DS_RESOLVED)
  add_executable(face_ds_cli face_ds_cli.cpp)
  target_link_libraries(face_ds_cli PRIVATE face::ds face::eval_fifo)
  target_include_directories(face_ds_cli PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}")
  set(FACE_DS_CLI_RPATH
      "${DS_ROOT}/lib" "${DS_ROOT}/lib/gst-plugins" "/usr/local/cuda/lib64")
  # Installed binaries also need the install prefix's lib directory for
  # libface_ds.so (shared build); $ORIGIN/../lib covers any prefix location.
  set_target_properties(face_ds_cli PROPERTIES
    BUILD_RPATH "${FACE_DS_CLI_RPATH}"
    INSTALL_RPATH "${FACE_DS_CLI_RPATH};$ORIGIN/../lib")
  if(FACE_INSTALL)
    install(TARGETS face_ds_cli RUNTIME DESTINATION bin)
  endif()
endif()
