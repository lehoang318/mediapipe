# GTK4 example (iteration 3): one shared UI module, two backend binaries.
# Backend selection is a build-time choice: face_gtk_ort links face::ort,
# face_gtk_ds links face::ds. The runtime gtk.backend config must name the
# same backend (enforced by the app, not the build). GTK is detected by the
# root CMake (FACE_BUILD_GTK=AUTO/ON/OFF); this file requires it.

pkg_check_modules(GTK4 REQUIRED IMPORTED_TARGET gtk4)

if(NOT TARGET face_render)
  message(FATAL_ERROR
    "the GTK example needs the shared renderer (face_render); "
    "build with FACE_BUILD_TOOLS=ON")
endif()

add_library(face_gtk_ui STATIC ui.cpp)
target_compile_features(face_gtk_ui PUBLIC cxx_std_17)
set_target_properties(face_gtk_ui PROPERTIES POSITION_INDEPENDENT_CODE ON)
target_include_directories(face_gtk_ui PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}")
# The gtk.backend check reads the raw config file with the vendored parser.
target_include_directories(face_gtk_ui PRIVATE
  "${PROJECT_SOURCE_DIR}/third_party")
target_link_libraries(face_gtk_ui PUBLIC
  PkgConfig::GTK4 face::common face_render face::eval_fifo ${OpenCV_LIBS})

if(FACE_BUILD_ORT)
  add_executable(face_gtk_ort main_ort.cpp)
  target_link_libraries(face_gtk_ort PRIVATE face_gtk_ui face::ort)
  # Let the loader find the ONNX Runtime/OpenCV shared objects (the gtk
  # container image installs them at /opt/ort and via apt).
  set(FACE_GTK_ORT_RPATH
      "${ORT_ROOT}/lib" "${ORT_ROOT}/lib64" "${OpenCV_DIR}/../..")
  set_target_properties(face_gtk_ort PROPERTIES
    BUILD_RPATH "${FACE_GTK_ORT_RPATH}"
    INSTALL_RPATH "${FACE_GTK_ORT_RPATH}")
  if(FACE_INSTALL)
    install(TARGETS face_gtk_ort RUNTIME DESTINATION bin)
  endif()
endif()

if(FACE_BUILD_DS_RESOLVED)
  add_executable(face_gtk_ds main_ds.cpp)
  target_link_libraries(face_gtk_ds PRIVATE face_gtk_ui face::ds)
  set(FACE_GTK_DS_RPATH
      "${DS_ROOT}/lib" "${DS_ROOT}/lib/gst-plugins" "/usr/local/cuda/lib64")
  # Installed binaries also need the install prefix's lib directory for
  # libface_ds.so (shared build); $ORIGIN/../lib covers any prefix location.
  set_target_properties(face_gtk_ds PROPERTIES
    BUILD_RPATH "${FACE_GTK_DS_RPATH}"
    INSTALL_RPATH "${FACE_GTK_DS_RPATH};$ORIGIN/../lib")
  if(FACE_INSTALL)
    install(TARGETS face_gtk_ds RUNTIME DESTINATION bin)
  endif()
endif()