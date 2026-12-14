# face::ort — ONNX Runtime backend. Builds and installs independently of
# DeepStream (neither backend references the other SDK).
add_library(face_ort STATIC
  src/face_ort.cpp
  src/face_pipeline.cpp
  src/decode.cpp
  src/source.cpp)
add_library(face::ort ALIAS face_ort)

target_compile_features(face_ort PUBLIC cxx_std_17)
set_target_properties(face_ort PROPERTIES POSITION_INDEPENDENT_CODE ON)

# The public header includes face/*.hpp, so face::common is a PUBLIC
# (interface) dependency. ONNX Runtime and OpenCV are private implementation
# dependencies; CMake propagates PRIVATE link libraries of a static library
# to consumers as link-only requirements.
target_include_directories(face_ort PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<INSTALL_INTERFACE:include>)
target_include_directories(face_ort PRIVATE src "${ORT_INCLUDE_DIR}")
target_link_libraries(face_ort PUBLIC face::common)
target_link_libraries(face_ort PRIVATE "${ORT_LIBRARY}" ${OpenCV_LIBS})

if(FACE_INSTALL)
  install(TARGETS face_ort ARCHIVE DESTINATION lib)
  install(DIRECTORY include/face_ort
    DESTINATION include
    FILES_MATCHING PATTERN "*.hpp")
endif()
