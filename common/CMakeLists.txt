# face::common — shared result/timing/config types and the shared detector
# math (SSD anchors). Both backends link it. Statistics, warm-up accounting
# and sample storage stay OUT of this library (eval/ and the tools own them).
add_library(face_common STATIC
  src/config.cpp
  src/anchors.cpp)
add_library(face::common ALIAS face_common)

target_compile_features(face_common PUBLIC cxx_std_17)
set_target_properties(face_common PROPERTIES POSITION_INDEPENDENT_CODE ON)

# include/ holds the public headers (face/*.hpp); src/ holds internal headers
# (anchors.h) shared by the in-tree backends. The vendored JSON parser is a
# private implementation detail of config.cpp.
target_include_directories(face_common PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/src>
  $<INSTALL_INTERFACE:include>)
target_include_directories(face_common PRIVATE "${PROJECT_SOURCE_DIR}/third_party")

if(FACE_INSTALL)
  install(TARGETS face_common
    ARCHIVE DESTINATION lib)
  install(DIRECTORY include/face
    DESTINATION include
    FILES_MATCHING PATTERN "*.hpp")
endif()
