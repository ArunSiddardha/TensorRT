add_executable(sample_nhwc_optimization
    sampleNHWCOptimization.cpp
)

target_include_directories(sample_nhwc_optimization
    PUBLIC ${PROJECT_SOURCE_DIR}/include
    PUBLIC ${PROJECT_SOURCE_DIR}/samples/common
)

target_link_libraries(sample_nhwc_optimization
    nvinfer
    nvonnxparser
    sample_common
)

set_target_properties(sample_nhwc_optimization PROPERTIES
    CXX_STANDARD 17
    CXX_STANDARD_REQUIRED YES
    CXX_EXTENSIONS NO
)
