cmake_minimum_required(VERSION 3.24)

# Override with -DCMAKE_CUDA_ARCHITECTURES=... when building without a GPU.
if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES AND NOT DEFINED ENV{CUDAARCHS})
    set(CMAKE_CUDA_ARCHITECTURES native)
endif()
project(nano_vllm VERSION 0.9.0 LANGUAGES CXX CUDA)
find_package(CUDAToolkit REQUIRED)

# The CLI also exposes the component tests through --self-test.
file(GLOB_RECURSE engine_sources CONFIGURE_DEPENDS src/*.cpp src/*.cu)
add_executable(nano-vllm ${engine_sources} tests/test_qwen3_model.cpp tests/test_sampler.cpp)
target_include_directories(nano-vllm PRIVATE include third_party)
target_link_libraries(nano-vllm PRIVATE CUDA::cublas)
set_target_properties(nano-vllm PROPERTIES
    CXX_STANDARD 20 CXX_STANDARD_REQUIRED YES CXX_EXTENSIONS NO
    CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED YES
    CUDA_RUNTIME_LIBRARY Shared)

if(WIN32)
    target_link_libraries(nano-vllm PRIVATE icu)
    target_compile_options(nano-vllm PRIVATE
        $<$<COMPILE_LANGUAGE:CXX>:/utf-8>
        $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/utf-8>)
else()
    find_package(ICU REQUIRED COMPONENTS uc i18n)
    target_link_libraries(nano-vllm PRIVATE ICU::i18n ICU::uc)
endif()

enable_testing()
add_test(NAME cli_help COMMAND nano-vllm --help)
add_test(NAME components COMMAND nano-vllm --self-test)
set_tests_properties(components PROPERTIES LABELS gpu)
