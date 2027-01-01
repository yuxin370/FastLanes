cmake_minimum_required(VERSION 3.22)
if (CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
    project(FastLanesGPU VERSION 0.1.7 LANGUAGES CXX CUDA)
    include(GNUInstallDirs)
    set(CMAKE_CXX_STANDARD 20)
    set(FLS_ENABLE_INSTALL ON)
    if (SKBUILD AND NOT FLS_DIR)
        find_package(Python3 COMPONENTS Interpreter REQUIRED)
        execute_process(
            COMMAND "${Python3_EXECUTABLE}" -c
                "from importlib.metadata import distribution; print(distribution('pyfastlanes').locate_file('pyfastlanes'))"
            OUTPUT_VARIABLE FLS_SDK_PREFIX OUTPUT_STRIP_TRAILING_WHITESPACE COMMAND_ERROR_IS_FATAL ANY)
        list(PREPEND CMAKE_PREFIX_PATH "${FLS_SDK_PREFIX}")
    endif ()
    find_package(FLS ${PROJECT_VERSION} EXACT CONFIG REQUIRED COMPONENTS core)
endif ()

find_package(CUDAToolkit REQUIRED)
if (SKBUILD AND NOT SKBUILD_PROJECT_VERSION_FULL MATCHES "[+]cu${CUDAToolkit_VERSION_MAJOR}${CUDAToolkit_VERSION_MINOR}$")
    message(FATAL_ERROR "GPU wheel ${SKBUILD_PROJECT_VERSION_FULL} does not match CUDA ${CUDAToolkit_VERSION}")
endif ()

set_source_files_properties(src/engine/materialization/selected_vector_compactor.cpp PROPERTIES LANGUAGE CUDA)
add_library(FlsGpu SHARED
        src/api/table.cu
        src/api/decode.cu
        src/core/enums.cu
        src/core/expression.cu
        src/cuda/launch/launch.cu
        src/cuda/memory/device_arena.cu
        src/cuda/memory/device_pool.cpp
        src/engine/materialization/metadata.cu
        src/engine/materialization/pinned_d2h.cu
        src/engine/materialization/selected_vector_compactor.cpp
        src/engine/materialization/zero_copy_materializer.cu
        src/engine/operators/column.cu
        src/engine/operators/rowgroup.cu
        src/engine/table/pipeline_state.cu
        src/engine/table/table.cu
        src/engine/workset/streams.cu
        src/engine/workset/upload.cu
        src/format/reader.cu
        src/format/rowgroup_io.cu
        src/format/schema_plan.cu
        src/io/csv_writer.cu
)
add_library(FLS::gpu ALIAS FlsGpu)
target_compile_features(FlsGpu PUBLIC cxx_std_20)
set(FLS_GPU_RPATH "$ORIGIN")
if (SKBUILD)
    if (CUDAToolkit_VERSION_MAJOR EQUAL 12)
        list(APPEND FLS_GPU_RPATH "$ORIGIN/../../nvidia/cuda_runtime/lib")
    else ()
        list(APPEND FLS_GPU_RPATH "$ORIGIN/../../nvidia/cu13/lib")
    endif ()
endif ()
set_target_properties(FlsGpu PROPERTIES
        SOVERSION 1
        EXPORT_NAME gpu
        FLS_CUDA_MAJOR "${CUDAToolkit_VERSION_MAJOR}"
        EXPORT_PROPERTIES FLS_CUDA_MAJOR
        CUDA_STANDARD 20
        CUDA_STANDARD_REQUIRED ON
        CUDA_RUNTIME_LIBRARY Shared
        CUDA_SEPARABLE_COMPILATION ON
        CUDA_RESOLVE_DEVICE_SYMBOLS ON
        INSTALL_RPATH "${FLS_GPU_RPATH}")
target_compile_options(FlsGpu PRIVATE
        $<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr;-lineinfo;--diag-suppress=550>)
target_compile_definitions(FlsGpu PRIVATE $<$<PLATFORM_ID:Linux>:FLS_GPU_ENABLE_IO_URING=1>)
target_include_directories(FlsGpu
    PUBLIC $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
           $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>
    PRIVATE include/fls/gpu src)
target_link_libraries(FlsGpu PUBLIC FLS::core CUDA::cudart)
target_link_options(FlsGpu PRIVATE $<$<PLATFORM_ID:Linux>:$<HOST_LINK:LINKER:--no-undefined>>)

if (FLS_ENABLE_INSTALL)
    # Wheels ship only the versioned shared library. Native installs also
    # need the linker name for consumers using -l instead of CMake targets.
    if (SKBUILD)
        set(FLS_GPU_NAMELINK NAMELINK_SKIP)
    endif ()
    install(TARGETS FlsGpu EXPORT FLSGpuTargets
            LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR} ${FLS_GPU_NAMELINK}
            RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR})
    install(EXPORT FLSGpuTargets NAMESPACE FLS:: DESTINATION ${CMAKE_INSTALL_LIBDIR}/FLS)
    install(DIRECTORY include/ DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})
endif ()

if (FLS_BUILD_TESTING)
    find_path(FLS_THRUST_INCLUDE_DIR thrust/version.h HINTS ${CUDAToolkit_INCLUDE_DIRS} PATH_SUFFIXES cccl REQUIRED)
    add_executable(fls_gpu_transfer_tests tests/cuda_transfer_failure_test.cpp src/cuda/memory/device_pool.cpp)
    target_include_directories(fls_gpu_transfer_tests PRIVATE include include/fls/gpu src ${CUDAToolkit_INCLUDE_DIRS})
    target_link_libraries(fls_gpu_transfer_tests PRIVATE GTest::gtest_main)
    gtest_discover_tests(fls_gpu_transfer_tests DISCOVERY_MODE PRE_TEST)

    add_executable(fls_gpu_tests
        tests/codec_test.cu tests/alp_bindings.cu tests/delta_test.cu
        tests/device_arena_test.cu tests/workset_selected_vectors_test.cu tests/reader_test.cu)
    target_link_libraries(fls_gpu_tests PRIVATE FlsGpu GTest::gtest_main)
    target_include_directories(fls_gpu_tests PRIVATE include/fls/gpu src ${FLS_THRUST_INCLUDE_DIR})
    target_compile_options(fls_gpu_tests PRIVATE
        $<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr;--diag-suppress=550>)
    set_target_properties(fls_gpu_tests PROPERTIES CUDA_STANDARD 20 CUDA_RUNTIME_LIBRARY Shared)
    gtest_discover_tests(fls_gpu_tests DISCOVERY_MODE PRE_TEST PROPERTIES LABELS "gpu")
endif ()
