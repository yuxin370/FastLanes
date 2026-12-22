find_package(CUDAToolkit REQUIRED)
find_path(FLS_THRUST_INCLUDE_DIR thrust/version.h HINTS ${CUDAToolkit_INCLUDE_DIRS} PATH_SUFFIXES cccl REQUIRED)

set_source_files_properties(src/engine/materialization/selected_vector_compactor.cpp PROPERTIES LANGUAGE CUDA)
add_library(FlsGpu SHARED
        src/api/table.cu
        src/core/enums.cu
        src/core/expression.cu
        src/cuda/launch/launch.cu
        src/cuda/memory/device_arena.cu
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
        src/format/compact_descriptor_v3.cpp
        src/format/compact_read_plan.cpp
        src/format/compact_shard_reader.cpp
        src/format/range_reader.cpp
        src/format/reader.cu
        src/format/rowgroup_io.cu
        src/format/schema_plan.cu
        src/io/csv_writer.cu
)
add_library(FLS::gpu ALIAS FlsGpu)
set_target_properties(FlsGpu PROPERTIES
        EXPORT_NAME gpu
        CUDA_STANDARD 20
        CUDA_STANDARD_REQUIRED ON
        CUDA_RUNTIME_LIBRARY Shared
        CUDA_SEPARABLE_COMPILATION ON
        CUDA_RESOLVE_DEVICE_SYMBOLS ON
        INSTALL_RPATH "$ORIGIN")
target_compile_options(FlsGpu PRIVATE
        $<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr;-lineinfo;--diag-suppress=550>)
target_compile_definitions(FlsGpu PRIVATE $<$<PLATFORM_ID:Linux>:FASTLENS_ENABLE_IO_URING=1>)
target_include_directories(FlsGpu PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include/fls/gpu>
        $<BUILD_INTERFACE:${FLS_THRUST_INCLUDE_DIR}>
        $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>
        $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}/fls/gpu>)
target_link_libraries(FlsGpu PUBLIC FastLanes::core CUDA::cudart)
target_link_options(FlsGpu PRIVATE $<$<PLATFORM_ID:Linux>:$<HOST_LINK:LINKER:--no-undefined>>)

if (FLS_ENABLE_INSTALL)
    install(TARGETS FlsGpu EXPORT FLSGpuTargets
            LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
            RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR})
    install(EXPORT FLSGpuTargets NAMESPACE FLS:: DESTINATION ${CMAKE_INSTALL_LIBDIR}/FLS)
    install(DIRECTORY include/ DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})
endif ()

if (FLS_BUILD_TESTING)
    add_executable(fls_gpu_transfer_tests tests/cuda_transfer_failure_test.cpp)
    target_include_directories(fls_gpu_transfer_tests PRIVATE include/fls/gpu ${CUDAToolkit_INCLUDE_DIRS})
    target_link_libraries(fls_gpu_transfer_tests PRIVATE GTest::gtest_main)
    gtest_discover_tests(fls_gpu_transfer_tests DISCOVERY_MODE PRE_TEST)
endif ()
