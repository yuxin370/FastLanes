include(GNUInstallDirs)
include(CMakePackageConfigHelpers)

# ────────────────────────────────────────────────
# 0. Global settings
# ────────────────────────────────────────────────
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
set(CMAKE_CUDA_RUNTIME_LIBRARY Shared)

option(FASTLENS_BUILD_TESTS "Build FASTLENS tests" ${BUILD_TESTING})
option(FASTLENS_BUILD_TOOLS "Build FASTLENS command-line tools" ON)
option(FASTLENS_BUILD_TORCH "Build optional PyTorch direct-DCT runtime bindings" OFF)
option(FASTLENS_INSTALL_TORCH_PACKAGE "Install the FASTLENS Python package and PyTorch binding" OFF)
option(FASTLENS_WITH_JPEG_DCT "Build JPEG DCT dataset reader/compressor" ON)
option(FASTLENS_CUDA_EMBED_SOURCE_IN_PTX "Embed CUDA source in PTX for diagnostic builds" OFF)
if (DEFINED FLS_ENABLE_INSTALL)
    set(FASTLENS_ENABLE_INSTALL_DEFAULT ${FLS_ENABLE_INSTALL})
else ()
    set(FASTLENS_ENABLE_INSTALL_DEFAULT ON)
endif ()
option(FASTLENS_ENABLE_INSTALL "Generate FASTLENS install and package targets" ${FASTLENS_ENABLE_INSTALL_DEFAULT})

# ────────────────────────────────────────────────
# 1. CUDA Toolkit
# ────────────────────────────────────────────────
if (FASTLENS_CONVERTER_ONLY)
    set(FASTLENS_BUILD_TESTS OFF)
    set(FASTLENS_BUILD_TOOLS ON)
    set(FASTLENS_WITH_JPEG_DCT ON)
    if (FASTLENS_BUILD_TORCH OR FASTLENS_INSTALL_TORCH_PACKAGE)
        message(FATAL_ERROR "FASTLENS_CONVERTER_ONLY cannot build the Torch extension")
    endif ()
else ()
    enable_language(CUDA)
    find_package(CUDAToolkit REQUIRED)
    if (SKBUILD AND NOT SKBUILD_PROJECT_VERSION_FULL MATCHES "[+]cu${CUDAToolkit_VERSION_MAJOR}${CUDAToolkit_VERSION_MINOR}$")
        message(FATAL_ERROR "FastLens wheel ${SKBUILD_PROJECT_VERSION_FULL} does not match CUDA ${CUDAToolkit_VERSION}")
    endif ()
endif ()
if (SKBUILD AND NOT FLS_DIR)
    find_package(Python3 COMPONENTS Interpreter REQUIRED)
    execute_process(
        COMMAND "${Python3_EXECUTABLE}" -c
                "from importlib.metadata import distribution; print(distribution('pyfastlanes').locate_file('pyfastlanes'))"
        OUTPUT_VARIABLE FASTLENS_SDK_PREFIX OUTPUT_STRIP_TRAILING_WHITESPACE
        COMMAND_ERROR_IS_FATAL ANY)
    list(PREPEND CMAKE_PREFIX_PATH "${FASTLENS_SDK_PREFIX}")
endif ()
if (FASTLENS_CONVERTER_ONLY)
    find_package(FLS 0.1.4 EXACT CONFIG REQUIRED COMPONENTS core)
else ()
    find_package(FLS 0.1.4 EXACT CONFIG REQUIRED COMPONENTS core gpu)
endif ()

if (FASTLENS_WITH_JPEG_DCT)
    find_package(JPEG REQUIRED)
endif ()

# ────────────────────────────────────────────────
# 2. User-tunable options & warnings
# ────────────────────────────────────────────────
option(FASTLENS_VERBOSE_BUILD "Print every compile/link command" OFF)
if (FASTLENS_VERBOSE_BUILD)
    set(CMAKE_VERBOSE_MAKEFILE ON)
endif ()

# Respect explicitly configured launchers. Otherwise use the same optional
# ccache executable for both host C++ and CUDA compilation.
find_program(FASTLENS_CCACHE_EXECUTABLE NAMES ccache)
if (FASTLENS_CCACHE_EXECUTABLE)
    if (NOT DEFINED CACHE{CMAKE_CXX_COMPILER_LAUNCHER})
        set(CMAKE_CXX_COMPILER_LAUNCHER "${FASTLENS_CCACHE_EXECUTABLE}" CACHE STRING
            "Launcher for C++ compilation")
    endif ()
    if (NOT DEFINED CACHE{CMAKE_CUDA_COMPILER_LAUNCHER})
        set(CMAKE_CUDA_COMPILER_LAUNCHER "${FASTLENS_CCACHE_EXECUTABLE}" CACHE STRING
            "Launcher for CUDA compilation")
    endif ()
endif ()

set(COMMON_WARNINGS "")
set(CLANG_ONLY_WARNINGS
        -Wno-c++98-compat-local-type-template-args
        -Wno-c++98-compat-pedantic
        -Wno-c++98-compat
        -Wno-padded
        -Wno-float-equal
        -Wno-global-constructors
        -Wno-exit-time-destructors
        -Wno-float-conversion
        -Wno-sign-conversion
        -Wno-implicit-int-float-conversion
        -Wno-unused-parameter
        -Wno-unused-variable
)

# set(NVCC_ANALYZE_FLAGS
#     --resource-usage
#     --keep
#     --keep-dir=${CMAKE_BINARY_DIR}/nvcc_keep
#     -Xptxas=-v
# )


macro(apply_warnings tgt)
	    target_compile_options(${tgt} PRIVATE
	            $<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr -lineinfo --diag-suppress=550>
	            $<$<COMPILE_LANGUAGE:CXX>:${COMMON_WARNINGS}>
	            $<$<AND:$<COMPILE_LANGUAGE:CXX>,$<CXX_COMPILER_ID:Clang>>:${CLANG_ONLY_WARNINGS}>
	            $<$<COMPILE_LANGUAGE:CUDA>:${COMMON_WARNINGS}>)
	    if (FASTLENS_CUDA_EMBED_SOURCE_IN_PTX)
	        target_compile_options(${tgt} PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-src-in-ptx>)
	    endif ()
endmacro()

find_package(Python3 COMPONENTS Interpreter QUIET)
if (NOT SKBUILD)
    if (Python3_Interpreter_FOUND)
        set(FASTLENS_INCLUDE_BOUNDARY_CHECK_COMMAND
            COMMAND ${Python3_EXECUTABLE}
                    ${CMAKE_CURRENT_SOURCE_DIR}/../scripts/check_include_boundaries.py
                    --repo-root ${CMAKE_CURRENT_SOURCE_DIR}/..
                    --fastlens-root ${CMAKE_CURRENT_SOURCE_DIR})
        add_custom_target(fastlens_include_boundary_checks
            ${FASTLENS_INCLUDE_BOUNDARY_CHECK_COMMAND}
            COMMENT "Checking FastLens include boundaries" VERBATIM)
    endif ()
    add_custom_target(fastlens_api_boundary_checks
        COMMAND ${CMAKE_COMMAND}
                -DFASTLENS_ROOT=${CMAKE_CURRENT_SOURCE_DIR}
                -P ${CMAKE_CURRENT_SOURCE_DIR}/cmake/FastLensPublicApiBoundaryCheck.cmake
        ${FASTLENS_INCLUDE_BOUNDARY_CHECK_COMMAND}
        COMMENT "Checking FastLens public API and include boundaries" VERBATIM)
endif ()

add_subdirectory(src)
if (FASTLENS_BUILD_TOOLS AND FASTLENS_WITH_JPEG_DCT)
    add_subdirectory(tools/jpeg_dct)
endif ()
if (FASTLENS_BUILD_TESTS)
    add_subdirectory(tests)
endif ()

if (FASTLENS_BUILD_TORCH)
    if (NOT FASTLENS_WITH_JPEG_DCT)
        message(FATAL_ERROR "FASTLENS_BUILD_TORCH requires FASTLENS_WITH_JPEG_DCT=ON")
    endif ()
    add_subdirectory(torch)
elseif (FASTLENS_INSTALL_TORCH_PACKAGE)
    message(FATAL_ERROR "FASTLENS_INSTALL_TORCH_PACKAGE requires FASTLENS_BUILD_TORCH=ON")
endif ()
