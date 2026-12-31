cmake_minimum_required(VERSION 3.22)
project(vidclean_core LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

option(VIDCLEAN_ENABLE_CUDA "Enable CUDA 12.9 acceleration kernels for Tesla P40 (sm_61)" OFF)

find_package(PkgConfig REQUIRED)
pkg_check_modules(AVFORMAT REQUIRED IMPORTED_TARGET libavformat)
pkg_check_modules(AVCODEC  REQUIRED IMPORTED_TARGET libavcodec)
pkg_check_modules(AVUTIL   REQUIRED IMPORTED_TARGET libavutil)
pkg_check_modules(SWSCALE  REQUIRED IMPORTED_TARGET libswscale)
pkg_check_modules(SWRESAMPLE REQUIRED IMPORTED_TARGET libswresample)
find_package(nlohmann_json REQUIRED)
find_package(Threads REQUIRED)

set(CORE_SOURCES
    src/main.cpp
    src/analyzer.cpp
    src/smartcutter.cpp
)

if(VIDCLEAN_ENABLE_CUDA)
    # Work around glibc >= 2.41 C23 cospi/sinpi/rsqrt noexcept collision with CUDA 12.8
    string(APPEND CMAKE_CUDA_FLAGS " -I${CMAKE_CURRENT_SOURCE_DIR}/cuda/compat")
    enable_language(CUDA)
    set(CMAKE_CUDA_STANDARD 17)
    set(CMAKE_CUDA_STANDARD_REQUIRED ON)
    set(CMAKE_POSITION_INDEPENDENT_CODE ON)
    # Tesla P40 is Pascal GP102 (sm_61); CUDA 12.9 is the final toolkit supporting sm_61.
    if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
        set(CMAKE_CUDA_ARCHITECTURES 61)
    endif()
    set(CUDA_CORE_SOURCES
        cuda/defect_kernels.cu
        cuda/commercial_kernels.cu
        cuda/tiered_memory.cu
        cuda/remaster_kernels.cu
        cuda/banner_scan_kernels.cu
        cuda/logo_learn_kernels.cu
        src/comdetect.cpp
        src/diagnostics.cpp
        src/gpu_remaster.cpp
        src/plugin_manager.cpp
    )
    list(APPEND CORE_SOURCES ${CUDA_CORE_SOURCES})

    # Shared library for in-process GPU-resident Python backend (`libvidclean_core.so`)
    add_library(vidclean_core SHARED
        ${CUDA_CORE_SOURCES}
        src/c_api.cpp
    )
    target_include_directories(vidclean_core PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/include
        ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES}
    )
    target_link_libraries(vidclean_core PRIVATE
        PkgConfig::AVFORMAT
        PkgConfig::AVCODEC
        PkgConfig::AVUTIL
        PkgConfig::SWSCALE
        PkgConfig::SWRESAMPLE
        nlohmann_json::nlohmann_json
        Threads::Threads
        ${CMAKE_DL_LIBS}
    )
    target_compile_definitions(vidclean_core PRIVATE VIDCLEAN_HAS_CUDA=1)
    target_compile_options(vidclean_core PRIVATE
        $<$<COMPILE_LANGUAGE:CUDA>:--use_fast_math -O3>
        $<$<COMPILE_LANGUAGE:CXX>:-O3 -Wall -Wextra -Wno-unused-parameter>
    )

    # Helper to build standalone versioned GPU processor plugins into `build/plugins/*.so`
    function(add_vidclean_cuda_plugin TARGET_NAME SOURCE_FILE)
        add_library(${TARGET_NAME} SHARED ${SOURCE_FILE})
        target_include_directories(${TARGET_NAME} PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
        set_target_properties(${TARGET_NAME} PROPERTIES
            LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/plugins"
        )
        target_compile_options(${TARGET_NAME} PRIVATE
            $<$<COMPILE_LANGUAGE:CUDA>:--use_fast_math -O3>
        )
    endfunction()

    add_vidclean_cuda_plugin(vc_deinterlace_v1 plugins/deinterlace_v1.cu)
    add_vidclean_cuda_plugin(vc_deinterlace_v2 plugins/deinterlace_v2.cu)
    add_vidclean_cuda_plugin(vc_deinterlace_v3 plugins/deinterlace_v3.cu)
    add_vidclean_cuda_plugin(vc_deinterlace_v4 plugins/deinterlace_v4.cu)
    add_vidclean_cuda_plugin(vc_deinterlace_v5 plugins/deinterlace_v5.cu)
    add_vidclean_cuda_plugin(vc_deinterlace_v6 plugins/deinterlace_v6.cu)
    add_vidclean_cuda_plugin(vc_deinterlace_v7 plugins/deinterlace_v7.cu)
    add_vidclean_cuda_plugin(vc_deblock_v1 plugins/deblock_v1.cu)
    add_vidclean_cuda_plugin(vc_color_contrast_v1 plugins/color_contrast_v1.cu)
    add_vidclean_cuda_plugin(vc_nonlinear_color_expand_v1 plugins/nonlinear_color_expand_v1.cu)
    add_vidclean_cuda_plugin(vc_local_spatiotemporal_tone_v1 plugins/local_spatiotemporal_tone_v1.cu)
    add_vidclean_cuda_plugin(vc_bug_removal_v1 plugins/bug_removal_v1.cu)
    add_vidclean_cuda_plugin(vc_bug_removal_v2 plugins/bug_removal_v2.cu)
    add_vidclean_cuda_plugin(vc_bug_removal_v3 plugins/bug_removal_v3.cu)
    add_vidclean_cuda_plugin(vc_bug_removal_v4 plugins/bug_removal_v4.cu)
    add_vidclean_cuda_plugin(vc_bug_removal_v5 plugins/bug_removal_v5.cu)
    add_vidclean_cuda_plugin(vc_banner_removal_v1 plugins/banner_removal_v1.cu)
endif()

add_executable(vidclean-core ${CORE_SOURCES})

target_include_directories(vidclean-core PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES}
)

target_link_libraries(vidclean-core PRIVATE
    PkgConfig::AVFORMAT
    PkgConfig::AVCODEC
    PkgConfig::AVUTIL
    PkgConfig::SWSCALE
    PkgConfig::SWRESAMPLE
    nlohmann_json::nlohmann_json
    Threads::Threads
    ${CMAKE_DL_LIBS}
)

if(VIDCLEAN_ENABLE_CUDA)
    target_compile_definitions(vidclean-core PRIVATE VIDCLEAN_HAS_CUDA=1)
    # P40 has strong FP32/INT8 and weak FP16; optimize strictly for FP32 throughput.
    target_compile_options(vidclean-core PRIVATE
        $<$<COMPILE_LANGUAGE:CUDA>:--use_fast_math -O3>
    )
endif()

target_compile_options(vidclean-core PRIVATE
    $<$<COMPILE_LANGUAGE:CXX>:-O3 -Wall -Wextra -Wno-unused-parameter>
)
