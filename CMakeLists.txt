cmake_minimum_required(VERSION 3.24)
project(spectral_cluster LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# ============================================================
# Options
# ============================================================
option(USE_CUDA "Enable CUDA GPU support" ON)

# ============================================================
# Dependencies
# ============================================================

# Eigen (header-only) — for CPU baseline
find_package(Eigen3 3.3 REQUIRED NO_MODULE)

# CUDA (optional)
if(USE_CUDA)
    include(CheckLanguage)
    check_language(CUDA)
    if(CMAKE_CUDA_COMPILER)
        enable_language(CUDA)
        set(CMAKE_CUDA_STANDARD 17)
        find_package(CUDAToolkit REQUIRED)
        add_compile_definitions(USE_CUDA)
        message(STATUS "CUDA enabled: ${CMAKE_CUDA_COMPILER_VERSION}")
    else()
        message(WARNING "CUDA compiler not found — building CPU-only")
        set(USE_CUDA OFF)
    endif()
endif()

# ============================================================
# Sources
# ============================================================

set(CPU_SOURCES
    src/main.cpp
    src/spectral_cpu.cpp
    src/utils.cpp
)

set(GPU_SOURCES
    src/spectral_gpu.cu
    src/graph.cu
    src/kmeans_gpu.cu
    src/refinement.cu
)

# ============================================================
# Target
# ============================================================

if(USE_CUDA)
    add_executable(spectral_cluster ${CPU_SOURCES} ${GPU_SOURCES})
    target_link_libraries(spectral_cluster
        PRIVATE
            Eigen3::Eigen
            CUDA::cusolver
            CUDA::cublas
            CUDA::cusparse
            CUDA::cudart
    )
    set_target_properties(spectral_cluster PROPERTIES
        CUDA_SEPARABLE_COMPILATION ON
        CUDA_ARCHITECTURES "70;75;80;86;89;90"
    )
else()
    add_executable(spectral_cluster ${CPU_SOURCES})
    target_link_libraries(spectral_cluster PRIVATE Eigen3::Eigen)
endif()

target_include_directories(spectral_cluster PRIVATE include)

# ============================================================
# Install
# ============================================================
install(TARGETS spectral_cluster DESTINATION bin)
