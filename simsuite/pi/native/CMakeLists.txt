cmake_minimum_required(VERSION 3.20)
project(fast_solver LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

# Find Python — use the venv's Python
# Allow override via -DPYTHON_EXECUTABLE
if(NOT DEFINED PYTHON_EXECUTABLE)
    set(PYTHON_EXECUTABLE "/home/andre/dev/source/KiCad_SimSuite/.venv/bin/python3")
endif()
find_package(Python 3.10 REQUIRED COMPONENTS Interpreter Development.Module)

# Find pybind11 — check venv site-packages first
execute_process(
    COMMAND "${PYTHON_EXECUTABLE}" -c "import pybind11; print(pybind11.get_cmake_dir())"
    OUTPUT_VARIABLE PYBIND11_CMAKE_DIR
    OUTPUT_STRIP_TRAILING_WHITESPACE
    ERROR_QUIET
)
if(PYBIND11_CMAKE_DIR)
    list(APPEND CMAKE_PREFIX_PATH "${PYBIND11_CMAKE_DIR}")
endif()
find_package(pybind11 3.0 REQUIRED)

# Find Eigen — try pkg-config first, then find module
find_package(Eigen3 3.3 QUIET NO_MODULE)
if(NOT Eigen3_FOUND)
    # Try pkg-config
    find_package(PkgConfig QUIET)
    if(PkgConfig_FOUND)
        pkg_check_modules(EIGEN3 IMPORTED_TARGET eigen3)
        if(EIGEN3_FOUND)
            message(STATUS "Eigen3 found via pkg-config: ${EIGEN3_INCLUDE_DIRS}")
            add_library(Eigen3::Eigen INTERFACE IMPORTED)
            set_target_properties(Eigen3::Eigen PROPERTIES
                INTERFACE_INCLUDE_DIRECTORIES "${EIGEN3_INCLUDE_DIRS}")
        endif()
    endif()
endif()
if(NOT Eigen3_FOUND AND NOT EIGEN3_FOUND)
    message(FATAL_ERROR "Eigen3 not found. Install with: sudo dnf install eigen3-devel")
endif()

# OpenMP
find_package(OpenMP QUIET)

# Get numpy include dirs
execute_process(
    COMMAND "${Python_EXECUTABLE}" -c "import numpy; print(numpy.get_include())"
    OUTPUT_VARIABLE NUMPY_INCLUDE_DIR
    OUTPUT_STRIP_TRAILING_WHITESPACE
)

# Define source directory for include paths
set(FAST_SOLVER_SRC_DIR ${CMAKE_CURRENT_SOURCE_DIR})

# ---- Main pybind11 module ----
pybind11_add_module(_fast_solver
    fast_solver.cpp
)

target_include_directories(_fast_solver PRIVATE
    ${NUMPY_INCLUDE_DIR}
    ${FAST_SOLVER_SRC_DIR}
)

# Link Eigen
if(TARGET Eigen3::Eigen)
    target_link_libraries(_fast_solver PRIVATE Eigen3::Eigen)
    target_compile_definitions(_fast_solver PRIVATE EIGEN_DONT_ALIGN_STATICALLY)
elseif(TARGET PkgConfig::EIGEN3)
    target_link_libraries(_fast_solver PRIVATE PkgConfig::EIGEN3)
else()
    # Try finding include dir manually
    find_path(EIGEN3_INCLUDE_DIR
        NAMES Eigen/Core
        PATHS
            /usr/include/eigen3
            /usr/local/include/eigen3
            ${CMAKE_INSTALL_PREFIX}/include/eigen3
    )
    if(EIGEN3_INCLUDE_DIR)
        target_include_directories(_fast_solver PRIVATE ${EIGEN3_INCLUDE_DIR})
    else()
        message(FATAL_ERROR "Cannot find Eigen3 include directory")
    endif()
endif()

# Link OpenMP
if(OpenMP_CXX_FOUND)
    target_link_libraries(_fast_solver PRIVATE OpenMP::OpenMP_CXX)
    target_compile_definitions(_fast_solver PRIVATE _OPENMP)
    message(STATUS "OpenMP found — multi-threading enabled")
else()
    message(WARNING "OpenMP not found — building single-threaded")
endif()

# Optimization flags
if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    target_compile_options(_fast_solver PRIVATE
        -O3 -march=native -ffast-math -funroll-loops
    )
elseif(MSVC)
    target_compile_options(_fast_solver PRIVATE /O2 /fp:fast)
endif()

# Install to the native package directory
set(INSTALL_DIR ${CMAKE_CURRENT_SOURCE_DIR})
set_target_properties(_fast_solver PROPERTIES
    LIBRARY_OUTPUT_DIRECTORY ${INSTALL_DIR}
)
