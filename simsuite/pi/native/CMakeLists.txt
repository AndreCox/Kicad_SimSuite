cmake_minimum_required(VERSION 3.20)
project(fast_solver LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

# Find Python — use the venv's Python
# Allow override via -DPYTHON_EXECUTABLE
if(NOT DEFINED PYTHON_EXECUTABLE)
    # Default to the project's own virtualenv (repo-relative, portable).
    # Override with -DPYTHON_EXECUTABLE=<python> to build for a different ABI.
    set(PYTHON_EXECUTABLE "${CMAKE_CURRENT_SOURCE_DIR}/../../../.venv/bin/python3")
endif()
# Pin find_package(Python) to the same interpreter: otherwise it resolves a
# system python instead of the venv, and pybind11_add_module tags the .so
# with the WRONG ABI (observed: cpython-314 .so built from a 3.12 venv).
if(NOT DEFINED Python_EXECUTABLE)
    set(Python_EXECUTABLE "${PYTHON_EXECUTABLE}" CACHE FILEPATH
        "Python interpreter used to build the extension module")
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

# Find Eigen — probe the system include dir FIRST (deterministic).
# NOTE: find_package(Eigen3) can pick up stale user-level configs whose
# recorded include paths no longer exist (observed: a dead course-project
# build dir under $HOME poisoned every fresh configure). The system
# eigen3 (eigen3-devel) is the intended dependency, so probe for it first
# and only fall back to find_package / pkg-config when it is absent.
find_path(EIGEN3_SYSTEM_INCLUDE_DIR
    NAMES Eigen/Core
    PATHS /usr/include/eigen3 /usr/local/include/eigen3
)
if(EIGEN3_SYSTEM_INCLUDE_DIR)
    add_library(Eigen3::Eigen INTERFACE IMPORTED)
    set_target_properties(Eigen3::Eigen PROPERTIES
        INTERFACE_INCLUDE_DIRECTORIES "${EIGEN3_SYSTEM_INCLUDE_DIR}")
    message(STATUS "Eigen3 found at ${EIGEN3_SYSTEM_INCLUDE_DIR} (system probe)")
    set(EIGEN3_FOUND TRUE)
endif()
if(NOT EIGEN3_FOUND)
    find_package(Eigen3 3.3 QUIET NO_MODULE)
endif()
if(NOT Eigen3_FOUND AND NOT EIGEN3_FOUND)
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

# Get numpy include dirs (same interpreter as the pybind11 probe — the venv)
execute_process(
    COMMAND "${PYTHON_EXECUTABLE}" -c "import numpy; print(numpy.get_include())"
    OUTPUT_VARIABLE NUMPY_INCLUDE_DIR
    OUTPUT_STRIP_TRAILING_WHITESPACE
)
if(NOT NUMPY_INCLUDE_DIR)
    message(FATAL_ERROR
        "numpy is not importable by ${PYTHON_EXECUTABLE} — "
        "install numpy into the venv or pass -DPYTHON_EXECUTABLE=<python>")
endif()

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
# NOTE: do NOT add -ffast-math here. The temp_grid API uses NaN as a
# "no data" sentinel and the assembly branches on std::isnan(); with
# -ffast-math GCC may fold those checks to constants, silently turning
# NaN temperatures into NaN conductances (observed 2026-12-09).
if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    target_compile_options(_fast_solver PRIVATE
        -O3 -march=native -funroll-loops
    )
elseif(MSVC)
    target_compile_options(_fast_solver PRIVATE /O2)
endif()

# Install to the native package directory
set(INSTALL_DIR ${CMAKE_CURRENT_SOURCE_DIR})
set_target_properties(_fast_solver PROPERTIES
    LIBRARY_OUTPUT_DIRECTORY ${INSTALL_DIR}
)
