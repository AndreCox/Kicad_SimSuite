#!/usr/bin/env bash
set -euo pipefail

# Build openEMS + CSXCAD from source for bundling with KiCad SimSuite.
# This script produces shared libraries + Python bindings needed by the
# KiCad Signal Integrity module (openems_bridge.py).
#
# The SI module generates a Python script that `import`s openEMS/CSXCAD,
# so Python support MUST be enabled. The generated script is then run
# with `python3 script.py`.
#
# Prerequisites (Fedora/RHEL):
#   sudo dnf install git cmake gcc-c++ boost-devel hdf5-devel \
#                    vtk-devel pugixml-devel rapidjson-devel fparser-devel \
#                    python3-devel
#
# Prerequisites (Ubuntu/Debian):
#   sudo apt install git cmake g++ libboost-dev libhdf5-dev \
#                    libvtk9-dev libpugixml-dev nlohmann-json3-dev \
#                    fparser-dev python3-dev

# Default to master: the old pinned tags (openEMS v0.0.36 = 2023, CSXCAD
# v0.6.2 = 2017) do not compile against modern VTK 9.5 / GCC 16.
# Pin a version via OPENEMS_VERSION / CSXCAD_VERSION (tag, with or without "v").
OPENEMS_VERSION="${OPENEMS_VERSION:-master}"
CSXCAD_VERSION="${CSXCAD_VERSION:-master}"
openems_ref="$OPENEMS_VERSION"; case "$openems_ref" in master|main|v*) ;; *) openems_ref="v$openems_ref";; esac
csxcad_ref="$CSXCAD_VERSION"; case "$csxcad_ref" in master|main|v*) ;; *) csxcad_ref="v$csxcad_ref";; esac
INSTALL_PREFIX="${1:-/tmp/openems-build}"
BUILD_DIR="/tmp/openems-build-src"
# fparser (CSXCAD dependency, no Fedora package + no sudo) is source-built
# into the same prefix — make cmake's find_library/find_path search it.
export CMAKE_PREFIX_PATH="${INSTALL_PREFIX}:${CMAKE_PREFIX_PATH:-}"
# openEMS master's cmake only find_library()s fparser and never adds its
# include dir to compile commands (upstream TODO). CPATH puts prefix/include
# on the compiler search path so #include "fparser.hh" resolves.
export CPATH="${INSTALL_PREFIX}/include${CPATH:+:$CPATH}"

echo "=== Building openEMS v${OPENEMS_VERSION} + CSXCAD v${CSXCAD_VERSION} ==="
echo "Install prefix: ${INSTALL_PREFIX}"

mkdir -p "${BUILD_DIR}" "${INSTALL_PREFIX}"

# --- Check prerequisites ---
echo ""
echo "--- Checking prerequisites ---"
for cmd in git cmake python3; do
    if ! command -v "$cmd" &>/dev/null; then
        echo "ERROR: $cmd not found. Please install it first." >&2
        exit 1
    fi
done

# --- CSXCAD ---
echo ""
echo "--- CSXCAD ---"
if [ ! -d "${BUILD_DIR}/CSXCAD" ]; then
    git clone --depth 1 --branch "$csxcad_ref" \
        https://github.com/thliebig/CSXCAD.git "${BUILD_DIR}/CSXCAD"
fi

pushd "${BUILD_DIR}/CSXCAD"
mkdir -p build && cd build
cmake .. \
    -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_INSTALL_PREFIX="${INSTALL_PREFIX}" \
    -DENABLE_PYTHON=ON \
    -DPYTHON_EXECUTABLE="$(command -v python3)" -DCMAKE_POLICY_VERSION_MINIMUM=3.5
make -j"$(nproc)"
make install
popd

# Set PKG_CONFIG_PATH so openEMS build finds CSXCAD
export PKG_CONFIG_PATH="${INSTALL_PREFIX}/lib/pkgconfig:${PKG_CONFIG_PATH:-}"

# --- openEMS ---
echo ""
echo "--- openEMS ---"
if [ ! -d "${BUILD_DIR}/openEMS" ]; then
    git clone --depth 1 --branch "$openems_ref" \
        https://github.com/thliebig/openEMS.git "${BUILD_DIR}/openEMS"
fi

pushd "${BUILD_DIR}/openEMS"
mkdir -p build && cd build
cmake .. \
    -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_INSTALL_PREFIX="${INSTALL_PREFIX}" \
    -DENABLE_PYTHON=ON \
    -DPYTHON_EXECUTABLE="$(command -v python3)" -DCMAKE_POLICY_VERSION_MINIMUM=3.5 \
    -DCSXCAD_ROOT_DIR="${INSTALL_PREFIX}" \
    -DFPARSER_ROOT_DIR="${INSTALL_PREFIX}"
make -j"$(nproc)"
make install
popd

echo ""
echo "=== openEMS + CSXCAD built successfully ==="
echo "  Libraries:  ${INSTALL_PREFIX}/lib/"
echo "  Python:     ${INSTALL_PREFIX}/lib/python*/site-packages/"
echo ""
echo "To make the Python packages importable:"
echo "  export PYTHONPATH=\"${INSTALL_PREFIX}/lib/python\$(python3 -c 'import sys; print(f\"{sys.version_info.major}.{sys.version_info.minor}\")')/site-packages:\${PYTHONPATH:-}\""
echo "  export LD_LIBRARY_PATH=\"${INSTALL_PREFIX}/lib:\${LD_LIBRARY_PATH:-}\""
echo ""
echo "To verify the installation:"
echo "  python3 -c 'from openEMS import openEMS; from CSXCAD import ContinuousStructure; print(\"OK\")'"