#!/usr/bin/env bash
set -euo pipefail

rm -rf build
mkdir -p build
cd build

PYTHON_BIN="${PYTHON:-python}"
PYBIND11_DIR="$(${PYTHON_BIN} -m pybind11 --cmakedir)"

cmake .. \
  -DCMAKE_BUILD_TYPE=Release \
  -Dpybind11_DIR="${PYBIND11_DIR}" \
  -DPYTHON_EXECUTABLE="$(command -v "${PYTHON_BIN}")"
cmake --build . -j "${CMAKE_BUILD_PARALLEL_LEVEL:-1}"
