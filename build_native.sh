#!/bin/sh
# Build the C++ speed-up module on Linux / macOS (needs g++ or clang++).
set -e
cd "$(dirname "$0")"
python3 -m pip install --upgrade pybind11 setuptools wheel
python3 setup_native.py build_ext --inplace
python3 tests/test_native.py
