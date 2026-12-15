"""Build the C++ module cscompress/_csa_native (.pyd on Windows, .so on Linux/macOS).

    pip install pybind11 setuptools
    python setup_native.py build_ext --inplace

Windows needs "Microsoft C++ Build Tools" (Desktop development with C++).
build_native.bat runs both commands for you. Without the module the program still
works: cscompress/_fast.py falls back to NumPy.
"""
import sys

from pybind11.setup_helpers import Pybind11Extension, build_ext
from setuptools import setup

if sys.platform == "win32":
    compile_args, link_args = ["/O2", "/EHsc"], []
else:
    compile_args, link_args = ["-O3", "-pthread"], ["-pthread"]

ext = Pybind11Extension(
    "cscompress._csa_native",
    ["native/csa_native.cpp"],
    include_dirs=["native"],
    cxx_std=17,
    extra_compile_args=compile_args,
    extra_link_args=link_args,
)

setup(
    name="csa-native",
    version="2.0.0",
    ext_modules=[ext],
    cmdclass={"build_ext": build_ext},
    zip_safe=False,
)
