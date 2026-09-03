import os
import subprocess
import sys
from setuptools import Extension, setup
from setuptools.command.build_ext import build_ext


class CMakeExtension(Extension):
    """Declare the CMake-built module to setuptools without C/C++ sources."""

    def __init__(self, name):
        super().__init__(name, sources=[])


class CMakeBuild(build_ext):
    def run(self):
        root = os.path.abspath(os.path.dirname(__file__))
        build_dir = os.path.join(root, "build")
        os.makedirs(build_dir, exist_ok=True)
        cmake_args = ["cmake", "..", "-DCMAKE_BUILD_TYPE=Release"]
        python = os.environ.get("PYTHON", sys.executable)
        try:
            pybind11_dir = subprocess.check_output(
                [python, "-m", "pybind11", "--cmakedir"],
                text=True,
            ).strip()
        except Exception:
            pybind11_dir = ""
        if pybind11_dir:
            cmake_args.append(f"-Dpybind11_DIR={pybind11_dir}")
        cmake_args.append(f"-DPYTHON_EXECUTABLE={os.path.abspath(python)}")
        subprocess.check_call(cmake_args, cwd=build_dir)
        jobs = os.environ.get("CMAKE_BUILD_PARALLEL_LEVEL", "1")
        subprocess.check_call(["cmake", "--build", ".", "-j", jobs], cwd=build_dir)


setup(
    name="json_init_ext",
    version="0.1",
    packages=["json_init_ext"],
    ext_modules=[CMakeExtension("json_init_ext.json_init_ext")],
    cmdclass={"build_ext": CMakeBuild},
)
