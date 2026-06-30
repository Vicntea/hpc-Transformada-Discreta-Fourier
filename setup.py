from setuptools import setup, Extension
from setuptools.command.build_ext import build_ext
import sys
import pybind11


class BuildExt(build_ext):
    """Custom build_ext to set compiler-specific flags (OpenMP, C++ standard).

    This lets the setup work with GCC/Clang (-fopenmp) or MSVC (/openmp).
    If the system doesn't have a supporting compiler installed, the build will still fail
    and the user must install Visual Studio Build Tools or use MinGW-w64.
    """

    def build_extensions(self):
        ct = self.compiler.compiler_type
        opts = []
        link_opts = []
        if ct == 'msvc':
            # MSVC: use /O2 and /openmp
            opts = ['/O2', '/std:c++14', '/openmp']
            # MSVC handles OpenMP at compile time; no special link flags
            link_opts = []
        else:
            # Assume gcc/clang
            opts = ['-O3', '-std=c++11', '-fopenmp']
            link_opts = ['-fopenmp']

        for ext in self.extensions:
            ext.extra_compile_args = opts
            ext.extra_link_args = link_opts

        build_ext.build_extensions(self)


ext_modules = [
    Extension(
        'cpu_fft',
        ['cpu_fft.cpp'],
        include_dirs=[pybind11.get_include()],
        language='c++',
    )
]

setup(
    name='cpu_fft',
    version='0.1',
    description='Naive DFT (sequential + OpenMP) exposed to Python via pybind11',
    ext_modules=ext_modules,
    cmdclass={'build_ext': BuildExt},
)

