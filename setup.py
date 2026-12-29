"""Build the optional native sparse count reader when Cython and a C compiler are available; no NumPy ABI dependency."""
from __future__ import annotations

import os
import warnings
from setuptools import Extension, setup
from setuptools.command.build_ext import build_ext


PURE = os.environ.get("FULCRUM_PURE_PYTHON", "").strip().lower() in ("1", "true", "yes")
REQUIRE_EXT = os.environ.get("FULCRUM_REQUIRE_EXT", "").strip().lower() in ("1", "true", "yes")


class CountBuild(build_ext):
    def build_extensions(self):
        # Preserve the multiply / add order of the NumPy molecule ranks and recurrences.
        flags = ["/fp:strict"] if self.compiler.compiler_type == "msvc" else [
            "-fno-fast-math", "-ffp-contract=off",
        ]
        for extension in self.extensions:
            extension.extra_compile_args = flags
        super().build_extensions()

    def run(self):
        try:
            super().run()
        except Exception as exc:
            if REQUIRE_EXT:
                raise
            warnings.warn(
                f"Optional native count reader could not be compiled ({exc}); falling back to pure-Python NumPy reader.",
                RuntimeWarning,
                stacklevel=2,
            )


extensions = []
if not PURE:
    try:
        from Cython.Build import cythonize
        extensions = cythonize(
            [Extension("fulcrum._trellis", ["src/fulcrum/_trellis.pyx"])],
            build_dir="build",
            quiet=True,
        )
        for ext in extensions:
            ext.optional = not REQUIRE_EXT
    except ImportError:
        if REQUIRE_EXT:
            raise
        extensions = []

setup(
    ext_modules=extensions,
    cmdclass={"build_ext": CountBuild} if extensions else {},
)
