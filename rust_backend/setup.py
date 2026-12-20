"""Cross-platform setuptools packaging for `zero-mul-bf16` (`pip install ./rust_backend`).

Automatically compiles the host native library (`zero_mul_bf16_rust.dll` on Windows or
`libzero_mul_bf16_rust.so` on Linux) if not already present in `build/`, while bundling
the shipped `SM 7.0+` PTX module (`t4_zero_mul_sm70.ptx`) and compiled host library inside
`_zero_mul_bf16_data/` so `import zero_mul_bf16` works from any working directory.
"""

from __future__ import annotations

import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

from setuptools import setup
from setuptools.command.build_py import build_py
from setuptools.dist import Distribution


HERE = Path(__file__).resolve().parent


class _NativeDistribution(Distribution):
    def has_ext_modules(self) -> bool:
        return True


def _run_windows_build(script: Path, *args: str) -> None:
    # Windows PowerShell must resolve its own built-ins (including Get-FileHash)
    # even when pip was launched from a newer PowerShell.
    env = os.environ.copy()
    env.pop("PSMODULEPATH", None)
    subprocess.check_call(
        ["powershell.exe", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(script), *args],
        cwd=str(script.parent),
        env=env,
    )


def _ensure_host_native_build() -> None:
    build_dir = HERE / "build"
    ptx_file = build_dir / "t4_zero_mul_sm70.ptx"
    if sys.platform == "win32":
        host_lib = build_dir / "zero_mul_bf16_rust.dll"
        if not host_lib.exists() or not ptx_file.exists():
            _run_windows_build(HERE / "build_all.ps1", "-SkipLinux")
    else:
        host_lib = build_dir / "libzero_mul_bf16_rust.so"
        if not host_lib.exists() or not ptx_file.exists():
            subprocess.check_call(["bash", str(HERE / "build.sh")], cwd=str(HERE))


def _bundle_c11_matrix_minimal(dst_dir: Path) -> None:
    code_dir = (HERE.parent / "code").resolve()
    local_data_dir = HERE / "_zero_mul_bf16_data"

    for src_name in ("matrix_minimal.h", "matrix_minimal.c"):
        src_fp = code_dir / src_name
        if not src_fp.exists() and (local_data_dir / src_name).exists():
            src_fp = local_data_dir / src_name
        if src_fp.exists():
            shutil.copy2(src_fp, dst_dir / src_name)

    if sys.platform == "win32":
        mm_dll = code_dir / "build" / "matrix_minimal.dll"
        if not mm_dll.exists() and (code_dir / "build_code.ps1").exists():
            # The C11 build writes a receipt beside its script. Keep the
            # repository's published receipt intact when installing a wheel.
            with tempfile.TemporaryDirectory() as tmp:
                stage = Path(tmp)
                for name in ("build_code.ps1", "matrix_minimal.c", "matrix_minimal.h"):
                    shutil.copy2(code_dir / name, stage / name)
                _run_windows_build(stage / "build_code.ps1")
                shutil.copy2(stage / "build" / "matrix_minimal.dll", dst_dir / "matrix_minimal.dll")
            return
        if not mm_dll.exists() and (local_data_dir / "matrix_minimal.dll").exists():
            mm_dll = local_data_dir / "matrix_minimal.dll"
        if mm_dll.exists():
            shutil.copy2(mm_dll, dst_dir / "matrix_minimal.dll")
    else:
        c_src = code_dir / "matrix_minimal.c"
        inc_dir = code_dir
        if not c_src.exists():
            c_src = dst_dir / "matrix_minimal.c"
            inc_dir = dst_dir
        out_so = dst_dir / "libmatrix_minimal.so"
        cc = shutil.which("cc") or shutil.which("gcc") or shutil.which("clang")
        if c_src.exists() and cc is not None:
            subprocess.check_call(
                [
                    cc,
                    "-std=c11",
                    "-O3",
                    "-shared",
                    "-fPIC",
                    f"-I{inc_dir}",
                    str(c_src),
                    "-lm",
                    "-o",
                    str(out_so),
                ]
            )
        elif (code_dir / "build" / "libmatrix_minimal.so").exists():
            shutil.copy2(code_dir / "build" / "libmatrix_minimal.so", out_so)
        elif (local_data_dir / "libmatrix_minimal.so").exists():
            shutil.copy2(local_data_dir / "libmatrix_minimal.so", out_so)


class _BuildNativeAndPy(build_py):
    def run(self) -> None:
        _ensure_host_native_build()
        super().run()
        dst_dir = Path(self.build_lib) / "_zero_mul_bf16_data"
        dst_dir.mkdir(parents=True, exist_ok=True)
        (dst_dir / "__init__.py").write_text(
            '"""Bundled native binaries, C11 solver runtime, and SM 7.0+/8.0+ PTX for zero_mul_bf16."""\n',
            encoding="utf-8",
        )
        src_dir = HERE / "build"
        for name in (
            "t4_zero_mul_sm70.ptx",
            "t4_cb_mma_sm80.ptx",
            "zero_mul_bf16_rust.dll",
            "libzero_mul_bf16_rust.so",
        ):
            fp = src_dir / name
            if fp.exists():
                shutil.copy2(fp, dst_dir / name)
        _bundle_c11_matrix_minimal(dst_dir)


setup(
    distclass=_NativeDistribution,
    py_modules=[
        "zero_mul_bf16",
        "_hybrid_embed_head",
        "_hybrid_cudagraph",
        "_hybrid_autostreamer",
        "_hybrid_bccb",
        "matrix_breakthrough_solvers",
    ],
    cmdclass={"build_py": _BuildNativeAndPy},
    options={
        "build": {
            "build_base": str(Path(tempfile.gettempdir()) / "zero_mul_bf16_setuptools_build"),
        }
    },
)
