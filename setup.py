from setuptools import setup, find_packages
from setuptools.command.build_ext import build_ext as _build_ext
from setuptools.extension import Extension
import ctypes
import glob
import os
import platform
import re
import shutil
import subprocess
import sys
import pathlib

# ---------------------------------------------------------------------------
# The OpenMM >= 8.4 Linux wheels need GLIBCXX_3.4.29 (GCC 11). Older systems
# such as RHEL 8 fail at import time, and pip cannot detect this by itself.
# ---------------------------------------------------------------------------
def _max_glibcxx():
    """Newest GLIBCXX_3.4.x in the libstdc++ this Python loads (None if unknown)."""
    try:
        ctypes.CDLL("libstdc++.so.6")
        with open("/proc/self/maps") as fh:
            path = next(line.split()[-1] for line in fh if "libstdc++" in line)
        data = pathlib.Path(path).read_bytes()
    except (OSError, StopIteration):
        return None
    versions = [int(x) for x in re.findall(rb"GLIBCXX_3\.4\.(\d+)", data)]
    return max(versions, default=None)


def _openmm_requirement() -> str:
    if not sys.platform.startswith("linux"):
        return "openmm>=8.0"
    found = _max_glibcxx()
    if found is not None and found >= 29:
        return "openmm>=8.0"
    print(f"[ribocg2all] Old or unknown libstdc++ (GLIBCXX_3.4.{found}); "
          "requiring openmm<8.4")
    return "openmm>=8.0,<8.4"


psfgen_sources = [
    "./psfgen_src/charmm_file.c",
    "./psfgen_src/charmm_parse_topo_defs.c",
    "./psfgen_src/extract_alias.c",
    "./psfgen_src/hash.c",
    "./psfgen_src/hasharray.c",
    "./psfgen_src/memarena.c",
    "./psfgen_src/pdb_file.c",
    "./psfgen_src/pdb_file_extract.c",
    "./psfgen_src/psf_file.c",
    "./psfgen_src/psf_file_extract.c",
    "./psfgen_src/python_psfgen.c",
    "./psfgen_src/stringhash.c",
    "./psfgen_src/topo_defs.c",
    "./psfgen_src/topo_mol.c",
    "./psfgen_src/topo_mol_output.c",
]

psfgen_ext = Extension(
    "_psfgen",
    define_macros=[("PSFGENTCLDLL_EXPORTS", "1")],
    include_dirs=["./psfgen_src"],
    sources=psfgen_sources,
)

# ---------------------------------------------------------------------------
# PyPI's Linux build of torch 2.7.1 has no kernels for NVIDIA Blackwell GPUs
# (RTX 50 series); the CUDA 12.8 build does. pip cannot be told about an extra
# index from here, so point at that wheel directly.
# ---------------------------------------------------------------------------
_CU128_WHEEL = ("https://download.pytorch.org/whl/cu128/torch-2.7.1%2Bcu128-"
                "{py}-{py}-manylinux_2_28_x86_64.whl")


def _torch_requirement() -> str:
    if sys.platform.startswith("linux") and platform.machine() == "x86_64":
        py = "cp%d%d" % sys.version_info[:2]
        if py in ("cp310", "cp311", "cp312", "cp313"):
            return "torch @ " + _CU128_WHEEL.format(py=py)
    return "torch==2.7.1"


# ---------------------------------------------------------------------------
# Build prerequisites: a C compiler (for _psfgen) and, on Linux, glibc >= 2.28
# (the PyTorch / OpenMM wheels need it). A missing compiler is installed with
# conda when this runs inside a conda environment; glibc cannot be installed.
# ---------------------------------------------------------------------------
def _glibc_version():
    try:
        name, ver = os.confstr("CS_GNU_LIBC_VERSION").split()
        if name == "glibc":
            return tuple(int(x) for x in ver.split(".")[:2])
    except (AttributeError, ValueError, OSError):
        pass
    return None  # not Linux, or not glibc (e.g. musl)


def _find_compiler():
    cc = os.environ.get("CC", "").split()
    for cand in (cc[:1] or []) + ["cc", "gcc", "clang"]:
        if shutil.which(cand):
            return cand
    return None


def _conda_compiler(prefix):
    """The compiler conda put into <prefix>/bin (named like x86_64-conda-linux-gnu-gcc)."""
    for pattern in ("*-conda-*-gcc", "*-conda-*-cc", "*-apple-darwin*-clang"):
        found = sorted(glob.glob(os.path.join(prefix, "bin", pattern)))
        if found:
            return found[0]
    return None


def _ensure_build_prerequisites():
    if sys.platform.startswith("linux"):
        glibc = _glibc_version()
        if glibc is not None and glibc < (2, 28):
            raise SystemExit(
                "[ribocg2all] glibc %d.%d is too old: the PyTorch and OpenMM wheels "
                "need glibc >= 2.28 (RHEL/CentOS 8, Ubuntu 18.04 or newer). "
                "glibc cannot be installed with conda; use a newer system or a container."
                % glibc)
    if _find_compiler():
        return
    prefix = os.environ.get("CONDA_PREFIX")
    conda = os.environ.get("CONDA_EXE") or shutil.which("conda") or shutil.which("mamba")
    if prefix and conda:
        print("[ribocg2all] No C compiler found; installing one with conda "
              "(conda install -c conda-forge c-compiler) ...", flush=True)
        subprocess.run([conda, "install", "-y", "-p", prefix, "-c", "conda-forge",
                        "c-compiler"], check=False)
        found = _conda_compiler(prefix)
        if found:
            os.environ["CC"] = found
            print("[ribocg2all] Using " + found, flush=True)
            return
    raise SystemExit(
        "[ribocg2all] No C compiler found (needed to build the _psfgen extension).\n"
        "  conda:          conda install -c conda-forge c-compiler\n"
        "  Debian/Ubuntu:  sudo apt install build-essential\n"
        "  RHEL/CentOS:    sudo yum install gcc\n"
        "  macOS:          xcode-select --install")


class build_ext(_build_ext):
    def run(self):
        _ensure_build_prerequisites()
        super().run()


setup(
    cmdclass={"build_ext": build_ext},
    packages=find_packages(exclude=["psfgen_src*"]),
    ext_modules=[psfgen_ext],
    install_requires=[
        _torch_requirement(),
        "torch_geometric>=2.5,<3",
        "e3nn>0.3.3",
        # MDAnalysis 2.8+ has no aarch64 wheels for Python 3.10.
        "MDAnalysis>=2.0,<2.8; python_version < '3.11' and platform_machine == 'aarch64'",
        "MDAnalysis>=2.0; python_version >= '3.11' or platform_machine != 'aarch64'",
        # No upper bound: current mdtraj and MDAnalysis need numpy 2, and without it
        # pip falls back to old releases that have no wheels on some platforms.
        "numpy>=1.23",
        # On macOS, conda's scipy (installed along with openmm) loads a second
        # OpenMP runtime next to torch's; the PyPI wheel does not, and the 1.15
        # wheels fail to load on recent macOS.
        "scipy>=1.9,<1.15; sys_platform == 'darwin'",
        "scipy>=1.9; sys_platform != 'darwin'",
        "biopython>=1.79",
        "tqdm>=4.60",
        "mdtraj>=1.9.7",
        "pandas>=1.3",
        "ml-collections>=0.1.0",
        "gdown>=4.6.0",
        "requests",
        "mrcfile>=1.4.0",
        _openmm_requirement(),  # arm64 macOS: conda install -c conda-forge openmm pdbfixer
        "pdbfixer>=1.9",        # arm64 macOS: conda install -c conda-forge openmm pdbfixer
    ],
    package_data={
        "ribocg2all": ["top_all36_na.rtf"],
        "cg2all": ["data/*"],
    },
    include_package_data=True,
)
