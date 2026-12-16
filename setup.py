from setuptools import setup, find_packages
from setuptools.extension import Extension
import ctypes
import os
import re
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
# dgl is compiled from source (see install_deps.sh). pip records what is
# installed before it runs this file, so it would not notice the torch and dgl
# installed here and could replace them. The script therefore installs all
# dependencies, and none are declared to pip below.
# ---------------------------------------------------------------------------
def _install_dependencies():
    env = dict(os.environ)
    # Undo pip's build isolation, so that the script installs into the real
    # environment and not into pip's temporary one.
    for name in ("PYTHONPATH", "PYTHONHOME", "PYTHONNOUSERSITE"):
        env.pop(name, None)
    path = [p for p in env.get("PATH", "").split(os.pathsep)
            if "pip-build-env-" not in p]
    env["PATH"] = os.pathsep.join([os.path.dirname(sys.executable)] + path)
    env["OPENMM_REQ"] = _openmm_requirement()
    script = pathlib.Path(__file__).resolve().parent / "install_deps.sh"
    subprocess.check_call(["bash", str(script)], env=env)


_install_dependencies()

setup(
    packages=find_packages(exclude=["psfgen_src*"]),
    ext_modules=[psfgen_ext],
    package_data={
        "ribocg2all": ["top_all36_na.rtf"],
        "cg2all": ["data/*"],
    },
    include_package_data=True,
)
