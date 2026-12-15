from setuptools import setup, find_packages
from setuptools.extension import Extension
import ctypes
import re
import subprocess
import sys
import pathlib

# ---------------------------------------------------------------------------
# Read dgl_cuda from [tool.ribocg2all] in pyproject.toml and install
# the CUDA-enabled DGL wheel before the rest of setup() runs.
# ---------------------------------------------------------------------------
_DGL_CUDA_INDEX = {
    "cu118": "https://data.dgl.ai/wheels/cu118/repo.html",
    "cu121": "https://data.dgl.ai/wheels/cu121/repo.html",
    "cu124": "https://data.dgl.ai/wheels/cu124/repo.html",
}

def _read_dgl_cuda_tag() -> str:
    """Read dgl_cuda from [tool.ribocg2all] in pyproject.toml."""
    if sys.version_info >= (3, 11):
        import tomllib
        opener = lambda f: open(f, "rb")
        loader = tomllib.load
    else:
        try:
            import tomli as tomllib
        except ImportError:
            print("[ribocg2all] WARNING: tomli not found; cannot read dgl_cuda setting. "
                  "Run: pip install tomli")
            return ""
        opener = lambda f: open(f, "rb")
        loader = tomllib.load

    _f = pathlib.Path(__file__).parent / "pyproject.toml"
    with opener(_f) as fh:
        cfg = loader(fh)
    return cfg.get("tool", {}).get("ribocg2all", {}).get("dgl_cuda", "")

_dgl_cuda_tag = _read_dgl_cuda_tag()
if _dgl_cuda_tag:
    _url = _DGL_CUDA_INDEX.get(_dgl_cuda_tag)
    if _url is None:
        print(f"[ribocg2all] Unknown dgl_cuda='{_dgl_cuda_tag}' in pyproject.toml. "
              f"Valid options: {list(_DGL_CUDA_INDEX)}")
    else:
        print(f"[ribocg2all] Installing DGL CUDA ({_dgl_cuda_tag}) ...")
        subprocess.check_call([
            sys.executable, "-m", "pip", "install", "dgl",
            "--find-links", _url, "--upgrade",
        ])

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

setup(
    packages=find_packages(exclude=["psfgen_src*"]),
    ext_modules=[psfgen_ext],
    install_requires=[
        # dgl 2.2 (latest on PyPI) ships graphbolt only for torch <= 2.3.0;
        # a newer torch makes `import dgl` fail. torchdata must match torch.
        "torch==2.3.0",
        "torchdata==0.8.0",
        "pydantic>=2.0",  # required by dgl.graphbolt, not declared by dgl
        "MDAnalysis>=2.0",
        "numpy>=1.23,<2.0",
        "scipy>=1.9",
        "biopython>=1.79",
        "tqdm>=4.60",
        "dgl>=1.0",
        "mdtraj>=1.9.7",
        "pandas>=1.3",
        "ml-collections>=0.1.0",
        "gdown>=4.6.0",
        "mrcfile>=1.4.0",
        "e3nn>0.3.3",
        _openmm_requirement(),  # arm64 macOS: conda install -c conda-forge openmm pdbfixer
        "pdbfixer>=1.9", # arm64 macOS: conda install -c conda-forge openmm pdbfixer
        # se3-transformer is not on PyPI
        "se3-transformer @ git+https://github.com/huhlim/SE3Transformer.git",
    ],
    package_data={
        "ribocg2all": ["top_all36_na.rtf"],
        "cg2all": ["data/*"],
    },
    include_package_data=True,
)
