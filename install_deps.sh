#!/usr/bin/env bash
# Install the dependencies of ribocg2all, compiling dgl from source.
# setup.py runs this during `pip install .`; there is no need to run it by hand.
#
# The dgl wheels on PyPI stop at torch 2.3.0, which has no kernels for NVIDIA
# Blackwell GPUs, so dgl is built here against a newer torch.
#
# DGL_SRC sets where dgl is cloned and built (default: ~/.ribocg2all/dgl).
# OPENMM_REQ is the openmm requirement chosen by setup.py.
set -euo pipefail

TORCH_VERSION=2.7.1
TORCH_INDEX=https://download.pytorch.org/whl/cu128
DGL_COMMIT=3d16000
DGL_SRC=${DGL_SRC:-$HOME/.ribocg2all/dgl}
SE3_URL=git+https://github.com/huhlim/SE3Transformer.git
OPENMM_REQ=${OPENMM_REQ:-openmm>=8.0}

die() { echo "[ribocg2all] ERROR: $*" >&2; exit 1; }

cd "$(dirname "${BASH_SOURCE[0]}")"

pyver=$(python -c 'import sys; print("%d.%d" % sys.version_info[:2])')
case "$pyver" in
    3.10|3.12) ;;
    *) die "Python $pyver is not supported; create an environment with 3.10 or 3.12" ;;
esac

# git, make and a C++ compiler are needed to compile dgl. Install the missing
# ones into the conda environment (no root needed), before the large downloads.
missing=()
command -v git  >/dev/null 2>&1 || missing+=(git)
command -v make >/dev/null 2>&1 || missing+=(make)
if ! command -v g++ >/dev/null 2>&1; then
    # macOS takes its compiler from Apple, which conda cannot install.
    [ "$(uname -s)" = Linux ] || die "no C++ compiler; run 'xcode-select --install' first"
    missing+=(gcc gxx)
fi
if [ ${#missing[@]} -gt 0 ]; then
    prefix=$(python -c 'import sys; print(sys.prefix)')
    conda=${CONDA_EXE:-conda}
    if [ ! -d "$prefix/conda-meta" ] || ! command -v "$conda" >/dev/null 2>&1; then
        die "missing ${missing[*]}; not a conda environment, so install them yourself"
    fi
    echo "[ribocg2all] Installing ${missing[*]} with conda"
    "$conda" install -y -p "$prefix" --freeze-installed -c conda-forge "${missing[@]}"
    # The environment's bin is first on PATH (see setup.py).
    hash -r
    for tool in git make g++; do
        command -v "$tool" >/dev/null 2>&1 || die "'$tool' is still missing after conda install"
    done
fi

# BUILD_TORCH and BUILD_SPARSE are the parts that link against torch. A CUDA
# build of torch makes their CMake step require the CUDA toolkit. ribocg2all uses
# neither: DGL runs without the tensoradapter plugin, only its allocator differs.
DGL_CMAKE_ARGS="-DBUILD_GRAPHBOLT=OFF -DUSE_LIBXSMM=OFF -DBUILD_TORCH=OFF -DBUILD_SPARSE=OFF"

# The cu128 index is for Linux; macOS takes torch from PyPI.
if [ "$(uname -s)" = Linux ]; then
    python -m pip install "torch==$TORCH_VERSION" --index-url "$TORCH_INDEX"
else
    python -m pip install "torch==$TORCH_VERSION"
    export CPLUS_INCLUDE_PATH="$(xcrun --show-sdk-path)/usr/include/c++/v1"
    # Apple clang ships without OpenMP.
    DGL_CMAKE_ARGS="$DGL_CMAKE_ARGS -DUSE_OPENMP=OFF"
fi

# The last two lines are what dgl needs at run time and at build time
# (cmake 4 is too new for it).
python -m pip install \
    "numpy>=1.23,<2.0" "scipy>=1.9" "biopython>=1.79" "tqdm>=4.60" \
    "MDAnalysis>=2.0" "mdtraj>=1.9.7" "pandas>=1.3" "ml-collections>=0.1.0" \
    "gdown>=4.6.0" "mrcfile>=1.4.0" "e3nn>0.3.3" "pydantic>=2.0" \
    "$OPENMM_REQ" "pdbfixer>=1.9" \
    networkx requests psutil packaging \
    cython "cmake>=3.18,<4"

python -m pip install --no-deps "se3-transformer @ $SE3_URL"

# conda's scipy (installed along with openmm) loads a second OpenMP runtime next
# to torch's, which aborts with "OMP: Error #15". The PyPI wheel does not;
# 1.15 wheels fail to load on recent macOS.
if [ "$(uname -s)" = Darwin ]; then
    python -m pip install --force-reinstall --no-deps "scipy>=1.9,<1.15"
fi

# pip runs setup.py more than once per install; build dgl only the first time.
# A PyPI dgl left in the environment fails this import and is replaced.
if python -c 'import dgl, dgl.function' >/dev/null 2>&1; then
    echo "[ribocg2all] dgl already imports, not rebuilding"
    exit 0
fi

echo "[ribocg2all] Compiling dgl in $DGL_SRC (this takes a while)"
[ -d "$DGL_SRC/.git" ] || git clone https://github.com/dmlc/dgl.git "$DGL_SRC"
git -C "$DGL_SRC" checkout "$DGL_COMMIT"
git -C "$DGL_SRC" submodule update --init --recursive
# build_dgl.sh must be started from DGL_HOME. -r removes an older build,
# -c is CPU only: dgl is only used by cg2all, which runs on the CPU.
(
    export DGL_HOME="$DGL_SRC"
    cd "$DGL_HOME"
    bash script/build_dgl.sh -r -c -t release -e "$DGL_CMAKE_ARGS"
)
python -m pip install --no-deps "$DGL_SRC/python"
python -c 'import dgl, dgl.function' || die "dgl was built but cannot be imported"
