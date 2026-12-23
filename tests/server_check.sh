#!/usr/bin/env bash
# Clean-install check for ribocg2all, for every supported Python version.
# For each version it builds a fresh conda environment, installs the package with
# `pip install -v .`, checks the GPU, runs the bundled examples, then DELETES the
# environment and all its caches before moving on to the next version.
#
# Usage (from anywhere):
#   bash tests/server_check.sh [--python "3.10 3.11 3.12 3.13"] [--root /scratch/$USER] [--full] [--keep]
#
#   --python LIST  Python versions to test (default: 3.10 3.11 3.12 3.13)
#   --root DIR     where to put the environments, caches and outputs (default: $TMPDIR or /tmp).
#                  Use a big disk, e.g. /scratch/$USER, if / is small.
#   --full         also run the large cocomo2_0.pdb example (--mode_prot CA --mode_disorder)
#   --keep         do not delete the environments and outputs afterwards
#
# Needs: conda, internet access (PyPI, download.pytorch.org, model weights download).
# Model weights are downloaded to ~/.ribocg2all/weights (or $RIBOCG2ALL_WEIGHTS) and are
# NOT removed, so later versions and runs are faster.
# Exit code: 0 if every version passed, 1 otherwise.

set -u

VERSIONS="3.10 3.11 3.12 3.13"
ROOT="${TMPDIR:-/tmp}"
FULL=0
KEEP=0
while [ $# -gt 0 ]; do
  case "$1" in
    --python) VERSIONS="$2"; shift 2 ;;
    --root)   ROOT="$2"; shift 2 ;;
    --full)   FULL=1; shift ;;
    --keep)   KEEP=1; shift ;;
    -h|--help) sed -n 2,18p "$0"; exit 0 ;;
    *) echo "unknown option: $1"; exit 2 ;;
  esac
done

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
command -v conda >/dev/null 2>&1 || { echo "conda not found in PATH"; exit 2; }
mkdir -p "$ROOT" || exit 2
BASE_PATH="$PATH"
CONDA_BIN="${CONDA_EXE:-$(command -v conda)}"
WORK=""

cleanup() {
  if [ "$KEEP" = 1 ]; then
    [ -n "$WORK" ] && echo "Kept: $WORK"
  elif [ -n "$WORK" ] && [ -d "$WORK" ]; then
    rm -rf "$WORK"
  fi
}
trap cleanup EXIT
trap 'exit 130' INT TERM

# Per-run result lists
declare -a NAMES RESULTS
record() {  # record NAME STATUS(PASS|FAIL|SKIP) [detail]
  NAMES+=("$1"); RESULTS+=("$2${3:+ ($3)}")
  printf '  [%s] %s %s\n' "$2" "$1" "${3:+- $3}"
}

echo "== ribocg2all clean-install check =="
echo "repo: $REPO"
echo "python versions: $VERSIONS"
echo "host: $(uname -srm)"
if [ "$(uname -s)" = Linux ]; then
  echo "glibc: $(getconf GNU_LIBC_VERSION 2>/dev/null)"
  command -v nvidia-smi >/dev/null && nvidia-smi --query-gpu=name,driver_version --format=csv,noheader | sed 's/^/gpu: /'
fi

count_atoms() { grep -c -E '^(ATOM|HETATM)' "$1" 2>/dev/null || echo 0; }

run_case() {  # run_case NAME INPUT ARGS...
  local name="$1" input="$2"; shift 2
  local slug="${name//[^A-Za-z0-9]/_}"
  local od="$OUT/$slug" log="$WORK/$slug.log"
  mkdir -p "$od"
  local t0=$SECONDS rc
  ribocg2all --input "$input" --output_path "$od/" "$@" >"$log" 2>&1; rc=$?
  if [ $rc -eq 0 ]; then
    local pdb n_in n_out
    pdb="$(find "$od" -name '*_AA.pdb' | head -1)"
    n_in="$(count_atoms "$input")"; n_out="$(count_atoms "${pdb:-/nonexistent}")"
    if [ -n "$pdb" ] && [ "$n_out" -gt "$n_in" ] && ! grep -qi "nan" "$pdb"; then
      record "$name" PASS "$n_in -> $n_out atoms, $((SECONDS - t0)) s"
    else
      record "$name" FAIL "no valid output (in=$n_in out=$n_out)"; tail -8 "$log"
    fi
  else
    record "$name" FAIL "exit code $rc"; tail -15 "$log"
  fi
}

test_one_version() {  # test_one_version PYVER ; uses $WORK, $ENV, $OUT
  local PYVER="$1" P="py$1"
  if conda create -y -q -p "$ENV" "python=$PYVER" >"$WORK/conda.log" 2>&1; then
    record "$P create env" PASS
  else
    record "$P create env" FAIL; tail -15 "$WORK/conda.log"; return
  fi
  export PATH="$ENV/bin:$BASE_PATH" CONDA_PREFIX="$ENV" CONDA_EXE="$CONDA_BIN"

  echo "   pip install -v .   (log: $WORK/install.log)"
  if (cd "$REPO" && pip install -v . >"$WORK/install.log" 2>&1); then
    record "$P pip install -v ." PASS
  else
    record "$P pip install -v ." FAIL; tail -30 "$WORK/install.log"; return
  fi
  grep -h "\[ribocg2all\]" "$WORK/install.log" | sed 's/^ */   note: /' | sort -u

  local VERS
  if VERS="$(python - <<'EOF' 2>&1
import torch, torch_geometric, openmm, MDAnalysis, mdtraj, numpy, scipy, _psfgen
import ribocg2all, cg2all
print("torch", torch.__version__, "| pyg", torch_geometric.__version__,
      "| numpy", numpy.__version__, "| scipy", scipy.__version__,
      "| openmm", openmm.__version__)
EOF
)"; then record "$P import packages" PASS "$VERS"
  else record "$P import packages" FAIL; echo "$VERS" | tail -8; return; fi

  # Run real GPU kernels: this is what fails with "no kernel image" on new GPUs.
  local GPU rc
  GPU="$(python - <<'EOF' 2>&1
import torch
if torch.cuda.is_available():
    x = torch.randn(512, 512, device="cuda"); (x @ x).sum().item(); torch.cuda.synchronize()
    print("cuda", torch.cuda.get_device_name(0), "capability",
          "%d.%d" % torch.cuda.get_device_capability(0), "torch.cuda", torch.version.cuda)
elif getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
    x = torch.randn(512, 512, device="mps"); (x @ x).sum().item(); print("mps")
else:
    print("none")
EOF
)"; rc=$?
  if [ $rc -ne 0 ]; then record "$P GPU kernels" FAIL; echo "$GPU" | tail -5
  elif [ "$GPU" = none ]; then record "$P GPU kernels" SKIP "no GPU, CPU only"
  else record "$P GPU kernels" PASS "$GPU"; fi

  if ribocg2all --help >/dev/null 2>&1; then record "$P ribocg2all --help" PASS
  else record "$P ribocg2all --help" FAIL; fi

  run_case "$P RNA com"        "$REPO/example/rna/8V1I_com.pdb" --mode_na com
  run_case "$P RNA p minimize" "$REPO/example/rna/8V1I_p.pdb"   --mode_na p --minimize
  run_case "$P DNA com"        "$REPO/example/dna/8TAA_com.pdb" --mode_na com
  run_case "$P DNA p minimize" "$REPO/example/dna/8TAA_p.pdb"   --mode_na p --minimize
  # Python API, exactly as shown in the README
  local apidir="$OUT/python_api" apilog="$WORK/python_api.log"
  mkdir -p "$apidir"
  if (cd "$apidir" && python - >"$apilog" 2>&1 <<EOF
from ribocg2all import run_backmapping
run_backmapping(
    input="$REPO/example/dna/8TAA_com.pdb",
    output="$apidir/output/",
    mode_na="com",
    mode_prot="ResidueBasedModel",
    weights=None,
    mode_disorder=False,
    minimize=True,
)
EOF
  ); then
    local apipdb; apipdb="$(find "$apidir/output" -name '*_AA.pdb' 2>/dev/null | head -1)"
    local na; na="$(count_atoms "${apipdb:-/nonexistent}")"
    if [ -n "$apipdb" ] && [ "$na" -gt 25 ] && ! grep -qi "nan" "$apipdb"; then
      record "$P python API run_backmapping" PASS "$na atoms"
    else
      record "$P python API run_backmapping" FAIL "no valid output"; tail -8 "$apilog"
    fi
  else
    record "$P python API run_backmapping" FAIL; tail -15 "$apilog"
  fi

  if [ "$FULL" = 1 ]; then
    run_case "$P cocomo" "$REPO/example/cocomo/cocomo2_0.pdb" --mode_na p --mode_prot CA --mode_disorder
  fi
}

for PYV in $VERSIONS; do
  echo
  echo "=== Python $PYV ==="
  WORK="$(mktemp -d "$ROOT/ribocg2all_check.XXXXXX")" || exit 2
  ENV="$WORK/env"; OUT="$WORK/out"; mkdir -p "$OUT" "$WORK/tmp"
  # Keep every cache inside $WORK so that deleting it leaves nothing behind.
  export PIP_CACHE_DIR="$WORK/pipcache" TMPDIR="$WORK/tmp" CONDA_PKGS_DIRS="$WORK/condapkgs"
  test_one_version "$PYV"
  export PATH="$BASE_PATH"
  cleanup
  [ "$KEEP" = 1 ] || echo "   removed test environment: $WORK"
  WORK=""
done

echo
echo "== summary =="
FAILED=0
for i in "${!NAMES[@]}"; do
  printf '  %-34s %s\n' "${NAMES[$i]}" "${RESULTS[$i]}"
  case "${RESULTS[$i]}" in FAIL*) FAILED=1 ;; esac
done
echo
if [ $FAILED = 0 ]; then echo "RESULT: PASS"; exit 0; else echo "RESULT: FAIL"; exit 1; fi
