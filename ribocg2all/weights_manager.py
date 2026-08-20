"""
Model weights manager.

Default storage: ~/.ribocg2all/weights/
On first use, missing weights are downloaded automatically.

Override location via:
  - CLI:        --weights /your/path
  - Env var:    RIBOCG2ALL_WEIGHTS=/your/path
"""

import os
import sys
from pathlib import Path

# ---------------------------------------------------------------------------
# Weight file registry
# ---------------------------------------------------------------------------

# Mapping from local filename → download URL
# Fill in the real URLs (HuggingFace, Google Drive, direct link, …)
WEIGHT_URLS: dict[str, str] = {
    "best_martini.pth": (
        "https://huggingface.co/ambrosehui/ribocg2all/resolve/main/"
        "best_martini.pth"
    ),
    "best_com.pth": (
        "https://huggingface.co/ambrosehui/ribocg2all/resolve/main/"
        "best_com.pth"
    ),
    "best_c4p.pth": (
        "https://huggingface.co/ambrosehui/ribocg2all/resolve/main/"
        "best_c4p.pth"
    ),
    "best_pc4pn.pth": (
        "https://huggingface.co/ambrosehui/ribocg2all/resolve/main/"
        "best_pc4pn.pth"
    ),
    # NOTE: no trained checkpoint has been uploaded for "spn3" yet — this URL
    # will 404 until best_spn3.pth is trained and pushed to the HF repo.
    "best_spn3.pth": (
        "https://huggingface.co/ambrosehui/ribocg2all/resolve/main/"
        "best_spn3.pth"
    ),
    "best_p.pth": (
        "https://huggingface.co/ambrosehui/ribocg2all/resolve/main/"
        "best_p.pth"
    ),
    "best_c3p.pth": (
        "https://huggingface.co/ambrosehui/ribocg2all/resolve/main/"
        "best_c3p.pth"
    ),
}

# Files required by each run mode
MODE_WEIGHTS: dict[str, list[str]] = {
    "martini": ["best_martini.pth"],
    "com":     ["best_martini.pth", "best_com.pth"],
    "c4p":     ["best_martini.pth", "best_c4p.pth"],
    "pc4pn":   ["best_martini.pth", "best_pc4pn.pth"],
    "spn3":    ["best_martini.pth", "best_spn3.pth"],
    "p":       ["best_martini.pth", "best_p.pth"],
    "c3p":     ["best_martini.pth", "best_c3p.pth"],
}

# ---------------------------------------------------------------------------
# Path resolution
# ---------------------------------------------------------------------------

DEFAULT_WEIGHTS_DIR = Path.home() / ".ribocg2all" / "weights"


def get_weights_dir(weights_arg: str = None) -> Path:
    """
    Priority:
    1. --weights CLI argument
    2. RIBOCG2ALL_WEIGHTS environment variable
    3. ~/.ribocg2all/weights/  (default, auto-download here)
    """
    if weights_arg:
        return Path(weights_arg)
    env = os.environ.get("RIBOCG2ALL_WEIGHTS")
    if env:
        return Path(env)
    return DEFAULT_WEIGHTS_DIR


# ---------------------------------------------------------------------------
# Download helpers
# ---------------------------------------------------------------------------

def _download_file(url: str, dest: Path) -> None:
    """Download a single file with a progress bar (no extra dependencies)."""
    import urllib.request

    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(".tmp")

    print(f"  Downloading {dest.name}")
    print(f"  From: {url}")

    def _reporthook(count, block_size, total_size):
        if total_size <= 0:
            return
        done = min(count * block_size, total_size)
        pct  = done / total_size * 100
        bar  = "#" * int(pct // 2)
        sys.stdout.write(f"\r  [{bar:<50}] {pct:5.1f}%  ({done/1e6:.1f}/{total_size/1e6:.1f} MB)")
        sys.stdout.flush()

    try:
        urllib.request.urlretrieve(url, tmp, reporthook=_reporthook)
        sys.stdout.write("\n")
        tmp.rename(dest)
    except Exception as e:
        if tmp.exists():
            tmp.unlink()
        raise RuntimeError(f"Failed to download {url}: {e}") from e


def _try_huggingface_hub(filename: str, dest: Path) -> bool:
    """
    Try downloading via huggingface_hub if installed.
    Returns True on success, False if the library is not available.
    """
    try:
        from huggingface_hub import hf_hub_download
    except ImportError:
        return False

    # Parse repo and filename from the URL stored in WEIGHT_URLS
    url = WEIGHT_URLS.get(filename, "")
    if "huggingface.co" not in url:
        return False

    # e.g. https://huggingface.co/your-org/ribocg2all/resolve/main/foo.pth
    parts = url.split("huggingface.co/")[1].split("/")
    repo_id   = "/".join(parts[:2])          # your-org/ribocg2all
    repo_file = "/".join(parts[4:])          # foo.pth  (skip resolve/main)

    try:
        cached = hf_hub_download(
            repo_id=repo_id,
            filename=repo_file,
            local_dir=str(dest.parent),
            local_dir_use_symlinks=False,
        )
        Path(cached).rename(dest)
        return True
    except Exception:
        return False


def download_weight(filename: str, dest_dir: Path) -> None:
    """Download a single weight file into dest_dir."""
    dest = dest_dir / filename

    if filename not in WEIGHT_URLS:
        raise ValueError(f"Unknown weight file: {filename}")

    url = WEIGHT_URLS[filename]

    # Try huggingface_hub first (handles auth tokens, resuming, etc.)
    if _try_huggingface_hub(filename, dest):
        print(f"  ✓ {filename}")
        return

    # Fall back to plain urllib download
    _download_file(url, dest)
    print(f"  ✓ {filename}")


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def ensure_weights(mode: str, weights_dir: Path) -> None:
    """
    Check that all weights needed for `mode` exist in `weights_dir`.
    Download any that are missing.
    """
    needed = MODE_WEIGHTS.get(mode)
    if needed is None:
        raise ValueError(f"Unknown mode '{mode}'. Valid: {list(MODE_WEIGHTS)}")

    missing = [f for f in needed if not (weights_dir / f).exists()]

    if not missing:
        return  # all present, nothing to do

    weights_dir.mkdir(parents=True, exist_ok=True)

    print(f"\n[ribocg2all] {len(missing)} weight file(s) not found in {weights_dir}")
    print("[ribocg2all] Starting download...\n")

    for filename in missing:
        download_weight(filename, weights_dir)

    print(f"\n[ribocg2all] All weights ready in {weights_dir}\n")
