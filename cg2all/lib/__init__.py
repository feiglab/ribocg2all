"""cg2all.lib — internal library package.

Two setup tasks are performed at package-import time, before any sub-module
is loaded:

1. **DGL graphbolt stub** – DGL 2.x ships a graphbolt C++ extension that is
   compiled for specific PyTorch versions.  When the binary is absent (e.g.
   PyTorch ≥ 2.4 with DGL 2.2.0, or on macOS arm64), DGL raises
   FileNotFoundError at import time even though cg2all only uses core DGL
   features (radius_graph, DGLGraph, GraphDataLoader) and never touches
   graphbolt.  Pre-populating ``sys.modules['dgl.graphbolt']`` with a stub
   module short-circuits DGL's dynamic loading before it is attempted.

2. **sys.path insertion** – all ``cg2all/lib/*.py`` files use bare imports
   (``from libconfig import …``, ``import libcg``, …) because they were
   originally standalone scripts.  Adding the lib directory to sys.path
   lets the Python interpreter resolve those bare names.
"""
import sys as _sys
import types as _types
import pathlib as _pathlib

# ── 1. DGL graphbolt stub ────────────────────────────────────────────────────
if "dgl" not in _sys.modules and "dgl.graphbolt" not in _sys.modules:
    _gb_stub = _types.ModuleType("dgl.graphbolt")
    _gb_stub._GRAPHBOLT_AVAILABLE = False  # type: ignore[attr-defined]
    _sys.modules["dgl.graphbolt"] = _gb_stub

# ── 2. sys.path setup for bare imports ──────────────────────────────────────
_LIB_HOME = str(_pathlib.Path(__file__).parent.resolve())
if _LIB_HOME not in _sys.path:
    _sys.path.insert(0, _LIB_HOME)
