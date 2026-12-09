#!/usr/bin/env python

import os
import sys
import pathlib
import torch

BASE = pathlib.Path(__file__).parents[1].resolve()
LIB_HOME = BASE / "lib"
DATA_HOME = BASE / "data"

# Weights are stored alongside ribocg2all weights so everything lives in one place.
# Priority: $RIBOCG2ALL_WEIGHTS env var → ~/.ribocg2all/weights
_weights_root = pathlib.Path(
    os.environ.get("RIBOCG2ALL_WEIGHTS", pathlib.Path.home() / ".ribocg2all" / "weights")
)
MODEL_HOME = _weights_root / "cg2all"

DTYPE = torch.get_default_dtype()
EPS = 1e-6
