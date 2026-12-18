"""cg2all package — coarse-grained → all-atom protein reconstruction."""

from cg2all.lib.snippets import convert_all2cg, convert_cg2all
from cg2all.script.convert_cg2all import run_convert

__all__ = ["convert_cg2all", "convert_all2cg"]
