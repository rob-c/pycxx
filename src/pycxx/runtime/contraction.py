"""``a * b + c`` as the translation calls it: fused where the machine's compiler fuses it."""

from __future__ import annotations

from pycppstd.contraction import fmuladd as fmuladd
from pycppstd.contraction import fmuladdf as fmuladdf

__all__ = ["fmuladd", "fmuladdf"]
