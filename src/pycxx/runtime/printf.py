"""C's ``printf`` family as a translation calls it, from :mod:`cppstd`."""

from __future__ import annotations

from pycppstd.printf import BITS as BITS
from pycppstd.printf import CONVERTERS as CONVERTERS
from pycppstd.printf import SPEC as SPEC
from pycppstd.printf import _Arguments as _Arguments
from pycppstd.printf import _character as _character
from pycppstd.printf import _conversion as _conversion
from pycppstd.printf import _decimal as _decimal
from pycppstd.printf import _integer as _integer
from pycppstd.printf import _pointer as _pointer
from pycppstd.printf import _signed as _signed
from pycppstd.printf import _spec as _spec
from pycppstd.printf import _text as _text
from pycppstd.printf import _unsigned as _unsigned
from pycppstd.printf import _value as _value
from pycppstd.printf import cformat as cformat
from pycppstd.printf import fprintf as fprintf
from pycppstd.printf import printf as printf
from pycppstd.printf import putchar as putchar
from pycppstd.printf import puts as puts
from pycppstd.printf import sprintf as sprintf

__all__ = ["cformat", "printf", "sprintf", "fprintf", "puts", "putchar"]
