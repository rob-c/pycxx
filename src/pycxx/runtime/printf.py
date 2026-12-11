"""C's ``printf`` family as a translation calls it, from :mod:`cppstd`."""

from __future__ import annotations

from pycxx.std.printf import BITS as BITS
from pycxx.std.printf import CONVERTERS as CONVERTERS
from pycxx.std.printf import SPEC as SPEC
from pycxx.std.printf import _Arguments as _Arguments
from pycxx.std.printf import _character as _character
from pycxx.std.printf import _conversion as _conversion
from pycxx.std.printf import _decimal as _decimal
from pycxx.std.printf import _integer as _integer
from pycxx.std.printf import _pointer as _pointer
from pycxx.std.printf import _signed as _signed
from pycxx.std.printf import _spec as _spec
from pycxx.std.printf import _text as _text
from pycxx.std.printf import _unsigned as _unsigned
from pycxx.std.printf import _value as _value
from pycxx.std.printf import cformat as cformat
from pycxx.std.printf import fprintf as fprintf
from pycxx.std.printf import printf as printf
from pycxx.std.printf import putchar as putchar
from pycxx.std.printf import puts as puts
from pycxx.std.printf import sprintf as sprintf

__all__ = ["cformat", "printf", "sprintf", "fprintf", "puts", "putchar"]
