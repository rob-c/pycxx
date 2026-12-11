"""Compatibility imports retain generic standard-library objects and state."""

import time as time

from pycxx.std.chrono import *  # noqa: F403
from pycxx.std.chrono import NAMED as NAMED
from pycxx.std.chrono import RATIOS as RATIOS
from pycxx.std.chrono import __all__ as __all__
from pycxx.std.chrono import _Casts as _Casts
from pycxx.std.chrono import _Chrono as _Chrono
from pycxx.std.chrono import _Clock as _Clock
from pycxx.std.chrono import _Durations as _Durations
from pycxx.std.chrono import _Kind as _Kind
from pycxx.std.chrono import _kind as _kind
from pycxx.std.chrono import _seconds as _seconds
