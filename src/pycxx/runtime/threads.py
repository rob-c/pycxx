"""Compatibility imports retain generic standard-library objects and state."""

import time as time

from pycxx.std.threads import *  # noqa: F403
from pycxx.std.threads import __all__ as __all__
from pycxx.std.threads import _ThisThread as _ThisThread
