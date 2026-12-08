"""Compatibility imports retain generic standard-library objects and state."""

import time as time

from pycppstd.threads import *  # noqa: F403
from pycppstd.threads import __all__ as __all__
from pycppstd.threads import _ThisThread as _ThisThread
