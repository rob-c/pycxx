"""C's ``<cstdio>`` files, ``<cerrno>``'s ``errno``, and ``<cstdlib>``'s ``rand``, as a
translation calls them, from :mod:`pycxx.std`."""

from __future__ import annotations

from pycxx.std.cerrno import *  # noqa: F403
from pycxx.std.cerrno import __all__ as _errors
from pycxx.std.cstdio import *  # noqa: F403
from pycxx.std.cstdio import __all__ as _files
from pycxx.std.stdlib import RAND_MAX as RAND_MAX
from pycxx.std.stdlib import getenv as getenv
from pycxx.std.stdlib import rand as rand
from pycxx.std.stdlib import remove as remove
from pycxx.std.stdlib import rename as rename
from pycxx.std.stdlib import srand as srand

__all__ = [*_errors, *_files, "getenv", "remove", "rename", "rand", "srand", "RAND_MAX"]
