"""C's ``<cstdio>`` files, and ``<cstdlib>``'s ``rand``, as a translation calls them, from
:mod:`cppstd`."""

from __future__ import annotations

from pycppstd.cstdio import *  # noqa: F403
from pycppstd.cstdio import __all__ as _files
from pycppstd.stdlib import RAND_MAX as RAND_MAX
from pycppstd.stdlib import getenv as getenv
from pycppstd.stdlib import rand as rand
from pycppstd.stdlib import srand as srand

__all__ = [*_files, "getenv", "rand", "srand", "RAND_MAX"]
