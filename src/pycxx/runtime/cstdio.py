"""C's ``<cstdio>`` files, and ``<cstdlib>``'s ``rand``, as a translation calls them, from
:mod:`cppstd`."""

from __future__ import annotations

from errno import EDOM as EDOM
from errno import EILSEQ as EILSEQ
from errno import ERANGE as ERANGE

from pycxx.std.cstdio import *  # noqa: F403
from pycxx.std.cstdio import __all__ as _files
from pycxx.std.stdlib import RAND_MAX as RAND_MAX
from pycxx.std.stdlib import getenv as getenv
from pycxx.std.stdlib import rand as rand
from pycxx.std.stdlib import remove as remove
from pycxx.std.stdlib import rename as rename
from pycxx.std.stdlib import srand as srand
from pycxx.std.stdlib import strerror as strerror

#: ``errno``: C's own error number, a name a program sets and reads, ``0`` until it does.
#: What the C library would set itself, this runtime has no failures to record; a program
#: that reads it without writing it gets the no-error answer, which a fresh C program
#: sees as well.
errno = 0

__all__ = [*_files, "EDOM", "EILSEQ", "ERANGE", "errno", "getenv", "remove", "rename",
          "rand", "srand", "RAND_MAX", "strerror"]
