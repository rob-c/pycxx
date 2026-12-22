"""C's ``errno``: why the last call of the library that failed did, which it leaves behind.

A C++ stream that could not be opened says only that, so a program that wants to say why asks
``std::strerror(errno)``. The library's own calls here note the error as they swallow it, and
a program may set it, or put it back to 0, as it may C's.
"""

from __future__ import annotations

import errno as _numbers
import os
import sys
from typing import Any

__all__ = ["c_errno", "perror", "strerror", "EACCES", "EEXIST", "EINTR", "EINVAL",
           "EIO", "EISDIR", "ENOENT", "ENOMEM", "ENOTDIR", "ERANGE"]  # fmt: skip

EACCES, EEXIST, EINTR, EINVAL = _numbers.EACCES, _numbers.EEXIST, _numbers.EINTR, _numbers.EINVAL
EIO, EISDIR, ENOENT, ENOMEM = _numbers.EIO, _numbers.EISDIR, _numbers.ENOENT, _numbers.ENOMEM
ENOTDIR, ERANGE = _numbers.ENOTDIR, _numbers.ERANGE


class _Errno:
    """The variable, which a program reads and assigns to as ``errno``."""

    value: int = 0


c_errno = _Errno()


def failed(error: OSError) -> None:
    """Leave behind why a call did not do what it was asked."""
    c_errno.value = error.errno or _numbers.EIO


def strerror(number: Any) -> str:
    """``std::strerror(n)``: the platform's text for an error number, as C's does."""
    return os.strerror(int(number))


def perror(text: Any = None) -> None:
    """``perror``: the error left behind on ``stderr``, after whose it is if that is given."""
    whose = f"{text}: " if text is not None and str(text) else ""
    print(f"{whose}{strerror(c_errno.value)}", file=sys.stderr)
