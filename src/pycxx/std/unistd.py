"""``<unistd.h>``: the POSIX calls a C++ program makes that this kit has.

ROOT's own unit tests include ``<unistd.h>`` and then call it: ``symlink("./realfile1",
"symlink_realfile1")`` in ``core/clingutils/test/TClingUtilsTests.cxx`` is how that test makes
the symlinks it asks ``GetRealPath`` about. Each answers as C does - 0 for what worked, -1 for
what did not - because the tests compare the answer with a number.
"""

from __future__ import annotations

import os
import secrets
import string
import time
from typing import Any as Any

from .cerrno import failed

__all__ = ["symlink", "getpid", "usleep", "fork", "waitpid", "WIFEXITED", "WEXITSTATUS",
           "mkstemp", "mkstemp_name", "mark_child", "exit_process"]


#: What ``mkstemp`` makes a name unique with.
UNIQUE = string.digits + string.ascii_letters


def symlink(target: Any, link: Any) -> int:
    """``symlink(target, link)``: ``link`` made pointing at ``target`` - 0 when it was made, and
    -1 when it could not be, as C answers."""
    try:
        os.symlink(str(target), str(link))
    except OSError as error:
        failed(error)
        return -1
    return 0


def getpid() -> int:
    """``getpid()``: this process's id, as C answers."""
    return os.getpid()


def usleep(microseconds: Any) -> int:
    """``usleep(us)``: the caller asleep for that many microseconds; 0, as C answers."""
    time.sleep(int(microseconds) / 1e6)
    return 0


#: Whether this process is a child made by :func:`fork`. A ``SystemExit`` in one would
#: unwind back into the runner that called the test, which is not what C's ``exit`` does:
#: :func:`~cppstd.arith.c_exit` ends the *process* when this is set.
IN_CHILD = False


def mark_child() -> None:
    """Note that this process is a ``fork``'s child, so :func:`exit_process` ends it."""
    global IN_CHILD
    IN_CHILD = True


def exit_process(code: Any = 0, child: bool | None = None) -> None:
    """``exit(code)``: the child's *process* ends, or the caller's macro stops.

    C's ``exit`` ends a process, and in a child ``fork`` made that is the whole point of the
    idiom - ``if (pid == 0) { work(); exit(EXIT_SUCCESS); }``. A ``SystemExit`` there would
    unwind into whatever ran the test, so the child would go on running. ``child`` says which
    of the two this is, ``None`` meaning "ask the flag ``fork`` set".
    """
    in_child = IN_CHILD if child is None else child
    if in_child:
        os._exit(int(code))
        return  # ``os._exit`` never returns; one patched by a test does
    raise SystemExit(int(code))


def fork() -> int:
    """``fork()``: the child's id in the parent, ``0`` in the child, ``-1`` when it failed.

    A child here is a real process of the operating system, as C's is: the translation that
    forked runs twice, and only the parent's side keeps the program's own bookkeeping.
    """
    pid = os.fork()
    if pid == 0:
        mark_child()
    return int(pid)


def waitpid(pid: int, status: Any, options: int = 0) -> int:
    """``waitpid(pid, &status, options)``: the id waited for, with the status written through."""
    found, told = os.waitpid(int(pid), int(options))
    status.value = told
    return int(found)


#: ``<sys/wait.h>``'s macros over a status ``waitpid`` wrote through: both ask the same
#: number, whose low byte is how the child ended and the byte above it what it returned.
_WSTATUS_EXITED = 0x7F
_WSTATUS_CODE = 0xFF00


def WIFEXITED(status: Any) -> bool:
    """``WIFEXITED(status)``: whether the child ``waitpid`` reported ended by itself."""
    return (int(status) & _WSTATUS_EXITED) == 0


def WEXITSTATUS(status: Any) -> int:
    """``WEXITSTATUS(status)``: the code an ``exit`` in that child gave."""
    return (int(status) & _WSTATUS_CODE) >> 8


def mkstemp(template: Any) -> int:
    """``mkstemp(template)``: ``template``'s ``XXXXXX`` made unique, the open file's descriptor.

    C writes the name back into the buffer it was given, which for a translated ``char *`` is
    the ``std::string``'s own text, so a caller that passes a string sees the new name only
    through the return of this call's ``name`` - hence :func:`mkstemp_name` beside it.
    """
    return int(_mkstemp(template)[0])


def mkstemp_name(template: Any) -> str:
    """The name ``mkstemp`` made of ``template``, for a caller that needs it back."""
    return str(_mkstemp(template)[1])


def _mkstemp(template: Any) -> tuple[int, str]:
    """The descriptor and the name a ``XXXXXX`` template became: six letters and digits for
    the six, as long as the template is, of a file its owner alone may read."""
    head, six, tail = str(template).partition("XXXXXX")
    while True:
        name = head + "".join(secrets.choice(UNIQUE) for _ in six) + tail
        try:
            return os.open(name, os.O_RDWR | os.O_CREAT | os.O_EXCL, 0o600), name
        except FileExistsError:
            if not six:
                raise
