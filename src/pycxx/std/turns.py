"""Whose line it is: a standard stream written to by several threads at once.

``std::cout << title << " started" << std::endl`` is three writes, in C++ and here, and
nothing in either keeps another thread from writing between them. In C++ they are some
nanoseconds apart, so it seldom happens; here the interpreter changes threads between any two
of them, and with three threads meeting it happened to most lines. So a thread that has begun
a line keeps its turn until the line ends, and the others wait for it.

They do not wait for ever. A thread may begin a line and then wait for the very thread it is
keeping out, so after :data:`PATIENCE` the turn is lost and the line is split, as C++ would
have split it. A thread that has lost its turn is not given another until it ends a line,
so that one printing dots costs the others one wait and not one a dot.

Nothing is held back or put in another order: each piece is written as it is made.
"""

from __future__ import annotations

import threading
import time
from typing import Any

__all__ = ["PATIENCE", "STDERR", "STDOUT", "Turns"]

#: How many seconds a line that has been begun keeps the other threads waiting.
PATIENCE = 0.25


class Turns:
    """The turns threads take at writing lines to one stream."""

    def __init__(self, patience: float = PATIENCE) -> None:
        self.patience = patience
        self._changed = threading.Condition()
        #: The thread whose line is begun and not ended, and until when that is its turn.
        self._owner: int | None = None
        self._until = 0.0
        #: The threads that have lost a turn since they last ended a line.
        self._late: set[int] = set()

    def write(self, target: Any, text: str) -> None:
        """``text`` written to ``target`` when it is this thread's turn."""
        if not text or threading.active_count() == 1:
            target.write(text)
            return
        me = threading.get_ident()
        with self._changed:
            self._wait(me)
            target.write(text)
            self._written(me, text)

    def _wait(self, me: int) -> None:
        """Until no other thread is in the middle of a line, or has been for too long."""
        while self._owner not in (None, me):
            left = self._until - time.monotonic()
            if left <= 0:
                self._late.add(self._owner)  # type: ignore[arg-type]
                self._owner = None
            else:
                self._changed.wait(left)

    def _written(self, me: int, text: str) -> None:
        """This thread's turn kept if its line is not ended, and given up if it is."""
        if text.endswith("\n"):
            self._late.discard(me)
            self._owner = None
        else:
            self._owner = None if me in self._late else me
        self._until = time.monotonic() + self.patience
        self._changed.notify_all()

    def leave(self) -> None:
        """This thread is ending: a line it has not ended keeps nobody waiting."""
        me = threading.get_ident()
        with self._changed:
            self._late.discard(me)
            if self._owner == me:
                self._owner = None
                self._changed.notify_all()


#: Standard output's turns, which ``cout`` and ``printf`` share as they share the stream.
STDOUT = Turns()
#: Standard error's.
STDERR = Turns()
