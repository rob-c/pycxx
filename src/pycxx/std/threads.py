"""``<thread>``, ``<mutex>``, ``<atomic>`` and ``<condition_variable>`` over Python's threading.

``std::thread t(f, a)`` starts ``f(a)`` at once, as C++'s does, and
``t.join()`` waits for it. A ``std::mutex`` is a lock; ``std::lock_guard``
and ``std::unique_lock`` take it as they are made and give it back in
``_destruct``, which the translation calls as the guard's scope ends - the
same as the destructor of one of the macro's own classes. ``std::atomic``
holds a value that ``++``, ``+=`` and ``fetch_add`` change under a lock.
"""

from __future__ import annotations

import functools
import os
import threading
import time
from enum import IntEnum
from typing import Any as Any

from .turns import STDERR, STDOUT

__all__ = [
    "thread",
    "mutex",
    "recursive_mutex",
    "lock_guard",
    "unique_lock",
    "scoped_lock",
    "atomic",
    "memory_order",
    "memory_order_relaxed",
    "memory_order_consume",
    "memory_order_acquire",
    "memory_order_release",
    "memory_order_acq_rel",
    "memory_order_seq_cst",
    "condition_variable",
    "this_thread",
    "ref",
    "cref",
]


class memory_order(IntEnum):
    """``std::memory_order``: the ordering an atomic operation asks for.

    Python's atomic operations run under a lock, which gives every thread the strongest
    ordering C++ has, so each order is accepted and the strongest is the one applied."""

    relaxed = 0
    consume = 1
    acquire = 2
    release = 3
    acq_rel = 4
    seq_cst = 5


memory_order_relaxed = memory_order.relaxed
memory_order_consume = memory_order.consume
memory_order_acquire = memory_order.acquire
memory_order_release = memory_order.release
memory_order_acq_rel = memory_order.acq_rel
memory_order_seq_cst = memory_order.seq_cst


def ref(value: Any) -> Any:
    """``std::ref(x)``: ``x`` itself, which a Python call shares anyway."""
    return value


cref = ref


def _processors() -> int:
    """How many threads the machine can run at once, or 0 where Python cannot say.

    C++ answers 0 for a machine whose count it cannot work out, and so does this.
    """
    return os.cpu_count() or 0


def _run(function: Any, args: tuple[Any, ...]) -> None:
    """What a thread runs: its function, and then its turns at the standard streams given up."""
    try:
        function(*args)
    finally:
        STDOUT.leave()
        STDERR.leave()


class thread:
    """``std::thread(f, args...)``: ``f(args...)`` running, from the moment it is made.

    ``f`` is anything C++ accepts as a thread's callable - a free function, a lambda, the
    ``operator()`` of a function object - which Python calls the same way. C++'s destructor of
    a thread that is still joinable calls ``std::terminate``, so a forgotten ``join()`` is not
    a silent detach here either: :meth:`_destruct` refuses, which is what a caller that ends
    one gets, and :meth:`detach` is how a program says the thread's end is nobody's to wait
    for. The translator does not yet list ``std::thread`` among the classes whose destructor
    it runs as a local's scope ends, so a local thread is left to run to its end.
    """

    def __init__(self, function: Any = None, *args: Any) -> None:
        self._thread: threading.Thread | None = None
        if isinstance(function, thread):
            # C++ has only the move: the work becomes this thread's, and the one moved from no
            # longer joins it. roottest's ttree_write builds one inside make_shared<std::thread>.
            self._thread, function._thread = function._thread, None
        elif function is not None:
            self._thread = threading.Thread(target=_run, args=(function, args), daemon=True)
            self._thread.start()

    @staticmethod
    def hardware_concurrency() -> int:
        """``std::thread::hardware_concurrency()``: the threads this machine can run at once.

        It describes the hardware, not the pool ``ROOT::EnableImplicitMT`` would make: C++
        offers no way to ask for anything else, and programs use it to bound a request.
        """
        return _processors()

    def join(self) -> None:
        if self._thread is not None:
            self._thread.join()
            self._thread = None

    def joinable(self) -> bool:
        return self._thread is not None

    def detach(self) -> None:
        self._thread = None

    def __deepcopy__(self, memo: Any) -> thread:
        """``std::thread`` is move-only: storing into a container moves the handle."""
        return self

    def get_id(self) -> int:
        return (self._thread.ident or 0) if self._thread is not None else 0

    def _destruct(self) -> None:
        """The destructor: C++ runs ``std::terminate`` on a thread still joinable here.

        Refusing is the honest reading of that: the program asked for a thread it never
        accounted for, and carrying on would detach it behind the author's back.
        """
        if self._thread is not None:
            raise RuntimeError(
                "a std::thread that is still joinable as its scope ends calls std::terminate in "
                "C++; call join() to wait for the thread or detach() to let it run on"
            )


class mutex:
    """``std::mutex``: ``lock()``, ``unlock()``, ``try_lock()``."""

    def __init__(self) -> None:
        self._lock: Any = threading.Lock()

    def lock(self) -> None:
        self._lock.acquire()

    def unlock(self) -> None:
        self._lock.release()

    def try_lock(self) -> bool:
        return bool(self._lock.acquire(blocking=False))


class recursive_mutex(mutex):
    """``std::recursive_mutex``: a lock the thread holding it may take again."""

    def __init__(self) -> None:
        self._lock = threading.RLock()


class unique_lock:
    """``std::unique_lock(m)`` and ``std::lock_guard(m)``: ``m`` held until ``_destruct``."""

    def __init__(self, *mutexes: Any) -> None:
        self.mutexes = mutexes
        self.owns = False
        self.lock()

    def lock(self) -> None:
        for held in self.mutexes:
            held.lock()
        self.owns = True

    def unlock(self) -> None:
        for held in reversed(self.mutexes):
            held.unlock()
        self.owns = False

    def owns_lock(self) -> bool:
        return self.owns

    def _destruct(self) -> None:
        if self.owns:
            self.unlock()


lock_guard = unique_lock
scoped_lock = unique_lock


class atomic:
    """``std::atomic<T>``: a value read, written and changed each time whole."""

    def __init__(self, value: Any = 0) -> None:
        self._value = value
        self._lock = threading.Lock()

    def load(self, order: Any = None) -> Any:
        del order
        return self._value

    def store(self, value: Any, order: Any = None) -> None:
        del order
        with self._lock:
            self._value = value

    def assigned(self, value: Any) -> Any:
        """``a = v``: the value stored, which is what C++'s ``operator=`` gives back."""
        self.store(value)
        return value

    def fetch_add(self, delta: Any, order: Any = None) -> Any:
        del order
        with self._lock:
            old = self._value
            self._value = old + delta
        return old

    def fetch_sub(self, delta: Any) -> Any:
        return self.fetch_add(-delta)

    def exchange(self, value: Any) -> Any:
        """``std::atomic::exchange``: the old value, with ``value`` stored in its place."""
        with self._lock:
            old = self._value
            self._value = value
        return old

    def compare_exchange_strong(self, expected: Any, desired: Any) -> bool:
        """``std::atomic::compare_exchange_strong``: store ``desired`` if still ``expected``.

        C++ takes ``expected`` by reference and, when the exchange fails, writes the value
        the atomic was seen to hold into it. The call the translation writes hands the
        variable over as a cell for exactly that, so a cell's value is compared and
        written back; a plain value, which is all a hand-written call can pass, is only
        compared - Python gives the callee no way back to the caller's variable.
        """
        with self._lock:
            cell = hasattr(expected, "value")
            held = expected.value if cell else expected
            if self._value != held:
                if cell:
                    expected.value = self._value
                return False
            self._value = desired
            return True

    def compare_exchange_weak(self, expected: Any, desired: Any) -> bool:
        """``std::atomic::compare_exchange_weak``: the strong one's answer. C++ allows a
        weak exchange to fail for no reason, but the translation runs a program's
        threads one at a time, so a failure without one would only stop a waiting loop
        early for nothing."""
        return self.compare_exchange_strong(expected, desired)

    def __iadd__(self, delta: Any) -> atomic:
        self.fetch_add(delta)
        return self

    def __isub__(self, delta: Any) -> atomic:
        self.fetch_add(-delta)
        return self

    def __int__(self) -> int:
        return int(self._value)

    __index__ = __int__

    def __float__(self) -> float:
        return float(self._value)

    def __add__(self, other: Any) -> Any:
        return self._value + other

    def __eq__(self, other: object) -> bool:
        return bool(self._value == other)

    def __lt__(self, other: Any) -> bool:
        return bool(self._value < other)

    __hash__ = None  # type: ignore[assignment]

    def __repr__(self) -> str:
        return f"atomic({self._value!r})"


class condition_variable:
    """``std::condition_variable``: ``wait(lock[, predicate])`` until notified."""

    def __init__(self) -> None:
        self._condition = threading.Condition()
        self._generation = 0

    def wait(self, lock: unique_lock, predicate: Any = None) -> None:
        while True:
            # The generation is read before the predicate, so a notify between them counts.
            with self._condition:
                seen = self._generation
            if predicate is not None and predicate():
                return
            lock.unlock()
            with self._condition:
                self._condition.wait_for(functools.partial(self._moved_on, seen))
            lock.lock()
            if predicate is None:
                return

    def _moved_on(self, seen: int) -> bool:
        return self._generation != seen

    def notify_all(self) -> None:
        with self._condition:
            self._generation += 1
            self._condition.notify_all()

    notify_one = notify_all


class thread_id:
    """``std::thread::id``: a thread's identity - the default one no thread's, which
    compares equal only to another default - compared and hashed by the token it is."""

    __slots__ = ("_token",)

    def __init__(self, token: Any = None) -> None:
        self._token = token

    def __eq__(self, other: object) -> bool:
        return isinstance(other, thread_id) and other._token == self._token

    def __ne__(self, other: object) -> bool:
        return not self == other

    def __hash__(self) -> int:
        return hash(self._token)

    def __repr__(self) -> str:
        return "std::thread::id" if self._token is None else f"<std::thread::id {self._token}>"


class _ThisThread:
    """``std::this_thread``: ``sleep_for(duration)``, ``get_id()``, ``yield``."""

    @staticmethod
    def sleep_for(duration: Any) -> None:
        seconds = duration.total_seconds() if hasattr(duration, "total_seconds") else duration
        time.sleep(max(float(seconds), 0.0))

    @staticmethod
    def get_id() -> thread_id:
        return thread_id(threading.get_ident())

    @staticmethod
    def _yield() -> None:
        time.sleep(0)


# ``std::this_thread::yield()`` is written ``getattr(this_thread, 'yield')()``: a keyword.
setattr(_ThisThread, "yield", staticmethod(_ThisThread._yield))
this_thread = _ThisThread()

#: ``std::thread::id``: the nested name a declaration of one spells.
thread.id = thread_id
