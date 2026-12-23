"""Standard chrono literals, as the durations the runtime counts and computes in.

``5ms`` was a :class:`datetime.timedelta`, which has no ``count()`` and rounds to
microseconds; it is ``milliseconds(5)``, an integer count in the tick the suffix
names, exact to the nanosecond - and arithmetically a duration besides.
"""

from __future__ import annotations

from typing import Any as Any

from .chrono import Duration

__all__ = ["duration_literal", "DURATIONS"]

#: ``std::chrono``'s suffixes, as the tick each counts in - C++'s own ``operator""``s
#: take an integer, and keep the nanosecond a ``timedelta`` cannot.
DURATIONS = {
    "ns": 1e-9,
    "us": 1e-6,
    "ms": 1e-3,
    "s": 1.0,
    "min": 60.0,
    "h": 3600.0,
}


def duration_literal(suffix: str, value: Any) -> Duration | None:
    """A standard duration - ``5ms`` is ``milliseconds(5)``, ``1.5s`` keeps its fraction -
    or ``None`` for another's."""
    period = DURATIONS.get(suffix)
    if period is not None:
        return Duration(value, period, real=isinstance(value, float))
    return None
