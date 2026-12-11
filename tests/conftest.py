"""The C++ translator's own tests: each leaves the runtime's shared state as it found it.

A program's declarations are kept for later lines, a host may adopt its
exceptions into GoogleTest's, and output streams keep their settings; a test
here that changes any of them must not change what the next one sees. These
tests run with nothing above :mod:`xrdroot.pycxx` imported, so none of them
may need a library past the standard one.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from contextlib import AbstractContextManager, contextmanager
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from pycxx import cache
from pycxx.runtime import streams as rt_streams
from pycxx.runtime.gtest import exceptions, internal, runner
from pycxx.runtime.namespace import DECLARED
from pycxx.std import (
    cmath,
    containers,
    istreams,
    objects,
    printf,
    stdlib,
    streams,
    units,
    vectorassign,
    vectorvalue,
)


@pytest.fixture(autouse=True)
def _runtime_restored(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    monkeypatch.setenv(cache.ENVIRONMENT, str(tmp_path / "cache"))
    declared = dict(DECLARED)
    kinds = (exceptions.INTERNAL, exceptions.LIBRARY, dict(exceptions.CAUGHT),
             list(exceptions.REFUSAL), list(runner.AFTER_TEST), dict(vars(internal)))  # fmt: skip
    outputs = [(stream, dict(vars(stream))) for stream in (rt_streams.cout, rt_streams.cerr)]
    try:
        yield
    finally:
        DECLARED.clear()
        DECLARED.update(declared)
        exceptions.INTERNAL, exceptions.LIBRARY = kinds[0], kinds[1]
        exceptions.CAUGHT.clear()
        exceptions.CAUGHT.update(kinds[2])
        exceptions.REFUSAL[:] = kinds[3]
        runner.AFTER_TEST[:] = kinds[4]
        vars(internal).clear()
        vars(internal).update(kinds[5])
        for stream, saved in outputs:
            vars(stream).clear()
            vars(stream).update(saved)


# --- C++ stdlib state fixture ---


def _mappings() -> list[dict[Any, Any]]:
    return [
        containers.NUMBERS,
        containers.TYPE_ALIASES,
        containers.PYTHON_TYPES,
        containers.TEMPLATES,
        containers._OPAQUE,
        stdlib._KINDS,
        streams.FORMATTERS,
        vectorvalue._KINDS,
        vectorassign._LAYOUTS,
        vectorassign._CAPACITIES,
        istreams.KINDS,
        istreams.PATTERNS,
        objects.DTYPES,
        printf.BITS,
        printf.CONVERTERS,
        units.DURATIONS,
    ]


def _restore_mapping(target: dict[Any, Any], saved: dict[Any, Any]) -> None:
    target.clear()
    target.update(saved)


def _restore_mappings(mappings: list[tuple[dict[Any, Any], dict[Any, Any]]]) -> None:
    for target, saved in mappings:
        _restore_mapping(target, saved)


@contextmanager
def _preserved_state() -> Iterator[None]:
    # Factory caches and provenance registries must describe the same concrete classes.
    mappings = [(target, dict(target)) for target in _mappings()]
    caches = [
        (template, template._made, dict(template._made))
        for template in containers.TEMPLATES.values()
    ]
    resolver = containers.TYPE_RESOLVER
    constructor = cmath.VECTOR_RESULT
    outputs = [
        (stream, dict(vars(stream))) for stream in (streams.cout, streams.cerr, streams.clog)
    ]
    random_state = np.random.get_state()
    try:
        yield
    finally:
        _restore_mappings(mappings)
        for template, cached, saved in caches:
            template._made = cached
            _restore_mapping(cached, saved)
        containers.set_type_resolver(resolver)
        cmath.set_vector_result(constructor)
        for stream, saved in outputs:
            _restore_mapping(vars(stream), saved)
        np.random.set_state(random_state)


@pytest.fixture(autouse=True)
def _cppstd_state_restored() -> Iterator[None]:
    with _preserved_state():
        yield


@pytest.fixture
def cppstd_state_context() -> Callable[[], AbstractContextManager[None]]:
    """Exercise restoration through the same context the autouse fixture uses."""
    return _preserved_state
