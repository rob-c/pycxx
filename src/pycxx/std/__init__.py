"""C++'s standard library behaviours, in Python, without a compiler or an interpreter.

A C++ program that a translator has turned into Python does not stop needing what
`<vector>`, `<string>`, `<iostream>`, `<cstdio>` and `<cmath>` gave it: a `std::vector` that
copies by value, a `T&` that writes through to what it refers to, an `ostringstream` that
formats the way `printf` does, a `std::filesystem` that lists a directory, a `cell` whose
address a closure can capture. This package is those behaviours, one module per header, with
NumPy underneath where the C++ is arithmetic and Python objects where it is not.

    >>> from pycxx.std.containers import std
    >>> v = std.vector["int"]([1, 2, 3])   # std::vector<int> v{1, 2, 3};
    >>> w = std.vector["int"](v)           # a copy, as C++'s copy constructor makes one
    >>> w.push_back(4)
    >>> len(v), len(w)
    (3, 4)

It is deliberately ignorant of ROOT: no `T` names, no interpreter, no dialect. A translator
that emits `pycxx.std.containers.Vector` for `std::vector` brings its own library knowledge.

The modules:

| header | module | what it is |
|---|---|---|
| `<vector>`, `<map>`, `<set>`, `<deque>`, `<list>` | `containers` | containers, value semantics |
| `<string>` | `strings` | `std::string`'s methods on Python `str` |
| `<iostream>`, `<sstream>` | `istreams`, `streams` | formatted input and output, over a buffer |
| `<cstdio>` | `cstdio`, `printf`, `cformat` | `printf`/`fprintf`/`snprintf` to the C rules |
| `<cmath>`, `<cstdlib>` | `cmath`, `stdlib`, `arith` | maths and integer arithmetic, C's way |
| `<filesystem>`, `<unistd.h>` | `filesystem`, `unistd` | paths, directories, process's file calls |
| `<chrono>`, `<thread>` | `chrono`, `threads` | clocks and durations |
| `<bitset>`, `<array>`, `<span>` | `bitset`, `span`, `buffers` | fixed-size things, memory views |
| `<type_traits>` | `typenames` | what a type is, and what it can be built from |
| — | `cells`, `references`, `valuecopy`, `objects` | the value model: addresses, copies |
| — | `units`, `random` | the C++ units of the standard, and its engines |
"""

from __future__ import annotations

from . import (
    arith as arith,
)
from . import (
    bitset as bitset,
)
from . import (
    buffers as buffers,
)
from . import (
    cells as cells,
)
from . import (
    cformat as cformat,
)
from . import (
    chrono as chrono,
)
from . import (
    cmath as cmath,
)
from . import (
    containers as containers,
)
from . import (
    cstdio as cstdio,
)
from . import (
    filesystem as filesystem,
)
from . import (
    istreams as istreams,
)
from . import (
    objects as objects,
)
from . import (
    printf as printf,
)
from . import (
    random as random,
)
from . import (
    references as references,
)
from . import (
    span as span,
)
from . import (
    stdlib as stdlib,
)
from . import (
    streams as streams,
)
from . import (
    strings as strings,
)
from . import (
    threads as threads,
)
from . import (
    typenames as typenames,
)
from . import (
    unistd as unistd,
)
from . import (
    units as units,
)
from . import (
    valuecopy as valuecopy,
)
from . import (
    vectorassign as vectorassign,
)
from . import (
    vectorvalue as vectorvalue,
)

__all__ = [
    "arith",
    "bitset",
    "buffers",
    "cells",
    "cformat",
    "chrono",
    "cmath",
    "containers",
    "cstdio",
    "filesystem",
    "istreams",
    "objects",
    "printf",
    "random",
    "references",
    "span",
    "stdlib",
    "streams",
    "strings",
    "threads",
    "typenames",
    "unistd",
    "units",
    "valuecopy",
    "vectorassign",
    "vectorvalue",
]
