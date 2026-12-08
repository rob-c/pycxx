# PyCXX

A C++ front end that emits Python and runs it: no compiler, no interpreter, no C++ toolchain.
Programs, macros and GoogleTest cases are translated to Python that reads like the C++ it came
from, with the semantics Python lacks added where they matter — integer division, `printf`,
`cout` formatting, cells for variables whose address is taken.

```python
import pycxx

print(pycxx.translate('int main() { return 7 / 2; }'))
# Translated from <macro> by pycxx. ...
# def main():
#     return 7 // 2

pycxx.run_source('int main() { return 7 / 2; }', 'a.cxx')   # 3, as C++ divides
pycxx.run_line('2 + 3')                                     # 5
```

A macro that uses the standard library runs too — `std::vector`, `std::string`, `std::cout` and
`printf` come from [`pycppstd`](../pycppstd), the standard library in Python that this emits.

```python
pycxx.run_source('#include <vector>\nint f() { std::vector<int> v{1, 2}; return v.size(); }',
                 'f.cxx')                                   # 2
```

## What it refuses, and how

What cannot be translated into Python that does the same thing is refused **by name, at the C++
line**, with a `Refusal` — never guessed:
`pycxx.errors.Refusal: 'union' at t.cxx:4 is not something this translator turns into Python`.
A translated program that fails while running raises `MacroError`, carrying the C++ line through
the translation's source map, so a traceback still points into the `.cxx`.

## A library on top of it

This package is deliberately ignorant of any library past the standard one. A library's dialect —
its typedefs, its headers' macros, the classes a program names without declaring and the
namespace they come from at run time — is a `Dialect` passed to `translate`/`run_program`, or
installed for a block with `using(dialect)`. Plain C++ is `CXX`, the default.

```python
from pycxx import Dialect, Prelude, using, translate

lab = Dialect(typedefs={"real_t": "double"},
              preludes={"lab/lab.h": Prelude("#define LAB_VERSION 3\n", "LAB_VERSION")})
with using(lab):
    translate('#include <lab/lab.h>\nreal_t f() { return LAB_VERSION; }')
```

## GoogleTest

`#include <gtest/gtest.h>` works with no library at all: `TEST`, `TEST_F`, `TEST_P`,
`TYPED_TEST` and the `EXPECT_*`/`ASSERT_*` families are macros the translator already reads, and
`run_program` runs the tests as `gtest_main` would, exiting non-zero on a failure. A host can add
its own checks through `pycxx.runtime.gtest.provide`.

## Install

```bash
pip install ./pycxx            # pycppstd comes with it
cd pycxx && python -m pytest   # 190 tests, no ROOT and no compiler
```

## Licence

GPL-3.0-or-later.
