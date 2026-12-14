# PyCXX

PyCXX translates C++ into Python and runs it without a C++ toolchain.
An optional native interface can call existing C++ libraries using Clang.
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
`printf` come from `pycxx.std`, the standard library in Python that this emits.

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
pip install ./pycxx
cd pycxx && python -m pytest
```

## Reflection and native libraries

For compiler-free introspection, parse a translation unit and look up its declarations.
The size can be unknown for a dependent type or one supplied by the host.

```python
from pycxx.describe import described, program_of

program = program_of("struct Point { double x, y; double norm() const; };", "point.hpp")
point = described(program, "Point")
print(point.size, [method.signature for method in point.methods])
```

For native execution on Linux or macOS, install a C++20-capable `clang++` and the
optional bindings for generating dictionaries.

```bash
pip install "pycxx[native] @ git+https://github.com/rob-c/pycxx@v2.7.0"
```

A session holds an independent symbol table. The compiler selects overloads,
checks constraints, instantiates templates and adjusts base pointers.

```python
from pycxx.native import Session, pointer

session = Session()
session.declare("""
namespace lab {
    template<class T, int N> struct Sample {
        T x;
        T scaled() const { return x * N; }
    };
    int read(const Sample<int, 3> *p) { return p ? p->scaled() : 0; }
}
""")
lab = session.gbl.lab
sample = lab.Sample[int, 3](7)
assert lab.read(pointer(sample)) == 21
assert lab.read(None) == 0
print(dir(lab), session.describe("lab::Sample"))
```

To expose an existing shared library, use `session.include("api.hpp", "libapi.so")`
or distribute an index alongside the matching header and binary.

```python
from pycxx.native import Dictionary, Session

index = Dictionary.generate("api.hpp", "libapi.so", flags=("-I/opt/lab/include",))
index.write("api.json")
client = Session()
client.register("api.json")
print(client.describe("lab::fit"))
result = client.gbl.lab.fit(3.5)
```

Reading an index requires neither libclang nor an active library. Registration
indexes declarations written in the named header. The first call for each C++
expression and combination of argument types compiles a small shared object and
loads it into the process. Subsequent calls reuse it. Each adapter is a separate
translation unit. Put shared mutable state in the library. Regenerate the index
when headers, dependencies, compiler options or binaries change. The direct
header is checked against its digest when building an adapter.

Only use trusted source, flags, dictionaries and libraries. Native code executes
with the Python process's privileges. Match the library's ABI and toolchain.
Pass Python integers, floats and booleans for values, `ctypes` scalars for mutable
references, and writable contiguous native NumPy arrays or `ctypes` pointers for
numeric buffers. Pass a class instance as a reference or use `pointer(instance)`.
Borrowed pointers keep their Python owners alive. The caller must still keep
storage alive for as long as C++ retains it and respect C++ invalidation rules.
Functions returning class instances by value transfer ownership to Python.
An index is PyCXX metadata and does not replace third-party serialisation dictionaries.

### Python overrides and native reflection

With the optional native toolchain, Python can derive from a C++ class. A call
through a C++ base reference uses the Python override. A qualified call through
Python's `super()` reaches the C++ implementation.

```python
from pycxx.native import Session

client = Session()
api = client.declare("""
#include <vector>
namespace samples {
    struct Weight {
        virtual ~Weight() = default;
        virtual double apply(double x) const { return x; }
    };
    std::vector<double> run(const Weight& w, std::vector<double> data) {
        for (double& x : data) x = w.apply(x);
        return data;
    }
}
""")
samples = client.gbl.samples

class Doubled(samples.Weight):
    def apply(self, x):
        return 2 * super().apply(x)

assert samples.run(Doubled(), [1, 2.5]) == [2.0, 5.0]
assert client.evaluate("samples::Weight{}.apply(4)") == 4.0
print(client.describe("samples::Weight::apply"))
```

Python subclasses can implement several C++ bases from the same dictionary.
For a class declared as `class Combined(api.Left, api.Right)`, pass one tuple of
constructor arguments per base, for example `Combined((3,), (4, 5))`. With
ordinary arguments the first base receives them and the others use their
default constructors. C++ adjusts the base pointers during virtual dispatch.

Synchronous overrides accept numeric references and pointers, class references
and pointers, strings and STL containers. Null pointers arrive as `None`.
Mutable numeric arguments and `std::string&` expose `.value`, and a mutable
vector or map can be edited in place. Changes are copied back on success.
Treat a numeric pointer as pointing to one element. A class argument is borrowed
for the callback only. An override may return a class object by value, reference
or pointer. The native type and const qualification must match. Keep objects alive
for as long as C++ retains their addresses. Final and `noexcept` methods cannot
be overridden.

Python callables also bind to synchronous `std::function` parameters. The adapter
rejects calls on another thread or after the enclosing call returns. Choose the
overload first if several function signatures are viable. A translated functor
with `operator()` can bind to a compatible callable parameter. Converting it to
a raw C function pointer requires an explicit adapter.

```python
client.declare("""
#include <functional>
int twice(std::function<int(int)> f, int n) { return f(f(n)); }
""")
assert client.gbl.twice(lambda i: i + 3, 7) == 13
```

Python exceptions raised in callbacks propagate to the Python caller. Native
C++ exceptions derive from `pycxx.native.NativeError` and carry `cpp_type` and
`what()`. Use `except client.exception_type("analysis::Failure")` to catch that
type or a registered subclass. Translated overloads keep the original exception
when it is unambiguous. Mixed conversion and execution failures retain the
exception as the `TypeError` cause. Dispatch does not retry a failing body.
An explicit `std::string` parameter preserves embedded nulls. Empty
`std::optional` values map to `None`, including inside containers.

Successive `client.declare()` calls extend one C++ header, so later declarations
can reuse earlier types, templates and overloads. Compiler flags stay fixed.
A syntax error leaves the previous declarations available. Keep shared mutable
state in a linked library because separate call adapters compile independently.
To distribute all the calls, pass the latest dictionary to `compile_dictionary`.

The compiler resolves overloaded operators and ordinary calls. Use
`obj.method.__overload__("int", True)` to select a const overload by its
canonical parameter types. The translated path also supports
`obj.__dispatch__("method", "int")`. Native sequences, sets, pairs, tuples
and maps convert by value, including nested numeric and string elements.
Choose the overload explicitly when the element type of an empty container
would otherwise be ambiguous. Read a polymorphic reference's dynamic type with
`client.dynamic_type(obj)`. A failed `client.dynamic_cast(samples.Weight, obj)`
returns a typed null pointer.

### Clang header modules

Use `api = client.import_module("Lab.pcm")` for a trusted named Clang header
module. The compiler identifies the module, libclang reads its saved declarations
and generated call sites import the module. Pass the implementation library as
the second argument when the module declares out-of-line functions. The module,
its imported dependencies, target, language options, compiler and libclang must
be compatible. Rebuild incompatible modules from their headers. This interface
does not start Cling or load ROOT streamers.

### Distributing compiled calls

After exercising the required calls, run
`client.compile_dictionary(api, "samples.so")` in the example above. This
bundles the declaration index and compiled adapters for those argument types.
In another process, use the same Python subclass definition with the new
session's symbols.

```python
from pycxx.native import Dictionary, Session

client = Session()
client.register(Dictionary.from_library("samples.so"))
samples = client.gbl.samples
print(client.describe("samples::Weight"))
```

Only open trusted binaries. Use a matching platform, C++ ABI and PyCXX bridge
version. An existing adapter can run without the header or a compiler. New
signatures still need the original header and toolchain. Distribute linked
libraries alongside the binary. The PyCXX entry point is `pycxx_dictionary_v1`.
Clang header modules use the separate import interface above.

## Licence

GPL-3.0-or-later.
