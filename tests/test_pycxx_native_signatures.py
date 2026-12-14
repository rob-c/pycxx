"""A callback or an exception crosses a C++ ownership boundary only for the active call."""

import shutil

import pytest

from pycxx.native import Dictionary, NativeError, Session

pytest.importorskip("clang.cindex")
pytestmark = pytest.mark.skipif(not shutil.which("clang++"), reason="requires clang++")


def test_dynamic_exception_types_survive_compiled_dispatch(tmp_path) -> None:
    session = Session()
    api = session.declare("""
        #include <stdexcept>
        namespace reader {
            struct Failure: std::runtime_error { using std::runtime_error::runtime_error; };
            struct Missing: Failure { using Failure::Failure; };
            int read(int i) {
                if (i < 0) throw Missing("missing");
                if (!i) throw 42;
                return i;
            }
        }
    """)

    def check(client):
        read = client.gbl.reader.read
        with pytest.raises(client.exception_type("reader::Failure")) as exc:
            read(-1)
        assert isinstance(exc.value, client.exception_type("reader::Missing"))
        assert exc.value.cpp_type == "reader::Missing" and exc.value.what() == "missing"
        with pytest.raises(NativeError) as number:
            read(0)
        assert number.value.cpp_type == "int"
        assert read(7) == 7

    check(session)
    binary = session.compile_dictionary(api, tmp_path / "failures.so")
    other = Session(compiler="missing-compiler")
    other.register(Dictionary.from_library(binary))
    check(other)


def test_pending_mutations_and_pointer_aliases_survive_virtual_dispatch(tmp_path) -> None:
    session = Session()
    item = session.declare("""
    #include <string>
    #include <vector>
    #include <map>
    struct Sample {int n;};
    struct Transform {
        virtual Sample *select(Sample *, int *, int &) = 0;
        virtual Sample &edit(Sample &, std::vector<int>&, std::string&) = 0;
        virtual Sample copy(const Sample *, std::map<std::string,int>&) = 0;
        virtual ~Transform() = default;
    };
    int run(Transform &t) {
        Sample s{7};
        int n = 2;
        if (t.select(nullptr, nullptr, n)) return -1;
        if (t.select(&s, &n, n) != &s || n != 5) return -2;
        std::string key{"old"};
        std::vector<int> v{1};
        if (&t.edit(s, v, key) != &s || key != "new" || v.size() != 2) return -3;
        std::map<std::string,int> m;
        auto copy = t.copy(&s, m);
        return copy.n + v.at(1) + m.at(key);
    }
    """)

    def check(ns):
        class Impl(ns.Transform):
            def select(self, sample, ptr, alias):
                if sample is None:
                    assert ptr is None
                    return None
                assert ptr is alias
                ptr.value += 3
                self.saved = sample
                return sample

            def edit(self, sample, values, text):
                values.append(9)
                text.value = "new"
                return sample

            def copy(self, sample, mapping):
                mapping["new"] = sample.n
                return ns.Sample(12)

        impl = Impl()
        assert ns.run(impl) == 28
        with pytest.raises(ReferenceError, match="expired"):
            _ = impl.saved.n

        class Broken(Impl):
            def edit(self, *args):
                return None

        with pytest.raises(TypeError, match="Sample"):
            ns.run(Broken())

    check(session.gbl)
    binary = session.compile_dictionary(item, tmp_path / "mutable.so")
    other = Session(compiler="missing-compiler")
    other.register(Dictionary.from_library(binary))
    check(other.gbl)


def test_std_function_marshals_nested_arguments_and_expires_when_cpp_keeps_a_copy() -> None:
    session = Session()
    session.declare("""
    #include <functional>
    #include <map>
    #include <vector>
    #include <string>
    using Transform = std::function<int(int)>;
    int twice(Transform fn, int n) {return fn(fn(n));}
    struct Saved {
        Transform fn;
        int call() {return fn(7);}
    };
    Saved save(Transform fn) {return {fn};}
    std::string render(const std::function<std::string(
        const std::map<int,std::vector<int>>&, int&)> &fn) {
        int n = 3;
        auto label = fn({{2,{5,6}}}, n);
        return label + std::to_string(n);
    }
    """)
    ns = session.gbl
    assert ns.twice(lambda i: i * 2, 4) == 16
    assert ns.twice(lambda i: i + 2, 4) == 8

    def broken(i):
        raise ValueError(f"bad input {i}")

    with pytest.raises(ValueError, match="bad input 3"):
        ns.twice(broken, 3)

    def label(mapping, n):
        n.value += sum(mapping[2])
        return "value="

    assert ns.render(label) == "value=14"
    saved = ns.save(lambda i: i + 1)
    with pytest.raises(NativeError, match="original active call"):
        saved.call()


def test_string_and_nullable_overloads_preserve_binary_text_and_missing_values() -> None:
    session = Session()
    session.declare("""
    #include <optional>
    #include <vector>
    #include <string>
    int length(int) { return -1; }
    int length(const std::string& s) {return int(s.size());}
    std::optional<int> maybe(std::optional<int> x) {return x;}
    std::vector<std::optional<int>> echo(std::vector<std::optional<int>> x) {return x;}
    """)
    ns = session.gbl
    measure = ns.length.__overload__("const std::string &")
    assert measure("a\0b") == 3
    assert ns.maybe(None) is None
    assert ns.maybe(0) == 0
    assert ns.echo([8, None, -3]) == [8, None, -3]
