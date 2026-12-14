"""The native C++ object has a real vtable and distinct addresses for its subobjects."""

import shutil

import pytest

from pycxx.native import Session, pointer

pytest.importorskip("clang.cindex")
pytestmark = pytest.mark.skipif(not shutil.which("clang++"), reason="requires clang++")


def test_two_native_interfaces_adjust_their_base_pointers_before_dispatch() -> None:
    session = Session()
    session.declare("""
    struct A {
        explicit A(int x) : first(x) {}
        virtual int read() const = 0;
        virtual ~A() = default;
        int first;
    };
    struct B {
        B(int y, int z) : second(y + z) {}
        virtual int read() const = 0;
        virtual int scale(int) = 0;
        virtual ~B() = default;
        int second;
    };
    int via_left(const A& a) {return a.read();}
    int via_right(B *b) {return b->scale(b->read());}
    B *sibling(A *a) {return dynamic_cast<B *>(a);}
    """)
    ns = session.gbl

    class Both(ns.A, ns.B):
        def read(self):
            return self.first + self.second

        def scale(self, n):
            return 2 * n

    obj = Both((3,), (4, 5))
    assert ns.via_left(obj) == 12 and ns.via_right(pointer(obj)) == 24
    right = ns.sibling(pointer(obj))
    assert right.address != obj.address
    right.contents.second = 7
    assert ns.via_left(obj) == 10 and ns.via_right(right) == 20
    assert session.sizeof(obj.cpp_type) >= session.sizeof("A")


def test_mixed_sessions_cannot_become_a_single_native_type() -> None:
    one, two = Session(), Session()
    one.declare("struct A {};")
    two.declare("struct B {};")
    with pytest.raises(TypeError, match="sessions"):

        class Impossible(one.gbl.A, two.gbl.B):
            pass


def test_virtual_arguments_and_returns_survive_dictionary_compilation(tmp_path) -> None:
    from pycxx.native import Dictionary

    session = Session()
    item = session.declare(r"""
    #include <string>
    #include <vector>
    struct Record { int sum; };
    struct Visitor {
        virtual std::vector<int> read(const std::string&,const Record&,int&) const = 0;
        virtual std::string fmt(std::vector<int>, const int&) = 0;
        virtual ~Visitor() = default;
    };
    std::string run(Visitor &v) {
        int n = 1;
        auto data = v.read(std::string("a\0b", 3), Record{5}, n);
        return v.fmt(data, n);
    }
    """)

    def check(ns):
        class Reader(ns.Visitor):
            def read(self, label, record, n):
                assert label == "a\0b"
                self.saved = record
                n.value += 8
                return [record.sum, 7]

            def fmt(self, data, count):
                assert data == [5, 7] and count == 9
                return "é\0β"

        impl = Reader()
        assert ns.run(impl) == "é\0β"
        with pytest.raises(ReferenceError, match="expired"):
            _ = impl.saved.sum

        class Failing(Reader):
            def read(self, *args):
                return [object()]

        with pytest.raises(TypeError, match="STL element"):
            ns.run(Failing())

    check(session.gbl)
    path = session.compile_dictionary(item, tmp_path / "visitor.so")
    new = Session(compiler="missing-compiler")
    new.register(Dictionary.from_library(path))
    check(new.gbl)


def test_later_declarations_reuse_types_and_extend_the_reflected_overload_set(tmp_path) -> None:
    from pycxx.native import Dictionary

    session = Session()
    session.declare(
        """
        namespace series {
            template<class T> struct Point { T x; };
            int score(int i) {return i+1;}
        }
    """,
        flags=("-DSCALE=3",),
    )
    ns = session.gbl.series
    score = ns.score
    point = ns.Point[int](7)
    assert score(4) == 5
    with pytest.raises(SyntaxError):
        session.declare("namespace series { int unfinished(")
    with pytest.raises(ValueError, match="flags"):
        session.declare("int x;", flags=("-DSCALE=1",))
    assert len(session.describe("series::score")) == 1
    latest = session.declare("""
        namespace series {
            template<class T> requires (sizeof(T) >= 4)
            int scaled(Point<T> p) {return p.x * SCALE;}
            double score(double d) {return d*2;}
        }
    """)
    assert ns.scaled(point) == 21 and score(2.25) == 4.5
    assert len(session.describe("series::score")) == 2
    path = session.compile_dictionary(latest, tmp_path / "series.so")
    new = Session(compiler="missing-compiler")
    new.register(Dictionary.from_library(path))
    assert new.gbl.series.score(4) == 5
    assert new.gbl.series.score(1.25) == 2.5
    assert new.gbl.series.scaled(new.gbl.series.Point[int](8)) == 24
