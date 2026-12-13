"""Conversion and destruction at the Python boundary of translated C++ functions."""

import copy

import pytest

from pycxx import translate
from pycxx.std.objects import array
from pycxx.std.stdlib import complex_type


def test_implicit_integral_vectors_check_every_element_before_construction() -> None:
    space = {}
    exec(
        str(
            translate(
                """
        #include <vector>
        int size(const std::vector<int>& v) { return v.size(); }
        int head(std::vector<int> v) { return v[0]; }
    """,
                "v.cpp",
            )
        ),
        space,
    )
    assert space["size"](range(4)) == 4
    assert space["head"]((5, 6)) == 5
    with pytest.raises(TypeError):
        space["size"]([1, 2.5])
    with pytest.raises(OverflowError):
        space["head"]([1 << 40])


def test_a_copy_calls_the_declared_constructor_and_owns_its_storage() -> None:
    space = {}
    exec(
        str(
            translate(
                """
        struct Item {
            int n;
            Item(int x) : n(x) {}
            Item(const Item &x) : n(x.n + 1) {}
        };
    """,
                "copy.cpp",
            )
        ),
        space,
    )
    item = space["Item"](4)
    assert item.__python_owns__
    item.__python_owns__ = False
    other = copy.deepcopy(item)
    assert not item.__python_owns__ and other.__python_owns__ and other.n == 5
    assert array("Item", (1, 2), [[item, other]], space["Item"]) == [[item, other]]


def test_complex_integer_components_keep_their_declared_width() -> None:
    z = complex_type("int")(2, 3)
    assert complex(z * z) == -5 + 12j


def test_explicit_overloads_bind_the_receiver_and_keep_pointer_depth() -> None:
    space = {}
    exec(
        str(
            translate(
                """
        struct A {};
        struct B {};
        struct Lookup {
            int get(A *p) {return 1;}
            int get(B *p) {return 2;}
        };
    """,
                "overload.cpp",
            )
        ),
        space,
    )
    cls = space["Lookup"]
    obj = cls()
    assert cls.get.__overload__("A *")(obj, space["A"]()) == 1
    assert obj.__dispatch__("get", "B*")(space["B"]()) == 2
    with pytest.raises(TypeError):
        obj.__dispatch__("get", 1)
    with pytest.raises(LookupError):
        obj.get.__overload__("A**")


def test_receiver_qualification_distinguishes_otherwise_identical_overloads() -> None:
    space = {}
    source = """
        struct Reader {
            int get(int) const;
            int get(int);
            int get(int, int) const;
        };
        int Reader::get(int x) const {return x;}
        int Reader::get(int x) {return x + 1;}
        int Reader::get(int x, int y) const {return x + y;}
    """
    exec(str(translate(source, "const.cpp")), space)
    reader = space["Reader"]()
    assert reader.get(1) == 2
    assert reader.get.__overload__("int", True)(1) == 1
    assert reader.get.__overload__(":any:", True)(2, 4) == 6
    assert reader.get.__overload__(":any:", False)(2) == 3


def test_list_backed_vectors_keep_the_original_reference_when_already_converted() -> None:
    from pycxx.std.objects import Overloaded

    class Vector(list):
        pass

    value = Vector([2, 3])
    assert Overloaded.vector(Vector, value) is value
    assert Overloaded.vector(Vector, (2, 3)) == value
