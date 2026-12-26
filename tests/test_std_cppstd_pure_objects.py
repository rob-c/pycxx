"""Generic arrays, overloads and algorithms work through their direct standard APIs."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from pycxx.std import cells, objects


def test_numeric_arrays_pad_rows_and_copy_raw_values_into_independent_storage() -> None:
    values = objects.array("short", (2, 3), [[1, 2], [3]])
    assert values.dtype == np.int16
    assert values.tolist() == [[1, 2, 0], [3, 0, 0]]
    copied = objects.value_copy(values)
    values[0, 0] = 9
    assert copied.tolist() == [[1, 2, 0], [3, 0, 0]]
    assert not np.shares_memory(values, copied)


def test_object_arrays_construct_each_element_and_convert_explicit_initializers() -> None:
    def make(value=""):
        return SimpleNamespace(value=value)

    made = objects.array("Object", 2, ["a"], make)
    assert [item.value for item in made] == ["a", ""] and made[0] is not made[1]
    nested = objects.array("Object", (2, 2), make=make)
    nested[0][0].value = "changed"
    assert [[item.value for item in row] for row in nested] == [["changed", ""], ["", ""]]


def test_overload_sets_select_types_check_arity_and_bind_instance_methods() -> None:
    overload = objects.Overloaded(
        "value",
        (lambda value: "int", 1, 1, (int,), (None,)),
        (lambda value: "other", 1, 1, (None,), (None,)),
    )
    assert overload(3) == "int" and overload("x") == "other"
    with pytest.raises(TypeError, match="no overload of value takes 0 arguments"):
        overload()

    class Holder:
        offset = 4
        value = objects.Overloaded(
            "value", (lambda self, value: self.offset + value, 2, 2, (None, int), (None, None))
        )

    assert Holder().value(3) == 7 and Holder.value is vars(Holder)["value"]


def test_an_overload_set_prefers_the_candidate_whose_declared_type_is_the_argument_s() -> None:
    """C++ ranks an exact match over a conversion, and every object parameter accepts every
    object - so a ``Print(const Values &)``, a ``Print(const std::vector<Values> &)`` and a
    ``Print(const std::vector<int> &)`` all *fit* a vector, and only the declared type says
    which one the program meant."""
    print_out = objects.Overloaded(
        "Print",
        (lambda one: "a value", 1, 1, (objects.AN_OBJECT,), (Values.__name__,)),
        (lambda one: "int rows", 1, 1, (objects.AN_OBJECT,), (IntRow.__cpp_name__,)),
        (lambda one: "value rows", 1, 1, (objects.AN_OBJECT,), (Row.__cpp_name__,)),
    )

    assert print_out(Values()) == "a value"
    assert print_out(IntRow()) == "int rows"
    assert print_out(Row()) == "value rows"


def test_an_overload_matches_a_typedef_name_the_class_is_known_by() -> None:
    """``TMatrixD`` is how the source spells a ``TMatrixT<double>``; the class names the
    typedef it also answers to so an exact overload matches under either spelling."""

    class Matrix:
        __cpp_name__ = "Matrix<double>"
        __cpp_aliases__ = ("MatrixD",)

    class FloatMatrix(Matrix):
        __cpp_name__ = "Matrix<float>"
        __cpp_aliases__ = ("MatrixF",)

    def one(wanted: str) -> Any:
        return (lambda value: wanted, 1, 1, (objects.AN_OBJECT,), (wanted,))

    chosen = objects.Overloaded("compare", one("MatrixF"), one("MatrixD"))
    assert chosen(Matrix()) == "MatrixD"
    assert chosen(FloatMatrix()) == "MatrixF"


def test_an_overload_set_asks_the_argument_that_is_an_address_before_the_number() -> None:
    """``a(0, &i)`` fits ``a(int, int)`` and ``a(int *, int *)`` alike - a ``0`` is C++'s null
    pointer constant as well as an ``int`` - and only ``&i`` says which call it is, since an
    ``int *`` does not convert to an ``int``. ROOT's plain ``TheClass::a`` answers 4 for that
    call and 1 for ``a(-1, 3)``, so the address is the argument a set is narrowed by first."""

    def of_int(one: Any, two: Any) -> int:
        return 1

    def of_pointer(one: Any, two: Any) -> int:
        return 4

    a = objects.Overloaded(
        "a",
        (of_int, 2, 2, (objects.INTEGRAL, objects.INTEGRAL), (None, None)),
        (of_pointer, 2, 2, (None, None), (None, None)),
        signatures=(("int,int", False), ("int*,int*", False)),
    )
    assert (a(0, cells.Cell(0, "int")), a(-1, 3)) == (4, 1)


def test_an_overload_set_prefers_the_pointer_parameter_that_keeps_its_constness() -> None:
    """``g((MyClass4 *)0)`` fits ``g(MyClass4 *)`` and ``g(const MyClass4 *)`` both, and C++
    calls the plain one: qualifying a pointer is a conversion, so only a parameter that already
    *is* ``MyClass4 *`` is an exact match. ``roottest/cling/const/runConst.C`` prints
    ``with const MyClass4*`` and then ``with MyClass4*``, and a ``str`` argument - spelled
    ``char *`` - still reaches its ``const char *`` parameter, no overload spelling it otherwise.
    """

    def keeping_const(one: Any) -> str:
        return "with const MyClass4*"

    def plain(one: Any) -> str:
        return "with MyClass4*"

    g = objects.Overloaded(
        "g",
        (keeping_const, 1, 1, (objects.AN_OBJECT,), ("MyClass4",)),
        (plain, 1, 1, (objects.AN_OBJECT,), ("MyClass4",)),
        signatures=(("const MyClass4*", False), ("MyClass4*", False)),
    )
    assert (g(objects.null_of("MyClass4")), g(objects.null_of("const MyClass4"))) == (
        "with MyClass4*",
        "with const MyClass4*",
    )

    takes_text = objects.Overloaded(
        "takes",
        (lambda one: "text", 1, 1, (str,), (None,)),
        signatures=(("const char*", False),),
    )
    assert takes_text("a") == "text"


def test_an_overload_set_reads_a_function_template_s_argument_as_its_shape() -> None:
    """``Print(const std::map<key,value> &)`` is emitted with its template's own parameter
    names, so no argument's type can equal it - the head and the number of arguments are what
    C++ deduces, and what decides the call."""
    counted = objects.Overloaded(
        "Print",
        (lambda one: "a value", 1, 1, (objects.AN_OBJECT,), (Values.__name__,)),
        (lambda one: "a map", 1, 1, (objects.AN_OBJECT,), ("map<key,value>",)),
    )

    assert counted(Counted()) == "a map"


def test_an_overload_set_falls_back_to_the_first_candidate_that_fits() -> None:
    """A parameter whose declared type the translation could not name is no barrier and no
    promise, so nothing can be exact and the order the functions were written in decides -
    which is the behaviour every program without such a name already had."""
    unnamed = objects.Overloaded(
        "f",
        (lambda one: "first", 1, 1, (objects.AN_OBJECT,), (None,)),
        (lambda one: "second", 1, 1, (objects.AN_OBJECT,), (None,)),
    )

    assert unnamed(Unnamed()) == "first"
    assert objects.cpp_name_of(3) == ""  # a number names no C++ type of its own


class Values:
    """A class a translation declared: its own name is the type it says it is."""


class IntRow:
    """``std::vector<int>``, which names its element type and no ``std::``."""

    __cpp_name__ = "vector<int>"


class Row:
    """``std::vector<Values>``."""

    __cpp_name__ = "vector<Values>"


class Counted:
    """``std::map<string,int>``, which a template parameter's own spelling cannot equal."""

    __cpp_name__ = "map<string,int>"


class Unnamed:
    """A value whose class names no C++ type at all."""


def test_range_algorithms_change_only_the_requested_range_and_keep_value_pairs() -> None:
    values = [3, 1, 2, 9]
    objects.sort_range(values, 0, 3, lambda left, right: left > right)
    assert values == [3, 2, 1, 9]
    objects.reverse_range(values, 1, None)
    assert values == [3, 9, 1, 2]
    assert list(objects.iterate({"key": 7})) == [objects.Pair("key", 7)]
    assert tuple(objects.Pair(1, 2)) == (1, 2)
    assert objects.Pair(1, 2) < objects.Pair(2, 1)


def test_generic_stores_and_increments_preserve_return_values_and_original_references() -> None:
    value = cells.Cell(3, "int")
    assert objects.preinc(value, 2) == 5 and objects.postinc(value, -1) == 5
    assert value.value == 4
    items = [0]
    assert objects.set_item(items, 0, 8) == 8 and items == [8]
    assert objects.set_attr(value, "value", 6) == 6 and value.value == 6
    assert objects.dynamic_cast(list, items) is items
    assert objects.dynamic_cast(dict, items) is None
    assert objects.pointee(value, "get") is value
    assert objects.pointee(SimpleNamespace(get=lambda: value), "get") is value


def test_a_record_a_library_hands_back_is_no_pointer_to_ask_for_get() -> None:
    """``GetPtr<void>()`` answers a record, which here is a ``dict``: its own ``get`` takes a
    key and a default, and the C++ ``p.get()`` of a record is the record itself."""
    assert objects.pointee({"a": 1}, "get") == {"a": 1}
    assert objects.pointee([1, 2], "get") == [1, 2]
    assert objects.pointee(SimpleNamespace(get=lambda: "held"), "get") == "held"


def test_the_address_of_a_number_is_an_array_of_that_one_number_to_numpy() -> None:
    held = SimpleNamespace(x=2.5)
    for address in (cells.Cell(2.5, "double"), cells.AttrRef(held, "x")):
        read = np.asarray(address)
        assert (read.tolist(), read.dtype) == ([2.5], np.float64)
        read[0] = 9.0  # a copy: the variable is not written through it
        assert address.value == 2.5
        assert np.asarray(address, dtype=np.int32).tolist() == [2]


def test_the_address_of_an_array_is_an_array_of_one_thing_and_not_the_array() -> None:
    row = np.arange(3.0)
    held = np.asarray(cells.Cell(row))
    assert held.shape == (1,) and held[0] is row
    assert np.asarray(cells.Cell("4.5"), dtype=float).tolist() == [4.5]


def test_an_address_is_never_shared_with_an_array() -> None:
    with pytest.raises(ValueError, match="copied into an array, never shared"):
        cells.Cell(1.0).__array__(copy=False)


def test_thrown_exceptions_preserve_the_original_value_and_exception_identity() -> None:
    exception = objects.CppException("failure")
    assert exception.what() == "failure"
    with pytest.raises(objects.CppException) as caught:
        objects.throw(exception)
    assert caught.value is exception
    with pytest.raises(objects.CppException) as caught:
        objects.throw(7)
    assert caught.value.value == 7 and caught.value.what() == "7"


def test_generate_puts_one_call_into_each_element_of_the_span_and_no_other() -> None:
    from pycxx.std import objects

    values = [0, 0, 9, 9]
    objects.generate_range(values, 0, 2, lambda: 7)
    assert values == [7, 7, 9, 9]
    objects.generate_range(values, 1, None, lambda: 1)
    assert values == [7, 1, 1, 1]


def test_shuffle_permutes_the_span_in_place_with_the_default_or_given_engine() -> None:
    from pycxx.std import objects, random

    values = list(range(20))
    objects.shuffle_range(values, 0, None, random.default_random_engine(3))
    assert sorted(values) == list(range(20)) and values != sorted(values)
    again = list(range(20))
    objects.shuffle_range(again, 0, 20, random.default_random_engine(3))
    assert again == values  # the same engine and seed draw the same swaps
    tail = [1, 2, 3]
    objects.shuffle_range(tail, 0, 1)
    assert tail == [1, 2, 3]  # a span of one has nowhere to swap


def test_next_permutation_walks_the_orders_and_rewinds_to_the_first() -> None:
    """Each call is one step of the lexicographic order, with a duplicate treated as C++ does:
    the last order rewinds to the first and answers false."""
    from pycxx.std import objects

    values = [1, 2, 3]
    assert objects.next_permutation_range(values, 0, None) is True
    assert values == [1, 3, 2]
    assert objects.next_permutation_range(values, 0, 3) is True
    assert values == [2, 1, 3]
    assert objects.next_permutation_range([3, 2, 1], 0, None) is False
    assert objects.next_permutation_range([1, 2, 2], 0, 3) is True
    # The suffix is descending, so its last element is its smallest and the successor is
    # often one back: ``[2, 3, 1]`` takes the 3, not the 1 it ends with.
    backwards = [2, 3, 1]
    assert objects.next_permutation_range(backwards, 0, 3) is True
    assert backwards == [3, 1, 2]


def test_next_permutation_rewinds_the_last_order_and_leaves_one_element_alone() -> None:
    from pycxx.std import objects

    rewind = [3, 2, 1]
    assert objects.next_permutation_range(rewind, 0, 3) is False
    assert rewind == [1, 2, 3]
    single = [5]
    assert objects.next_permutation_range(single, 0, None) is False
    assert single == [5]
    assert objects.next_permutation_range([1, 2, 2], 0, 3) is True


def test_the_last_permutation_rewinds_to_the_first_and_one_element_is_the_last() -> None:
    from pycxx.std import objects

    rewind = [3, 2, 1]
    assert objects.next_permutation_range(rewind, 0, None) is False
    assert rewind == [1, 2, 3]
    single = [5]
    assert objects.next_permutation_range(single, 0, 3) is False
    assert single == [5]
    assert objects.next_permutation_range([3, 2, 1], 0, 3) is False


def test_a_value_is_stored_where_a_c_pointer_would_put_it() -> None:
    """``store``/``load``: the two shapes an out-parameter has here - a cell's ``.value`` and an
    array's first element - and the refusal for something that is neither. A null pointer is
    nowhere, and writing through one does nothing."""
    cell = cells.Cell(0.0)
    cells.store(cell, 2.5)
    assert cells.load(cell) == 2.5
    array = np.zeros(2)
    cells.store(array, 3.5)
    assert array[0] == 3.5 and cells.load(array) == 3.5
    cells.store(None, 1)
    with pytest.raises(TypeError, match="not somewhere to put a number"):
        cells.store(object(), 1)


def test_an_overload_for_the_nearest_base_class_wins() -> None:
    """``void f(Shape *)`` and ``void f(Plane *)`` handed a ``Square``, which is a ``Plane``:
    C++ prefers the conversion to the nearer base, in whichever order the two are written."""

    class Shape:
        pass

    class Plane(Shape):
        pass

    class Square(Plane):
        pass

    def one(wanted: str | None) -> Any:
        return (lambda value, n: wanted, 2, 2, (objects.AN_OBJECT, None), (wanted, None))

    chosen = objects.Overloaded("f", one("Shape"), one("Plane"), one("Other"))
    assert (chosen(Square(), 1), chosen(Plane(), 1), chosen(Shape(), 1)) == (
        "Plane", "Plane", "Shape",
    )  # fmt: skip
    assert chosen(object(), 1) == "Shape"  # no base of it: the first that takes an object
    assert objects.Overloaded("f", one(None))(Square(), 1) is None


def test_an_array_of_pointers_goes_to_the_overload_for_its_elements() -> None:
    """An array of ``TH2 *`` converts to no array of ``TH1 *``, whatever it holds."""

    def one(wanted: str) -> Any:
        return (lambda value: wanted, 1, 1, (objects.AN_OBJECT,), (wanted,))

    chosen = objects.Overloaded("copies", one("TH1"), one("TH2"))
    assert chosen(objects.array("TH2*", 3)) == "TH2"
    assert chosen(objects.array("TH1*", 3)) == "TH1"
    assert chosen(objects.ObjectArray([None])) == "TH1"  # one that was never declared


def test_each_argument_is_measured_on_its_own_when_overloads_are_ranked() -> None:
    """``void f(TH1 *h[3], Scheme *)`` and ``void f(TH2 *h[3], Scheme *)``: the array's type is
    exact, and the scheme's a base class or a null pointer's."""

    class Scheme:
        pass

    class Written(Scheme):
        pass

    def one(wanted: str) -> Any:
        return (lambda array, scheme: wanted, 2, 2, (objects.AN_OBJECT,) * 2, (wanted, "Scheme"))

    chosen = objects.Overloaded("copies", one("TH1"), one("TH2"))
    for scheme in (Scheme(), Written(), None):
        assert chosen(objects.array("TH2*", 3), scheme) == "TH2"
        assert chosen(objects.array("TH1*", 3), scheme) == "TH1"


def test_a_double_accumulated_with_float_elements_keeps_its_tail() -> None:
    """An element read is a Python number, as wide as C's arithmetic makes it.

    NumPy 2 keeps a Python number added to a NumPy scalar of an array's width at
    that width, so a double accumulated with float elements would round to the
    float at every step and drift, where C widens each element and keeps the
    double: a helix of tree107, whose chi2 is exact but whose running sum is not,
    shows it.
    """
    chi2 = objects.array("float", 3, [0.1, 0.2, 0.3])
    sumstat = 0.0
    for n in range(3):
        sumstat += chi2[n]
    widened = [float(np.float32(each)) for each in (0.1, 0.2, 0.3)]
    assert sumstat == widened[0] + widened[1] + widened[2]
    assert isinstance(sumstat, float) and isinstance(chi2[1], float)
    whole = objects.array("int", 2, [5, 7])
    total = 0
    for n in range(2):
        total += whole[n]
    assert total == 12 and isinstance(total, int)
    assert isinstance(chi2[0:2], np.ndarray) and chi2.tolist() == widened
