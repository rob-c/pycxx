"""Free modifying operators use the same overload selection in statements and expressions."""

import pytest

from pycxx import Refusal, translate


def test_free_prefix_postfix_and_compound_operators_preserve_references() -> None:
    source = """
    struct Count { int n; };
    Count& operator++(Count &a) { a.n += 2; return a; }
    Count operator++(Count &a, int) { Count copy{a.n}; a.n += 3; return copy; }
    Count& operator+=(Count &a, int n) { a.n += 2*n; return a; }
    int go() {
        Count c{1};
        ++c; c++; c += 1;
        int old = (c++).n;
        int now = (++c).n;
        return old * 10000 + now * 100 + (c += 2).n;
    }
    """
    ns = {}
    exec(str(translate(source, "counter.cpp")), ns)
    assert ns["go"]() == 81317


def test_a_postfix_operator_needs_the_dummy_int_parameter() -> None:
    with pytest.raises(Refusal, match="operator"):
        translate("struct A {}; A operator--(A &a, double) {return a;}", "bad.cpp")


def test_python_operands_reach_free_operators_in_both_orders() -> None:
    source = """
    struct Amount { int n; };
    Amount operator*(Amount a, int k) { return Amount{a.n * k}; }
    Amount operator*(int k, Amount a) { return Amount{a.n * k + 1}; }
    Amount operator-(Amount a) { return Amount{-a.n}; }
    bool operator<(int k, Amount a) { return k < a.n; }
    Amount& operator+=(Amount &a, int k) { a.n += k; return a; }
    """
    ns = {}
    exec(str(translate(source, "amount.cpp")), ns)
    value = ns["Amount"](3)
    assert (value * 4).n == 12 and (4 * value).n == 13
    assert (-value).n == -3 and 2 < value
    alias = value
    value += 5
    assert alias is value and value.n == 8
    with pytest.raises(TypeError):
        _ = value * "invalid"


def test_pointers_retain_their_element_type_during_overload_selection() -> None:
    from array import array

    import numpy as np

    source = """
    struct Item { int n; ~Item(){ n++; } };
    int pick(int*) {return 1;}
    int pick(double*) {return 2;}
    int pick(const float*) {return 3;}
    int pick(Item&) {return 4;}
    int pick(Item*) {return 5;}
    """
    ns = {}
    exec(str(translate(source, "pick.cpp")), ns)
    pick = ns["pick"]
    assert pick(array("d", [0])) == 2
    assert pick(memoryview(array("i", [0]))) == 1
    assert pick(np.zeros(2, dtype=np.float32)) == 3
    item = ns["Item"](3)
    assert pick(item) == 4
    null = type("Item", (ns["Item"],), {"_cxx_null_": True})()
    assert pick(null) == 5
    item.__destruct__()
    item.__destruct__()
    assert item.n == 4 and not item.__python_owns__


def test_scalars_strings_and_pointer_references_keep_distinct_types() -> None:
    source = """
    struct Handle {};
    int select(bool b) { return 1; }
    int select(int i) { return 2; }
    int select(float* p) { return 3; }
    int select(const char* p) { return 4; }
    void rebind(Handle*& p) {}
    """
    ns = {"__name__": "example"}
    exec(str(translate(source, "select.cpp")), ns)
    select = ns["select"]
    assert select.__module__ == "example"
    assert select(True) == 1 and select(1) == 2 and select("a") == 4
    with pytest.raises(TypeError, match="pointer storage"):
        ns["rebind"](ns["Handle"]())
