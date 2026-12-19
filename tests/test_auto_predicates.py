"""References preserve identity, while value declarations copy the same initializer."""

from dataclasses import replace

from pycxx import run_source
from pycxx.dialect import active
from pycxx.translation import translation


def test_auto_reference_binds_the_pointee_and_plain_auto_copies_it():
    source = """
    struct Counter { int value; };
    int check() {
        auto p = std::make_unique<Counter>();
        auto &alias = *p;
        const auto &view = *p;
        auto copy = *p;
        alias.value = 7;
        copy.value = 9;
        return view.value + p->value;
    }
    """
    assert run_source(source, call=False)["check"]() == 14


def test_a_host_predicate_combines_eagerly_and_boolean_logic_still_short_circuits():
    dialect = replace(active(), logical_objects=frozenset({"Predicate"}))
    source = """
    struct Predicate {};
    auto combine(Predicate x, Predicate y) { return x && !y || x; }
    bool truth(bool x, bool y) { return x && !y || x; }
    """
    python = translation(source, dialect=dialect).python
    assert "x & ~y | x" in python
    assert "and" in python and "or" in python
