"""Overload viability is determined before entering a user-defined function."""

import pytest

from pycxx import translate


def _api(source):
    ns = {}
    exec(str(translate(source, "binding.cpp")), ns)
    return ns


def test_bool_and_integer_conversions_distinguish_binding_input_from_cpp_expressions() -> None:
    ns = _api("""
        bool enabled(bool b) {return b;}
        int number(int n) {return n;}
        int pick(bool b) {return 1;}
        int pick(int n) {return 2;}
        int exercise() {return enabled(8) ? pick(8) : 0;}
    """)
    assert ns["exercise"]() == 2
    assert ns["enabled"](0) is False and ns["enabled"](1) is True
    assert ns["number"](True) == 1 and type(ns["number"](False)) is int
    assert ns["pick"](False) == 1 and ns["pick"](0) == 2
    with pytest.raises(ValueError, match="bool"):
        ns["enabled"](4)


def test_a_translated_functor_is_callable_but_cannot_stand_in_for_a_raw_address() -> None:
    ns = _api("""
        struct Plus {int operator()(int n) {return n+1;}};
        int run(int (*f)(int)) {return f(4);}
        int take(int (*f)(int)) {return 1;}
        int take(std::function<int(int)> const& f) {return f(7);}
        int call(int (*f)(int)) {return 1;}
        template<class F> int call(F f) {return f(8);}
    """)
    plus = ns["Plus"]()
    assert ns["run"](lambda n: 3 * n) == 12
    assert ns["take"](plus) == 8 and ns["call"](plus) == 9
    with pytest.raises(TypeError, match="function pointer"):
        ns["run"](plus)


def test_mixed_overload_errors_retain_the_cause_and_never_repeat_side_effects() -> None:
    ns = _api("""
        struct Missing : std::exception {
            const char *what() const noexcept override {return "missing";}
        };
        struct Reader {
            int calls = 0;
            int parse(int n) {return n;}
            int parse(const char *text) {++calls; throw Missing{};}
            int parse(const std::string& text) {++calls; throw Missing{};}
        };
        struct Item {
            Item(int n) {}
            Item(const char *label) {throw Missing{};}
        };
    """)
    reader = ns["Reader"]()
    with pytest.raises(TypeError) as exc:
        reader.parse("unknown")
    assert isinstance(exc.value.__cause__, ns["Missing"])
    assert reader.calls == 1
    with pytest.raises(ns["Missing"]) as chosen:
        reader.parse.__overload__("const char*")("unknown")
    assert chosen.value.what() == "missing" and reader.calls == 2
    with pytest.raises(ns["Missing"]):
        ns["Item"]("unknown")
