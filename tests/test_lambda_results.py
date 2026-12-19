"""Scalar result types and container storage survive calls across the Python boundary."""

from pycxx import run_source
from pycxx.std.containers import std
from pycxx.std.references import assign_into, store_through


def test_scalar_lambda_results_retain_width_when_a_cast_does_no_work():
    ns = run_source("""
        auto counter = [] { return std::uint64_t(10); };
        auto narrow = [](double d) { return static_cast<float>(d); };
        auto declared = []() -> unsigned short { return 1; };
        auto opaque = [] { return 2; };
    """, call=False)
    assert ns["counter"].__cpp_return_type__ == "unsigned long"
    assert ns["narrow"].__cpp_return_type__ == "float"
    assert ns["declared"].__cpp_return_type__ == "unsigned short"
    assert not hasattr(ns["opaque"], "__cpp_return_type__")


def test_a_reference_store_replaces_a_container_and_retains_its_identity():
    nested = std.vector[std.vector["int"]]
    dest = nested()
    source = nested([std.vector["int"]([3, 4])])
    import pytest

    with pytest.raises(TypeError, match="returned by value"):
        assign_into(dest, source)
    assert store_through(dest, source) is dest
    source[0][0] = 5
    assert list(dest.front()) == [3, 4]
    for cls in (std.set["int"], std.multiset["int"]):
        held = cls([8])
        assign_into(held, cls([2, 1, 1]))
        assign_into(held, held)
        assert list(held) == list(cls([1, 1, 2]))


def test_inline_friend_comparisons_are_available_to_python_containers():
    ns = run_source("""
        struct Hit {
            int id;
            friend bool operator==(const Hit &a, const Hit &b) { return a.id == b.id; }
            friend bool operator<(const Hit &a, const Hit &b) { return a.id < b.id; }
            friend class Keeper;
        };
    """, call=False)
    hit = ns["Hit"]
    assert sorted([hit(2), hit(1)]) == [hit(1), hit(2)]
    assert hit(3) != hit(4)


def test_a_callback_identifies_its_output_reference_and_input_template():
    ns = run_source("""
        auto accumulate = [](double &total, const std::vector<int> &xs) {
            total += xs.size();
        };
    """, call=False)
    assert ns["accumulate"].__cpp_parameters__ == (("double", True), ("std::vector<int>", False))


def test_a_host_method_can_return_a_typed_handle_to_a_container():
    from pycxx import Dialect, translate

    dialect = Dialect(
        template_results={"fetch": "Handle<std::vector<T>>", "read": "View<T>"},
        held_results=frozenset({"Handle"}),
        method_returns={("View", "operator()"): "T"},
    )
    code = translate("""
        template<class T> bool numeric(T x) { return std::is_integral_v<T>; }
        void check() {
            auto held = data.fetch<int>();
            auto view = data.read<float>();
            numeric(held->front());
            numeric(view(0));
        }
    """, "check.C", dialect)
    assert "def numeric__int(" in code
    assert "def numeric__float(" in code


def test_emplace_rechecks_the_dictionary_after_its_class_has_been_reloaded(monkeypatch):
    from pycxx.std import containers

    class First:
        pass

    class Second:
        pass

    classes = {"Reloaded": First}
    monkeypatch.setattr(containers, "TYPE_RESOLVER", classes.get)
    objects = std.vector["Reloaded"]()
    objects.emplace_back()
    classes["Reloaded"] = Second
    objects.emplace_back()
    assert isinstance(objects[0], First)
    assert isinstance(objects[1], Second)


def test_an_ordered_set_uses_comparison_for_keys_with_no_python_hash():
    class Hit:
        def __init__(self, x):
            self.x = x

        def __lt__(self, other):
            return self.x < other.x

        def __eq__(self, other):
            return self.x == other.x

    kind = std.set["Hit"]
    held = kind([Hit(2), Hit(1), Hit(2)])
    assert held == kind([Hit(1), Hit(2)])
    assert [h.x for h in held] == [1, 2]
    assert Hit(1) in held and Hit(3) not in held
    assert held.erase(Hit(1)) == 1
    assert held.erase(Hit(1)) == 0
    nested = std.set["std::set<Hit>"]([held, kind([Hit(1)])])
    assert [next(iter(v)).x for v in nested] == [1, 2]
    vector = std.vector["Hit"]
    vectors = std.set["std::vector<Hit>"]([vector([Hit(4)]), vector([Hit(3)])])
    assert [v[0].x for v in vectors] == [3, 4]
