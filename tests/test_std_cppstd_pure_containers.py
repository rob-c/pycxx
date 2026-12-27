"""Container contracts need neither a ROOT resolver nor interpreter fixtures."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest

from pycxx.std import containers, references, stdlib


def test_standard_template_spellings_share_one_concrete_numeric_class() -> None:
    vector = containers.std.vector
    assert vector["float"] is vector("float") is vector[np.dtype("float32")]
    assert vector[int] is vector["int"]
    assert vector[float] is vector["double"]
    assert vector["std::vector<int>"] is vector[vector["int"]]


def test_numeric_vectors_reserve_storage_without_changing_their_logical_values() -> None:
    value = containers.std.vector["int"]([1, 2, 3])
    value.reserve(20)
    storage = value._data
    source = type(value)([7, 8, 9, 10])
    assert references.assign_vector(value, source) is value
    assert value._data is storage
    assert value.capacity() >= 20 and list(value) == [7, 8, 9, 10]
    source[0] = 99
    assert value.front() == 7


def test_nested_vectors_copy_occurrences_and_preserve_references_on_element_assignment() -> None:
    leaf = containers.std.vector["int"]
    source = leaf([1, 2])
    values = containers.std.vector[leaf]([source, source])
    held, sibling = values[0], values[1]
    assert held is not source and sibling is not source and held is not sibling
    source[0] = 10
    assert [list(item) for item in values] == [[1, 2], [1, 2]]
    values[0] = leaf([7, 8, 9])
    assert values[0] is held and values[1] is sibling
    assert list(held) == [7, 8, 9] and list(sibling) == [1, 2]


def test_map_insertion_preserves_order_and_existing_values() -> None:
    std = containers.std
    mapping = std.map["string", "int"]()
    mapping["b"] += 2
    mapping["a"] = 1
    mapping.insert(std.pair["string", "int"]("a", 99))
    assert mapping.keys() == ["a", "b"] and mapping.values() == [1, 2]
    assert [(str(key), value) for key, value in mapping] == [("a", 1), ("b", 2)]
    with pytest.raises(IndexError, match="not a key"):
        mapping.at("missing")


def test_string_search_and_mutation_keep_the_standard_sentinels() -> None:
    value = containers.std.string("hello world")
    assert value.find("world") == 6 and value.rfind("o") == 7
    assert value.find("missing") == containers.NPOS
    assert str(value.substr(6)) == "world"
    value.assign("x")
    value.append("yz")
    assert str(value) == "xyz" and value.compare("xyz") == 0


def test_opaque_construction_uses_only_the_explicit_local_resolver() -> None:
    class Value:
        def __init__(self, left: int, right: int) -> None:
            self.pair = left, right

    seen = []

    def resolver(name: str) -> type:
        seen.append(name)
        return Value

    containers.set_type_resolver(resolver)
    values = containers.std.vector["CppstdPureP2ValueFixture"]()
    values.emplace_back(7, 9)
    assert values[0].pair == (7, 9)
    assert seen == ["CppstdPureP2ValueFixture"]


def test_an_object_of_another_class_is_kept_rather_than_built_into_the_element() -> None:
    """C++ converts a number into a class through a constructor it can see. An object of an
    unrelated class has no such conversion, so an element keeps it as it was given - which is
    what a reader hands over when the object it read already stands for the element."""

    class Made:
        def __init__(self, *arguments: Any) -> None:
            self.arguments = arguments

    class Elsewhere:
        def __init__(self) -> None:
            self.tag = "kept"

    containers.set_type_resolver(lambda name: Made if name == "CppstdPureKeptValue" else None)
    try:
        values = containers.std.vector["CppstdPureKeptValue"]()
        values.push_back(Elsewhere())
        values.push_back(3)
        assert type(values[0]) is Elsewhere and values[0].tag == "kept"
        assert values[1].arguments == (3,)
        keyed = containers.std.map["int", "CppstdPureKeptValue"]()
        held = Elsewhere()
        keyed[1] = held
        assert type(keyed[1]) is Elsewhere and keyed[1].tag == "kept"
    finally:
        containers.set_type_resolver(None)


def test_numeric_limits_keep_the_declared_integer_width_and_float_precision() -> None:
    limits = stdlib.numeric_limits
    assert limits["int"].min() == -(2**31) and limits["int"].max() == 2**31 - 1
    assert limits["unsigned short"].min() == 0 and limits["unsigned short"].max() == 65535
    assert limits["double"].epsilon() == 2.220446049250313e-16
    assert limits["bool"].min() is False and limits["bool"].max() is True


def test_generic_file_streams_write_and_close_without_loading_a_reader(tmp_path: Path) -> None:
    target = tmp_path / "values.txt"
    output = containers.std.ofstream(target)
    assert output.is_open()
    output << "answer " << 42
    output.close()
    assert not output.is_open() and target.read_text() == "answer 42"
    assert stdlib.remove(target) == 0 and stdlib.remove(target) == -1


def test_lists_and_deques_grow_and_shrink_at_both_ends() -> None:
    held = containers.std.list["int"]([2, 3])
    held.push_front(1)
    held.pop_back()
    assert list(held) == [1, 2] and type(held).__cpp_name__ == "list<int>"
    held.pop_front()
    queue = containers.std.deque["std::string"]()
    queue.push_back("b")
    queue.push_front("a")
    assert list(held) == [2] and list(queue) == ["a", "b"]


def test_a_multimap_keeps_every_pair_in_key_order() -> None:
    held = containers.std.multimap["int", "double"]([(2, 1.0), (1, 5.0)])
    held.insert((2, 3.0))
    assert held.items() == [(1, 5.0), (2, 1.0), (2, 3.0)]
    assert (held.size(), len(held), held.count(2), held.empty()) == (3, 3, 2, False)
    assert held[0].second == 5.0 and held.begin() != held.end()
    held.clear()
    assert held.empty() and list(held) == []


def test_unordered_containers_are_their_ordered_kin_by_another_name() -> None:
    table = containers.std.unordered_map["int", "int"]()
    table[2] = 4
    kinds = containers.std.unordered_set["int"]()
    kinds.insert(3)
    assert type(table).__cpp_name__ == "unordered_map<int,int>" and dict(table.items()) == {2: 4}
    assert type(kinds).__cpp_name__ == "unordered_set<int>" and list(kinds) == [3]


def test_a_vector_is_made_from_a_range_and_inserted_into() -> None:
    from pycxx.std.containers import std
    from pycxx.std.objects import Pair

    numbers = std.vector["double"]([1.0, 2.0, 3.0])
    part = std.vector["double"](numbers.begin() + 1, numbers.end())
    assert list(part) == [2.0, 3.0]
    at = part.insert(part.begin(), 2, 0.5)
    part.insert(at + 1, 9.0)
    part.insert(len(part), numbers.begin(), numbers.begin() + 1)
    assert list(part) == [0.5, 9.0, 0.5, 2.0, 3.0, 1.0]
    pairs = std.vector["std::pair<double,double>"]([Pair(1.0, 2.0)])
    more = std.vector["std::pair<double,double>"](pairs.begin(), pairs.end())
    more.insert(more.end(), pairs.begin(), pairs.end())
    assert [p.first for p in more] == [1.0, 1.0]


def test_a_braced_list_deduces_its_container_element_type_as_cpp17_does() -> None:
    std = containers.std
    assert type(std.vector([1, 2, 3])) is std.vector["int"]
    assert type(std.vector([1.5, 2])) is std.vector["double"]
    assert type(std.vector([True, False])) is std.vector["bool"]
    assert list(std.vector(["a", "b"])) == ["a", "b"]
    made = std.array([1, 2, 3])
    assert type(made) is std.vector["int"] and list(made) == [1, 2, 3]


def test_the_stream_names_std_has_are_the_streams_own() -> None:
    from pycxx.std import streams

    assert containers.std.ostringstream is streams.ostringstream
    assert containers.std.setw is streams.setw
    with pytest.raises(AttributeError, match=r"std::nothing is not a name"):
        containers.std.nothing  # noqa: B018


#: Every template of the family whose C++ declarations name ``::iterator`` and
#: ``::const_iterator`` - the names the translator emits for a declared iterator.
CONTAINER_TEMPLATES = ("vector", "list", "deque", "set", "multiset", "map", "multimap",
                       "forward_list", "unordered_map", "unordered_set",
                       "unordered_multimap", "unordered_multiset")  # fmt: skip


def test_every_container_template_names_the_iterator_a_declaration_makes() -> None:
    """``std::list<std::pair<TBranch*,TClonesArray*> >::iterator iBranch;`` of a macro: the
    translator drops the template arguments of a nested name, so every template answers the
    one class, and its ``const_iterator`` is the same one."""
    for name in CONTAINER_TEMPLATES:
        template = containers.TEMPLATES[name]
        assert template.const_iterator is template.iterator
        assert repr(template.iterator()) == "<iterator, no container given>"


def test_a_declared_iterator_is_walked_from_begin_to_end_as_cpp_walks_one() -> None:
    """The loop of ``readauto``: assign ``begin()``, compare against ``end()``, ``iBranch->first``
    and ``iBranch++`` - over the containers a macro declares one of."""
    declared = containers.TEMPLATES["list"].iterator
    branches = containers.std.list["std::pair<int,double>"]()
    branches.push_back(containers.std.make_pair(1, 2.0))
    branches.push_back(containers.std.make_pair(3, 4.0))
    walked = []
    it = declared()
    it = branches.begin()
    while it != branches.end():
        walked.append((it.first, it.second))
        it += 1
    assert walked == [(1, 2.0), (3, 4.0)]

    numbers = containers.std.vector["int"]([7, 8])
    held = []
    at = numbers.begin()
    while at != numbers.end():
        held.append((int(at), float(at)))
        at = at + 1
    assert held == [(7, 7.0), (8, 8.0)]

    table = containers.std.map["std::string","int"]()
    table["a"] = 1
    pairs = []
    key = containers.std.map.iterator()
    key = table.find("a")
    while key != table.end():
        pairs.append((key.first, key.second))
        key += 1
    assert pairs == [("a", 1)]


def test_an_iterator_no_container_gave_out_reads_nothing_and_steps_nowhere() -> None:
    """An unassigned one is compared and stepped before ``begin()`` replaces it; reading
    through it refuses with what to do instead of failing on an index."""
    unassigned = containers.std.deque.iterator()
    assert unassigned == containers.std.deque.iterator()
    assert unassigned != containers.std.vector["int"]([1]).begin()
    assert unassigned.__iadd__(1) is unassigned and unassigned + 1 is unassigned
    with pytest.raises(TypeError, match="assign it a container's begin"):
        unassigned.__deref__()
    with pytest.raises(TypeError, match="assign it a container's begin"):
        unassigned.second  # noqa: B018
    assert not hasattr(unassigned, "__wrapped__")


def test_a_sets_iterator_steps_the_elements_in_the_order_iteration_gives() -> None:
    """``std::set<float>::const_iterator i = s.begin(); i != s.end(); ++i``: a set is indexed
    by no position, so its iterator counts off the elements in the order iteration gives."""
    values = containers.std.set["double"]()
    for value in (3.0, 1.0, 2.0):
        values.insert(value)
    walked = []
    at = values.begin()
    while at != values.end():
        walked.append(float(at))
        at += 1
    assert walked == [1.0, 2.0, 3.0]
    assert values.end() - values.begin() == 3
    assert float(values.begin() + 2) == 3.0 and float(values.end() - 1) == 3.0
    assert at == values.end()

    names = containers.std.set["std::string"]()
    names.insert("b")
    assert names.begin().c_str() == "b"

    repeats = containers.std.multiset["int"]()
    repeats.insert(1)
    repeats.insert(2)
    repeats.insert(1)
    seen = []
    each = repeats.begin()
    while each != repeats.end():
        seen.append(int(each))
        each += 1
    assert seen == [1, 1, 2]


def test_the_std_algorithms_take_the_range_a_translated_call_hands_them() -> None:
    """``std.shuffle(v.begin(), v.end(), g)``, ``std.generate(x, x + n, f)``: the emitter
    lowers an algorithm it does not name to an attribute of ``std``, so the namespace must
    read a range back to the container it came from and write there."""
    std = containers.std
    values = std.vector["int"]([3, 1, 2])
    std.shuffle(values.begin(), values.end())
    # the shuffle is libc++'s, over the default engine this runtime keeps - `minstd_rand`,
    # whose modulus is 48271 - so the order is this one.
    assert list(values) == [2, 3, 1]
    std.next_permutation(values.begin(), values.end())
    assert list(values) == [3, 1, 2]
    doubles = std.vector["double"]([0.0, 0.0])
    std.generate(doubles.begin(), doubles.end(), lambda: 2.5)
    assert list(doubles) == [2.5, 2.5]
    array = np.zeros(3)
    std.generate(array, array[3:], lambda: 1.0)
    assert array.tolist() == [1.0, 1.0, 1.0]


def test_a_std_algorithm_refuses_a_range_it_cannot_follow_back_to_one_container() -> None:
    std = containers.std
    left = std.vector["int"]([1, 2]).begin()
    right = std.vector["int"]([3, 4]).end()
    with pytest.raises(TypeError, match=r"the ends of two different containers"):
        std.shuffle(left, right)
    with pytest.raises(TypeError, match=r"cannot follow back to its container"):
        std.generate(3, 4, lambda: 0)


def test_a_vector_emplaces_erases_and_gives_up_its_spare_room() -> None:
    """``v.emplace(v.begin(), 9)``, the erase of one element and of a range, and
    ``shrink_to_fit``: the additions and removals at a position that a loop filtering a
    vector in place writes."""
    std = containers.std
    emplaced = std.vector["int"]([1, 2])
    at = emplaced.emplace(emplaced.begin(), 9)
    assert list(emplaced) == [9, 1, 2] and int(at) == 9
    numbers = std.vector["int"]([1, 2, 3])
    numbers.erase(numbers.begin() + 1)
    assert list(numbers) == [1, 3]
    numbers = std.vector["int"]([1, 2, 3, 4])
    followed = numbers.erase(numbers.begin() + 1, numbers.begin() + 3)
    assert list(numbers) == [1, 4] and int(followed) == 4
    words = std.vector["std::string"](["b"])
    words.emplace(words.begin(), "a")
    assert list(words) == ["a", "b"]
    roomy = std.vector["int"]()
    roomy.reserve(100)
    roomy.push_back(1)
    roomy.shrink_to_fit()
    assert (roomy.size(), roomy.capacity()) == (1, 1)


def test_an_array_fills_its_fixed_elements() -> None:
    """``a.fill(7)``: every element of the fixed size set, which a ``std::array`` has as
    its own member and answers because an array here is the vector of its size."""
    made = containers.std.array["int", 3]([1, 2, 3])
    made.fill(7)
    assert [made[0], made[1], made[2]] == [7, 7, 7]
    words = containers.std.array["std::string", 2](["a", "b"])
    words.fill("z")
    assert list(words) == ["z", "z"]


def test_a_list_splices_a_whole_list_and_a_range_of_it() -> None:
    """``l1.splice(l1.end(), l2)`` and the range form: the elements moved out of one list
    into the other - the elements themselves, not copies, so the list they left shrinks."""
    std = containers.std
    whole = std.list["int"]([1, 3])
    other = std.list["int"]([2])
    whole.splice(whole.end(), other)
    assert list(whole) == [1, 3, 2] and list(other) == [] and other.size() == 0
    ranged = std.list["int"]([1, 5])
    source = std.list["int"]([2, 3, 4])
    ranged.splice(ranged.begin() + 1, source, source.begin(), source.begin() + 2)
    assert list(ranged) == [1, 2, 3, 5] and list(source) == [4]


def test_a_list_removes_the_elements_a_predicate_holds_of() -> None:
    """``l.remove_if(big)``: the removal a predicate decides, where ``remove`` asks the
    element itself - the shape the probe measured missing."""
    held = containers.std.list["int"]([1, 2, 3, 4])
    held.remove_if(lambda value: value > 2)
    assert list(held) == [1, 2]


def test_a_forward_list_inserts_after_the_position_it_is_given() -> None:
    """``fl.insert_after(fl.begin(), 2)``: the addition after the element an iterator is
    at, which is the only insertion a singly-linked list names."""
    held = containers.std.forward_list["int"]([1, 3])
    at = held.insert_after(held.begin(), 2)
    assert list(held) == [1, 2, 3] and int(at) == 2


def test_a_maps_value_type_is_the_pair_its_elements_are() -> None:
    """``m.insert(std::map<int, int>::value_type(2, 20))``: the pair a nested name makes,
    carrying the template arguments a constructor expression keeps - and read off the
    values when a declaration's nested name drops them."""
    std = containers.std
    made = std.map.value_type["int", "int"](2, 20)
    assert type(made).__cpp_name__ == "pair<int,int>"
    mapping = std.map["int", "int"]()
    mapping.insert(made)
    assert (mapping[2], mapping.size()) == (20, 1)
    mapping.insert(std.map.value_type(3, 30))
    assert (mapping[3], mapping.size()) == (30, 2)


def test_a_map_erases_at_an_iterator_and_answers_contains() -> None:
    """``m.erase(m.find(2))``: the erase a loop makes as it walks, which answers the
    iterator at what followed - and ``contains``, the question C++20 asked beside
    ``count``."""
    mapping = containers.std.map["int", "int"]([(1, 10), (2, 20)])
    followed = mapping.erase(mapping.find(2))
    assert mapping.count(2) == 0 and mapping.size() == 1 and followed == mapping.end()
    assert (mapping.contains(1), mapping.contains(2)) == (True, False)
    assert mapping.erase(2) == 0 and mapping.erase(1) == 1


def test_a_map_bounds_its_keys_below_and_above_and_as_one_range() -> None:
    """``lower_bound``, ``upper_bound`` and ``equal_range``: the ordered lookups a map
    answers - a key that is not there finds its neighbours, as the order a map keeps
    promises."""
    mapping = containers.std.map["int", "int"]([(1, 10), (3, 30), (5, 50)])
    assert (mapping.lower_bound(3).first, mapping.lower_bound(4).first) == (3, 5)
    assert (mapping.upper_bound(3).first, mapping.upper_bound(1).first) == (5, 3)
    assert mapping.lower_bound(9) == mapping.end()
    spanned = mapping.equal_range(3)
    assert (spanned.first.first, spanned.second.first) == (3, 5)


def test_a_map_insert_answers_the_iterator_and_whether_the_key_was_new() -> None:
    """``insert`` gives back ``pair<iterator, bool>``: the element's place and whether the
    key was not there - the question ROOT's ``treeprocessors`` asks as
    ``if (!nEntriesCountsMap.insert({nentries, 1U}).second)``, counting the tasks that
    reached a cluster count already counted."""
    mapping = containers.std.map["int", "int"]([(1, 10)])
    fresh = mapping.insert((2, 20))
    assert (fresh.first.first, fresh.first.second, fresh.second) == (2, 20, True)
    held = mapping.insert((2, 99))
    assert (held.first.first, held.first.second, held.second) == (2, 20, False)
    assert mapping[2] == 20


def test_a_map_inserts_or_assigns_and_tries_to_emplace() -> None:
    """``insert_or_assign`` overwrites a key that is held and ``try_emplace`` leaves it
    alone: the two insertions C++17 gave a map beside ``operator[]``, which a loop that
    reaches a key twice must be able to make."""
    mapping = containers.std.map["int", "int"]([(1, 10)])
    mapping.insert_or_assign(1, 99)
    mapping.insert_or_assign(2, 20)
    assert (mapping[1], mapping[2], mapping.size()) == (99, 20, 2)
    mapping.try_emplace(1, 11)
    mapping.try_emplace(2, 22)
    assert (mapping[1], mapping[2], mapping.size()) == (99, 20, 2)
    mapping.try_emplace(3)
    assert (mapping[3], mapping.size()) == (0, 3)


def test_a_set_a_multiset_and_an_unordered_set_find_their_elements() -> None:
    """``s.find(x)``: an iterator at the element equal to ``x``, or ``end()`` - a map's
    find over a set's own elements, which the three spellings of a set answer."""
    std = containers.std
    numbers = std.set["int"]([1, 2])
    assert numbers.find(2) != numbers.end() and numbers.find(9) == numbers.end()
    repeats = std.multiset["int"]([1, 1, 2])
    assert repeats.find(1).__deref__() == 1 and repeats.count(1) == 2
    hashed = std.unordered_set["int"]([5])
    assert hashed.find(5) != hashed.end() and hashed.find(9) == hashed.end()


def test_a_span_reads_its_front_and_takes_a_part_of_itself() -> None:
    """``sp.front()``, ``*sp.begin()`` and ``sp.subspan(1, 2)``: the reading and the part
    a program takes of a span over an array - still a view of the same elements, which
    is the whole of what a span is."""
    std = containers.std
    arr = np.array([1, 2, 3, 4], dtype=np.int32)
    held = std.span["int"](arr)
    assert held.front() == 1 and held.begin().__deref__() == 1
    part = held.subspan(1, 2)
    assert list(part) == [2, 3] and part.size() == 2
    part[0] = 9
    assert arr[1] == 9
    assert list(held.subspan(2)) == [3, 4]


def test_a_class_derives_from_enable_shared_from_this_by_its_own_template_name() -> None:
    """``struct E : std::enable_shared_from_this<E>``: the CRTP base, which a declaration
    names with its template argument - so the subscript answers the base itself, and
    ``shared_from_this()`` hands the object back."""
    base = containers.std.enable_shared_from_this
    assert base["E"] is base

    class E(base["E"]):
        def __init__(self) -> None:
            self.v = 6

    made = E()
    shared = made.shared_from_this()
    assert shared is made and shared.v == 6


def test_std_addressof_hands_back_what_a_dereference_reads() -> None:
    """``int* p = std::addressof(x); *p`` - which reads ``p[0]`` once translated - so the
    address is the cell a translated ``&x`` gives, while an object is its own pointer
    here, as the kit's other pointers are."""
    std = containers.std
    pointer = std.addressof(4)
    assert pointer[0] == 4
    pointer[0] = 5
    assert pointer.value == 5
    held = std.vector["int"]([1])
    assert std.addressof(held) is held


def test_iterators_access_smart_pointer_storage_before_the_pointees_methods() -> None:
    class Item:
        def get(self) -> int:
            return 42

    held = Item()
    pointers = containers.std.list["std::unique_ptr<Item>"]([held, None])
    assert pointers.begin().get() is held
    assert (pointers.begin() + 1).get() is None
    assert containers.std.vector["Item"]([held]).begin().get() == 42
    target = containers.std.vector["std::list<double>*"]()
    assert references.assign_into(target, [held, None]) is target
    assert target[0] is held and target[1] is None
    assert containers.element_type(target.element) is target.element


def test_nested_pointees_keep_the_pointer_after_the_template_arguments() -> None:
    from pycxx.std.typenames import name_for_io

    assert name_for_io("unique_ptr<unique_ptr<Item>>") == "Item**"
    assert name_for_io("vector<unique_ptr<const list<int>>>") == "vector<list<int>*>"
    assert name_for_io("A<unique_ptr<int>>") == "A<unique_ptr<int> >"


def test_an_element_pushed_from_the_end_is_handed_back_as_c_hands_its_reference() -> None:
    numbers = containers.std.vector["int"]()
    assert numbers.emplace_back(3) == 3
    assert numbers.emplace_back(4) == 4
    assert list(numbers) == [3, 4] and numbers.size() == 2


def test_a_vectors_element_is_emplaceable_and_read_back_where_it_was_placed() -> None:
    class Guard:
        def __init__(self, path: str) -> None:
            self.path = path

    containers.extend_type_resolver(
        lambda name: Guard if name == "CppstdPureEmplacedGuard" else None
    )
    guards = containers.std.vector["CppstdPureEmplacedGuard"]()
    placed = guards.emplace_back("one.root")
    assert isinstance(placed, Guard) and placed is guards[0]
    assert placed.path == "one.root" and guards.emplace_back("two.root").path == "two.root"
    containers.ABOVE_RESOLVERS.clear()


def test_a_layer_above_answers_first_and_the_installed_resolver_answers_the_rest() -> None:
    class Above:
        pass

    class Below:
        pass

    asked = []

    def below(name: str) -> type | None:
        asked.append(("below", name))
        return Below if name == "CppstdPureBelowName" else None

    def above(name: str) -> type | None:
        asked.append(("above", name))
        return Above if name == "CppstdPureAboveName" else None

    containers.set_type_resolver(below)
    containers.extend_type_resolver(above)
    assert containers.resolved_type("CppstdPureAboveName") is Above
    assert containers.resolved_type("CppstdPureBelowName") is Below
    assert containers.resolved_type("CppstdPureNoName") is None
    assert asked[0] == ("above", "CppstdPureAboveName")  # the layer above is asked first
    assert ("below", "CppstdPureAboveName") not in asked  # and not asked again for its own
    containers.set_type_resolver(None)
    containers.ABOVE_RESOLVERS.clear()


def test_an_opaque_element_is_built_from_a_value_of_another_type_as_c_plus_plus_converts() -> None:
    """``clusters.push_back(j)`` of a ``std::vector<BxCluster>`` stores a ``BxCluster``."""

    class Cluster:
        def __init__(self, hits: int) -> None:
            self.hits = hits

    containers.extend_type_resolver(
        lambda name: Cluster if name == "CppstdPureConvertedCluster" else None
    )
    clusters = containers.std.vector["CppstdPureConvertedCluster"]()
    clusters.push_back(7)
    assert isinstance(clusters[0], Cluster) and clusters[0].hits == 7
    already = Cluster(9)
    clusters.push_back(already)
    assert clusters[1] is not already and clusters[1].hits == 9  # a value is copied, as C++ does
    unresolved = containers.std.vector["CppstdPureNoSuchCluster"]()
    unresolved.push_back(4)
    assert unresolved[0] == 4  # a type nothing resolves keeps what it was given
    containers.ABOVE_RESOLVERS.clear()


def test_a_container_compares_lexicographically_as_c_plus_plus_does() -> None:
    """Every standard container has ``operator<``: its elements in order, the first
    difference deciding and the shorter of two equal prefixes the lesser - which is what
    orders a ``std::set<std::set<char>>``, whose elements are sets."""
    std = containers.std
    short, long = std.set["char"](["a", "b"]), std.set["char"](["a", "c"])
    assert short < long and long > short and not long < short
    assert short <= short and short >= short
    nested = std.set[type(short)]([long, short])
    assert list(nested) == [short, long]


def test_a_multiset_of_objects_is_compared_by_the_copies_in_order() -> None:
    """Two multisets holding the same elements are equal however each was filled, since the
    ``<`` order decides what they hold rather than the order they were inserted in - which
    is what a ``std::multiset<CustomStruct>`` read from a file is compared by."""

    class Held:
        _cxx_layout_ = ("Held", [])

        def __init__(self, value: int = 0) -> None:
            self.value = value

        def __eq__(self, other: object) -> bool:
            return isinstance(other, Held) and other.value == self.value

        def __lt__(self, other: Held) -> bool:
            return self.value < other.value

        __hash__ = None  # type: ignore[assignment]

    ordered = containers.std.multiset[Held]
    first, second = ordered([Held(3), Held(2), Held(2)]), ordered([Held(2), Held(3), Held(2)])
    assert first == second
    assert second == ordered([Held(2), Held(2), Held(3)])
    assert first != ordered([Held(2), Held(2)])
    assert first.count(Held(2)) == 2


def test_an_unordered_multiset_holds_every_copy_of_its_elements() -> None:
    """An unordered multiset holds each element as often as it was inserted: what it is
    compared by is every copy, not the distinct elements a set keeps."""
    std = containers.std
    hashed = std.unordered_multiset["int"]([2, 2, 3])
    ordered = std.multiset["int"]([3, 2, 2])
    assert list(hashed) == [2, 2, 3]
    assert hashed == ordered and ordered == hashed


def test_a_braced_map_keeps_the_value_its_key_was_first_given() -> None:
    """``std::map<int,std::string> m{{0,"a"},{0,"b"}}`` inserts each pair, and an insert of a
    key already there changes nothing: the map holds ``a``, where ``m[0] = "b"`` would
    replace it."""
    mapping = containers.std.map["int", "std::string"]([(0, "a"), (0, "b")])
    assert mapping[0] == "a"
    mapping[0] = "b"
    assert mapping[0] == "b"


def test_an_unordered_container_is_copied_into_the_ordered_one_of_its_kind() -> None:
    """An unordered spelling holds the same elements in an order C++ promises nothing of, so
    ``m = w`` of one ``std::multiset`` and one ``std::unordered_multiset`` inserts each
    element, as the copy assignment of one container into the other does."""
    std = containers.std
    kept: Any = std.multiset["float"]()
    references.assign_into(kept, std.unordered_multiset["float"]([1.0, 1.0, 2.0]))
    assert kept.count(1.0) == 2 and len(list(kept)) == 3
    pairs: Any = std.multimap["std::string", "float"]()
    references.assign_into(pairs, std.unordered_multimap["std::string", "float"]([("a", 1.0)]))
    assert pairs.count("a") == 1


def test_a_standard_string_compares_with_the_bytes_it_holds_as_cppyy_compares_them() -> None:
    # A ``std::string`` read back from a file is compared with the bytes a script wrote it
    # from, which cppyy makes true by converting those bytes to a ``std::string`` first.
    value = containers.std.string("foobar")
    assert value == b"foobar" and value == "foobar" and value == containers.std.string("foobar")
    assert not value == b"fooba" and not value == 7
    assert hash(value) == hash("foobar")


def test_a_standard_string_stores_through_its_value_as_a_reference_parameter_does() -> None:
    """A translated ``T &`` writes ``filled.value = text``, and a ``std::string`` here is the
    text: the property is the only way to take that write, and it keeps the object identity a
    cell handed across a call needs."""
    value = containers.std.string("before")
    value.value = "after"
    assert str(value) == "after" and value == "after"


def test_a_character_reference_into_an_empty_string_is_a_cell_that_has_no_value_yet() -> None:
    """``is_holding`` answers from the class: an ``ItemRef`` into a ``std::string`` that is
    still empty cannot be read, and being asked whether it *is* a cell must not read it."""
    from pycxx.std.cells import ItemRef, is_holding

    held = ItemRef(containers.std.string(""), 0)
    assert is_holding(held)
    with pytest.raises(IndexError):
        _ = held.value


def test_a_vector_of_smart_pointers_unwraps_one_braced_collection_of_them() -> None:
    """``std::vector<std::unique_ptr<T>> v{parts}``: braces around a container copy its elements."""

    class Item:
        def __init__(self, value: int) -> None:
            self.value = value

    first, second = Item(1), Item(2)
    parts = [first, second]
    held = containers.std.vector["std::unique_ptr<Item>"]([parts])
    assert len(held) == 2
    assert held[0] is first and held[1] is second
    nested = containers.std.vector["std::vector<int>"]([[1, 2]])
    assert len(nested) == 1 and list(nested[0]) == [1, 2]


def test_a_set_or_map_erases_a_range_through_iterators() -> None:
    """C++ erases through a set's or map's iterator, answering an iterator at what followed."""
    std = containers.std
    numbers: Any = std.set["int"]([1, 2, 3, 4])
    after = numbers.erase(numbers.begin(), numbers.end())
    assert list(numbers) == [] and after == numbers.end()
    first = std.set["int"]([1, 2, 3])
    following = first.erase(first.begin())
    assert list(first) == [2, 3] and following == first.begin()
    mapping: Any = std.map["int", "int"]({1: 1, 2: 2, 3: 3})
    stopped = mapping.erase(mapping.begin(), mapping.end())
    assert mapping.items() == [] and stopped == mapping.end()
    kept: Any = std.multiset["int"]([1, 2, 3])
    middle = kept.erase(kept.begin() + 1, kept.end())
    assert list(kept) == [1] and middle == kept.end()
