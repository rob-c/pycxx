"""Tuples as the elements of containers: converted, compared, copied and made of nothing."""

from __future__ import annotations

import copy

import pytest

from pycxx.std.containers import std


def test_a_vector_converts_each_value_of_a_tuple_to_its_own_type():
    rows = std.vector["std::tuple<float,int,bool>"]()
    rows.emplace_back(0.1, 2.9, 1)
    rows.push_back((1.5, 3, False))
    rows.push_back([2.5, 4, True])
    assert rows[0] == (0.10000000149011612, 2, True)
    assert std.get[1](rows[1]) == 3
    assert [type(value) for value in rows[2]] == [float, int, bool]


def test_a_tuple_nothing_was_given_for_holds_each_types_zero():
    rows = std.vector["tuple<double,string>"](2)
    assert rows[1] == (0.0, "")
    assert type(rows[0]).__cpp_name__ == "tuple<double,string>"


def test_a_map_keeps_a_copy_of_a_tuple_of_one_value_and_of_several():
    ones = std.map["int", "std::tuple<float>"]()
    ones[3] = std.make_tuple(0.5)
    ones[4] = (2.5,)
    assert [tuple(ones[key]) for key in (3, 4)] == [(0.5,), (2.5,)]
    held = std.map["string", "std::tuple<int,float>"]()
    held["a"] = std.make_tuple(1, 2.5)
    assert held["a"] == (1, 2.5)
    assert copy.deepcopy(held["a"]) == (1, 2.5)


def test_a_tuple_stands_inside_a_pair():
    rows = std.vector["std::pair<int,std::tuple<int,float>>"]()
    rows.push_back([1, [2, 3.5]])
    assert rows[0].second == (2, 3.5)


def test_a_pair_is_taken_where_a_tuple_of_two_is_held():
    rows = std.vector["std::tuple<int,float>"]()
    rows.push_back(std.make_pair(1, 2.5))
    assert rows[0] == (1, 2.5)


def test_a_tuple_of_a_type_nothing_declares_is_refused_by_that_types_name():
    with pytest.raises(TypeError, match="triple<int>"):
        std.vector["std::tuple<triple<int>,int>"]
