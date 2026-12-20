"""``std::set`` of a class's objects: keyed by the ``<`` and ``==`` the class declares.

A Python set hashes its elements, and a class that says what equality is - a translated
``operator==`` - has no hash to give, so a ``set<CustomStruct>`` a macro fills raised
"unhashable type: 'CustomStruct'".  C++ asks an ordered set for no hash: it is the ``<``
the class declares, and ``==``'s answer for an element already held.
"""

from __future__ import annotations

from pycxx import run_source


def test_a_set_of_objects_holds_each_of_them_once_and_in_order(capsys) -> None:
    """The elements a program inserts twice are held once, iteration gives the ``<`` order,
    and ``count``/``erase`` answer for an element equal to the one asked about."""
    source = r"""
    #include <cstdio>
    #include <set>
    struct Item {
       int a;
       bool operator<(const Item &other) const { return a < other.a; }
       bool operator==(const Item &other) const { return a == other.a; }
    };
    void sets()
    {
       std::set<Item> held;
       held.insert(Item{2});
       held.insert(Item{1});
       held.insert(Item{2});
       printf("%d", (int)held.size());
       for (const auto &item : held) printf(" %d", item.a);
       printf(" %d %d", (int)held.count(Item{1}), (int)held.erase(Item{1}));
       printf(" %d\n", (int)held.size());
    }
    """
    run_source(source, "sets.C")
    assert capsys.readouterr().out == "2 1 2 1 1 1\n"


def test_a_multiset_of_objects_counts_the_copies_it_holds(capsys) -> None:
    """``std::multiset`` keeps every insertion, so the same object twice is two entries and
    ``count`` says so - the tally a ``set`` keeps as one."""
    source = r"""
    #include <cstdio>
    #include <set>
    struct Item {
       int a;
       bool operator<(const Item &other) const { return a < other.a; }
       bool operator==(const Item &other) const { return a == other.a; }
    };
    void multisets()
    {
       std::multiset<Item> held;
       held.insert(Item{2});
       held.insert(Item{1});
       held.insert(Item{2});
       printf("%d %d %d\n", (int)held.size(), (int)held.count(Item{2}), (int)held.erase(Item{2}));
    }
    """
    run_source(source, "multisets.C")
    assert capsys.readouterr().out == "3 2 2\n"


def test_an_unordered_set_of_objects_needs_only_the_equality_the_class_declares(capsys) -> None:
    """``std::unordered_set`` is the ``std::hash`` specialisation a program writes, which this
    program did not: C++ would not compile it, and a branch read from a file hands the runtime
    one - so what the stand-in promises is that equality alone decides which elements it holds.
    """
    source = r"""
    #include <cstdio>
    #include <unordered_set>
    struct Item {
       int a;
       bool operator==(const Item &other) const { return a == other.a; }
    };
    void usets()
    {
       std::unordered_set<Item> held;
       held.insert(Item{5});
       held.insert(Item{5});
       printf("%d %d\n", (int)held.size(), (int)held.count(Item{5}));
    }
    """
    run_source(source, "usets.C")
    assert capsys.readouterr().out == "1 1\n"
