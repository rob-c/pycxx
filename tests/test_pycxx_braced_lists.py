"""A braced list is built as what it is given to: the program's own class, or a container.

``std::vector<Sample> data{{"a", 0u, {"f*.root"}, {{{"tree", "f.root"}}}}}`` names no type
inside its braces: C++ works each one out from what it initialises - an element of the
vector, a parameter of ``Sample``'s constructor, a field of an aggregate. A library's
container can turn a list of numbers into its elements, and cannot build a class only the
program knows, so the translation builds those where it can see the type. What each program
prints here is what it prints compiled.
"""

from __future__ import annotations

from pathlib import Path

from pycxx import run_program, translate
from pycxx.runtime import moved_in

#: A fixture as ROOT's ``dataframe_datasetspec.cxx`` writes its own: samples of file globs
#: and, per glob, the trees it matches - a class with a constructor holding an aggregate.
FIXTURE = r"""
#include <cstdio>
#include <string>
#include <vector>
typedef unsigned long long Entry;
struct Tree { std::string tree; std::string file; Entry start; Entry end; };
struct Sample {
   std::string name;
   std::vector<std::string> globs;
   std::vector<std::vector<Tree>> trees;
   Sample(const std::string &n, const std::vector<std::string> &g,
          const std::vector<std::vector<Tree>> &t) : name(n), globs(g), trees(t) {}
   unsigned long long Ends(const std::vector<Tree> &more) const {
      unsigned long long n = 0;
      for (const auto &group : trees) for (const auto &t : group) n += t.end;
      for (const auto &t : more) n += t.end;
      return n;
   }
};
std::vector<Sample> data{
   {"simulated", {"f0*.root"}, {{{"tree", "f0.root", 0u, 4u}, {"tree", "f00.root", 4u, 9u}}}},
   {"real", {"f1.root", "f11*.root"},
    {{{"subTree", "f1.root", 15u, 22u}}, {{"subTree", "f11.root", 22u, 30u}}}}};
size_t count(const std::vector<std::string> &v) { return v.size(); }
Tree made() { return {"m", "f", 5u, 6u}; }
int main() {
   for (const auto &d : data) {
      printf("%s %zu %zu:", d.name.c_str(), d.globs.size(), d.trees.size());
      for (const auto &group : d.trees)
         for (const auto &t : group)
            printf(" %s/%s[%llu,%llu]", t.file.c_str(), t.tree.c_str(), t.start, t.end);
      printf("\n");
   }
   Sample s{"n", {"g", "h"}, {{{"t", "f", 0u, 1u}}}};
   printf("%zu %zu %s %llu\n", count({"a", "b", "c"}), s.globs.size(), s.trees[0][0].file.c_str(),
          s.Ends({{"u", "v", 2u, 3u}}));
   std::vector<Tree> v;
   v.push_back({"p", "q", 7u, 8u});
   v.push_back(made());
   printf("%zu %llu %llu\n", v.size(), v[0].end, v[1].end);
   v = {{"x", "y", 11u, 12u}};
   Tree one = {"c", "d", 3u, 4u};
   one = {"e", "f", 13u, 14u};
   printf("%zu %llu %llu\n", v.size(), v[0].end, one.end);
   return 0;
}
"""

#: What ``c++ -std=c++17`` makes of it prints.
PRINTED = """simulated 1 1: f0.root/tree[0,4] f00.root/tree[4,9]
real 2 2: f1.root/subTree[15,22] f11.root/subTree[22,30]
3 2 f 4
2 8 6
1 12 14
"""


def test_a_fixture_of_nested_braced_lists_is_the_objects_cxx_builds(tmp_path: Path, capsys) -> None:
    source = tmp_path / "fixture.cxx"
    source.write_text(FIXTURE)
    assert run_program([source], use_cache=False) == 0
    assert capsys.readouterr().out == PRINTED


def test_each_braced_list_is_built_as_the_class_or_container_it_fills() -> None:
    python = translate(FIXTURE, "fixture.cxx")
    assert "Sample('simulated', CXX.std.vector['std::string'](['f0*.root'])," in python
    assert "CXX.std.vector['Tree']([Tree('tree', 'f0.root', 0, 4), Tree('tree'," in python
    assert "count(CXX.std.vector['std::string'](['a', 'b', 'c']))" in python
    assert "s.Ends(CXX.std.vector['Tree']([Tree('u', 'v', 2, 3)]))" in python
    assert "v.push_back(Tree('p', 'q', 7, 8))" in python
    # ``v = {{...}}`` is C++'s ``operator=(initializer_list)``: the container ``v`` already is
    # is refilled, not replaced, so a tree branch holding ``v``'s address goes on reading it.
    assert "assign_into(v, [Tree('x', 'y', 11, 12)])" in python
    assert "one = Tree('e', 'f', 13, 14)" in python


def test_what_names_no_class_of_the_programs_is_left_the_list_it_was() -> None:
    """A library builds its own from a list: a container of numbers, a class it declares,
    an argument of a function of its own - and a pointer is no object to build."""
    source = """
    #include <vector>
    struct Own { int a; };
    void take(Own *p, int n);
    void f(std::vector<Own> *held) {
       std::vector<std::vector<int>> rows{{1, 2}, {3}};
       std::map<std::string, Own> named{{"k", {1}}};
       Lib made{1, {2, 3}};
       Lib::Call({4, 5}, {{6}});
       made.push_back({7, 8});
       held->push_back({9});
       take({}, {10});
    }
    """
    python = translate(source, "f.C")
    assert "CXX.std.vector['std::vector<int>']([[1, 2], [3]])" in python
    assert "[['k', [1]]]" in python
    assert "CXX.Lib(1, [2, 3])" in python and "CXX.Lib.Call([4, 5], [[6]])" in python
    assert "made.push_back([7, 8])" in python and "push_back([9])" in python
    assert "take([], [10])" in python


def test_an_aggregate_given_one_braced_list_takes_its_fields_as_the_arguments() -> None:
    """``P({1, 2.0})``: C++ initialises an aggregate field by field from the one braced list,
    which is the member-wise constructor the translation emits - not one value the first
    field is given, which is what the list alone would be."""
    source = """
    #include <vector>
    struct P { short a; float b; };
    struct Single { std::vector<int> v; };
    struct Made {
       Made(int n);
    };
    void f() {
       P p({3, 30.0});
       std::vector<P> v;
       v.emplace_back(P({4, 40.0}));
       Single one({1, 2, 3});
       Made m({4, 5});
    }
    """
    python = translate(source, "f.C")
    assert "p = P(3, 30.0)" in python
    assert "v.emplace_back(P(4, 40.0))" in python
    # A single field takes the whole list: the clauses are the one field's own value, and a
    # class with a constructor of its own reads the list as the one parameter it has.
    assert "one = Single(CXX.std.vector['int']([1, 2, 3]))" in python
    assert "m = Made([4, 5])" in python


def test_a_class_with_constructors_takes_the_one_of_as_many_parameters() -> None:
    source = """
    #include <vector>
    struct In { int a; int b; };
    struct Out {
       Out(int n);
       Out(const std::vector<In> &all, const In &one);
       Out(int a, int b, int c);
    };
    void f() {
       Out two{{{1, 2}, {3, 4}}, {5, 6}};
       Out three{7, 8, 9};
       Out more{1, 2, 3, {4}};
    }
    """
    python = translate(source, "f.C")
    assert "two = Out(CXX.std.vector['In']([In(1, 2), In(3, 4)]), In(5, 6))" in python
    assert "three = Out(7, 8, 9)" in python
    assert "more = Out(1, 2, 3, [4])" in python  # no constructor takes four: as written


#: A vector given only a count is that many objects, each its own.
COUNTED = r"""
#include <cstdio>
#include <string>
#include <vector>
struct Spec {
   std::vector<std::string> names;
   void Add(const std::string &name) { names.push_back(name); }
};
int main() {
   std::vector<Spec> specs(3);
   specs[0].Add("a");
   specs[2].Add("b");
   specs[2].Add("c");
   std::vector<int> numbers(2);
   std::vector<std::string> words(2);
   std::vector<Spec *> pointers(2);
   printf("%zu %zu %zu | %d %zu %d\n", specs[0].names.size(), specs[1].names.size(),
          specs[2].names.size(), numbers[1], words[1].size(), pointers[0] == nullptr);
   return 0;
}
"""


def test_a_vector_given_a_count_holds_that_many_objects_each_its_own(
    tmp_path: Path, capsys
) -> None:
    source = tmp_path / "counted.cxx"
    source.write_text(COUNTED)
    assert run_program([source], use_cache=False) == 0
    assert capsys.readouterr().out == "1 0 2 | 0 0 1\n"  # as it prints compiled
    python = translate(COUNTED, "counted.cxx")
    assert "default_filled(CXX.std.vector['Spec'](3), lambda: Spec())" in python
    assert "numbers = CXX.std.vector['int'](2)" in python
    assert "words = CXX.std.vector['std::string'](2)" in python
    assert "pointers = CXX.std.vector['Spec*'](2)" in python
    filled = translate("void f(double x) { std::vector<LibBox> a(3), b(x), c(3, 4); }", "f.C")
    assert filled.count("default_filled") == 1 and "lambda: CXX.LibBox()" in filled


def test_new_uses_the_list_constructor_only_for_braces(tmp_path: Path, capsys) -> None:
    source = tmp_path / "heap.cxx"
    source.write_text(r"""
#include <vector>
#include <cstdio>
int main() {
   auto p = new std::vector<float>{1.0, 2.0};
   auto q = new std::vector<float>(1, 2.0);
   auto r = new std::vector<int>{3};
   auto s = new std::vector<int>{};
   printf("%d %.1f %.1f %d %.1f %d %d %d\n", int(p->size()), p->at(0), p->at(1),
          int(q->size()), q->at(0), int(r->size()), r->at(0), int(s->size()));
   delete p; delete q; delete r; delete s;
}
""")
    assert run_program([source], use_cache=False) == 0
    assert capsys.readouterr().out == "2 1.0 2.0 1 2.0 1 3 0\n"


#: Each class says when it is copied; what each line prints is what clang's program prints,
#: with room reserved so that no vector moves what it holds to a bigger place.
MOVED = r"""
#include <cstdio>
#include <vector>
struct Moves {
   int n = 0;
   Moves() = default;
   Moves(int i) : n(i) {}
   Moves(Moves &&) = default;
   Moves(const Moves &o) : n(o.n) { printf("copy %d\n", n); }
};
struct Copies {
   int n = 0;
   Copies() = default;
   Copies(int i) : n(i) {}
   Copies(const Copies &o) : n(o.n) { printf("only copy %d\n", n); }
};
int main()
{
   std::vector<Moves> v(2);
   v.reserve(9);
   v.push_back(Moves(1));
   v.push_back(Moves{2});
   v.push_back({3});
   Moves kept(4);
   v.push_back(kept);
   kept.n = 5;
   printf("%zu %d %d %d %d\n", v.size(), v[2].n, v[3].n, v[4].n, v[5].n);
   Moves again = v[2];
   std::vector<Copies> w;
   w.reserve(9);
   w.push_back(Copies(6));
   printf("%d %d\n", again.n, w[0].n);
   return 0;
}
"""


def test_an_object_made_for_a_container_is_moved_in_and_one_with_a_name_is_copied(
    tmp_path: Path, capsys
) -> None:
    source = tmp_path / "moved.cxx"
    source.write_text(MOVED)
    assert run_program([source], use_cache=False) == 0
    assert capsys.readouterr().out == "copy 4\n6 1 2 3 4\ncopy 1\nonly copy 6\n1 6\n"


def test_what_has_no_attributes_is_stored_as_the_container_stores_it() -> None:
    held: list[object] = []
    moved_in(held.append, 3)
    assert held == [3]


#: As ``clang++`` prints it.
TAKEN = r"""
#include <cstdio>
#include <map>
#include <vector>
struct Held { int n = 1; };
int main()
{
   std::vector<Held> v(3);
   std::map<int, Held> m;
   Held four;
   four.n = 4;
   m[7] = four;
   Held a = v[0], b = v.at(1), c = v.back(), d = m[7];
   a.n = b.n = c.n = d.n = 9;
   Held &there = v[0];
   there.n = 5;
   printf("%d %d %d %d\n", v[0].n, v[1].n, v[2].n, m[7].n);
   return 0;
}
"""


def test_a_variable_made_of_a_containers_element_is_another_object(tmp_path: Path, capsys) -> None:
    source = tmp_path / "taken.cxx"
    source.write_text(TAKEN)
    assert run_program([source], use_cache=False) == 0
    assert capsys.readouterr().out == "5 1 1 4\n"


#: ``std::string`` given braces rather than parentheses: C++ fills it from the list -
#: one ``const char *`` item is the text, characters are the text they spell - where a
#: member of an aggregate is initialised the same way as a variable is.
SPELLED = r"""
#include <cstdio>
#include <string>
struct Mat { std::string name; double z; };
void spelled() {
   Mat mat{{"Si"}, 14.0};
   std::string one{"Fe"};
   std::string spelled = {"U"};
   std::string chars{'a', 'b'};
   printf("%s %s %s %s %g\n", mat.name.c_str(), one.c_str(), spelled.c_str(), chars.c_str(), mat.z);
}
int main() {
   spelled();
   return 0;
}
"""


def test_a_braced_list_given_a_string_is_the_text_that_list_spells(tmp_path: Path, capsys) -> None:
    """A string class is no container the runtime fills from a list: ``{"Si"}`` is the text
    ``Si`` - the constructor the ``const char *`` item reaches - and ``{'a', 'b'}`` is ``ab``,
    the ``initializer_list<char>`` one. Fields of an aggregate are initialised as variables
    are, so a struct's ``std::string`` member takes its braces the same way."""
    python = translate(SPELLED, "spelled.cxx")
    assert "mat = Mat(cstr('Si'), 14.0)" in python
    assert "one = cstr('Fe')" in python and "spelled = cstr('U')" in python
    assert "chars = chr(ord('a')) + chr(ord('b'))" in python
    source = tmp_path / "spelled.cxx"
    source.write_text(SPELLED)
    assert run_program([source], use_cache=False) == 0
    assert capsys.readouterr().out == "Si Fe U ab 14\n"


#: An array of aggregates, braced as ROOT's ``test_material_units.cxx`` braces its rows: a
#: string member given its own braces, a text from a call, and a rank-2 grid beside it.
ROWS = r"""
#include <cstdio>
#include <string>
struct Row { std::string name; double z; };
const char *name_of(int i) { return i ? "Fe" : "Si"; }
Row rows[2] = {{{name_of(0)}, 14.0}, {{name_of(1)}, 26.0}};
int main() {
   printf("%s %g %s %g\n", rows[0].name.c_str(), rows[0].z, rows[1].name.c_str(), rows[1].z);
   Row grid[2][2] = {{{{name_of(0)}, 1.5}, {{name_of(1)}, 2.5}},
                     {{{name_of(1)}, 3.5}, {{name_of(0)}, 4.5}}};
   printf("%s %g %s %g\n", grid[0][1].name.c_str(), grid[0][1].z, grid[1][1].name.c_str(),
          grid[1][1].z);
   Row *held = new Row[2]{{{"Si"}, 7.0}, {{"U"}, 8.0}};
   printf("%s %g %s %g\n", held[0].name.c_str(), held[0].z, held[1].name.c_str(), held[1].z);
   return 0;
}
"""


def test_an_array_of_aggregates_is_one_object_per_braced_clause(tmp_path: Path, capsys) -> None:
    """``Row rows[2] = {{{"Si"}, 14.0}, ...}`` builds two ``Row``: a clause of an array of the
    program's classes initialises an element, and each of its own clauses the element's fields -
    a list handed the clauses as they stand left ``rows[0]`` a Python list, so a field read
    from it raised rather than answering the member. A rank-2 array is a row of clauses, and
    ``new Row[2]{...}`` an array's too."""
    python = translate(ROWS, "rows.cxx")
    built = "array('Row', 2, [Row(cstr(name_of(0)), 14.0), Row(cstr(name_of(1)), 26.0)], make=Row)"
    assert built in python
    assert "[[Row(cstr(name_of(0)), 1.5), Row(cstr(name_of(1)), 2.5)]" in python
    assert "[Row(cstr('Si'), 7.0), Row(cstr('U'), 8.0)]" in python
    source = tmp_path / "rows.cxx"
    source.write_text(ROWS)
    assert run_program([source], use_cache=False) == 0
    assert capsys.readouterr().out == "Si 14 Fe 26\nFe 2.5 Si 4.5\nSi 7 U 8\n"


def test_an_initializer_list_of_pairs_builds_each_pair(tmp_path: Path, capsys) -> None:
    """``std::initializer_list<std::pair<double,double>>{{a, b}, ...}`` holds pairs, not
    lists: C++ builds each element as the pair its type names before the loop sees it."""
    source = tmp_path / "pairs.cxx"
    source.write_text(r"""
    #include <cstdio>
    #include <initializer_list>
    #include <utility>
    int main() {
        auto limits = std::initializer_list<std::pair<double, double>>{{0.1, 1.5}, {-0.3, 2.0}};
        for (auto item : limits)
            printf("%g %g\n", item.first, item.second);
        return 0;
    }
    """)
    assert run_program([source], use_cache=False) == 0
    assert capsys.readouterr().out == "0.1 1.5\n-0.3 2\n"
