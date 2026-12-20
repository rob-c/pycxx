"""A template's value parameter given an enumerator: the default is the number it stands for.

``template <typename CollectionT, Int_t CollectionKind = ROOT::kSTLvector>`` is what ROOT's
ntuple tests write, and a macro writes an enumerator wherever C++ needs a number. An
instance can only be made where that default is a number the translator knows, so the
enumeration's items in order - the first zero, each after one more - answer it.
"""

from __future__ import annotations

from pycxx import translation


def test_a_default_of_an_enumerator_lets_the_template_be_instantiated() -> None:
    """``Proxy<int>`` with ``Kind`` defaulted to ``kSTLvector`` is the instance ``Proxy<int, 1>``,
    and the body reads the number through the default as much as through a written argument."""
    made = translation(
        """
        enum ECollectionType { kSTLvector = 1, kSTLlist = 2 };
        template <typename T, int Kind = kSTLvector> class Proxy {
           public: int kind() { return Kind; } };
        void p() { Proxy<int> one; (void)one.kind(); }
        """
    ).python
    assert "class Proxy__int_1" in made
    assert "one.kind()" in made


def test_an_enumerator_named_through_its_namespace_is_the_same_number() -> None:
    """``ROOT::kSTLvector`` written outside ``ROOT`` and ``kSTLvector`` inside it are one
    enumerator, so either spelling of a default gives the one instance."""
    made = translation(
        """
        namespace ROOT { enum ECollectionType { kSTLvector = 1 }; }
        template <typename T, int Kind = ROOT::kSTLvector> class Proxy {
           public: int kind() { return Kind; } };
        void p() { Proxy<int> one; (void)one.kind(); }
        """
    ).python
    assert "class Proxy__int_1" in made


def test_an_enumerator_as_an_array_size_gives_the_array_its_extent() -> None:
    """``int a[kSize]``: C++ reads the enumerator's number when it lays the array out, so the
    extent is known - ``sizeof`` of it is the twelve bytes of three ``int``s."""
    made = translation(
        """
        enum { kSize = 3 };
        void p() { int arr[kSize] = {1, 2, 3}; printf("%lu", (unsigned long)sizeof(arr)); }
        """
    ).python
    assert "array('int', kSize, [1, 2, 3])" in made
    assert "printf('%lu', 12)" in made


def test_a_scoped_enumerator_is_the_value_a_specialisation_is_keyed_by() -> None:
    """``Kind::kUnknown`` is an ``enum class``'s name, so no scope around it holds it: the
    enumeration the qualifier names is the one that gives the number, and a specialisation
    keyed by it is the class an instance with that default is.

    ROOT's ``RColumnElement<bool, ENTupleColumnType::kUnknown>`` is such a specialisation,
    and without the number it is one for arguments the translator cannot work out.
    """
    made = translation(
        """
        enum class Kind { kUnknown = 0, kReal = 1 };
        template <typename T, Kind K = Kind::kUnknown> class Box {
           public: int which() { return 0; } };
        template <> class Box<bool, Kind::kUnknown> {
           public: int which() { return 7; } };
        int p() { Box<bool> b; Box<int> i; return 10 * b.which() + i.which(); }
        """
    ).python
    assert "class Box__bool_0" in made
    assert "Box__bool_0()" in made
    assert "Box__int_0()" in made
