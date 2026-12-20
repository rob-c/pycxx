"""A class declared inside a function belongs to that block, not to the program.

C++ scopes a class to the block that declares it, so two functions may each declare a
``struct Point`` with members of their own, and each use inside its function means its own.
ROOT's ``treeplayer_regressions`` declares four differently-shaped ``DatasetRAII`` structs,
one in each test case, and a translation that shares one of them between them writes the
wrong files.
"""

from __future__ import annotations

from pycxx import run_source, translate


def test_two_functions_declaring_a_struct_of_one_name_each_get_their_own(capsys) -> None:
    """``first``'s ``Point`` is an ``int`` and ``second``'s two ``double``s: the layout, the
    constructor and the offset of ``x`` are each declaration's own."""
    source = r"""
    #include <cstdio>
    void first()
    {
       struct Point { int x; };
       Point p{7};
       printf("%d %d\n", (int)sizeof(Point), p.x);
    }
    void second()
    {
       struct Point { double x; double y; };
       Point p{2.5, 3.5};
       printf("%d %f %f\n", (int)sizeof(Point), p.x, p.y);
    }
    void t()
    {
       first();
       second();
    }
    """
    python = translate(source, "t.C")
    assert "_cxx_layout_ = ('Point', (), (('x', 'int', '', ()),))" in python
    two_fields = "_cxx_layout_ = ('Point', (), (('x', 'double', '', ()), ('y', 'double', '', ())))"
    assert two_fields in python
    run_source(source, "t.C")
    assert capsys.readouterr().out == "4 7\n16 2.500000 3.500000\n"


def test_a_local_class_of_one_functions_own_methods_is_not_the_others(capsys) -> None:
    """Each declaration brings its own methods: a ``Write`` of the first that the second never
    declares is not written into the second's class."""
    source = r"""
    #include <cstdio>
    void first()
    {
       struct Box {
          int value{1};
          void Write() { printf("first %d\n", value); }
       } box;
       box.Write();
    }
    void second()
    {
       struct Box {
          double value{2.5};
          double Twice() { return 2 * value; }
       } box;
       printf("second %f\n", box.Twice());
    }
    void t()
    {
       first();
       second();
    }
    """
    python = translate(source, "t.C")
    assert python.count("def Write(") == 1
    run_source(source, "t.C")
    assert capsys.readouterr().out == "first 1\nsecond 5.000000\n"
