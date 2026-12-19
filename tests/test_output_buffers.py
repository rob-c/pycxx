"""Stream formatting belongs to the output stream even while its destination changes."""

from io import StringIO

from pycxx.std.streams import endl, hex, ostream, ostringstream, streambuf


def test_nested_buffer_swaps_preserve_identity_and_formatting():
    file = StringIO()
    output = ostream(file)
    original = output.rdbuf()
    saved = ostringstream("prefix")
    assert output.rdbuf(saved.rdbuf()) is original
    assert output.redirected
    output << hex << 31 << endl
    second = streambuf()
    assert output.rdbuf(second) is saved.rdbuf()
    output << 32
    assert output.rdbuf(original) is second
    assert not output.redirected
    output << 33
    saved << 34
    assert file.getvalue() == "21"
    assert saved.str() == "prefix1f\n34"
    assert second.str() == "20"
    assert original.sputn("ab", 1) == 1
    original.flush()
    assert file.getvalue() == "21a"


def test_replacing_the_contents_keeps_an_installed_string_buffer():
    source, dest = ostringstream(), ostringstream()
    original = source.rdbuf(dest.rdbuf())
    source << "old"
    dest.str("new")
    source << "!"
    source.rdbuf(original)
    assert source.str() == ""
    assert dest.str() == "new!"
