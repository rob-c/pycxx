"""``std::ios_base``'s names and the stream state they set, as translated C++ asks for them."""

from __future__ import annotations

from pycxx import run_source


def test_setstate_and_rdstate_through_the_translator(capsys) -> None:
    """``in.setstate(std::ios_base::failbit)`` fails the stream, and ``rdstate()`` reads
    back the same bit - the shape ``roottest``'s macros and ``tSemaphore.C`` use."""
    source = r"""
    #include <sstream>
    void state() {
       std::istringstream in("1");
       printf("%d\n", (int)in.good());
       in.setstate(std::ios_base::failbit);
       printf("%d %d\n", (int)in.fail(), (int)(in.rdstate() == std::ios_base::failbit));
       in.clear();
       printf("%d\n", (int)(in.rdstate() == std::ios_base::goodbit));
    }
    """
    run_source(source, "state.C")
    assert capsys.readouterr().out == "1\n1 1\n1\n"


def test_the_format_flag_names_resolve_to_one_value_each(capsys) -> None:
    """``std::ios_base::hex`` answers, and the mask is its members' bits - what
    ``ostr.setf(ios_base::hex)`` hands the stream, as ``cmspb_orig.C`` writes it."""
    source = r"""
    #include <ios>
    void flags() {
       std::ios_base::fmtflags f = std::ios_base::hex;
       printf("%d %d\n", (int)(f == std::ios_base::hex),
              (int)(std::ios_base::basefield
                    == (std::ios_base::dec | std::ios_base::oct | std::ios_base::hex)));
    }
    """
    run_source(source, "flags.C")
    assert capsys.readouterr().out == "1 1\n"
