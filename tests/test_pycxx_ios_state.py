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


def test_setf_and_unsetf_change_the_base_the_stream_writes(capsys) -> None:
    """``ostr.unsetf(dec); ostr.setf(hex)`` writes hexadecimal, exactly as
    ``cmspb_orig.C`` changes a number's base - and what a stream's own
    ``setf`` answers is the flags it replaced, which C++ gives back."""
    source = r"""
    #include <sstream>
    void base() {
       std::ostringstream o;
       o << 255 << " ";
       o.unsetf(std::ios_base::dec);
       o.setf(std::ios_base::hex);
       o << 255 << " ";
       o.unsetf(std::ios_base::hex);
       o.setf(std::ios_base::oct);
       o << 255;
       printf("%s\n", o.str().c_str());
       std::ostringstream p;
       std::ios_base::fmtflags was = p.setf(std::ios_base::hex);
       printf("%d\n", (int)((was & std::ios_base::basefield) == std::ios_base::dec));
    }
    """
    run_source(source, "base.C")
    assert capsys.readouterr().out == "255 ff 377\n1\n"


def test_a_failed_extraction_stores_zero_and_sets_failbit_without_the_eof_bit(capsys) -> None:
    """``is >> v`` of text that is not a number stores the zero C++11 says and fails the
    stream - without the eof bit, which the reference machine's library leaves down
    because the read never reached the end of the text, and bad() with it."""
    source = r"""
    #include <sstream>
    void failed() {
       std::istringstream is("abc");
       int v = 99;
       is >> v;
       printf("v=%d fail=%d state=%d eof=%d bad=%d\n", v, (int)is.fail(),
              (int)(is.rdstate() == std::ios_base::failbit), (int)is.eof(), (int)is.bad());
    }
    """
    run_source(source, "failed.C")
    assert capsys.readouterr().out == "v=0 fail=1 state=1 eof=0 bad=0\n"


def test_the_eof_bit_follows_the_last_extraction_and_a_later_read_stores_nothing(capsys) -> None:
    """``is >> a >> b >> c`` off the end of the text sets eofbit and not failbit - the
    read took its characters first - and a read through a stream already at its end
    stores nothing at all, as C++'s sentry fails before the extraction runs."""
    source = r"""
    #include <sstream>
    void ended() {
       std::istringstream is("1 2 3");
       int a, b, c;
       is >> a >> b >> c;
       printf("eof=%d fail=%d\n", (int)is.eof(), (int)is.fail());
       int d = 7;
       is >> d;
       printf("d=%d eof=%d fail=%d\n", d, (int)is.eof(), (int)is.fail());
    }
    """
    run_source(source, "ended.C")
    assert capsys.readouterr().out == "eof=1 fail=0\nd=7 eof=1 fail=1\n"


def test_a_file_that_cannot_open_leaves_failbit_without_the_eof_bit(capsys) -> None:
    """``std::ifstream in("no such path")`` fails the open with failbit alone - the end
    of nothing was never reached - so a getline through it reads no line and answers
    the stream's falsity, which the free ``std::getline`` gives back."""
    source = r"""
    #include <fstream>
    #include <string>
    void missing() {
       std::ifstream in("/no-such-dir-at-all/none.txt");
       std::string line;
       bool ok = static_cast<bool>(std::getline(in, line));
       printf("%s line=<%s>\n", ok ? "got" : "none", line.c_str());
       printf("%d %d\n", (int)in.eof(), (int)in.fail());
    }
    """
    run_source(source, "missing.C")
    assert capsys.readouterr().out == "none line=<>\n0 1\n"


def test_an_ofstream_that_cannot_open_answers_failbit_and_no_truth(capsys) -> None:
    """``std::ofstream f("/no-such-dir/out.txt")`` is closed, failed and false - the
    state C++'s own open failure leaves, which ``rdstate()`` reads back as the fail
    bit and ``if (!f)`` asks of one."""
    source = r"""
    #include <fstream>
    void refused() {
       std::ofstream f("/no-such-dir-at-all/out.txt");
       printf("%s %s\n", f.is_open() ? "open" : "closed", f.fail() ? "fail" : "good");
       printf("%d %d %d\n", (int)f.rdstate(), (int)f.bad(), (int)f.good());
       if (!f) printf("bad\n"); else printf("good\n");
    }
    """
    run_source(source, "refused.C")
    assert capsys.readouterr().out == "closed fail\n4 0 0\nbad\n"


def test_bad_stays_down_on_both_kinds_of_reading_stream(capsys) -> None:
    """``bad()`` is the bit a broken device raises, which neither a file read as one
    text nor a string held in one place can - the state the reference machine's
    library answers on both, whatever else has happened to them."""
    source = r"""
    #include <fstream>
    #include <sstream>
    void unbroken() {
       std::ifstream in("/no-such-dir-at-all/none.txt");
       printf("file=%d\n", (int)in.bad());
       std::istringstream is("abc");
       int v = 99;
       is >> v;
       printf("string=%d\n", (int)is.bad());
    }
    """
    run_source(source, "unbroken.C")
    assert capsys.readouterr().out == "file=0\nstring=0\n"


def test_openmode_values_combine_with_or_as_one_mask(tmp_path, capsys) -> None:
    """``std::ios::in | std::ios::out`` is one openmode value, as C++'s bitmask type
    builds - the mode a ``std::fstream`` is handed, which it reads as one."""
    (tmp_path / "w1.txt").write_text("alpha\nbeta\n")
    source = r"""
    #include <fstream>
    void mode() {
       std::ios::openmode m = std::ios::in | std::ios::out;
       printf("mode-ok\n");
       std::fstream f("__PATH__", std::ios::in | std::ios::out);
       printf("%s\n", f.is_open() ? "open" : "closed");
    }
    """.replace("__PATH__", str(tmp_path / "w1.txt"))
    run_source(source, "mode.C")
    assert capsys.readouterr().out == "mode-ok\nopen\n"


def test_a_fstream_opens_closes_and_reads_its_file(tmp_path, capsys) -> None:
    """``std::fstream f; f.open(path, std::ios::in)`` opens, reads a line where the
    file is, and ``close()`` answers closed - the open and the state a default-made
    fstream keeps, which a program that reopens one relies on."""
    (tmp_path / "w1.txt").write_text("alpha\nbeta\n")
    source = r"""
    #include <fstream>
    #include <string>
    void reopen() {
       std::fstream f;
       f.open("__PATH__", std::ios::in);
       printf("%s\n", f.is_open() ? "open" : "closed");
       std::string line;
       std::getline(f, line);
       printf("%s\n", line.c_str());
       f.close();
       printf("%s\n", f.is_open() ? "open" : "closed");
    }
    """.replace("__PATH__", str(tmp_path / "w1.txt"))
    run_source(source, "reopen.C")
    assert capsys.readouterr().out == "open\nalpha\nclosed\n"


def test_a_fstream_writes_where_reading_left_its_one_position(tmp_path, capsys) -> None:
    """``std::fstream`` keeps one position: ``<<`` after a ``getline`` writes at the
    place reading stopped, which a reader of the file sees - measured of the machine's
    libc++, whose buffer writes the ``XY`` past the read line and not over the file."""
    path = tmp_path / "io.txt"
    source = r"""
    #include <fstream>
    #include <string>
    void both() {
       { std::ofstream f("__PATH__"); f << "abcdef" << std::endl; }
       std::fstream f("__PATH__", std::ios::in | std::ios::out);
       std::string line;
       std::getline(f, line);
       printf("%s\n", line.c_str());
       f << "XY" << std::endl;
       f.close();
       std::ifstream chk("__PATH__");
       std::getline(chk, line);
       printf("%s\n", line.c_str());
    }
    """.replace("__PATH__", str(path))
    run_source(source, "both.C")
    assert capsys.readouterr().out == "abcdef\nabcdef\n"
    assert path.read_text() == "abcdef\nXY\n"
