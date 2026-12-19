"""``<cerrno>``'s names as a translation calls them: errno set and read, the constants, strerror."""

from __future__ import annotations

from pycxx import run_source


def test_errno_the_constants_and_strerror_answer_through_the_translator(capsys) -> None:
    source = r"""
    #include <cerrno>
    #include <cstring>
    #include <cstdio>
    void p() {
       errno = EDOM;
       printf("%d\n", (int)(errno == EDOM));
       printf("%d\n", (int)(ERANGE != 0) + (int)(EILSEQ != 0));
       printf("%d\n", (int)(strlen(strerror(EDOM)) > 0));
    }
    """
    run_source(source, "p.C")
    assert capsys.readouterr().out == "1\n2\n1\n"
