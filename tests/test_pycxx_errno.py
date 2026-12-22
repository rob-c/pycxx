"""``errno``, which the library's failing calls leave behind and a program reads and sets."""

from __future__ import annotations

from pathlib import Path

import pytest

from pycxx import run_program
from pycxx.std import unistd

PROGRAM = r"""
#include <cerrno>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iostream>
#include <unistd.h>
void told(const char *what) {
   std::cout << what << " " << (errno == ENOENT) << " " << std::strerror(errno) << std::endl;
   errno = 0;
}
int main() {
   told("nothing");
   FILE *f = fopen("NAME/none", "r"); told("fopen");
   std::ifstream in("NAME/none"); told("ifstream");
   std::ofstream out("NAME/none/at/all"); told("ofstream");
   remove("NAME/none"); told("remove");
   rename("NAME/none", "NAME/some"); told("rename");
   symlink("NAME", "NAME/none/link"); told("symlink");
   errno = EACCES; perror("mine"); perror("");
   printf("%s\n", strerror(ENOTDIR));
   return 0;
}
"""


def test_errno_says_why_the_last_call_that_failed_did(
    tmp_path: Path, capfd: pytest.CaptureFixture[str]
) -> None:
    source = tmp_path / "why.cpp"
    source.write_text(PROGRAM.replace("NAME", str(tmp_path)))
    run_program([source], use_cache=False)
    out, err = capfd.readouterr()
    first, *rest = out.splitlines()
    assert first.startswith("nothing 0 ")
    calls = ("fopen", "ifstream", "ofstream", "remove", "rename", "symlink")
    assert rest == [f"{call} 1 No such file or directory" for call in calls] + ["Not a directory"]
    assert err == "mine: Permission denied\nPermission denied\n"


def test_mkstemp_fills_in_six_characters_and_refuses_a_whole_name_that_is_taken(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    drawn = iter("aaaaaa" "aaaaaa" "bbbbbb")
    monkeypatch.setattr(unistd.secrets, "choice", lambda _: next(drawn))
    for six in ("aaaaaa", "bbbbbb"):  # the second time the first name is taken
        assert unistd.mkstemp_name(tmp_path / "a-XXXXXX.txt") == str(tmp_path / f"a-{six}.txt")
    with pytest.raises(FileExistsError):
        unistd.mkstemp(tmp_path / "a-aaaaaa.txt")
