"""Threads that share ``cout``: whose line is written when, with the threads made to meet."""

from __future__ import annotations

import io
import threading

import pytest

from pycxx.std import streams, turns
from pycxx.std.printf import printf, putchar, puts
from pycxx.std.threads import thread


class Met(turns.Turns):
    """Turns that say when a thread has come to wait for another's line to end."""

    def __init__(self, patience: float) -> None:
        super().__init__(patience)
        self.came = threading.Event()

    def _wait(self, me: int) -> None:
        if self._owner not in (None, me):
            self.came.set()
        super()._wait(me)


@pytest.fixture
def patient(monkeypatch):
    """Standard output's turns with more patience than a loaded machine can use up."""
    monkeypatch.setattr(turns.STDOUT, "patience", 60.0)


def test_a_line_that_is_begun_is_ended_before_another_thread_writes() -> None:
    met, out = Met(60.0), io.StringIO()
    other = threading.Thread(target=met.write, args=(out, "theirs\n"))
    other.start()
    other.join()
    other = threading.Thread(target=met.write, args=(out, "theirs\n"))
    hold = threading.Event()
    idle = threading.Thread(target=hold.wait)  # so that there are two threads from the start
    idle.start()
    met.write(out, "mine ")
    other.start()
    assert met.came.wait(60)
    met.write(out, "")
    met.write(out, "and mine\n")
    other.join()
    hold.set()
    idle.join()
    assert out.getvalue() == "theirs\nmine and mine\ntheirs\n"


def test_a_line_that_is_not_ended_is_split_and_its_thread_keeps_no_one_waiting_again() -> None:
    ours, out = turns.Turns(0.0), io.StringIO()
    hold = threading.Event()
    idle = threading.Thread(target=hold.wait)
    idle.start()

    def write(text: str) -> None:
        other = threading.Thread(target=ours.write, args=(out, text))
        other.start()
        other.join()

    ours.write(out, ".")
    write("theirs\n")
    ours.patience = 60.0
    ours.write(out, ".")  # it has lost its turn, so this begins none: the next does not wait
    write("theirs\n")
    ours.write(out, "\n")
    ours.write(out, "again ")
    assert ours._owner == threading.get_ident()
    ours.leave()
    write("theirs\n")
    hold.set()
    idle.join()
    assert out.getvalue() == ".theirs\n.theirs\n\nagain theirs\n"


def test_a_thread_that_ends_in_the_middle_of_a_line_keeps_no_one_waiting(patient, capsys) -> None:
    begun = thread(lambda: streams.cout << "begun ")
    begun.join()
    other = thread(lambda: streams.cout << "ended" << streams.endl)
    other.join()
    assert capsys.readouterr().out == "begun ended\n"


def test_lines_of_threads_released_together_are_whole(patient, capsys) -> None:
    gate = threading.Barrier(3)

    def say(title: str) -> None:
        for _ in range(50):
            gate.wait(60)
            streams.cout << title << " started" << streams.endl
            printf("%s printed\n", title)

    threads = [thread(say, title) for title in ("first", "second", "third")]
    for each in threads:
        each.join()
    expected = [f"{t} {w}" for t in ("first", "second", "third") for w in ("started", "printed")]
    assert sorted(capsys.readouterr().out.splitlines()) == sorted(expected * 50)


def test_what_one_thread_writes_stays_in_the_order_it_wrote_it(capsys) -> None:
    def mixed() -> None:
        streams.cout << "a"
        printf("%d", 1)
        putchar("b")
        puts("c")

    running = thread(mixed)
    running.join()
    assert capsys.readouterr().out == "a1bc\n"
