"""``<sys/wait.h>``'s status macros, which a program that forks and waits reads."""

from __future__ import annotations

from pycxx.std.unistd import WEXITSTATUS, WIFEXITED


def test_a_status_a_waited_child_wrote_says_how_it_ended() -> None:
    """``waitpid`` writes a status whose low byte says how the child ended and the byte
    above it what it returned, which is what the two macros read - as POSIX defines
    them, and as macOS's and Linux's ``<sys/wait.h>`` lay them out."""
    assert WIFEXITED(0x0000) is True and WEXITSTATUS(0x0000) == 0
    assert WIFEXITED(0x0100) is True and WEXITSTATUS(0x0100) == 1
    assert WIFEXITED(0x7F00) is True and WEXITSTATUS(0x7F00) == 0x7F
    # A child a signal ended left its number in the low byte, and the high
    # macros answer that it did not exit.
    assert WIFEXITED(0x0009) is False
    assert WIFEXITED(0x000F) is False
