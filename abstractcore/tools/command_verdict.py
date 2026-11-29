"""How a finished shell command is reported, shared by `execute_command` and `shell_exec`.

The verdict comes from the exit code alone: the command's output is never scanned (no text
heuristics). A failing command usually says why at the END of its output (the compiler's last
error, the test summary), so a long failing output keeps its head AND its tail in the preview.
"""

from __future__ import annotations

import signal
from typing import Tuple

NO_PIPEFAIL_NOTE = (
    "Note: this shell has no pipefail; a pipeline's exit code is its last command's only, "
    "so an earlier failing stage is not reported."
)
UNKNOWN_PIPEFAIL_NOTE = (
    "Note: whether this shell has pipefail is unknown (its check did not finish); an earlier "
    "failing pipeline stage may not be reported."
)

_SIGPIPE = int(getattr(signal, "SIGPIPE", 13))


def command_failure_sentence(return_code: int) -> str:
    """The failure verdict of a non-zero exit. 141 = 128 + SIGPIPE; a negative code is a
    signal that killed the shell itself."""
    sentence = f"Command failed (exit code {return_code})"
    if return_code in (128 + _SIGPIPE, -_SIGPIPE):
        return (
            f"{sentence}. This is the code of a process killed by SIGPIPE, which usually means it "
            "was writing to a pipe whose reader stopped early (for example `head` or `grep -q`), "
            "so it was cut off before finishing; rerun without that stage if its completion matters."
        )
    return sentence + _signal_suffix(return_code)


def _signal_suffix(return_code) -> str:
    if return_code is None or return_code >= 0:
        return ""
    try:
        name = signal.Signals(-return_code).name
    except Exception:
        name = f"signal {-return_code}"
    return f": terminated by {name}"


UNREADABLE_EXIT_CODE_SENTENCE = (
    "Command failed: its exit code could not be read, so it is not reported as a success"
)


def session_ended_sentence(return_code, *, not_run: bool = False) -> str:
    """The failure verdict when a command ended the persistent shell itself (`exit`, `set -e`
    then a failing command, a sourced script that exits). `not_run`: the shell ended before
    this command, while the previous one, which had timed out, was being interrupted. The
    interrupt may have ended it (the command had `exec`ed over the shell, or an INT trap
    exits), it may have exited by itself in that moment, or another thread closed the session:
    these cannot be told apart, so the sentence claims none of them."""
    code = "unknown" if return_code is None else str(return_code)
    status = f"(exit code {code}{_signal_suffix(return_code)})"
    lost = "its state (working directory, environment, background jobs) is lost and the next call starts a new session"
    if not_run:
        return (
            "The shell session ended while the previous command, which had timed out, was being interrupted "
            f"{status}; this command was not run; {lost}"
        )
    return f"The shell session ended during this command {status}; {lost}"


def join_head_and_tail(head: str, tail: str, omitted: int) -> str:
    return f"{head}\n... ({omitted} chars omitted) ...\n{tail}"


def head_and_tail(text: str, *, limit: int) -> Tuple[str, bool]:
    """``(preview, truncated)``: ``text`` itself when it fits, else its first quarter-budget and
    its last three-quarter-budget with the omitted count between them."""
    s = "" if text is None else str(text)
    if limit <= 0 or len(s) <= limit:
        return s, False
    head_n = limit // 4
    tail_n = limit - head_n
    return join_head_and_tail(s[:head_n], s[-tail_n:], len(s) - head_n - tail_n), True
