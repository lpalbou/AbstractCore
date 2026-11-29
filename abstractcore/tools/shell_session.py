"""Persistent shell sessions (backlog 0215).

The default `execute_command` tool is a one-shot `subprocess.run(...)`: `cd`, `export`, virtualenv
activation, and interactive REPLs do not persist across calls. This module adds a persistent,
long-lived shell whose working directory and environment survive between commands, plus a
`write_stdin` primitive for feeding input to an interactive process — the core of a Codex-style
`unified_exec` surface.

Transport: a PTY (pseudo-terminal), NOT a plain pipe. An earlier pipe-based design delivered the
exit-code sentinel over the same stdin as the command, so a stdin-consuming command (`cat`, a bare
REPL, `read`), `set -x`, or an unterminated quote could swallow or desync the sentinel; binary
output killed the reader thread. The PTY design fixes all of these:

- The command is written as a `{ … }` group and its status line (`printf … "$?"`, which prints
  the sentinel) on the line after it, so the status line WAITS IN THE TERMINAL'S INPUT QUEUE while
  the command runs. That is what lets a syntax error, or a shell the command `exec`s, still report
  a status. Its cost: the first thing the command reads from the terminal is that status line. A
  prompt (`read -p`, a `[Y/n]` question, Python's input()) takes it as its answer and carries on
  with it, a REPL or a bare `cat` reads it as its first input, and the call then waits out its
  timeout because no status line is left to print. Only a command whose input comes from
  elsewhere (`echo y | cmd`, `cmd <<< y`, `cmd </dev/null`, a heredoc) is safe from this; later
  reads of the same command can be fed with `write_stdin`. `set -x` and binary output keep the
  boundary intact.
- Terminal ECHO is disabled, so the command bytes we write are not echoed back into the read stream
  (the sentinel appears only via `printf`).
- Output post-processing (`\r\n`) is normalized to `\n`; undecodable bytes are `errors="replace"`d
  so binary output never kills the reader.
- A STARTUP DRAIN consumes the shell's banner/first prompt so it is never attributed to the first
  command.

Scope / non-goals: POSIX shells only (bash preferred; Windows out of scope); this is NOT an OS
sandbox (that is a separate tier, backlog 0062) — a persistent session is at least as powerful as
the one-shot tool and must be gated by the same approval/workspace policy by its callers. Output is
bounded for the model with an explicit `#[WARNING:TRUNCATION]` marker (ADR-0026); the session keeps
running regardless. A command with no output and no return (a bare `cat` with no input, an infinite
loop) still hits the per-call timeout, which marks the session `_degraded`; the next `run()` then
resyncs deterministically (Ctrl-C + a discard-until-sync sentinel) so stale output does not bleed
into it; a foreground process that outlives every interrupt gets the session closed instead, and
a shell that ends while it is being interrupted (the command had `exec`ed over it, an INT trap
exits, it exits by itself, or the session is closed from another thread) is reported as an ended
session with the shell's own status.

The engine is hardened and adversarially verified (bounded O(n) sentinel scan + capped memory on
huge output, deterministic post-timeout resync, fd-leak-free reopen, process-group teardown). It is
still a host-owned PRIMITIVE — exposing it as an agent-callable tool is a separate, approval-gated,
run-scoped step (see backlog 0215) because a persistent shell, once approved, escapes per-call
workspace-cwd confinement exactly like `execute_command`.
"""

from __future__ import annotations

import atexit
import os
import queue
import shutil
import signal
import threading
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Dict, NamedTuple, Optional, Tuple

from .command_verdict import head_and_tail, join_head_and_tail

_DEFAULT_TIMEOUT_S = 120.0
_MAX_OUTPUT_CHARS = 20000
# On a failing command the preview keeps its first quarter and its last three quarters.
_FAILURE_TAIL_CHARS = _MAX_OUTPUT_CHARS - _MAX_OUTPUT_CHARS // 4
_STARTUP_DRAIN_TIMEOUT_S = 5.0
# After a timed-out command: interrupts sent, each followed by a fresh sync marker awaited this long.
_RESYNC_ATTEMPTS = 3
_RESYNC_ATTEMPT_TIMEOUT_S = 5.0
# PTY read size: 64 KiB keeps big-output commands to few syscalls/queue hops (small reads made a
# multi-MB command hundreds of round-trips). The reader is event-driven — run() wakes the instant a
# chunk lands — so this only affects large-output throughput, not short-command latency.
_READ_CHUNK_BYTES = 65536

# Sentinel object marking end-of-stream on the reader queue.
_EOF = object()

# What interrupting a timed-out command led to: its shell printed a fresh sync marker, kept its
# foreground process through the interrupt, or ended (its output stream closed).
_SYNCED, _STUCK, _ENDED = "synced", "stuck", "ended"


class _Read(NamedTuple):
    out: str                      # the output (its head once the reader stopped growing it)
    code: Optional[int]           # the command's exit code (None: no sentinel)
    timed_out: bool
    tail: Optional[str]           # the kept tail when `out` is only the head
    total: int                    # output chars in total
    eof: bool                     # the shell ended (the PTY closed)
    reasserted: Optional[bool]    # pipefail re-asserted after the command (None: not tried)


def _strip_sentinel_newline(text: str) -> str:
    # The sentinel printf prepends a newline; drop the single trailing newline it added.
    return text[:-1] if text.endswith("\n") else text


def _pick_shell() -> Optional[str]:
    for candidate in ("bash", "sh"):
        path = shutil.which(candidate)
        if path:
            return path
    return None


def _shell_argv(shell_path: str) -> list[str]:
    # Non-login, non-rc shell to avoid profile banners / user rc noise. `sh` ignores these flags
    # it doesn't know only if they exist; dash accepts neither, so only add them for bash.
    if os.path.basename(shell_path).startswith("bash"):
        # `+H`: no history expansion, so `!` in "Hello, World!" or "#!/bin/sh" is plain text
        # (an interactive bash turns it on, and an unmatched event failed the command silently).
        return [shell_path, "--norc", "--noprofile", "+H"]
    return [shell_path]


def _quiet_terminal(fd: int) -> None:
    """Clear ECHO (our written command bytes are not echoed back) and ONLCR (newlines are not
    turned into \\r\\n) on the terminal ``fd``."""
    import termios

    try:
        attrs = termios.tcgetattr(fd)
        attrs[3] = attrs[3] & ~termios.ECHO  # lflag
        attrs[1] = attrs[1] & ~termios.ONLCR  # oflag
        termios.tcsetattr(fd, termios.TCSANOW, attrs)
    except Exception:
        pass


@dataclass
class ShellCommandResult:
    stdout: str
    exit_code: Optional[int]
    timed_out: bool = False
    truncated: bool = False
    # Whether the session shell runs pipelines with pipefail (a failing stage fails the
    # pipeline). None = not a command result (startup / read_output), or unknown.
    pipefail: Optional[bool] = None
    # The command ended the session shell itself (`exit`, `set -e` then a failure, a sourced
    # script that exits); `exit_code` is then the shell's own exit status (None if unknown).
    session_ended: bool = False
    # The status line arrived but carried no readable exit code: never a success.
    exit_code_unreadable: bool = False
    # With `session_ended`: the shell ended while the previous, timed-out command was being
    # interrupted (by that interrupt, by itself, or closed from another thread: not told apart),
    # so THIS command was never run.
    not_run: bool = False


@dataclass
class ShellSession:
    """A persistent PTY-backed shell with durable cwd/env across commands."""

    session_id: str
    shell_path: str
    cwd: Optional[str] = None
    _pid: Optional[int] = field(default=None, repr=False)
    _master_fd: Optional[int] = field(default=None, repr=False)
    _reader: Optional[threading.Thread] = field(default=None, repr=False)
    _chunks: "queue.Queue" = field(default_factory=queue.Queue, repr=False)
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)
    _closed: bool = False
    _degraded: bool = False  # set after a timeout; next run() drains stale buffered output first
    # Round 12: the OS sandbox the whole session runs inside (abstractcore.tools.sandbox).
    # None = no workspace policy (library use). Fixed at start: a `cd` cannot leave it.
    sandbox: Any = field(default=None, repr=False)
    sandbox_key: str = ""
    # Measured in THIS session at start (a failing first stage must decide the status) and
    # re-asserted after every command. None = unknown (the measurement did not finish).
    pipefail: Optional[bool] = None
    _exit_status: Optional[int] = field(default=None, repr=False)  # set once the shell ended
    _reap_lock: threading.Lock = field(default_factory=threading.Lock, repr=False)
    _pty_closed: threading.Event = field(default_factory=threading.Event, repr=False)

    def start(self, *, env: Optional[Dict[str, str]] = None) -> None:
        import pty

        argv = _shell_argv(self.shell_path)
        sandbox = self.sandbox
        if sandbox is not None and getattr(sandbox, "refuses", False):
            raise RuntimeError(sandbox.refusal())
        if sandbox is not None and sandbox.spec is not None:
            # The host's scrubbed env (never os.environ when the host gave one) + private TMPDIR.
            if sandbox.kind == "unsandboxed":
                run_env = sandbox.env_for()
            else:
                argv, run_env = sandbox.wrap(argv, self.cwd)
        else:
            run_env = dict(os.environ)
        # No interactive prompt strings in the output stream; venv activate scripts rewrite PS1
        # unless VIRTUAL_ENV_DISABLE_PROMPT is set, which would re-introduce prompt noise.
        run_env.update({"PS1": "", "PS2": "", "VIRTUAL_ENV_DISABLE_PROMPT": "1"})
        if env:
            run_env.update({str(k): str(v) for k, v in env.items()})

        pid, master_fd = pty.fork()
        if pid == 0:  # child
            # ECHO (so our written command bytes aren't echoed back) and ONLCR (so newlines are not
            # translated to \r\n in the output stream) are cleared HERE, before exec, so the shell
            # can never start its line editor with echo still on: set from the parent, this raced
            # the shell's startup, and a readline that read the terminal first kept echoing every
            # command (the sentinel line included) for the whole session.
            _quiet_terminal(0)
            try:
                if self.cwd:
                    os.chdir(self.cwd)
            except Exception:
                pass
            try:
                os.execvpe(argv[0], argv, run_env)
            except Exception:
                os._exit(127)
            return  # unreachable

        # Parent.
        self._pid = pid
        self._master_fd = master_fd

        def _drain() -> None:
            # Line endings are normalised HERE, once, so every length the readers compute (the
            # omitted count of a long output) is on the text the caller sees. A `\r\n` split
            # across two reads is still one newline.
            pending_cr = False
            while True:
                try:
                    data = os.read(master_fd, _READ_CHUNK_BYTES)
                except OSError:
                    break  # EIO on child exit
                if not data:
                    break
                text = data.decode("utf-8", errors="replace")
                if pending_cr and text.startswith("\n"):
                    text = text[1:]
                pending_cr = text.endswith("\r")
                self._chunks.put(text.replace("\r\n", "\n").replace("\r", "\n"))
            self._pty_closed.set()
            self._chunks.put(_EOF)

        self._reader = threading.Thread(target=_drain, daemon=True)
        self._reader.start()

        # Startup drain: run a sync sentinel and discard everything up to it (the shell banner /
        # first prompt), so it is never attributed to the first real command.
        self._run_raw("", timeout_s=_STARTUP_DRAIN_TIMEOUT_S)
        # Disable job control (`set +m`). A PTY makes bash interactive, which turns job control ON
        # and puts every `&` background job in its OWN process group — so a single killpg(shell pg)
        # on close would ORPHAN those children. With job control off, background jobs stay in the
        # shell's process group and close()'s killpg reaps the whole tree. Job listing (`jobs`) and
        # `&` still work.
        # No completion either: a literal TAB in a command (a Makefile written by a heredoc) was
        # eaten by readline's completion. `bind` is bash's; other shells ignore the line.
        self._run_raw("set +m; bind 'set disable-completion on' 2>/dev/null || :", timeout_s=_STARTUP_DRAIN_TIMEOUT_S)
        # Pipelines fail when any stage fails, as in execute_command (2026-11-17: a failing
        # `cargo build | grep | head` reported exit 0). Tried in a subshell first so a shell
        # without the option never errors in the session itself, then measured here: the
        # answer is what this session's own shell does, not an assumption about its name.
        self._run_raw("(set -o pipefail) 2>/dev/null && set -o pipefail", timeout_s=_STARTUP_DRAIN_TIMEOUT_S)
        probe = self._run_raw("false | true", timeout_s=_STARTUP_DRAIN_TIMEOUT_S)
        self.pipefail = {1: True, 0: False}.get(probe.exit_code) if not probe.timed_out else None

    def is_alive(self) -> bool:
        if self._pty_closed.is_set() and self._pid is not None and not self._closed:
            # The shell is gone (its terminal closed): kill the group while the exited shell
            # still holds the pid, then reap it, in that order (`_reap`).
            self._reap()
            return False
        with self._reap_lock:
            pid = self._pid
            if pid is None or self._closed:
                return False
            try:
                done, status = os.waitpid(pid, os.WNOHANG)
            except ChildProcessError:
                self._pid = None
                return False
            except Exception:
                return True
            if done == 0:
                return True  # waitpid returns (0, 0) while alive
            # It exited while something (a background job) still holds its terminal, and THIS
            # call reaped it: keep its status for the command that ended it (a concurrent run()
            # reports it), end its group at once (that job keeps the group id in use, so it cannot
            # name another process), and forget the pid so close() never signals a reused one.
            self._exit_status = os.waitstatus_to_exitcode(status)
            self._kill_group(pid)
            self._pid = None
            return False

    @staticmethod
    def _kill_group(pid: int) -> None:
        try:
            os.killpg(pid, signal.SIGKILL)  # pty.fork made the shell its group's leader
        except Exception:
            pass

    def _read_until_sentinel(self, sentinel: str, *, deadline: float) -> "_Read":
        """Accumulate output until `sentinel:<code>[:<pipefail re-asserted>]\\n` appears.

        Returns a `_Read`: `tail` is None when `out` is the whole output, else the last chars
        kept once the head stopped growing (also on a timeout or when the shell ended, so the
        LATEST output is never lost); `total` is the number of output chars (the sentinel's own
        newline excluded).

        Bounded in BOTH cpu and memory (adversarial-review hardening):
        - Incremental marker search (a search offset), so a large output is scanned once — O(n),
          not O(n²) which turned a finished big-output command into a FALSE timeout.
        - The accumulated buffer is capped: once output exceeds a head cap we stop growing it and
          keep only a rolling tail (marker detection + the failure preview's tail), so
          multi-hundred-MB output cannot blow up the reader's heap. `_run_raw` applies the final
          `_MAX_OUTPUT_CHARS` preview cap.
        """
        marker = sentinel + ":"
        head_cap = _MAX_OUTPUT_CHARS + 4096
        window = max(4096, 4 * len(marker)) + _FAILURE_TAIL_CHARS
        head = ""            # bounded output capture (<= head_cap)
        head_search_from = 0  # incremental find offset into `head`
        tail = ""            # rolling last `window` chars once we stop growing head
        received = 0         # chars received in total
        truncated = False

        def _parse(after: str) -> Tuple[Optional[int], Optional[bool]]:
            fields = after.split("\n", 1)[0].strip().split(":")
            try:
                code: Optional[int] = int(fields[0])
            except ValueError:
                code = None
            reasserted = None if len(fields) < 2 else fields[1] == "1"
            return code, reasserted

        def _unfinished(*, timed_out: bool, eof: bool) -> "_Read":
            # No sentinel: a timeout or the shell ended. Keep the latest output too.
            if not truncated:
                out = self._normalize(head)
                return _Read(out, None, timed_out, None, len(out), eof, None)
            return _Read(self._normalize(head), None, timed_out, self._normalize(tail), received, eof, None)

        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                self._degraded = True
                return _unfinished(timed_out=True, eof=False)
            try:
                chunk = self._chunks.get(timeout=min(remaining, 0.5))
            except queue.Empty:
                continue
            if chunk is _EOF:
                return _unfinished(timed_out=False, eof=True)
            received += len(chunk)

            if not truncated:
                head += chunk
                idx = head.find(marker, max(0, head_search_from - (len(marker) - 1)))
                if idx != -1:
                    after = head[idx + len(marker):]
                    if "\n" not in after:
                        # Exit-code newline not fully arrived; wait, but don't rescan from 0.
                        head_search_from = idx
                        continue
                    out = self._normalize(_strip_sentinel_newline(head[:idx]))
                    code, reasserted = _parse(after)
                    return _Read(out, code, False, None, len(out), False, reasserted)
                head_search_from = len(head)
                if len(head) > head_cap:
                    # Switch to bounded mode: freeze the captured head, keep only a rolling tail.
                    truncated = True
                    tail = head[-window:]
            else:
                tail = (tail + chunk)[-window:]
                idx = tail.find(marker)
                if idx != -1:
                    after = tail[idx + len(marker):]
                    if "\n" not in after:
                        continue
                    # Middle was dropped; return the captured head (‹_run_raw› adds the truncation
                    # note since head_cap > _MAX_OUTPUT_CHARS), the kept tail and the exit code.
                    before = tail[:idx]
                    kept = _strip_sentinel_newline(before)
                    total = received - (len(tail) - idx) - (len(before) - len(kept))
                    code, reasserted = _parse(after)
                    return _Read(self._normalize(head), code, False, self._normalize(kept), total, False, reasserted)

    @staticmethod
    def _normalize(text: str) -> str:
        return text.replace("\r\n", "\n").replace("\r", "\n")

    def _write(self, data: str) -> None:
        assert self._master_fd is not None
        os.write(self._master_fd, data.encode("utf-8", errors="replace"))

    def _run_raw(self, command: str, *, timeout_s: float) -> ShellCommandResult:
        sentinel = f"__ABSTRACT_SENTINEL_{uuid.uuid4().hex}__"
        # The command runs inside `{ :\n<command>\n\n}` and the status line after it is a plain
        # `printf … "$?"`. The group is parsed as a whole before it runs, so:
        # - a command line left open (a trailing `&&`, `||`, `|`, `f()`, an unclosed `if`/quote)
        #   is a syntax error at the `}` and fails at once with its own status, never the
        #   previous call's; the blank line ends a trailing `\`, which keeps its status;
        # - nothing the command defines (`exit() { :; }`, `alias exit=true`) can shadow the
        #   status line, which uses no shell variable (a `readonly` cannot refuse it);
        # - a shell the command `exec`s reads the status line too, and reports.
        # Two costs. The status line waits in the terminal's input queue while the command runs,
        # so the first read the command makes from the terminal gets it: a prompt (`read -p`,
        # Python's input()) takes it as its ANSWER and carries on with it, a REPL reads it as its
        # first input, and the call then waits out its timeout (no status line is left to print).
        # The status line cannot be held back until the group has returned (it IS the signal
        # that it returned). On the command's own logical line (the group inside an `eval '…'`
        # followed by the printf, tried 2026-11-29) a shell the command `exec`s never prints it
        # (the call waits out its timeout) and `set -x` traces the whole envelope; with the
        # printf outside the `eval`, `set -e` also ends the session on a harmless
        # `false && true`. So callers are told instead: give a prompt its answer in the command
        # (`echo y | cmd`, `cmd </dev/null`). And an alias defined and used in the same call is
        # not expanded (aliases apply from the next call).
        # When the session has pipefail, the status line also says whether this shell still
        # accepts it (measured in a subshell: `exec dash`), then puts it back (`set +o
        # pipefail`) with its trace and any DEBUG-trap output discarded, so nothing leaks into the
        # next call's output.
        if self.pipefail:
            printf = (
                f"printf '\\n%s:%s:%s\\n' '{sentinel}' \"$?\" "
                "\"$(set -o pipefail 2>/dev/null && echo 1 || echo 0)\"; "
                "{ set -o pipefail || :; } >/dev/null 2>&1\n"
            )
        else:
            printf = f"printf '\\n%s:%s\\n' '{sentinel}' \"$?\"\n"
        line = printf if not command else f"{{ :\n{command}\n\n}}\n{printf}"
        self._write(line)
        deadline = time.monotonic() + max(1.0, float(timeout_s))
        r = self._read_until_sentinel(sentinel, deadline=deadline)
        out, code = r.out, r.code
        if r.reasserted is False:
            self.pipefail = False
        if r.eof:
            code = self._reap()
        truncated = False
        unfinished = r.timed_out or r.eof
        if (unfinished or code not in (None, 0)) and (r.tail is not None or len(out) > _MAX_OUTPUT_CHARS):
            # A failing, timed-out or ending command says why at the END: keep its head AND its
            # tail (the same split as execute_command). `tail` is what the reader kept once it
            # stopped growing `out`.
            if r.tail is None:
                out, truncated = head_and_tail(out, limit=_MAX_OUTPUT_CHARS)
            else:
                head_part = out[: _MAX_OUTPUT_CHARS // 4]
                tail_part = r.tail[-_FAILURE_TAIL_CHARS:]
                out = join_head_and_tail(head_part, tail_part, max(0, r.total - len(head_part) - len(tail_part)))
                truncated = True
        elif len(out) > _MAX_OUTPUT_CHARS:
            #[WARNING:TRUNCATION] bounded session-command preview for the model
            out = out[:_MAX_OUTPUT_CHARS].rstrip() + "\n… (truncated; full output exceeded the preview bound)"
            truncated = True
        return ShellCommandResult(
            stdout=out,
            exit_code=code,
            timed_out=r.timed_out,
            truncated=truncated,
            session_ended=r.eof,
            exit_code_unreadable=code is None and not unfinished,
        )

    def _reap(self) -> Optional[int]:
        """The ended shell's exit status. Its process group is killed while the exited shell
        (a zombie) still holds the pid, then it is reaped and the pid forgotten, so close() can
        never signal a process that reuses it. A concurrent is_alive() that reaped first left
        the status in `_exit_status`."""
        with self._reap_lock:
            pid = self._pid
            if pid is None:
                return self._exit_status
            self._kill_group(pid)
            try:
                _, status = os.waitpid(pid, 0)
                self._exit_status = os.waitstatus_to_exitcode(status)
            except ChildProcessError:
                pass
            self._pid = None
            return self._exit_status

    def run(self, command: str, *, timeout_s: float = _DEFAULT_TIMEOUT_S) -> ShellCommandResult:
        """Run one command in the persistent session; returns its output + exit code.

        Serialized per session (one command at a time). Working directory and environment set by a
        command persist into the next.
        """
        if not self.is_alive():
            raise RuntimeError(f"shell session '{self.session_id}' is not running")
        cmd = str(command or "")
        with self._lock:
            # If a PRIOR command timed out, a foreground process may still be running and consuming
            # the tty (e.g. a bare `cat`/REPL). Resync DETERMINISTICALLY: send Ctrl-C, then a fresh
            # SYNC sentinel, and discard everything up to and including it. Late stale output from
            # the interrupted command arrives BEFORE the sync sentinel and is dropped — unlike a
            # fixed-sleep drain, this closes the race where output emitted just after the sleep
            # window bled into the next command. A process that outlives the interrupt gets more
            # (see _resync); a session that never syncs is closed, never reused.
            if self._degraded:
                resynced = self._resync()
                if resynced == _ENDED:
                    # The shell ended during the interrupt: the interrupt ended it (the timed-out
                    # command had `exec`ed over it, or an INT trap exits), it exited by itself, or
                    # another thread closed the session. Nothing kept running: it is an ended
                    # session, with the shell's status when known, and this command was not run.
                    return ShellCommandResult(stdout="", exit_code=self._reap(), session_ended=True, not_run=True)
                if resynced != _SYNCED:
                    # Output that no sync marker closed may still belong to the old command:
                    # the session is not reused (closed, like a dead one; open() replaces it).
                    self.close()
                    raise RuntimeError(
                        f"shell session '{self.session_id}' could not be resynchronised after a "
                        "timed-out command (its foreground process kept running through "
                        f"{_RESYNC_ATTEMPTS} interrupts); the session was closed, start a new one"
                    )
                self._degraded = False
            result = self._run_raw(cmd, timeout_s=timeout_s)
            result.pipefail = self.pipefail
            return result

    def _resync(self) -> str:
        """Interrupt the timed-out command, then discard output up to a FRESH sync marker.

        The command may still be running, may have ended on its own since the timeout (the
        shell is then idle at its prompt), or may be waiting in a `read`: all three end with
        the marker and the session kept. The shell prints a marker only once the foreground
        command has ended, and runs queued lines in order, so everything before the latest
        marker is the old command's (an earlier attempt's marker included). A command that outlives an interrupt (a trapped SIGINT, or
        bash continuing a loop whose child exited as the signal landed) gets another interrupt
        and a new marker. Returns `_SYNCED` once a marker arrived, `_ENDED` when the shell ended
        instead (its output stream closed), `_STUCK` when no attempt's marker arrives.
        """
        # The Ctrl-C discarded the pending status line, and with it the pipefail re-assert.
        reassert = "{ set -o pipefail || :; } >/dev/null 2>&1; " if self.pipefail else ""
        for _attempt in range(_RESYNC_ATTEMPTS):
            sync = f"__ABSTRACT_SYNC_{uuid.uuid4().hex}__"
            try:
                self._write("\x03")  # ETX -> SIGINT to the foreground process group
                # A no-op line goes first. A reader that was waiting on the terminal when the
                # Ctrl-C landed (the shell itself, idle because the command had ended on its
                # own, or its `read`) can be handed what follows the Ctrl-C BEFORE it handles the
                # interrupt, and then drops it with the line it was reading: on Linux bash lost
                # the sync line's first byte (`rintf: command not found`) and dash the whole
                # line, on every attempt, so an idle session was closed as stuck. What such a
                # reader drops is one read: a byte, or in dash a line. The `:` line is that
                # read (100/100 on bash, bash --noediting and dash; without it 0 to 11). It is
                # `:` and not an empty line, which a prompt that survives the interrupt would
                # take as "the default answer".
                self._write(f":\n{reassert}printf '\\n%s\\n' '{sync}'\n")
            except Exception:
                # The terminal took no input: the shell is gone once its output stream has closed.
                return _ENDED if self._pty_closed.wait(_RESYNC_ATTEMPT_TIMEOUT_S) else _STUCK
            # Matched with its newline: the marker as printed, never as typed (quoted).
            outcome = self._discard_until(sync + "\n", deadline=time.monotonic() + _RESYNC_ATTEMPT_TIMEOUT_S)
            if outcome != _STUCK:
                return outcome
        return _STUCK

    def _discard_until(self, marker: str, *, deadline: float) -> str:
        """Discard output up to `marker`: `_SYNCED` once it was read, `_ENDED` when the stream
        ended first (the shell is gone, so no later attempt can help), `_STUCK` at the deadline."""
        seen = ""
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return _STUCK
            try:
                chunk = self._chunks.get(timeout=min(remaining, 0.5))
            except queue.Empty:
                continue
            if chunk is _EOF:
                return _ENDED
            # Only a tail long enough to hold a marker split across chunks is kept.
            seen = (seen + chunk)[-(len(marker) + 4096):]
            if marker in seen:
                return _SYNCED

    def write_stdin(self, data: str) -> None:
        """Feed raw input to the session (for interactive prompts / REPLs)."""
        if not self.is_alive():
            raise RuntimeError(f"shell session '{self.session_id}' is not running")
        with self._lock:
            self._write(data if data.endswith("\n") else data + "\n")

    def read_output(self, *, timeout_s: float = 2.0, idle_s: float = 0.5, max_chars: int = _MAX_OUTPUT_CHARS) -> ShellCommandResult:
        """Drain whatever output the session produces within a bounded window.

        The companion to `write_stdin` for interactive processes (REPLs, prompts): there is no
        sentinel to wait for, so we read until the stream goes quiet for `idle_s` (or `timeout_s`
        elapses). Never resyncs and never touches `_degraded` — an interactive foreground process
        is a legitimate state here, not a failure. Exit code is unknowable in this mode (None).
        """
        if not self.is_alive():
            raise RuntimeError(f"shell session '{self.session_id}' is not running")
        with self._lock:
            deadline = time.monotonic() + max(0.1, float(timeout_s))
            idle = max(0.05, float(idle_s))
            out = ""
            got_any = False
            ended = False
            while True:
                now = time.monotonic()
                if now >= deadline:
                    break
                # After the first data arrives, a quiet gap of `idle_s` ends the read early.
                wait_s = min(deadline - now, idle if got_any else (deadline - now))
                try:
                    chunk = self._chunks.get(timeout=max(0.05, wait_s))
                except queue.Empty:
                    if got_any:
                        break
                    continue
                if chunk is _EOF:
                    ended = True
                    break
                out += chunk
                got_any = True
                if len(out) > max_chars + 4096:
                    break
            out = self._normalize(out)
            truncated = False
            if len(out) > max_chars:
                #[WARNING:TRUNCATION] bounded interactive-read preview for the model
                out = out[:max_chars].rstrip() + "\n… (truncated; full output exceeded the preview bound)"
                truncated = True
            if ended:
                # The input ended the shell (`exit 3` typed into it): its status, reaped.
                return ShellCommandResult(stdout=out, exit_code=self._reap(), truncated=truncated, session_ended=True)
            return ShellCommandResult(stdout=out, exit_code=None, timed_out=False, truncated=truncated)

    def close(self) -> None:
        self._closed = True
        fd = self._master_fd
        # Kill the whole process group (the PTY session leader), reaping foreground + background
        # children so nothing is orphaned; then reap the shell to avoid a zombie.
        with self._reap_lock:
            pid = self._pid
            self._pid = None
        if pid is not None:
            try:
                os.killpg(os.getpgid(pid), signal.SIGKILL)
            except Exception:
                try:
                    os.kill(pid, signal.SIGKILL)
                except Exception:
                    pass
            try:
                os.waitpid(pid, 0)
            except Exception:
                pass
        if fd is not None:
            try:
                os.close(fd)
            except Exception:
                pass
        self._pid = None
        self._master_fd = None


def namespaced_session_id(namespace: str, session_id: str) -> str:
    """Build a registry key scoped to a namespace (e.g. a run id).

    Hosts inject the namespace at their trust boundary so callers cannot reach another
    scope's sessions by guessing ids. An empty namespace means process-global.
    """
    ns = str(namespace or "").strip()
    sid = str(session_id or "").strip() or "main"
    return f"{ns}::{sid}" if ns else sid


def _sandbox_key(sandbox: Any) -> str:
    if sandbox is None:
        return ""
    import json

    return json.dumps(sandbox.describe(), sort_keys=True)


class ShellSessionRegistry:
    """Process-local registry of persistent shell sessions keyed by id."""

    def __init__(self) -> None:
        self._sessions: Dict[str, ShellSession] = {}
        self._lock = threading.Lock()

    def open(
        self,
        *,
        session_id: Optional[str] = None,
        cwd: Optional[str] = None,
        env: Optional[Dict[str, str]] = None,
        sandbox: Any = None,
    ) -> ShellSession:
        """Open (or return) a session. `sandbox` (abstractcore.tools.sandbox.Sandbox) binds the
        whole session; an alive session started under a DIFFERENT sandbox is replaced (its
        workspaces changed), so a session never keeps wider access than the current call."""
        shell_path = _pick_shell()
        if not shell_path:
            raise RuntimeError("No POSIX shell (bash/sh) found for a persistent session")
        sid = str(session_id or f"sh_{uuid.uuid4().hex[:12]}")
        key = _sandbox_key(sandbox)
        with self._lock:
            existing = self._sessions.get(sid)
            if existing is not None:
                if existing.is_alive() and existing.sandbox_key == key:
                    return existing
                # Dead session being replaced: close it first so its PTY master fd is released
                # (reopen-after-abnormal-death would otherwise leak the fd).
                try:
                    existing.close()
                except Exception:
                    pass
            session = ShellSession(session_id=sid, shell_path=shell_path, cwd=cwd, sandbox=sandbox, sandbox_key=key)
            session.start(env=env)
            self._sessions[sid] = session
            return session

    def get(self, session_id: str) -> Optional[ShellSession]:
        with self._lock:
            return self._sessions.get(str(session_id))

    def close(self, session_id: str) -> bool:
        with self._lock:
            session = self._sessions.pop(str(session_id), None)
        if session is None:
            return False
        session.close()
        return True

    def close_all(self) -> None:
        with self._lock:
            sessions = list(self._sessions.values())
            self._sessions.clear()
        for s in sessions:
            try:
                s.close()
            except Exception:
                pass

    def close_namespace(self, namespace: str) -> int:
        """Close every session whose key belongs to `namespace` (see namespaced_session_id).

        Hosts call this at their scope's end-of-life boundary (e.g. a run reaching a
        terminal state) so approved sessions never outlive the work they were approved for.
        Returns the number of sessions closed.
        """
        ns = str(namespace or "").strip()
        if not ns:
            return 0
        prefix = f"{ns}::"
        with self._lock:
            keys = [k for k in self._sessions if k.startswith(prefix)]
            sessions = [self._sessions.pop(k) for k in keys]
        for s in sessions:
            try:
                s.close()
            except Exception:
                pass
        return len(sessions)


# Process-wide default registry (host-owned; never persisted in RunState).
_DEFAULT_REGISTRY = ShellSessionRegistry()

# Hygiene: reap any still-open sessions (and their process groups) at interpreter exit so a
# crashed/interrupted host never strands shell children.
atexit.register(_DEFAULT_REGISTRY.close_all)


def get_shell_session_registry() -> ShellSessionRegistry:
    return _DEFAULT_REGISTRY


__all__ = [
    "ShellSession",
    "ShellSessionRegistry",
    "ShellCommandResult",
    "get_shell_session_registry",
    "namespaced_session_id",
]
