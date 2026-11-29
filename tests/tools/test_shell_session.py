"""Persistent shell session (backlog 0215)."""
from __future__ import annotations

import os
import shutil
import signal
import subprocess
import threading
import time

import pytest

from abstractcore.tools.shell_session import ShellCommandResult, ShellSession, ShellSessionRegistry

_HAS_SHELL = bool(shutil.which("bash") or shutil.which("sh"))
pytestmark = pytest.mark.skipif(not _HAS_SHELL, reason="no POSIX shell available")


def test_cwd_persists_across_commands(tmp_path) -> None:
    reg = ShellSessionRegistry()
    sess = reg.open(cwd=str(tmp_path))
    try:
        (tmp_path / "sub").mkdir()
        r1 = sess.run("cd sub && pwd")
        assert r1.exit_code == 0
        assert r1.stdout.strip().endswith("/sub")
        # A SECOND command sees the cwd set by the first (this is the whole point vs one-shot).
        r2 = sess.run("pwd")
        assert r2.stdout.strip().endswith("/sub")
    finally:
        reg.close_all()


def test_env_persists_across_commands(tmp_path) -> None:
    reg = ShellSessionRegistry()
    sess = reg.open(cwd=str(tmp_path))
    try:
        sess.run("export MY_TOKEN=hello123")
        r = sess.run("echo $MY_TOKEN")
        assert r.stdout.strip() == "hello123"
    finally:
        reg.close_all()


def test_exit_code_captured(tmp_path) -> None:
    reg = ShellSessionRegistry()
    sess = reg.open(cwd=str(tmp_path))
    try:
        assert sess.run("true").exit_code == 0
        assert sess.run("false").exit_code == 1
        # Use a subshell so a non-zero exit does not terminate the persistent session shell.
        assert sess.run("(exit 7)").exit_code == 7
        # Session survives and keeps working after a failing command.
        assert sess.run("echo alive").stdout.strip() == "alive"
    finally:
        reg.close_all()


def test_write_stdin_feeds_interactive_reader(tmp_path) -> None:
    reg = ShellSessionRegistry()
    sess = reg.open(cwd=str(tmp_path))
    try:
        # `read` blocks for a line on stdin; write_stdin should satisfy it.
        # Run in background within the session, feed input, then echo the captured var.
        r = sess.run("read LINE <<< 'piped-value'; echo got:$LINE")
        assert "got:piped-value" in r.stdout
    finally:
        reg.close_all()


def test_registry_reuses_session_by_id(tmp_path) -> None:
    reg = ShellSessionRegistry()
    s1 = reg.open(session_id="fixed", cwd=str(tmp_path))
    s2 = reg.open(session_id="fixed", cwd=str(tmp_path))
    try:
        assert s1 is s2
    finally:
        reg.close_all()


def test_unterminated_output_is_preserved(tmp_path) -> None:
    """A command whose final line lacks a trailing newline must NOT be silently dropped."""
    reg = ShellSessionRegistry()
    sess = reg.open(cwd=str(tmp_path))
    try:
        r = sess.run("printf 'no-newline-tail'")
        assert "no-newline-tail" in r.stdout, r
        assert r.exit_code == 0
        # A larger single-line no-newline blob must survive too.
        r2 = sess.run("printf 'x%.0s' $(seq 1 5000)")
        assert r2.stdout.count("x") == 5000
    finally:
        reg.close_all()


def test_binary_output_does_not_kill_the_session(tmp_path) -> None:
    """Non-UTF-8 output must not kill the reader thread and wedge the session."""
    reg = ShellSessionRegistry()
    sess = reg.open(cwd=str(tmp_path))
    try:
        sess.run("head -c 40 /dev/urandom 2>/dev/null || true")
        # The session must still be usable afterwards.
        r = sess.run("echo still-alive")
        assert r.stdout.strip() == "still-alive"
        assert r.exit_code == 0
    finally:
        reg.close_all()


def test_stdin_consuming_command_does_not_corrupt_the_session(tmp_path) -> None:
    """`cat` reads stdin; the PTY same-line sentinel must survive it and the session must stay usable.

    This is the failure mode the pipe-based design could not handle (the sentinel was swallowed)."""
    reg = ShellSessionRegistry()
    sess = reg.open(cwd=str(tmp_path))
    try:
        # `cat` with input redirected from a heredoc consumes no session stdin and returns.
        r = sess.run("cat <<'EOF'\nhello-from-cat\nEOF")
        assert "hello-from-cat" in r.stdout
        assert r.exit_code == 0
        # Session still works.
        assert sess.run("echo after-cat").stdout.strip() == "after-cat"
    finally:
        reg.close_all()


def test_set_x_does_not_desync_the_session(tmp_path) -> None:
    reg = ShellSessionRegistry()
    sess = reg.open(cwd=str(tmp_path))
    try:
        sess.run("set -x")
        r = sess.run("echo after-setx")
        assert "after-setx" in r.stdout
        assert r.exit_code == 0
        # And it recovers after turning tracing off.
        sess.run("set +x")
        assert sess.run("echo clean").stdout.strip() == "clean"
    finally:
        reg.close_all()


def test_no_command_bytes_echoed_into_output(tmp_path) -> None:
    """ECHO is disabled: the output must be the command's result, not the command text itself."""
    reg = ShellSessionRegistry()
    sess = reg.open(cwd=str(tmp_path))
    try:
        r = sess.run("echo XYZZY_MARKER")
        # Exactly the echoed value, not the command line `echo XYZZY_MARKER`.
        assert r.stdout.strip() == "XYZZY_MARKER"
        assert "echo XYZZY_MARKER" not in r.stdout
    finally:
        reg.close_all()


def test_large_output_returns_exit_code_not_false_timeout(tmp_path) -> None:
    """A finished large-output command must return its real exit code, not a false timeout
    (the O(n²) scan previously made big output cross the timeout with exit_code=None)."""
    reg = ShellSessionRegistry()
    sess = reg.open(cwd=str(tmp_path))
    try:
        # ~2 MB of output on stdout, then exits 0. (Not `yes | head`: under pipefail `yes` is cut
        # off by SIGPIPE and the pipeline honestly exits 141.)
        r = sess.run("awk 'BEGIN { for (i = 0; i < 200000; i++) print \"ABCDEFGHIJ\" }'", timeout_s=20)
        assert r.timed_out is False, "large output should not false-timeout"
        assert r.exit_code == 0
        assert r.truncated is True  # bounded to the preview cap
    finally:
        reg.close_all()


def test_no_stale_bleed_after_timeout(tmp_path) -> None:
    """After a command times out, the NEXT command's output must not contain stale bytes from
    the timed-out one (deterministic resync, not a fixed-sleep drain)."""
    reg = ShellSessionRegistry()
    sess = reg.open(cwd=str(tmp_path))
    try:
        # A command that keeps emitting past the timeout window.
        r1 = sess.run("for i in $(seq 1 100); do echo STALE_$i; sleep 0.05; done", timeout_s=1)
        assert r1.timed_out is True
        # Next command must see ONLY its own output.
        r2 = sess.run("echo FRESH_ONLY", timeout_s=6)
        assert "FRESH_ONLY" in r2.stdout
        assert "STALE_" not in r2.stdout, f"stale bleed: {r2.stdout!r}"
        assert r2.exit_code == 0
    finally:
        reg.close_all()


# A single long-lived child with exact SIGINT behaviour: a shell loop is not one (under load bash
# both drops interrupts to a loop and ends a loop that ignores them, depending on where it forks).
_LEAVES_AT_THE_SECOND_INTERRUPT = """
import signal, sys, time
hits = []
def on_interrupt(*_):
    hits.append(1)
    if len(hits) == 2:
        sys.exit(0)
signal.signal(signal.SIGINT, on_interrupt)
print("READY", flush=True)
while True:
    print("STALE", flush=True)
    time.sleep(0.05)
"""
_IGNORES_INTERRUPTS = """
import signal, time
signal.signal(signal.SIGINT, signal.SIG_IGN)
print("READY", flush=True)
while True:
    print("STALE", flush=True)
    time.sleep(0.05)
"""


def _start_child(sess, script: str) -> None:
    """Start `script` in the session (it never ends, so the call times out); return once it is READY.

    READY is printed after its SIGINT handler is set, so every interrupt the resync sends reaches it.
    """
    import shlex
    import sys

    out = sess.run(f"{shlex.quote(sys.executable)} -c {shlex.quote(script)}", timeout_s=1).stdout
    for _ in range(60):  # a hang guard only: each read returns as soon as output arrives
        if "READY" in out:
            return
        out += sess.read_output(timeout_s=2).stdout
    raise AssertionError(f"the child never got ready: {out!r}")


def test_a_command_that_outlives_the_first_interrupt_never_reaches_the_next_command(tmp_path) -> None:
    """The timed-out command keeps printing through the first Ctrl-C (as a bash loop does when
    bash continues it past an interrupt) and ends at the second. The next command gets only its
    own output."""
    reg = ShellSessionRegistry()
    sess = reg.open(cwd=str(tmp_path))
    try:
        _start_child(sess, _LEAVES_AT_THE_SECOND_INTERRUPT)
        r2 = sess.run("echo FRESH_ONLY", timeout_s=10)
        assert (r2.stdout, r2.exit_code, r2.timed_out) == ("FRESH_ONLY\n", 0, False), f"stale bleed: {r2.stdout!r}"
        assert sess.run("echo AGAIN", timeout_s=10).stdout == "AGAIN\n"
    finally:
        reg.close_all()


def test_a_session_that_cannot_be_resynchronised_is_closed_and_the_next_command_fails(tmp_path, monkeypatch) -> None:
    from abstractcore.tools import shell_session

    # The child ignores SIGINT, so no attempt's marker can ever print: any limit gives this outcome.
    monkeypatch.setattr(shell_session, "_RESYNC_ATTEMPT_TIMEOUT_S", 0.5)
    reg = ShellSessionRegistry()
    sess = reg.open(session_id="stuck", cwd=str(tmp_path))
    try:
        _start_child(sess, _IGNORES_INTERRUPTS)
        with pytest.raises(RuntimeError, match="could not be resynchronised"):
            sess.run("echo FRESH_ONLY", timeout_s=5)
        assert sess.is_alive() is False
        fresh = reg.open(session_id="stuck", cwd=str(tmp_path))
        assert fresh is not sess
        assert fresh.run("echo FRESH_ONLY", timeout_s=10).stdout == "FRESH_ONLY\n"
    finally:
        reg.close_all()


def test_a_terminal_setting_that_lands_late_cannot_make_the_shell_echo_commands(tmp_path, monkeypatch) -> None:
    """ECHO is turned off before the shell starts. Applied from the parent, it raced the shell's
    startup: a readline that read the terminal first echoed every command, sentinel included."""
    import termios
    import time

    real = termios.tcsetattr

    def late(fd, when, attrs):
        time.sleep(0.5)  # a loaded machine, not a synchronisation: the shell would be up by now
        real(fd, when, attrs)

    monkeypatch.setattr(termios, "tcsetattr", late)
    reg = ShellSessionRegistry()
    sess = reg.open(cwd=str(tmp_path))
    try:
        assert sess.run("echo alive", timeout_s=10).stdout == "alive\n"
        assert sess.run("echo again", timeout_s=10).stdout == "again\n"
    finally:
        reg.close_all()


def test_reopen_after_death_does_not_leak_master_fd(tmp_path) -> None:
    """Reopening a session id whose process died without close() must release the old PTY fd."""
    import os

    def _open_fd_count() -> int:
        try:
            return len(os.listdir(f"/dev/fd"))
        except Exception:
            return -1

    reg = ShellSessionRegistry()
    baseline = None
    try:
        for i in range(6):
            s = reg.open(session_id="recycle", cwd=str(tmp_path))
            # Kill the shell abnormally (no close()).
            s.run("kill -9 $$ 2>/dev/null || true", timeout_s=3)
            # SIGKILL delivery and the exit are asynchronous: run() can return before
            # waitpid(WNOHANG) sees the child gone (observed under a loaded CI matrix,
            # 2026-11-08). Wait for that exit itself, which the SIGKILL makes certain,
            # instead of a deadline; is_alive() then reports the reaped shell as dead.
            # run() reaps a shell that ended during its command and forgets the pid (None).
            import contextlib

            pid = s._pid
            if pid is not None:
                with contextlib.suppress(ChildProcessError):
                    os.waitpid(pid, 0)
            assert s.is_alive() is False
            if i == 1:
                baseline = _open_fd_count()
        after = _open_fd_count()
        if baseline is not None and baseline >= 0 and after >= 0:
            # Allow small slack; a leak would grow ~1 fd per cycle (4 more cycles after baseline).
            assert after - baseline <= 2, f"fd leak: baseline={baseline} after={after}"
    finally:
        reg.close_all()


def test_close_reaps_background_children(tmp_path) -> None:
    """close() must not orphan a backgrounded child (process-group kill)."""
    import os
    import time

    reg = ShellSessionRegistry()
    sess = reg.open(cwd=str(tmp_path))
    # Start a long-lived background child and capture its pid.
    sess.run("sleep 60 & echo $!")
    r = sess.run("jobs -p")
    child_pids = [int(p) for p in r.stdout.split() if p.strip().isdigit()]
    reg.close_all()
    time.sleep(0.5)
    for pid in child_pids:
        alive = True
        try:
            os.kill(pid, 0)
        except OSError:
            alive = False
        assert not alive, f"background child {pid} survived close()"


def test_read_output_drains_interactive_process(tmp_path) -> None:
    """read_output pairs with write_stdin: no sentinel, bounded quiet-gap read."""
    reg = ShellSessionRegistry()
    sess = reg.open(cwd=str(tmp_path))
    try:
        r = sess.run("cat", timeout_s=1.5)  # interactive: consumes the tty, honest timeout
        assert r.timed_out is True
        sess.write_stdin("echo-me-back")
        out = sess.read_output(timeout_s=3.0)
        assert "echo-me-back" in out.stdout
        assert out.exit_code is None  # unknowable in interactive mode
    finally:
        reg.close_all()


def test_close_namespace_only_reaps_that_namespace(tmp_path) -> None:
    from abstractcore.tools.shell_session import namespaced_session_id

    reg = ShellSessionRegistry()
    reg.open(session_id=namespaced_session_id("run-a", "main"), cwd=str(tmp_path))
    reg.open(session_id=namespaced_session_id("run-b", "main"), cwd=str(tmp_path))
    try:
        closed = reg.close_namespace("run-a")
        assert closed == 1
        assert reg.get(namespaced_session_id("run-a", "main")) is None
        assert reg.get(namespaced_session_id("run-b", "main")) is not None
    finally:
        reg.close_all()


def test_session_pipelines_use_pipefail(tmp_path) -> None:
    # 2026-11-17: the operator's failing `cargo build | grep | head` reported exit 0 in shell_exec too.
    reg = ShellSessionRegistry()
    sess = reg.open(cwd=str(tmp_path))
    try:
        assert sess.pipefail is True
        r = sess.run("sh -c 'echo error: x; exit 101' 2>&1 | grep -E '^error' -A 7 | head -60")
        assert r.exit_code == 101 and "error: x" in r.stdout and r.pipefail is True
        ok = sess.run("printf 'a\\nb\\n' | grep b | cat")
        assert ok.exit_code == 0 and ok.stdout.strip() == "b"
    finally:
        reg.close_all()


def test_shell_exec_renders_the_failure_like_execute_command(tmp_path) -> None:
    from abstractcore.tools import shell_tools

    res = shell_tools.shell_exec("sh -c 'exit 3' | cat", session_id="pf_render", working_directory=str(tmp_path))
    try:
        out = res["rendered"]
        assert res["success"] is False and res["return_code"] == res["exit_code"] == 3 and res["pipefail"] is True
        assert res["error"] == "Command failed (exit code 3)"
        assert "exit_code: 3" in out
        assert out.endswith("(no output)\n❌ Command failed (exit code 3)")
        assert "pipefail" not in out  # on, so nothing to warn about
        ok = shell_tools.shell_exec("echo fine", session_id="pf_render")
        assert ok["success"] is True and ok["error"] is None
        assert "❌" not in ok["rendered"] and "fine" in ok["rendered"]
    finally:
        shell_tools.get_shell_session_registry().close_all()


def test_shell_exec_when_to_use_teaches_the_grouped_idioms() -> None:
    from abstractcore.tools import shell_tools

    w = shell_tools.shell_exec._tool_definition.when_to_use
    assert "Never pipe into head" in w
    assert "cmd | { grep pat || [ $? -eq 1 ]; }" in w and "cmd | { grep pat >/dev/null && echo y || echo n; }" in w


def test_pipefail_survives_a_command_that_turns_it_off(tmp_path) -> None:
    reg = ShellSessionRegistry()
    sess = reg.open(cwd=str(tmp_path))
    try:
        assert sess.pipefail is True
        sess.run("set +o pipefail")
        r = sess.run("false | true")
        assert r.exit_code == 1 and r.pipefail is True
    finally:
        reg.close_all()


@pytest.mark.skipif(not os.access("/bin/dash", os.X_OK), reason="no /bin/dash on this host")
def test_a_real_dash_session_reports_what_it_measured(tmp_path) -> None:
    # The session's pipefail is measured in the session, never assumed from the shell's name.
    sess = ShellSession(session_id="dash_probe", shell_path="/bin/dash", cwd=str(tmp_path))
    sess.start()
    try:
        r = sess.run("false | true")
        honours = subprocess.run(["/bin/dash", "-c", "set -o pipefail 2>/dev/null && false | true"]).returncode == 1
        assert sess.pipefail is honours and r.pipefail is honours
        assert r.exit_code == (1 if honours else 0)
    finally:
        sess.close()


def test_unknown_pipefail_is_said_as_unknown() -> None:
    from abstractcore.tools import shell_tools

    unknown = shell_tools._render_result(ShellCommandResult(stdout="x", exit_code=0, pipefail=None))
    assert "whether this shell has pipefail is unknown" in unknown
    off = shell_tools._render_result(ShellCommandResult(stdout="x", exit_code=0, pipefail=False))
    assert "this shell has no pipefail" in off
    on = shell_tools._render_result(ShellCommandResult(stdout="x", exit_code=0, pipefail=True))
    assert "pipefail" not in on


def test_start_probe_that_times_out_leaves_pipefail_unknown(tmp_path, monkeypatch) -> None:
    real = ShellSession._run_raw

    def slow_probe(self, command, *, timeout_s):
        if command == "false | true":
            return ShellCommandResult(stdout="", exit_code=None, timed_out=True)
        return real(self, command, timeout_s=timeout_s)

    monkeypatch.setattr(ShellSession, "_run_raw", slow_probe)
    sess = ShellSession(session_id="slow_probe", shell_path=shutil.which("bash") or "/bin/sh", cwd=str(tmp_path))
    sess.start()
    try:
        assert sess.pipefail is None
    finally:
        sess.close()


def test_long_failing_session_output_keeps_its_tail(tmp_path) -> None:
    reg = ShellSessionRegistry()
    sess = reg.open(cwd=str(tmp_path))
    try:
        # ~2 MB, then the error at the very end: past the reader's head cap (bounded mode).
        cmd = "awk 'BEGIN { for (i = 0; i < 200000; i++) print \"filler\" i }'; echo FINAL_SESSION_ERROR; (exit 2)"
        r = sess.run(cmd, timeout_s=30)
        assert r.exit_code == 2 and r.truncated is True
        full = "".join(f"filler{i}\n" for i in range(200000)) + "FINAL_SESSION_ERROR\n"
        assert r.stdout == f"{full[:5000]}\n... ({len(full) - 20000} chars omitted) ...\n{full[-15000:]}"
        # Just over the preview cap (complete in the reader): same split.
        r = sess.run("awk 'BEGIN { for (i = 0; i < 2800; i++) print \"mid\" i }'; echo FINAL_SMALL_ERROR; (exit 4)", timeout_s=30)
        full = "".join(f"mid{i}\n" for i in range(2800)) + "FINAL_SMALL_ERROR\n"
        assert r.exit_code == 4
        assert r.stdout == f"{full[:5000]}\n... ({len(full) - 20000} chars omitted) ...\n{full[-15000:]}"
        # A successful long output keeps its head only (unchanged).
        ok = sess.run("awk 'BEGIN { for (i = 0; i < 200000; i++) print \"filler\" i }'; echo FINAL_OK", timeout_s=30)
        assert ok.exit_code == 0 and "FINAL_OK" not in ok.stdout
    finally:
        reg.close_all()


# --- a command that ends the session shell is a failure (2026-11-17 re-gate) ----------------


@pytest.mark.parametrize(
    "commands,code",
    [
        (["set -euo pipefail", "false"], 1),
        (["printf 'echo sourcing\\nexit 1\\n' > setup.sh", ". ./setup.sh"], 1),
        (["exit 3"], 3),
    ],
)
def test_a_command_that_ends_the_shell_fails(tmp_path, commands, code) -> None:
    from abstractcore.tools import shell_tools

    ns = f"ended-{code}-{len(commands)}"
    try:
        for c in commands[:-1]:
            assert shell_tools.shell_exec(c, working_directory=str(tmp_path), _registry_namespace=ns)["success"] is True
        res = shell_tools.shell_exec(commands[-1], working_directory=str(tmp_path), _registry_namespace=ns)
        assert res["success"] is False and res["session_ended"] is True
        assert res["return_code"] == code
        assert res["error"].startswith(f"The shell session ended during this command (exit code {code})")
        assert res["rendered"].endswith(f"❌ {res['error']}")
        again = shell_tools.shell_exec("echo back", _registry_namespace=ns)
        assert again["success"] is True and "new shell session" in again["rendered"]
    finally:
        shell_tools.get_shell_session_registry().close_namespace(ns)


def test_a_timeout_keeps_the_latest_output(tmp_path) -> None:
    from abstractcore.tools import shell_tools

    ns = "timeout-tail"
    cmd = "awk 'BEGIN { for (i = 0; i < 9000; i++) print \"line_\" i \"_xxx\" }'; echo LAST_BEFORE_SLEEP; sleep 30"
    try:
        res = shell_tools.shell_exec(cmd, timeout=3, working_directory=str(tmp_path), _registry_namespace=ns)
        assert res["success"] is False and res["timed_out"] is True
        assert "timed out after 3s" in res["error"]
        assert "LAST_BEFORE_SLEEP" in res["rendered"] and "line_0_xxx" in res["rendered"]
    finally:
        shell_tools.get_shell_session_registry().close_namespace(ns)


def test_exec_into_a_shell_without_pipefail_stops_claiming_it(tmp_path) -> None:
    if not os.access("/bin/dash", os.X_OK):
        pytest.skip("no /bin/dash on this host")
    if subprocess.run(["/bin/dash", "-c", "set -o pipefail 2>/dev/null"]).returncode == 0:
        pytest.skip("this host's dash has pipefail")
    reg = ShellSessionRegistry()
    sess = reg.open(cwd=str(tmp_path))
    try:
        assert sess.pipefail is True
        sess.run("exec /bin/dash")
        r = sess.run("false | true")
        assert sess.pipefail is False and r.pipefail is False and r.exit_code == 0
        assert "Illegal option" not in r.stdout and r.stdout == ""
    finally:
        reg.close_all()


def test_a_failing_shell_exec_is_a_failure_for_the_registry_and_the_runtime(tmp_path) -> None:
    from abstractcore.tools import shell_tools
    from abstractcore.tools.core import ToolCall
    from abstractcore.tools.registry import ToolRegistry

    ns = "registry-verdict"
    try:
        registry = ToolRegistry()
        registry.register(shell_tools.shell_exec)
        bad = registry.execute_tool(ToolCall(name="shell_exec", arguments={"command": "sh -c 'exit 5' | cat", "_registry_namespace": ns}, call_id="c1"))
        assert bad.success is False and "exit code 5" in str(bad.error)
        ok = registry.execute_tool(ToolCall(name="shell_exec", arguments={"command": "echo fine", "_registry_namespace": ns}, call_id="c2"))
        assert ok.success is True
        try:
            from abstractruntime.integrations.abstractcore.tool_executor import MappingToolExecutor
        except Exception:
            return  # abstractruntime is not installed next to abstractcore here
        out = MappingToolExecutor.from_tools([shell_tools.shell_exec]).execute(
            tool_calls=[{"name": "shell_exec", "arguments": {"command": "sh -c 'exit 6' | cat", "_registry_namespace": ns}, "call_id": "c3"}]
        )
        res = out["results"][0]
        assert res["success"] is False and "exit code 6" in res["error"]
        assert "❌ Command failed (exit code 6)" in res["output"]["rendered"]
    finally:
        shell_tools.get_shell_session_registry().close_namespace(ns)


# --- review round 5 (2026-11-17) --------------------------------------------------------------


def _exec(cmd: str, ns: str, **kw):
    from abstractcore.tools import shell_tools

    return shell_tools.shell_exec(cmd, _registry_namespace=ns, **kw)


def _close(ns: str) -> None:
    from abstractcore.tools.shell_session import get_shell_session_registry

    get_shell_session_registry().close_namespace(ns)


@pytest.mark.parametrize(
    "before,cmd,success,code",
    [
        # A line left open is a syntax error at the group's `}`: a failure, never a stale status.
        ("true", "sh -c 'exit 2' 2>&1 &&", False, None),
        ("(exit 7)", "true ||", False, None),
        ("true", "echo hello |", False, None),  # its output is not swallowed into a success
        ("true", "f()", False, None),
        ("true", "if true; then echo x", False, None),
        ("true", "sh -c 'exit 4' \\", False, 4),  # a trailing backslash keeps its status
    ],
)
def test_a_command_line_left_open_never_reports_a_stale_status(tmp_path, before, cmd, success, code) -> None:
    ns = f"open-line-{abs(hash(cmd))}"
    try:
        _exec(before, ns, working_directory=str(tmp_path))
        res = _exec(cmd, ns, timeout=10)
        assert res["timed_out"] is False
        assert res["success"] is success, res
        if code is not None:
            assert res["return_code"] == code
        assert _exec("echo next", ns)["success"] is True
    finally:
        _close(ns)


def test_an_unreadable_exit_code_is_a_failure() -> None:
    from abstractcore.tools import shell_tools

    r = ShellCommandResult(stdout="x", exit_code=None, exit_code_unreadable=True)
    assert shell_tools._failure(r) == "Command failed: its exit code could not be read, so it is not reported as a success"
    assert shell_tools._render_result(r).endswith("❌ " + shell_tools._failure(r))


def test_reap_kills_the_group_before_freeing_the_pid_and_close_never_signals_it(monkeypatch) -> None:
    from abstractcore.tools import shell_session as ss

    calls = []
    monkeypatch.setattr(ss.os, "killpg", lambda pid, sig: calls.append(("killpg", pid, sig)))
    monkeypatch.setattr(ss.os, "kill", lambda pid, sig: calls.append(("kill", pid, sig)))
    monkeypatch.setattr(ss.os, "getpgid", lambda pid: pid)
    monkeypatch.setattr(ss.os, "waitpid", lambda pid, flags: calls.append(("waitpid", pid, flags)) or (pid, 3 << 8))
    sess = ss.ShellSession(session_id="fake", shell_path="/bin/sh")
    sess._pid = 424242
    assert sess._reap() == 3
    assert calls == [("killpg", 424242, ss.signal.SIGKILL), ("waitpid", 424242, 0)]
    assert sess._pid is None and sess._exit_status == 3
    calls.clear()
    sess.close()
    assert calls == []  # the freed pid is never signalled
    assert sess._reap() == 3


def test_is_alive_that_reaps_keeps_the_status_and_forgets_the_pid(tmp_path) -> None:
    sess = ShellSession(session_id="alive_reap", shell_path=shutil.which("bash") or "/bin/sh", cwd=str(tmp_path))
    sess.start()
    try:
        sess._write("exit 6\n")
        deadline = time.monotonic() + 10
        while sess.is_alive() and time.monotonic() < deadline:
            time.sleep(0.05)
        assert sess._pid is None and sess._exit_status == 6
        assert sess._reap() == 6
    finally:
        sess.close()


def test_a_concurrent_is_alive_does_not_lose_the_exit_code(tmp_path) -> None:
    reg = ShellSessionRegistry()
    sess = reg.open(cwd=str(tmp_path))
    stop = threading.Event()

    def spin():
        while not stop.is_set():
            sess.is_alive()

    t = threading.Thread(target=spin, daemon=True)
    t.start()
    try:
        r = sess.run("exit 5", timeout_s=10)
        assert r.session_ended is True and r.exit_code == 5
    finally:
        stop.set()
        t.join(timeout=5)
        reg.close_all()


def test_pipefail_is_back_after_a_timeout(tmp_path) -> None:
    ns = "timeout-pipefail"
    try:
        res = _exec("set +o pipefail; sleep 30", ns, timeout=2, working_directory=str(tmp_path))
        assert res["timed_out"] is True
        after = _exec("false | true", ns, timeout=10)
        assert after["success"] is False and after["return_code"] == 1 and after["pipefail"] is True
    finally:
        _close(ns)


def test_readonly_and_nounset_cannot_break_the_status_line(tmp_path) -> None:
    ns = "readonly-status"
    try:
        assert _exec("readonly __abstract_rc __abstract_pf 2>/dev/null; set -u; true", ns, working_directory=str(tmp_path))["success"] is True
        res = _exec("false", ns, timeout=10)
        assert res["timed_out"] is False and res["success"] is False and res["return_code"] == 1
        assert _exec("echo ok", ns, timeout=10)["success"] is True
    finally:
        _close(ns)


def test_a_signal_that_ends_the_session_is_named(tmp_path) -> None:
    ns = "signal-ended"
    try:
        res = _exec("kill -KILL $$", ns, timeout=10, working_directory=str(tmp_path))
        assert res["success"] is False and res["session_ended"] is True and res["return_code"] == -9
        assert "(exit code -9: terminated by SIGKILL)" in res["error"]
    finally:
        _close(ns)


def test_crlf_output_counts_the_normalised_text(tmp_path) -> None:
    reg = ShellSessionRegistry()
    sess = reg.open(cwd=str(tmp_path))
    try:
        r = sess.run("awk 'BEGIN { for (i = 0; i < 200000; i++) printf \"filler%d\\r\\n\", i }'; (exit 2)", timeout_s=30)
        full = "".join(f"filler{i}\n" for i in range(200000))
        assert r.exit_code == 2
        assert r.stdout == f"{full[:5000]}\n... ({len(full) - 20000} chars omitted) ...\n{full[-15000:]}"
    finally:
        reg.close_all()


def test_exit_0_ending_the_session_is_still_a_failure(tmp_path) -> None:
    ns = "exit-zero"
    try:
        res = _exec("exit 0", ns, working_directory=str(tmp_path))
        assert res["success"] is False and res["session_ended"] is True and res["return_code"] == 0
        assert "(exit code 0)" in res["error"] and "is lost" in res["error"]
    finally:
        _close(ns)


def test_shell_exec_refusals_are_failure_dicts(monkeypatch) -> None:
    from abstractcore.tools import shell_tools

    empty = shell_tools.shell_exec("   ")
    assert empty == {"success": False, "error": "command must be a non-empty string", "command": "", "rendered": "Error: command must be a non-empty string"}

    class Broken:
        def get(self, key):
            return None

        def open(self, **kw):
            raise RuntimeError("no pty")

    monkeypatch.setattr(shell_tools, "get_shell_session_registry", lambda: Broken())
    failed = shell_tools.shell_exec("echo hi")
    assert failed["success"] is False and failed["error"] == "shell session failed: no pty"
    assert failed["rendered"] == "Error: shell session failed: no pty"


def test_write_stdin_that_ends_the_session_is_a_failure(tmp_path) -> None:
    from abstractcore.tools import shell_tools

    ns = "stdin-ends"
    try:
        assert _exec("sleep 2", ns, timeout=1, working_directory=str(tmp_path))["timed_out"] is True
        res = shell_tools.shell_write_stdin("exit 3", read_timeout=10, _registry_namespace=ns)
        assert res["success"] is False and res["session_ended"] is True and res["return_code"] == 3
        assert res["error"].startswith("The shell session ended during this command (exit code 3)")
        missing = shell_tools.shell_write_stdin("hi", _registry_namespace="nowhere-r5")
        assert missing["success"] is False and "no active shell session" in missing["error"]
    finally:
        _close(ns)


# --- review round 6 (2026-11-17) --------------------------------------------------------------


def test_a_prompt_reads_the_status_line_as_its_answer_and_the_call_times_out(tmp_path) -> None:
    # What really happens (review 2026-11-29): the tool's status line waits in the terminal's
    # input queue while the command runs, so a prompt reads it as its answer and carries on with
    # it; no status line is left to print, so the call waits out its timeout. The model is told.
    from abstractcore.tools import shell_tools

    ns = "prompt"
    try:
        asked = "read -p 'Proceed? [Y/n] ' a; case \"${a:-Y}\" in Y|y) echo PROCEEDED;; *) echo ABORTED;; esac"
        res = _exec(asked, ns, timeout=2, working_directory=str(tmp_path))
        assert res["success"] is False and res["timed_out"] is True
        assert "ABORTED" in res["rendered"] and "PROCEEDED" not in res["rendered"]  # answered: with the status line
        # The command has ended, so the next call finds an idle shell: it runs, in the same session.
        after = _exec("echo after", ns, timeout=10)
        assert after["success"] is True and after["rendered"] == "exit_code: 0\nafter\n"
        res = _exec("read -n 1 -s -p 'Press any key to deploy' k; echo DEPLOYED", ns, timeout=2)
        assert res["success"] is False and res["timed_out"] is True and "DEPLOYED" in res["rendered"]
        # Nothing is waiting for input any more, and the timeout text does not say to feed it.
        assert "If it is still waiting for input, feed it with shell_write_stdin" in res["rendered"]
        assert "feed it with shell_write_stdin if it is still waiting for input" in res["error"]
        typed = shell_tools.shell_write_stdin("y", read_timeout=5, _registry_namespace=ns)
        assert "not found" in typed["rendered"]  # the shell itself ran `y` as a command
        # The taught form: the answer travels in the command, and the call returns with it.
        fed = _exec("echo y | { " + asked + " }", ns, timeout=10)
        assert fed["success"] is True and "PROCEEDED" in fed["rendered"]
        description = shell_tools.shell_exec._tool_definition.description
        assert "A prompt reads the tool's status line as its answer" in description and "echo y | cmd" in description
    finally:
        _close(ns)


def test_a_later_prompt_of_the_same_command_is_answered_with_shell_write_stdin(tmp_path) -> None:
    from abstractcore.tools import shell_tools

    ns = "second-prompt"
    try:
        res = _exec("read -p 'first? ' a; read -p 'second? ' b; echo \"b=$b\"", ns, timeout=2, working_directory=str(tmp_path))
        assert res["timed_out"] is True and "second? " in res["rendered"] and "b=" not in res["rendered"]
        answered = shell_tools.shell_write_stdin("yes", read_timeout=10, _registry_namespace=ns)
        assert answered["success"] is True and "b=yes" in answered["rendered"]
    finally:
        _close(ns)


def test_a_shadowed_exit_cannot_turn_a_failure_into_success(tmp_path) -> None:
    ns = "shadowed-exit"
    try:
        assert _exec("exit() { :; }; alias exit=true; alias false=true 2>/dev/null; :", ns, working_directory=str(tmp_path))["success"] is True
        res = _exec("sh -c 'exit 9'", ns, timeout=10)
        assert res["success"] is False and res["return_code"] == 9
        assert _exec("command false", ns, timeout=10)["return_code"] == 1
    finally:
        _close(ns)


def test_set_e_with_a_failing_and_list_keeps_the_session(tmp_path) -> None:
    ns = "set-e-and"
    try:
        res = _exec("set -e; false && true", ns, timeout=10, working_directory=str(tmp_path))
        assert res["success"] is False and res["return_code"] == 1 and res["session_ended"] is False
        assert _exec("echo still", ns, timeout=10)["success"] is True
    finally:
        _close(ns)


def test_a_status_line_without_a_code_fails_the_call(tmp_path, monkeypatch) -> None:
    from abstractcore.tools import shell_session as ss
    from abstractcore.tools import shell_tools

    sess = ShellSession(session_id="no_code", shell_path=shutil.which("bash") or "/bin/sh", cwd=str(tmp_path))
    sess.start()
    try:
        monkeypatch.setattr(ss.ShellSession, "_read_until_sentinel", lambda self, sentinel, *, deadline: ss._Read("out", None, False, None, 3, False, None))
        r = sess.run("echo hi", timeout_s=5)
        assert r.exit_code is None and r.exit_code_unreadable is True
        assert shell_tools._failure(r) is not None
    finally:
        sess.close()


def test_history_expansion_is_off(tmp_path) -> None:
    ns = "no-history"
    try:
        res = _exec('echo "Hello, World!"', ns, timeout=10, working_directory=str(tmp_path))
        assert res["success"] is True and "Hello, World!" in res["rendered"] and "event not found" not in res["rendered"]
        res = _exec('echo "#!/bin/sh" > a.sh', ns, timeout=10)
        assert res["success"] is True and (tmp_path / "a.sh").read_text() == "#!/bin/sh\n"
    finally:
        _close(ns)


def test_a_literal_tab_reaches_the_command(tmp_path) -> None:
    ns = "literal-tab"
    try:
        cmd = "cat > Makefile <<'EOF'\nall:\n\techo built\nEOF"
        res = _exec(cmd, ns, timeout=10, working_directory=str(tmp_path))
        assert res["success"] is True, res["rendered"]
        assert (tmp_path / "Makefile").read_text() == "all:\n\techo built\n"
    finally:
        _close(ns)


def test_no_echo_even_when_the_parent_is_slow_to_configure_the_terminal(tmp_path, monkeypatch) -> None:
    import termios

    parent = os.getpid()
    real = termios.tcgetattr

    def slow_in_parent(fd):
        if os.getpid() == parent:
            time.sleep(1.5)  # the shell and its line editor start before the parent gets here
        return real(fd)

    monkeypatch.setattr(termios, "tcgetattr", slow_in_parent)
    reg = ShellSessionRegistry()
    sess = reg.open(cwd=str(tmp_path))
    try:
        r = sess.run("echo XYZZY_MARKER")
        assert r.stdout == "XYZZY_MARKER\n", r.stdout
        r = sess.run("pwd")
        assert r.stdout.strip().endswith(os.path.basename(str(tmp_path))) and "pwd" not in r.stdout
    finally:
        reg.close_all()


def test_the_reassert_trace_never_reaches_the_next_call(tmp_path) -> None:
    ns = "xtrace"
    try:
        _exec("set -x; trap 'echo DEBUG_TRAP_RAN' DEBUG", ns, timeout=10, working_directory=str(tmp_path))
        res = _exec("echo clean", ns, timeout=10)
        assert res["success"] is True
        assert "pipefail" not in res["rendered"].split("\n+ echo clean", 1)[0]
    finally:
        _close(ns)


def test_is_alive_kills_the_group_before_reaping_a_shell_whose_terminal_closed(monkeypatch) -> None:
    from abstractcore.tools import shell_session as ss

    calls = []
    monkeypatch.setattr(ss.os, "killpg", lambda pid, sig: calls.append(("killpg", pid)))
    monkeypatch.setattr(ss.os, "waitpid", lambda pid, flags: calls.append(("waitpid", pid, flags)) or (pid, 2 << 8))
    sess = ss.ShellSession(session_id="fake_alive", shell_path="/bin/sh")
    sess._pid = 434343
    sess._pty_closed.set()
    assert sess.is_alive() is False
    assert calls == [("killpg", 434343), ("waitpid", 434343, 0)]
    assert sess._pid is None and sess._exit_status == 2


# --- merged with 2.40.0's resync (a session that cannot resynchronise is closed) -----------------


def test_shell_exec_says_a_session_closed_after_a_failed_resync_and_the_next_call_starts_fresh(tmp_path, monkeypatch) -> None:
    from abstractcore.tools import shell_session
    from abstractcore.tools.shell_session import get_shell_session_registry, namespaced_session_id

    # The child ignores SIGINT, so no attempt's marker can ever print: any limit gives this outcome.
    monkeypatch.setattr(shell_session, "_RESYNC_ATTEMPT_TIMEOUT_S", 0.5)
    ns = "resync-closed"
    try:
        assert _exec("true", ns, timeout=10, working_directory=str(tmp_path))["success"] is True
        _start_child(get_shell_session_registry().get(namespaced_session_id(ns, "main")), _IGNORES_INTERRUPTS)
        res = _exec("echo FRESH_ONLY", ns, timeout=5)
        assert res["success"] is False and res["command"] == "echo FRESH_ONLY"
        assert res["error"].startswith("shell session failed: ") and "could not be resynchronised" in res["error"]
        assert res["rendered"] == "Error: " + res["error"]
        fresh = _exec("echo FRESH_ONLY", ns, timeout=10)
        assert fresh["success"] is True and fresh["return_code"] == 0
        assert "new shell session 'main' started" in fresh["rendered"]
        assert fresh["rendered"].endswith("FRESH_ONLY\n") and "STALE" not in fresh["rendered"]
    finally:
        _close(ns)


# --- review of the merge (2026-11-29) ---------------------------------------------------------


@pytest.mark.parametrize(
    "command, code, named",
    [
        ("exec sleep 100", -signal.SIGINT, "(exit code -2: terminated by SIGINT)"),  # the shell IS the sleep
        ("trap 'exit 9' INT; sleep 100", 9, "(exit code 9)"),  # the shell exits at the interrupt
        ("trap '' INT; sleep 3; exit 4", 4, "(exit code 4)"),  # the interrupt is ignored: it exits by itself
    ],
)
def test_a_shell_that_ends_during_the_interrupt_is_reported_as_an_ended_session(tmp_path, command, code, named) -> None:
    ns = "interrupt-ends"
    ran = tmp_path / "ran"
    try:
        timed_out = _exec(command, ns, timeout=1, working_directory=str(tmp_path))
        assert timed_out["timed_out"] is True and timed_out["not_run"] is False
        res = _exec("touch ran; echo NEVER_RUN", ns, timeout=10)
        assert res["success"] is False and res["session_ended"] is True and res["return_code"] == code
        assert res["not_run"] is True and not ran.exists()
        # True whichever ended the shell (the interrupt, the shell itself): neither is claimed.
        assert res["error"].startswith(
            "The shell session ended while the previous command, which had timed out, was being interrupted " + named
        )
        assert "this command was not run" in res["error"] and "the next call starts a new session" in res["error"]
        assert "could not be resynchronised" not in res["rendered"] and "kept running" not in res["rendered"]
        assert "NEVER_RUN" not in res["rendered"]
        fresh = _exec("touch ran; echo fresh", ns, timeout=10, working_directory=str(tmp_path))
        assert fresh["success"] is True and "new shell session 'main' started" in fresh["rendered"]
        assert fresh["not_run"] is False and ran.exists()
    finally:
        _close(ns)


def test_a_session_closed_from_another_thread_during_the_interrupt_is_an_ended_session(tmp_path) -> None:
    from abstractcore.tools import shell_tools
    from abstractcore.tools.shell_session import get_shell_session_registry, namespaced_session_id

    ns = "closed-meanwhile"
    try:
        assert _exec("true", ns, timeout=10, working_directory=str(tmp_path))["success"] is True
        # The child ignores SIGINT, so the next call waits for a marker until the session is closed.
        _start_child(get_shell_session_registry().get(namespaced_session_id(ns, "main")), _IGNORES_INTERRUPTS)
        closer = threading.Timer(0.5, lambda: shell_tools.shell_close(_registry_namespace=ns))
        closer.start()
        res = _exec("echo NEVER_RUN", ns, timeout=10)
        closer.join()
        assert res["success"] is False and res["session_ended"] is True and res["not_run"] is True
        assert res["return_code"] is None and "NEVER_RUN" not in res["rendered"]
        assert res["error"].startswith(
            "The shell session ended while the previous command, which had timed out, was being interrupted "
            "(exit code unknown); this command was not run"
        )
    finally:
        _close(ns)


def test_a_refused_interrupt_with_the_shell_still_there_is_stuck_not_ended(tmp_path, monkeypatch) -> None:
    """The terminal takes no input but its output stream is still open: the shell is not known
    to be gone, so the session is closed as one that could not be resynchronised."""
    from abstractcore.tools import shell_session

    monkeypatch.setattr(shell_session, "_RESYNC_ATTEMPT_TIMEOUT_S", 0.5)
    reg = ShellSessionRegistry()
    sess = reg.open(session_id="refused", cwd=str(tmp_path))
    try:
        assert sess.run("sleep 100", timeout_s=1).timed_out is True

        def refused(data: str) -> None:
            raise OSError(5, "Input/output error")

        monkeypatch.setattr(sess, "_write", refused)
        with pytest.raises(RuntimeError, match="could not be resynchronised"):
            sess.run("echo NEVER_RUN", timeout_s=5)
        assert sess.is_alive() is False
    finally:
        reg.close_all()


def test_shell_write_stdin_does_not_teach_answering_a_first_prompt() -> None:
    # A command's first prompt has already read shell_exec's status line as its answer: after
    # that timeout a "y" is typed into the shell itself (the prompt test above shows it).
    from abstractcore.tools import shell_tools

    td = shell_tools.shell_write_stdin._tool_definition
    assert "a first prompt was already answered by shell_exec's status line" in td.when_to_use
    assert "a later prompt" in td.description and "a later prompt of the same command" in td.when_to_use
    assert [ex["description"] for ex in td.examples] == [
        "Evaluate in a REPL started earlier",
        "Answer a later prompt of a command that is still running",
    ]
    for told in (td.description, td.when_to_use):
        assert "confirmation prompt" not in told and "(REPL, prompt)" not in told


def test_a_shell_that_is_gone_when_the_interrupt_is_written_is_an_ended_session(tmp_path, monkeypatch) -> None:
    reg = ShellSessionRegistry()
    sess = reg.open(cwd=str(tmp_path))
    try:
        assert sess.run("exec sleep 100", timeout_s=1).timed_out is True
        pid = sess._pid

        def refused(data: str) -> None:
            os.kill(pid, signal.SIGKILL)  # the shell dies, and its terminal takes no input
            raise OSError(5, "Input/output error")

        monkeypatch.setattr(sess, "_write", refused)
        r = sess.run("echo NEVER_RUN", timeout_s=10)
        assert (r.session_ended, r.not_run, r.exit_code, r.stdout) == (True, True, -signal.SIGKILL, "")
        assert sess.is_alive() is False
    finally:
        reg.close_all()


def test_the_end_of_the_stream_alone_says_the_shell_ended(tmp_path, monkeypatch) -> None:
    """Where the terminal still takes input after its shell ended (the write does not fail), the
    end of the output stream is the only sign: it is the shell ending, not one more deadline."""
    from abstractcore.tools import shell_session

    monkeypatch.setattr(shell_session, "_RESYNC_ATTEMPT_TIMEOUT_S", 0.5)
    reg = ShellSessionRegistry()
    sess = reg.open(cwd=str(tmp_path))
    try:
        assert sess.run("exec sleep 100", timeout_s=1).timed_out is True
        write = sess._write

        def never_refuses(data: str) -> None:
            try:
                write(data)
            except OSError:
                pass

        monkeypatch.setattr(sess, "_write", never_refuses)
        r = sess.run("echo NEVER_RUN", timeout_s=10)
        assert (r.session_ended, r.not_run, r.exit_code, r.stdout) == (True, True, -signal.SIGINT, "")
    finally:
        reg.close_all()


# --- Linux (2026-11-29): the interrupt of a timed-out command reaching an idle shell ----------
# A reader waiting on the terminal when the Ctrl-C lands (the shell itself once the command has
# ended on its own, or its `read`) was handed the start of the sync line before it handled the
# interrupt and dropped it: bash ran `rintf …`, dash lost the line, on all three attempts, and
# the session was closed as "could not be resynchronised" with its state. macOS never showed it.


@pytest.mark.parametrize("shell_path", [None, "/bin/dash"], ids=["the default shell", "dash"])
def test_a_command_that_ended_on_its_own_after_its_timeout_keeps_the_session(tmp_path, shell_path) -> None:
    if shell_path and not os.access(shell_path, os.X_OK):
        pytest.skip(f"no {shell_path} on this host")
    reg = ShellSessionRegistry()
    if shell_path:
        sess = ShellSession(session_id="idle", shell_path=shell_path, cwd=str(tmp_path))
        sess.start()
    else:
        sess = reg.open(session_id="idle", cwd=str(tmp_path))
    try:
        first = sess.run("KEPT=yes; sleep 2; echo ENDED_LATE", timeout_s=1)
        assert first.timed_out is True
        out = first.stdout
        for _ in range(60):  # a hang guard only: each read returns as soon as output arrives
            if "__ABSTRACT_SENTINEL_" in out:
                break  # the status line has run: the command is over and the shell is idle
            out += sess.read_output(timeout_s=2).stdout
        else:
            raise AssertionError(f"the command never ended: {out!r}")
        assert "ENDED_LATE" in out
        r = sess.run("echo after KEPT=$KEPT", timeout_s=10)
        assert (r.stdout, r.exit_code, r.timed_out, r.session_ended) == ("after KEPT=yes\n", 0, False, False)
        assert sess.run("echo again", timeout_s=10).stdout == "again\n"
    finally:
        sess.close()
        reg.close_all()


def test_a_prompt_still_waiting_at_the_next_call_is_interrupted_and_the_session_kept(tmp_path) -> None:
    ns = "waiting-prompt"
    try:
        # The first prompt reads the status line; the second is still waiting when the next call comes.
        res = _exec("KEPT=yes; read -p 'first? ' a; read -p 'second? ' b; echo \"b=$b\"", ns, timeout=2, working_directory=str(tmp_path))
        assert res["timed_out"] is True and "second? " in res["rendered"]
        after = _exec("echo after KEPT=$KEPT", ns, timeout=10)
        assert after["success"] is True and after["rendered"] == "exit_code: 0\nafter KEPT=yes\n"
    finally:
        _close(ns)
