"""Agent-callable persistent shell tools (backlog 0220).

These expose the persistent PTY shell engine (`shell_session.py`) as tools a model can call:
`shell_exec` runs commands in a session whose working directory and environment persist across
calls; `shell_write_stdin` feeds input to an interactive foreground process (a REPL, a later
prompt of a running command; its FIRST prompt has already read `shell_exec`'s status line);
`shell_close` ends a session.

Safety posture (deliberate, per backlog 0220):
- OPT-IN: not part of the default toolsets. Hosts enable them explicitly
  (`ABSTRACT_ENABLE_SHELL_TOOLS=1` for the default-toolset path, or by wiring `SHELL_TOOLS`
  into their executor).
- APPROVAL-GATED by default at the runtime layer (listed in `_DEFAULT_REQUIRE_APPROVAL`
  alongside `execute_command`).
- SANDBOXED (round 12): a host running the session for a run stamps the run's workspace set as
  the hidden `_sandbox` argument; the whole session (and everything it starts) runs inside the
  OS sandbox built from it (`abstractcore.tools.sandbox`), so `cd` cannot leave the run's
  workspaces. No sandbox available on the host = the call is refused. NOT durable — see the
  tool descriptions.
- SCOPED: hosts inject `_registry_namespace` (hidden from the model schema) at their trust
  boundary so one run's sessions are unreachable from another run. The AbstractRuntime
  TOOL_CALLS handler overwrites this argument with the run id and closes the namespace when
  the run reaches a terminal state.

Non-durability contract: sessions live in THIS process only. After a host restart/replay, a
session id resolves to a fresh shell; every fresh open is explicitly announced in the tool
output ("new session started") so the model never assumes state survived.
"""

from __future__ import annotations

from typing import Any, Dict, Optional

from .command_verdict import (
    NO_PIPEFAIL_NOTE,
    UNKNOWN_PIPEFAIL_NOTE,
    UNREADABLE_EXIT_CODE_SENTENCE,
    command_failure_sentence,
    session_ended_sentence,
)
from .core import tool
from .sandbox import KIND_UNSANDBOXED, sandbox_for_tool_call
from .shell_session import (
    ShellCommandResult,
    get_shell_session_registry,
    namespaced_session_id,
)

_DEFAULT_SESSION_ID = "main"

# Per-call ceiling. Models routinely confuse units (600000 "ms" arrives as seconds) and a
# foreground command that needs longer than this should be backgrounded (`&`) instead of
# holding the act/observe round open. The session itself keeps running after a timeout.
_MAX_TIMEOUT_S = 600.0


def _coerce_float(value, default: float, *, cap: Optional[float] = None) -> float:
    try:
        f = float(value)
    except Exception:
        return default
    if f <= 0:
        return default
    return min(f, cap) if cap else f


def _new_session_notice(session_id: str) -> str:
    return (
        f"[new shell session '{session_id}' started — no state carries over from before "
        "(a session never survives a host restart; cwd/env/venv must be re-established)]"
    )


def _render_result(result: ShellCommandResult, *, prefix_lines: Optional[list] = None) -> str:
    parts: list[str] = list(prefix_lines or [])
    if result.timed_out:
        parts.append(
            "[timed out — the foreground process may still be running. If it is still waiting "
            "for input, feed it with shell_write_stdin; otherwise retry later, or shell_close the "
            "session to kill it.]"
        )
    if result.exit_code is not None:
        parts.append(f"exit_code: {result.exit_code}")
        # Same verdict wording as execute_command (exit code only, output never scanned).
        if result.session_ended:
            pass
        elif result.pipefail is False:
            parts.append(NO_PIPEFAIL_NOTE)
        elif result.pipefail is None:
            parts.append(UNKNOWN_PIPEFAIL_NOTE)
    out = result.stdout if result.stdout else "(no output)"
    parts.append(out)
    failure = _failure(result)
    if failure and not result.timed_out:
        parts.append(f"❌ {failure}")
    return "\n".join(parts)


def _failure(result: ShellCommandResult, *, timeout_s: Optional[float] = None) -> Optional[str]:
    """The failure sentence of a command result, or None when it succeeded."""
    if result.session_ended:
        return session_ended_sentence(result.exit_code, not_run=result.not_run)
    if result.timed_out:
        within = f" after {timeout_s:g}s" if timeout_s else ""
        return (
            f"Command timed out{within}; the session survives (feed it with shell_write_stdin if it is "
            "still waiting for input, or shell_close it)"
        )
    if result.exit_code_unreadable:
        return UNREADABLE_EXIT_CODE_SENTENCE
    if result.exit_code not in (None, 0):
        return command_failure_sentence(int(result.exit_code))
    return None


def _refused(command: str, message: str, rendered: Optional[str] = None) -> Dict[str, Any]:
    return {"success": False, "error": message, "command": command, "rendered": rendered or f"Error: {message}"}


@tool(
    # The prompt warning is what really happens (shell_session._run_raw): the status line waits
    # in the terminal's input queue, so a prompt reads it as its answer and carries on.
    description=(
        "Run a command in a PERSISTENT shell session (cwd/env/venv persist; sandboxed under a "
        "workspace policy; NOT durable). A prompt reads the tool's status line as its answer: "
        "pipe one in (echo y | cmd)."
    ),
    when_to_use=(
        "Stateful shell work (venv, cd, background & jobs); a 'new shell session' notice means "
        "prior state is gone. Never pipe into head. Group grep tests: cmd | { grep pat || [ $? -eq 1 ]; }, "
        "cmd | { grep pat >/dev/null && echo y || echo n; }"
    ),
    # Side-effect tag for consumers (abstractagent repeat-guard reads
    # ToolDefinition.tags); mirrors tools/inventory.py — test-pinned.
    tags=["mutating"],
    hide_args=["_registry_namespace", "_sandbox"],
    examples=[
        {"description": "Create and use a venv across calls", "arguments": {"command": "python3 -m venv .venv && source .venv/bin/activate && pip install requests"}},
        {"description": "Next call, same session: venv still active", "arguments": {"command": "python -c 'import requests; print(requests.__version__)'"}},
        {"description": "Parallel session with its own state", "arguments": {"command": "cd /tmp && ls", "session_id": "scratch"}},
    ],
)
def shell_exec(
    command: str,
    session_id: str = _DEFAULT_SESSION_ID,
    working_directory: Optional[str] = None,
    timeout: float = 120,
    _registry_namespace: str = "",
    _sandbox: Optional[dict] = None,
) -> Dict[str, Any]:
    """Run `command` in the persistent session `session_id`, creating it if needed.

    `working_directory` sets the INITIAL cwd when the session is first created (ignored on an
    existing session — use `cd` there). `timeout` bounds this call in seconds; on timeout the
    session survives and resyncs on the next call, which interrupts what is still in the
    foreground and runs its command in the same session whether the timed-out command is still
    running, has ended on its own or is waiting at a prompt (one that cannot resync is closed, and that
    call says so; one whose shell ended while it was being interrupted is reported as ended, with
    the shell's exit code or signal and `not_run: true`: that call's command was not run).

    Do not start a command that prompts (`read -p`, a `[Y/n]` confirmation, an installer's
    question) bare: the tool's status line is already waiting in the terminal's input queue, so
    the prompt reads it as its answer and carries on with it, and the call then waits out its
    timeout. Give the answer in the command (`echo y | cmd`, `cmd <<< y`, the command's own
    `--yes` flag) or take its input away (`cmd </dev/null`). A REPL reads that line as its first
    input (one error message), then waits for `shell_write_stdin`, which also answers any later
    prompt of the same command.

    Args:
        command: Shell command line to run in the session (bash syntax; pipelines use pipefail, so any failing stage sets exit_code; a trailing `&` starts a background process that outlives the call).
        session_id: Name of the persistent session to run in (default: "main"); a new name starts a separate shell with its own cwd and environment.
        working_directory: Initial directory of the session when this call creates it (default: the current directory); ignored on an existing session, use `cd` there.
        timeout: Seconds this call waits for the command (default: 120); on timeout the output so far is returned, the session survives and resyncs on the next call (or is closed if it cannot).
    """
    cmd = str(command or "").strip()
    if not cmd:
        return _refused(cmd, "command must be a non-empty string")
    sid = str(session_id or "").strip() or _DEFAULT_SESSION_ID
    key = namespaced_session_id(_registry_namespace, sid)
    registry = get_shell_session_registry()

    sandbox = sandbox_for_tool_call(_sandbox)
    if sandbox.refuses:
        return _refused(cmd, sandbox.refusal(), f"Error: {sandbox.refusal()}\n{sandbox.rendered_line()}")
    bound = sandbox if (sandbox.spec is not None or sandbox.kind != KIND_UNSANDBOXED) else None

    existing = registry.get(key)
    timeout_s = _coerce_float(timeout, 120.0, cap=_MAX_TIMEOUT_S)
    try:
        session = registry.open(
            session_id=key,
            cwd=str(working_directory).strip() if working_directory else None,
            sandbox=bound,
        )
        created = session is not existing
        result = session.run(cmd, timeout_s=timeout_s)
        timeout_s = max(1.0, timeout_s)  # the session's own floor: the wait that really applied
    except Exception as e:
        return _refused(cmd, f"shell session failed: {e}")

    prefix = [_new_session_notice(sid)] if created else []
    if bound is not None:
        prefix.append(bound.rendered_line())
    failure = _failure(result, timeout_s=timeout_s)
    # Shaped like execute_command's result, so hosts see a failure as a failure (`success`)
    # while the model reads the same text as before (`rendered`).
    out: Dict[str, Any] = {
        "success": failure is None,
        "error": failure,
        "command": cmd,
        "session_id": sid,
        "return_code": result.exit_code,
        "exit_code": result.exit_code,
        "pipefail": result.pipefail,
        "timed_out": bool(result.timed_out),
        "session_ended": bool(result.session_ended),
        # True only with session_ended: the shell ended before this command could run.
        "not_run": bool(result.not_run),
        "output_truncated": bool(result.truncated),
        "rendered": _render_result(result, prefix_lines=prefix or None),
    }
    if bound is not None:
        out["sandbox"] = bound.describe()
    return out


@tool(
    # A command's FIRST prompt is not a case for this tool: it has already read shell_exec's
    # status line as its answer, so after that timeout the input would be typed into the shell.
    description=(
        "Send a line of input to the interactive foreground process of a persistent shell session "
        "(a REPL, a later prompt), then return the output produced within a short window."
    ),
    when_to_use=(
        "Only when a prior shell_exec left a process still waiting for input: a REPL, or a later prompt "
        "of the same command (a first prompt was already answered by shell_exec's status line). Not "
        "for normal commands: use shell_exec."
    ),
    tags=["mutating"],
    hide_args=["_registry_namespace"],
    examples=[
        {"description": "Evaluate in a REPL started earlier", "arguments": {"input": "print(6*7)", "read_timeout": 3}},
        {"description": "Answer a later prompt of a command that is still running", "arguments": {"input": "y"}},
    ],
)
def shell_write_stdin(
    input: str,
    session_id: str = _DEFAULT_SESSION_ID,
    read_timeout: float = 5,
    _registry_namespace: str = "",
) -> Dict[str, Any]:
    """Write `input` (newline-terminated) to the session's foreground process and read output.

    The process must still be waiting for input (a REPL, a later prompt of a running command).
    A command's first prompt is not: it read `shell_exec`'s status line as its answer and went
    on, so once that call has timed out nothing is waiting and the input is typed into the shell
    itself, which runs it as a command (`y: command not found`).

    Args:
        input: Text written to the session's foreground process, newline-terminated (one line per call).
        session_id: Session whose foreground process receives the input (default: "main").
        read_timeout: Seconds to collect output after writing the input (default: 5).
    """
    sid = str(session_id or "").strip() or _DEFAULT_SESSION_ID
    key = namespaced_session_id(_registry_namespace, sid)
    session = get_shell_session_registry().get(key)
    if session is None or not session.is_alive():
        message = (
            f"no active shell session '{sid}'. Start one with shell_exec first "
            "(sessions do not survive host restarts)."
        )
        return {"success": False, "error": message, "session_id": sid, "rendered": f"Error: {message}"}
    try:
        session.write_stdin(str(input if input is not None else ""))
        result = session.read_output(timeout_s=_coerce_float(read_timeout, 5.0, cap=_MAX_TIMEOUT_S))
    except Exception as e:
        message = f"shell session failed: {e}"
        return {"success": False, "error": message, "session_id": sid, "rendered": f"Error: {message}"}
    # An interactive read has no exit code; only input that ended the shell is a failure.
    failure = _failure(result)
    return {
        "success": failure is None,
        "error": failure,
        "session_id": sid,
        "return_code": result.exit_code,
        "exit_code": result.exit_code,
        "session_ended": bool(result.session_ended),
        "output_truncated": bool(result.truncated),
        "rendered": _render_result(result),
    }


@tool(
    description=(
        "Close a persistent shell session, killing its process group (foreground and background "
        "children). Sessions are also closed automatically when the run ends."
    ),
    when_to_use=(
        "When done with a session whose processes should stop now (e.g. a dev server you "
        "started), or to recycle a session stuck on an interactive process."
    ),
    tags=["mutating"],
    hide_args=["_registry_namespace"],
    examples=[{"description": "Close the default session", "arguments": {}}],
)
def shell_close(
    session_id: str = _DEFAULT_SESSION_ID,
    _registry_namespace: str = "",
) -> str:
    """Close session `session_id` and reap its process group.

    Args:
        session_id: Session to close (default: "main").
    """
    sid = str(session_id or "").strip() or _DEFAULT_SESSION_ID
    key = namespaced_session_id(_registry_namespace, sid)
    closed = get_shell_session_registry().close(key)
    if closed:
        return f"Shell session '{sid}' closed (process group terminated)."
    return f"No active shell session '{sid}' (nothing to close)."


SHELL_TOOLS = [shell_exec, shell_write_stdin, shell_close]

__all__ = ["shell_exec", "shell_write_stdin", "shell_close", "SHELL_TOOLS"]
