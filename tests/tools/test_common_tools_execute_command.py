from __future__ import annotations

import os
import subprocess
import tempfile
import time

import pytest
from tests.timing import timing_budget  # wall-clock budgets: reported, asserted only under ABSTRACTCORE_TIMING_STRICT=1

from abstractcore.tools.command_verdict import NO_PIPEFAIL_NOTE
from abstractcore.tools.common_tools import execute_command


def test_execute_command_includes_command_in_output() -> None:
    out = execute_command("echo hello", timeout=10)
    assert isinstance(out, dict)
    assert out.get("command") == "echo hello"
    assert out.get("success") is True
    rendered = str(out.get("rendered") or "")
    assert "Command:" in rendered
    assert "echo hello" in rendered


def test_execute_command_accepts_string_args() -> None:
    out = execute_command("echo hello", timeout="10", capture_output="true")  # type: ignore[arg-type]
    assert isinstance(out, dict)
    assert out.get("success") is True
    assert "hello" in str(out.get("stdout") or "")


def test_execute_command_parses_allow_dangerous_false_string() -> None:
    # If allow_dangerous is the string "false", it must NOT bypass the security block.
    with tempfile.NamedTemporaryFile(prefix="abstractcore_execute_command_", delete=True) as f:
        cmd = f"chmod 777 {f.name}"
        out = execute_command(cmd, allow_dangerous="false")  # type: ignore[arg-type]
        assert isinstance(out, dict)
        assert out.get("success") is False
        assert "CRITICAL SECURITY BLOCK" in str(out.get("rendered") or "")


def test_execute_command_captures_stderr_and_nonzero_exit() -> None:
    out = execute_command("echo out && echo err >&2 && exit 4", timeout=10)
    assert out["success"] is False
    assert out["return_code"] == 4
    assert "out" in str(out.get("stdout") or "")
    assert "err" in str(out.get("stderr") or "")


@pytest.mark.skipif(os.name != "posix", reason="process-tree timeout semantics are POSIX-specific")
def test_execute_command_timeout_treekills_orphan_and_never_pins() -> None:
    """FACE 1 (runtime c5004): a shell that backgrounds a grandchild holding
    the stdout pipe and then sleeps past the timeout used to PIN the calling
    thread forever — subprocess.run kills only the shell, and the captured
    stdout read waits for pipe EOF that the orphaned grandchild keeps open.
    The Popen + start_new_session + tree-kill path must (a) return at ~timeout
    (never hang), (b) report an honest timeout, (c) leave no orphan alive."""
    marker = f"core_face1_pin_probe_{int(time.time() * 1000)}"
    # Backgrounded grandchild (holds stdout, sleeps long) + a foreground sleep
    # past the 2s timeout. The marker makes the orphan uniquely greppable.
    cmd = f"(sleep 40 # {marker}\n) & sleep 40"

    t0 = time.monotonic()
    out = execute_command(cmd, timeout=2, allow_dangerous=False)
    elapsed = time.monotonic() - t0

    # (a) never pinned — returns near the timeout + a small kill/drain grace.
    assert elapsed < 40, f"execute_command waited for the background child's sleep 40 ({elapsed:.1f}s)"
    timing_budget(elapsed, 2 + 8, "execute_command timeout + kill/drain grace")
    # (b) honest timeout verdict (message reads "timed out" since 2026-07-27).
    assert out["success"] is False
    err = str(out.get("error") or "").lower()
    assert ("timeout" in err) or ("timed out" in err)
    # (c) no orphan survives the tree-kill.
    time.sleep(0.5)
    res = subprocess.run(["pgrep", "-fl", marker], capture_output=True, text=True)
    leftover = [ln for ln in (res.stdout or "").splitlines() if marker in ln and "pgrep" not in ln]
    assert not leftover, f"orphan survived the timeout tree-kill: {leftover}"


# ---------------------------------------------------------------------------
# Timeout observability + clamp (2026-07-27 incident: a model passed
# timeout=30000 meaning milliseconds — an 8h20m wait — and the timeout result
# discarded every captured byte, so the model had nothing to diagnose from).
# The markers below are built with printf '%s' composition so the marker text
# appears in the OUTPUT but never in the command line that the render echoes.
# ---------------------------------------------------------------------------


@pytest.mark.skipif(os.name != "posix", reason="/bin/sh + signal semantics are POSIX-specific")
def test_timeout_result_includes_prekill_stdout_and_stderr() -> None:
    t0 = time.monotonic()
    out = execute_command(
        "printf 'pre_%s\\n' KILL_OUT; printf 'pre_%s\\n' KILL_ERR >&2; sleep 30",
        timeout=1,
    )
    elapsed = time.monotonic() - t0

    assert elapsed < 30, f"the timeout path waited for the sleep 30 ({elapsed:.1f}s)"
    timing_budget(elapsed, 10, "timeout path drain after the tree died")
    assert out["success"] is False
    assert "timed out after 1s and was killed (including all child processes)" in str(out["error"])
    rendered = str(out["rendered"])
    assert "Output captured before the kill:" in rendered
    assert "pre_KILL_OUT" in rendered
    assert "pre_KILL_ERR" in rendered
    # Full output also rides the structured fields for durable evidence.
    assert "pre_KILL_OUT" in str(out["stdout"])
    assert "pre_KILL_ERR" in str(out["stderr"])


@pytest.mark.skipif(os.name != "posix", reason="/bin/sh + signal semantics are POSIX-specific")
def test_timeout_prekill_output_keeps_tail_with_truncation_label() -> None:
    # ~45k chars of stdout before the sleep: over the 20000-char render cap.
    cmd = (
        "printf 'HEAD_%s\\n' MARKER; "
        "i=0; while [ $i -lt 3000 ]; do echo \"filler_line_$i\"; i=$((i+1)); done; "
        "printf 'TAIL_%s\\n' MARKER; sleep 30"
    )
    out = execute_command(cmd, timeout=1)

    assert out["success"] is False
    assert out["stdout_truncated"] is True
    # The full drained output keeps everything; the render keeps the TAIL —
    # the end of the log is where the failure usually shows.
    assert "HEAD_MARKER" in str(out["stdout"])
    assert "TAIL_MARKER" in str(out["stdout_preview"])
    assert "HEAD_MARKER" not in str(out["stdout_preview"])
    rendered = str(out["rendered"])
    assert "TAIL_MARKER" in rendered
    assert "HEAD_MARKER" not in rendered
    assert "#TRUNCATION" in rendered
    assert "showing the last 20000" in rendered


@pytest.mark.skipif(os.name != "posix", reason="/bin/sh + signal semantics are POSIX-specific")
def test_timeout_with_no_output_says_so() -> None:
    out = execute_command("sleep 30", timeout=1)
    assert out["success"] is False
    assert (
        "No output was captured before the kill (a backgrounded child "
        "writing to files or inheriting the terminal is invisible here)."
    ) in str(out["rendered"])
    assert out["stdout"] == ""
    assert out["stderr"] == ""


def test_timeout_clamp_note_on_success_render() -> None:
    # The incident value: 30000 (meant as milliseconds). The command is fast,
    # so nothing waits — the clamp only shortens the DEADLINE.
    out = execute_command("echo hi", timeout=30000)
    assert out["success"] is True
    assert (
        "Note: requested timeout 30000s exceeded the 600s tool maximum; 600s was used. "
        "For longer work, run it in the background and poll, or raise the host executor timeout."
    ) in str(out["rendered"])


@pytest.mark.skipif(os.name != "posix", reason="/bin/sh + signal semantics are POSIX-specific")
def test_timeout_clamp_note_on_timeout_render(monkeypatch: pytest.MonkeyPatch) -> None:
    # The ceiling is read at call time, so tests can lower it and exercise a
    # REAL clamped timeout without waiting 600s.
    from abstractcore.tools import common_tools

    monkeypatch.setattr(common_tools, "EXECUTE_COMMAND_MAX_TIMEOUT_S", 1.0)
    out = execute_command("printf 'clamped_%s\\n' RUN_OUT; sleep 30", timeout=5)

    assert out["success"] is False
    assert out["timeout_clamped"] is True
    assert out["requested_timeout_s"] == 5.0
    assert out["timeout_s"] == 1
    rendered = str(out["rendered"])
    assert "timed out after 1s" in rendered
    assert "Note: requested timeout 5s exceeded the 1s tool maximum; 1s was used." in rendered
    # The clamp note and the captured output ride the SAME timeout render.
    assert "clamped_RUN_OUT" in rendered


@pytest.mark.skipif(os.name != "posix", reason="uses /bin/sh sleep timing")
@pytest.mark.parametrize("bad_timeout", [0, float("nan"), float("inf")])
def test_nonsense_timeout_falls_back_to_default(bad_timeout: float) -> None:
    # With the 300s default applied, a 1.2s command succeeds. If the nonsense
    # value leaked through, timeout=0 would expire immediately and NaN/inf
    # would wait forever / hit the clamp — all observable as a non-success.
    out = execute_command("sleep 1.2; printf 'default_%s\\n' APPLIED", timeout=bad_timeout)
    assert out["success"] is True
    assert "default_APPLIED" in str(out["stdout"])
    # Falling back to the default is not a clamp; no note should appear.
    assert "tool maximum" not in str(out["rendered"])


def test_timeout_schema_teaches_seconds_and_ceiling() -> None:
    # The docstring never reaches the model; the exported JSON Schema is the
    # only channel that can say the unit and the ceiling at call time.
    definition = getattr(execute_command, "_tool_definition", None)
    assert definition is not None
    meta = definition.parameters.get("timeout")
    assert isinstance(meta, dict)
    description = str(meta.get("description") or "")
    assert "Seconds" in description
    assert "600" in description
    assert "clamped" in description


@pytest.mark.skipif(os.name != "posix", reason="process-tree semantics are POSIX-specific")
def test_timeout_drain_survives_grandchild_holding_pipe() -> None:
    # The adversarial drain shape: the shell backgrounds a grandchild that
    # inherits the captured pipes and sleeps. The tree-kill enumerates it via
    # ancestry BEFORE killing, so the pipes close and the drain returns fast
    # WITH both processes' pre-kill output.
    t0 = time.monotonic()
    out = execute_command(
        "(printf 'CHILD_%s\\n' OUT; sleep 30) & printf 'PARENT_%s\\n' OUT; sleep 30",
        timeout=1,
    )
    elapsed = time.monotonic() - t0

    assert elapsed < 30, f"the drain waited for the sleep 30 despite the tree-kill ({elapsed:.1f}s)"
    timing_budget(elapsed, 12, "drain after the tree-kill")
    assert out["success"] is False
    assert "PARENT_OUT" in str(out["stdout"])
    assert "CHILD_OUT" in str(out["stdout"])


@pytest.mark.skipif(os.name != "posix", reason="signal semantics are POSIX-specific")
def test_timeout_drain_gives_up_and_salvages_when_kill_misses_a_holder(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Simulate the residual hazard the 5s drain bound exists for: a pipe
    # holder the kill could not reach (fork race / ps failure / stuck in
    # uninterruptible I/O). We replace the tree-kill with a kill of ONLY the
    # direct shell; the backgrounded grandchild keeps the pipes open for 8s
    # (self-expiring, so the test leaks nothing). The drain must give up at
    # ~5s — never pin — and still salvage the bytes read before the kill.
    import signal as _signal

    from abstractcore.tools import process_tree

    def _kill_only_direct_child(proc):  # type: ignore[no-untyped-def]
        try:
            os.kill(proc.pid, _signal.SIGKILL)
        except Exception:
            pass

    monkeypatch.setattr(process_tree, "hard_kill_tree", _kill_only_direct_child)

    t0 = time.monotonic()
    out = execute_command(
        "(printf 'G_%s\\n' OUT; sleep 8) & printf 'P_%s\\n' OUT; sleep 30",
        timeout=1,
    )
    elapsed = time.monotonic() - t0

    # ~1s wait + ~5s bounded drain; never the grandchild's full 8s, and never
    # an unbounded pin.
    assert elapsed < 30, f"the drain was not bounded: it waited for the sleep 30 ({elapsed:.1f}s)"
    timing_budget(elapsed, 13, "bounded drain (~1 s wait + ~5 s drain)")
    assert out["success"] is False
    rendered = str(out["rendered"])
    assert "the captured output may be incomplete" in rendered
    # Salvage: the pre-kill bytes ride the drain-stage TimeoutExpired on POSIX.
    assert "P_OUT" in str(out["stdout"])


def test_success_render_byte_stable_without_clamp() -> None:
    # Pin: when the clamp does not fire, the ordinary success render is
    # byte-identical to the pre-2026-07-27 format (reconstructed here from
    # the returned fields, since execution time varies per run).
    out = execute_command("printf 'stable_%s\\n' OUT", timeout=10)
    assert out["success"] is True
    expected = "\n".join(
        [
            f"🖥️  Command executed on {out['platform']}",
            f"💻 Command: {out['command']}",
            f"📁 Working directory: {out['working_directory']}",
            f"⏱️  Execution time: {out['duration_s']:.2f}s",
            "🔢 Return code: 0",
            *([] if out["pipefail"] else [NO_PIPEFAIL_NOTE]),  # cmd.exe, or a /bin/sh without it
            "\n📤 STDOUT:\nstable_OUT\n",
            "\n✅ Command completed successfully",
        ]
    )
    assert out["rendered"] == expected


# ---------------------------------------------------------------------------
# Pipelines fail when any stage fails (2026-11-17: `cargo build 2>&1 | grep -E
# '^error' -A 7 | head -60` failed to build, and the tool said "Return code: 0"
# and "Command completed successfully"). The verdict comes from the exit code
# alone; stdout/stderr are kept in full and never scanned.
# ---------------------------------------------------------------------------

posix_only = pytest.mark.skipif(os.name != "posix", reason="pipefail applies to POSIX shells")


@posix_only
def test_failing_first_stage_of_a_pipe_fails_the_command() -> None:
    out = execute_command("sh -c 'exit 3' | cat", timeout=10)
    assert out["pipefail"] is True
    assert out["success"] is False
    assert out["return_code"] == 3
    assert out["error"] == "Command failed (exit code 3)"
    assert "❌ Command failed (exit code 3)" in out["rendered"]


@posix_only
def test_the_reported_cargo_shape_is_a_failure_with_its_output() -> None:
    cmd = "sh -c 'echo error: x; echo noise; exit 101' 2>&1 | grep -E '^error' -A 7 | head -60"
    out = execute_command(cmd, timeout=10)
    assert out["success"] is False
    assert out["return_code"] == 101
    assert "error: x" in out["stdout"]
    rendered = out["rendered"]
    assert "🔢 Return code: 101" in rendered
    assert "error: x" in rendered
    assert rendered.endswith("❌ Command failed (exit code 101)")
    assert "completed successfully" not in rendered
    assert "non-zero exit code" not in rendered


@posix_only
def test_successful_pipeline_succeeds() -> None:
    out = execute_command("printf 'a\\nb\\n' | grep b | cat", timeout=10)
    assert out["success"] is True
    assert out["return_code"] == 0
    assert out["error"] is None
    assert out["stdout"] == "b\n"
    assert out["pipefail"] is True


@posix_only
def test_sigpipe_exit_141_is_a_failure_that_names_the_cut_off() -> None:
    out = execute_command("yes | head -n 1", timeout=10)
    assert out["success"] is False
    assert out["return_code"] == 141
    assert out["stdout"] == "y\n"
    assert "killed by SIGPIPE" in out["error"] and "cut off before finishing" in out["error"]
    assert "rerun without that stage" in out["rendered"]


@posix_only
def test_nonzero_exit_without_capture_still_says_failed() -> None:
    out = execute_command("exit 5", timeout=10, capture_output=False)
    assert out["success"] is False
    assert "❌ Command failed (exit code 5)" in out["rendered"]


@posix_only
def test_shell_without_pipefail_is_visible(monkeypatch: pytest.MonkeyPatch) -> None:
    from abstractcore.tools import sandbox as sb

    monkeypatch.setattr(sb, "_SHELL", (("/bin/sh", "-c"), False))
    out = execute_command("echo hi", timeout=10)
    assert out["success"] is True
    assert out["pipefail"] is False
    assert "this shell has no pipefail" in out["rendered"]


@posix_only
def test_tool_metadata_teaches_pipefail_and_no_truncating_pipes() -> None:
    td = execute_command._tool_definition
    assert "pipefail" in td.description
    assert "head" in td.when_to_use and "[ $? -eq 1 ]" in td.when_to_use
    for ex in td.examples or []:
        assert "| head" not in str(ex.get("arguments", {}).get("command", ""))


# --- review round 2 (2026-11-17) --------------------------------------------------------


@posix_only
def test_taught_match_test_after_a_pipe_survives_a_large_producer() -> None:
    # `grep -q` exits at the first match; the producer then gets SIGPIPE (141) and pipefail
    # fails the pipeline, inverting `&& yes || no`. The taught `grep pat >/dev/null` reads it all.
    out = execute_command("seq 1 200000 | grep -E '^5$' >/dev/null && echo yes || echo no", timeout=30)
    assert out["success"] is True and out["stdout"] == "yes\n", out["rendered"]
    td = execute_command._tool_definition
    assert "cmd | { grep pat >/dev/null && echo y || echo n; }" in td.when_to_use


@posix_only
def test_taught_match_test_keeps_a_failing_producer() -> None:
    # Ungrouped, `producer | grep pat >/dev/null && echo yes || echo no` answers CLEAN with rc 0
    # when the producer fails (the `||` branch swallows the pipeline's failure).
    cmd = "sh -c 'echo \"error: boom\"; exit 101' 2>&1 | { grep error >/dev/null && echo HAS_ERRORS || echo CLEAN; }"
    out = execute_command(cmd, timeout=10)
    assert out["success"] is False and out["return_code"] == 101
    assert out["stdout"] == "HAS_ERRORS\n"
    no_match = execute_command("echo a | { grep zzz >/dev/null && echo yes || echo no; }", timeout=10)
    assert no_match["success"] is True and no_match["stdout"] == "no\n"
    big = execute_command("seq 1 200000 | { grep -E '^5$' >/dev/null && echo yes || echo no; }", timeout=30)
    assert big["success"] is True and big["stdout"] == "yes\n", big["rendered"]


@posix_only
def test_taught_no_match_form_keeps_the_producers_and_greps_own_failure() -> None:
    failed = execute_command("sh -c 'echo a; exit 101' | { grep zzz || [ $? -eq 1 ]; }", timeout=10)
    assert failed["success"] is False and failed["return_code"] == 101
    no_match = execute_command("echo a | { grep zzz || [ $? -eq 1 ]; }", timeout=10)
    assert no_match["success"] is True and no_match["return_code"] == 0
    bad_pattern = execute_command("echo a | { grep -E '(' || [ $? -eq 1 ]; }", timeout=10)
    assert bad_pattern["success"] is False  # grep's own error (exit 2) still fails
    td = execute_command._tool_definition
    assert "cmd | { grep pat || [ $? -eq 1 ]; }" in td.when_to_use
    assert "|| true" not in td.when_to_use
    assert all("|| true" not in str(ex["arguments"]["command"]) for ex in td.examples)


@posix_only
def test_long_failing_output_keeps_its_tail() -> None:
    cmd = "i=0; while [ $i -lt 2000 ]; do echo \"filler_line_${i}_xxxxxxxxxx\"; i=$((i+1)); done; printf 'FINAL_%s\\n' BUILD_ERROR; exit 2"
    out = execute_command(cmd, timeout=30)
    assert len(out["stdout"]) > 51_000
    assert out["success"] is False and out["return_code"] == 2
    assert out["stdout_truncated"] is True
    rendered = out["rendered"]
    assert "FINAL_BUILD_ERROR" in rendered
    assert "filler_line_0_" in rendered  # the head is kept too
    stdout = out["stdout"]
    assert f"\n... ({len(stdout) - 20000} chars omitted) ...\n{stdout[-15000:]}" in rendered
    assert f"📤 STDOUT:\n{stdout[:5000]}\n... (" in rendered
    assert "`stdout`" not in rendered and "field" not in rendered  # the runtime may pop/offload it
    assert rendered.endswith("❌ Command failed (exit code 2)")


@posix_only
def test_long_successful_output_still_keeps_its_head_only() -> None:
    cmd = "i=0; while [ $i -lt 1700 ]; do echo \"filler_line_${i}_xxxxxxxxxx\"; i=$((i+1)); done; printf 'FINAL_%s\\n' OK_MARK"
    out = execute_command(cmd, timeout=30)
    assert out["success"] is True
    assert "FINAL_OK_MARK" not in out["rendered"] and "(output truncated," in out["rendered"]


@posix_only
def test_failure_without_output_says_so() -> None:
    out = execute_command("exit 9", timeout=10)
    assert out["success"] is False
    assert out["rendered"].endswith("\n(no output)\n\n❌ Command failed (exit code 9)")
    noisy = execute_command("echo something; exit 9", timeout=10)
    assert "(no output)" not in noisy["rendered"]


@posix_only
def test_a_signal_that_killed_the_shell_is_named() -> None:
    out = execute_command("kill -KILL $$", timeout=10)
    assert out["success"] is False and out["return_code"] == -9
    assert out["error"] == "Command failed (exit code -9): terminated by SIGKILL"
    assert "terminated by SIGKILL" in out["rendered"]


@posix_only
def test_head_is_still_warned_against_tail_is_not() -> None:
    w = execute_command._tool_definition.when_to_use
    assert "never pipe into head" in w and "tail" not in w


@posix_only
def test_long_failing_stderr_keeps_its_tail() -> None:
    cmd = "i=0; while [ $i -lt 600 ]; do echo \"err_line_${i}_xxxxxxxxxx\" >&2; i=$((i+1)); done; printf 'LAST_%s\\n' STDERR_ERROR >&2; exit 3"
    out = execute_command(cmd, timeout=30)
    assert len(out["stderr"]) > 5000 and out["stderr_truncated"] is True
    assert "LAST_STDERR_ERROR" in out["rendered"]
    stderr = out["stderr"]
    assert f"❌ STDERR:\n{stderr[:1250]}\n... ({len(stderr) - 5000} chars omitted) ...\n{stderr[-3750:]}" in out["rendered"]
    assert "err_line_0_" in out["rendered"]


@posix_only
def test_plain_exit_141_is_not_blamed_on_a_pipeline_stage() -> None:
    out = execute_command("exit 141", timeout=10)
    assert out["success"] is False and out["return_code"] == 141
    assert "later pipeline stage" not in out["error"]
    assert "usually" in out["error"]


@posix_only
def test_the_shell_is_resolved_once_per_call(monkeypatch: pytest.MonkeyPatch) -> None:
    from abstractcore.tools import sandbox as sb

    calls = []
    answers = iter([(("/bin/sh", "-c"), False), (("/bin/sh", "-o", "pipefail", "-c"), True)])

    def flaky():
        calls.append(1)
        return next(answers)

    monkeypatch.setattr(sb, "posix_shell", flaky)
    out = execute_command("sh -c 'exit 3' | cat", timeout=10)
    assert len(calls) == 1
    assert out["pipefail"] is False and out["return_code"] == 0  # the argv and the field agree


# --- review of the merge (2026-11-29): what the model is told is true on Windows too ---------


class _WindowsOs:
    """`os` as common_tools sees it on Windows: only its name differs. The command then runs the
    way it does there (`shell=True`, no pipefail prefix); on a POSIX host that shell is /bin/sh."""

    name = "nt"

    def __getattr__(self, key):
        return getattr(os, key)


def test_on_windows_every_result_says_a_pipeline_reports_its_last_command(monkeypatch: pytest.MonkeyPatch) -> None:
    from abstractcore.tools import common_tools

    monkeypatch.setattr(common_tools, "os", _WindowsOs())
    out = execute_command("echo hi", timeout=10)
    assert out["success"] is True and out["pipefail"] is False
    assert NO_PIPEFAIL_NOTE in out["rendered"].splitlines()
    assert "this shell has no pipefail" in NO_PIPEFAIL_NOTE and "last command's" in NO_PIPEFAIL_NOTE


def test_the_windows_guidance_makes_no_pipefail_promise_and_uses_no_posix_syntax() -> None:
    from abstractcore.tools.common_tools import _execute_command_guidance
    from abstractcore.tools.core import _validate_tool_metadata

    told = _execute_command_guidance("nt")
    everything = " ".join([told["description"], told["when_to_use"], *(str(ex) for ex in told["examples"])])
    assert "pipefail" not in everything
    assert "A pipeline (a | b) reports only its last command's exit code" in told["description"]
    for posix_only_text in ("[ $? -eq 1 ]", "{ grep", "head", "/dev/null", "ls -la", "rm "):
        assert posix_only_text not in everything, posix_only_text
    # Over-long text raises at import, and only a Windows host would ever import it.
    _validate_tool_metadata(name="execute_command", **told)


def test_the_shipped_tool_carries_the_guidance_of_the_platform_it_runs_on() -> None:
    from abstractcore.tools.common_tools import _execute_command_guidance

    td = execute_command._tool_definition
    here = _execute_command_guidance(os.name)
    assert (td.description, td.when_to_use, td.examples) == (here["description"], here["when_to_use"], here["examples"])
    assert _execute_command_guidance("posix") != _execute_command_guidance("nt")
    assert "pipelines use pipefail" in _execute_command_guidance("posix")["description"]
