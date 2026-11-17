"""The shell a POSIX string command runs in (`sandbox.posix_shell`): bash with pipefail when the
host has it, else /bin/sh with pipefail only when that shell honours it, else /bin/sh without it
(reported, never silent). Resolved once per process. Fake shells under tmp_path stand in for
"no bash" and "a /bin/sh without pipefail" (dash before it gained the option)."""

from __future__ import annotations

import os
import stat
import subprocess
import sys

import pytest

from abstractcore.tools import sandbox as sb

pytestmark = pytest.mark.skipif(os.name != "posix", reason="POSIX shell selection")


@pytest.fixture(autouse=True)
def _fresh_shell():
    sb._reset_posix_shell_for_tests()
    yield
    sb._reset_posix_shell_for_tests()


def _script(path, body: str) -> str:
    path.write_text("#!/bin/sh\n" + body)
    path.chmod(path.stat().st_mode | stat.S_IXUSR)
    return str(path)


def _real_bash() -> str:
    for cand in ("/bin/bash", "/usr/bin/bash"):
        if os.access(cand, os.X_OK):
            return cand
    pytest.skip("no bash on this host")


# Stands in for a /bin/sh that honours pipefail (macOS bash-as-sh, Ubuntu's dash 0.5.12).
def _sh_with_pipefail(tmp_path, bash: str) -> str:
    return _script(tmp_path / "sh", f'exec {bash} --posix "$@"\n')


# Refuses `-o pipefail` the way macOS's dash 0.5.11 does ("Illegal option -o pipefail", exit 2).
def _sh_without_pipefail(tmp_path) -> str:
    return _script(tmp_path / "sh", 'if [ "$1" = "-o" ]; then echo "Illegal option -o $2" >&2; exit 2; fi\nexec /bin/sh "$@"\n')


def test_sh_with_pipefail_is_preferred_over_bash(tmp_path, monkeypatch):
    # Each platform keeps its own /bin/sh semantics when that shell can do pipefail.
    bash = _real_bash()
    sh = _sh_with_pipefail(tmp_path, bash)
    monkeypatch.setattr(sb, "_BASH_CANDIDATES", ("/nonexistent/bash", bash))
    monkeypatch.setattr(sb, "_POSIX_SH", sh)
    assert sb.posix_shell() == ((sh, "-o", "pipefail", "-c"), True)
    assert subprocess.run(sb.posix_shell_argv("false | true")).returncode == 1


def test_bash_posix_is_used_when_sh_lacks_pipefail(tmp_path, monkeypatch):
    bash = _real_bash()
    monkeypatch.setattr(sb, "_BASH_CANDIDATES", ("/nonexistent/bash", bash))
    monkeypatch.setattr(sb, "_POSIX_SH", _sh_without_pipefail(tmp_path))
    argv, pipefail = sb.posix_shell()
    assert argv == (bash, "--posix", "-o", "pipefail", "-c") and pipefail is True
    assert subprocess.run(sb.posix_shell_argv("false | true")).returncode == 1


def test_the_real_host_shell_honours_pipefail():
    argv, pipefail = sb.posix_shell()
    assert pipefail is True, argv
    assert subprocess.run(list(argv) + ["false | true"]).returncode == 1
    if sys.platform == "darwin":
        assert argv == ("/bin/sh", "-o", "pipefail", "-c")  # macOS /bin/sh is bash in POSIX mode


def test_sh_without_pipefail_is_reported(tmp_path, monkeypatch):
    sh = _sh_without_pipefail(tmp_path)
    monkeypatch.setattr(sb, "_BASH_CANDIDATES", ())
    monkeypatch.setattr(sb, "_POSIX_SH", sh)
    assert sb.posix_shell() == ((sh, "-c"), False)
    assert sb.posix_shell_argv("ls") == [sh, "-c", "ls"]


def test_neither_shell_reads_bash_env(tmp_path, monkeypatch):
    marker = tmp_path / "bash_env_ran"
    rc = tmp_path / "rc.sh"
    rc.write_text(f"touch {marker}\n")
    monkeypatch.setenv("BASH_ENV", str(rc))
    monkeypatch.setenv("ENV", str(rc))
    bash = _real_bash()
    for argv in (sb.posix_shell()[0], (bash, "--posix", "-o", "pipefail", "-c")):
        assert subprocess.run(list(argv) + ["true"]).returncode == 0
        assert not marker.exists(), argv


def test_an_accepted_but_ignored_option_is_not_pipefail(tmp_path, monkeypatch):
    # The probe checks the BEHAVIOUR (a failing first stage decides the status), not only that
    # the option is accepted.
    sh = _script(tmp_path / "sh", 'if [ "$1" = "-o" ]; then shift 2; fi\nexec /bin/sh "$@"\n')
    monkeypatch.setattr(sb, "_BASH_CANDIDATES", ())
    monkeypatch.setattr(sb, "_POSIX_SH", sh)
    assert sb.posix_shell()[1] is False


def test_resolved_once_per_process(monkeypatch):
    calls = []
    real = sb._honours_pipefail

    def counting(argv):
        calls.append(tuple(argv))
        return real(argv)

    monkeypatch.setattr(sb, "_honours_pipefail", counting)
    first = sb.posix_shell()
    probes = len(calls)
    assert probes >= 1
    for _ in range(5):
        assert sb.posix_shell() == first
        sb.posix_shell_argv("echo hi")
    assert len(calls) == probes, calls


def test_a_probe_that_raised_is_not_cached(tmp_path, monkeypatch):
    bash = _real_bash()
    sh = _sh_with_pipefail(tmp_path, bash)
    monkeypatch.setattr(sb, "_BASH_CANDIDATES", (bash,))
    monkeypatch.setattr(sb, "_POSIX_SH", sh)
    real_run = subprocess.run
    raised = []

    def flaky_run(*args, **kwargs):
        if not raised:
            raised.append(True)
            raise OSError(11, "Resource temporarily unavailable")  # e.g. fork failed under load
        return real_run(*args, **kwargs)

    monkeypatch.setattr(subprocess, "run", flaky_run)
    # The sh probe raised, bash answered: used for this call, not remembered.
    assert sb.posix_shell() == ((bash, "--posix", "-o", "pipefail", "-c"), True)
    assert raised and sb._SHELL is None
    assert sb.posix_shell() == ((sh, "-o", "pipefail", "-c"), True)
    assert sb._SHELL is not None  # a probe that answered is cached


def test_a_probe_killed_by_a_signal_is_not_cached(tmp_path, monkeypatch):
    bash = _real_bash()
    sh = _sh_with_pipefail(tmp_path, bash)
    monkeypatch.setattr(sb, "_BASH_CANDIDATES", ())
    monkeypatch.setattr(sb, "_POSIX_SH", sh)
    real_run = subprocess.run
    killed = []

    def killed_once(args, **kwargs):
        if not killed:
            killed.append(True)
            return subprocess.CompletedProcess(args, -9)
        return real_run(args, **kwargs)

    monkeypatch.setattr(subprocess, "run", killed_once)
    assert sb.posix_shell() == ((sh, "-c"), False)  # no answer: ran without pipefail, once
    assert sb._SHELL is None
    assert sb.posix_shell() == ((sh, "-o", "pipefail", "-c"), True)
