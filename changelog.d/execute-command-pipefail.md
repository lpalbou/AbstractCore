### Fixed

- **A failing command in a pipeline fails `execute_command` and `shell_exec`** (`tools/common_tools.py`,
  `tools/command_verdict.py`, `tools/sandbox.py`, `tools/shell_session.py`, `tools/shell_tools.py`). Commands
  ran in `/bin/sh` without pipefail, so a pipeline reported its last stage's status: `cargo build 2>&1 |
  grep -E '^error' | head -60` failed to build and the tool said "Return code: 0" and "Command completed
  successfully".
  - `execute_command`: POSIX string commands, sandboxed or not, run in `/bin/sh -o pipefail -c` when that
    shell supports it (macOS, where `/bin/sh` is bash; Ubuntu's dash 0.5.12), else in
    `bash --posix -o pipefail -c`, else in plain `/bin/sh -c`. The choice is probed once per process; a
    probe that gave no answer is not remembered. Neither shell reads `$BASH_ENV`. The result's new
    `pipefail` field says whether pipefail was on, and the render says so when it was not. A non-zero
    exit reads "❌ Command failed (exit code N)" with `success: false`, the full stdout/stderr, "(no
    output)" when there was none and the signal name when one killed the shell; a long failing output
    keeps its head and its tail in the preview (a successful one keeps its head, as before). Exit 141
    says it is a process killed by SIGPIPE, usually cut off by a stage such as `head` that stopped reading.
  - `shell_exec`: each session turns pipefail on at start, measures it in the session itself and turns it
    back on after every command; a shell without it, or a measurement that did not finish, is said in the
    output. A non-zero `exit_code` is followed by the same "❌ Command failed (exit code N)" line, and a
    long failing output keeps its head and its tail. The tool still returns text, as before.
  - Both tools teach grouped grep tests, so the producer's failure still counts:
    `cmd | { grep pat || [ $? -eq 1 ]; }` accepts no match (grep's own errors still fail) and
    `cmd | { grep pat >/dev/null && echo yes || echo no; }` tests for a match; and that output is
    already previewed, so piping into `head` is unnecessary.
