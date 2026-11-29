### Fixed

- **On Linux, a shell session is kept after a timed-out command that has ended on its own**
  (`tools/shell_session.py`). The `shell_exec` call that follows a timeout interrupts the session and
  waits for a marker line. When the timed-out command was no longer running (it finished late, or its
  prompt had read the tool's status line and carried on) or was waiting in the shell's `read`, the reader
  on the terminal was handed the start of the marker line before it handled the interrupt and dropped it:
  bash ran `rintf …`, dash lost the whole line, on each of the three attempts. Since 2.40.0 that call
  failed after 15 seconds with "could not be resynchronised … (its foreground process kept running through
  3 interrupts)" although nothing was running, and the session was closed with its working directory and
  environment. A no-op line now precedes the marker line, so the call runs in the same session. macOS was
  not affected.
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
    On Windows the command still runs in `cmd.exe` (the Windows sandbox runs a string command through its
    own launcher as before), which has no pipefail: `pipefail` is false, every finished command's result says that a pipeline
    reports its last command's exit code, and the description, guidance and examples the model reads there
    are the `cmd.exe` ones (no pipefail promise, no POSIX grouping syntax).
  - `shell_exec` now returns a dict instead of plain text: `success`, `error` (a short sentence on failure),
    `command`, `session_id`, `return_code`/`exit_code`, `pipefail`, `timed_out`, `session_ended`,
    `not_run`, `output_truncated`, `rendered` (the previous text) and, under a sandbox, `sandbox`. `success` is false on a
    non-zero exit, an exit code that could not be read, a timeout (the wait is `timeout` seconds, at most 600
    and at least 1; 0, a negative or a non-numeric value means 120), or a command that ended the session shell (`exit 3`, `set -e` then a failure, a sourced script that exits,
    `exit 0` too, since the session's state is lost): "The shell session ended during this command (exit code
    N)", with the signal named when one killed it. Refusals (an empty command, no sandbox, a session that could
    not start, a session closed because it could not be resynchronised after a timed-out command) are `{success: false, error, command, rendered}`. When the shell ends while the interrupt sent before the next command is under way (the timed-out command was `exec sleep 100`, an INT trap exits, the shell exits by itself, or the session is closed from elsewhere), that call reports an ended session with the shell's exit code or signal when known, `not_run: true`, and an error saying its command was not run. Each command runs in a
    `{ … }` group read as a whole, so a command line left open (a trailing `&&`, `||` or `|`, an unclosed `if`
    or quote) fails at once with a syntax error instead of reporting the previous call's status, a trailing
    `\` keeps its status, and nothing the command
    defines (`exit() { :; }`, an alias) can change the reported status; an alias defined in a call applies
    from the next call. The status line waits in the terminal's input queue while the command runs, so a
    command that prompts (`read -p`, a `[Y/n]` confirmation) reads it as its answer and carries on with it,
    and the call then waits out its timeout: the `shell_exec` description tells the model not to start a
    prompting command bare and to give the answer in the command (`echo y | cmd`); `shell_write_stdin`
    and the timeout message say that only a process still waiting for input (a REPL, a later prompt of
    the same command) can be fed. History expansion is off (`!` is literal), completion is off (a TAB reaches the
    command), and the terminal never echoes commands back. Each session turns pipefail on at
    start, measures it in the session itself and turns it back on after every command and after a timeout;
    a shell that refuses it (for example after `exec dash`) is then reported as having none, and an unfinished
    measurement as unknown. A long failing or timed-out output keeps its head and its latest output; omitted
    counts are on the normalised text. Callers that used the returned string now read `rendered`.
  - `shell_write_stdin` also returns a dict: `success`, `error`, `session_id`, `return_code`/`exit_code`
    (null unless the input ended the shell), `session_ended`, `output_truncated`, `rendered`; input that ends
    the shell (`exit 3`) is a failure, and a refusal (no active session, a failed write) is
    `{success: false, error, session_id, rendered}`. `shell_close` still returns text.
  - Both tools teach grouped grep tests on macOS and Linux, so the producer's failure still counts:
    `cmd | { grep pat || [ $? -eq 1 ]; }` accepts no match (grep's own errors still fail) and
    `cmd | { grep pat >/dev/null && echo yes || echo no; }` tests for a match; and that output is
    already previewed, so piping into `head` is unnecessary.
