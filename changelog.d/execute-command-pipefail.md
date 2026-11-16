### Fixed

- **A failing command in a pipeline fails `execute_command` and `shell_exec`** (`tools/common_tools.py`,
  `tools/sandbox.py`, `tools/shell_session.py`, `tools/shell_tools.py`). Commands ran in `/bin/sh` without
  pipefail, so a pipeline reported its last stage's status: `cargo build 2>&1 | grep -E '^error' | head -60`
  failed to build and the tool said "Return code: 0" and "Command completed successfully". POSIX string
  commands now run in `bash --posix -o pipefail -c`, sandboxed or not (or `/bin/sh -o pipefail` when there is
  no bash and that shell supports it; a probe that could not run is retried, never remembered); persistent
  `shell_exec` sessions turn pipefail on and measure it at start. The result's new `pipefail` field says
  whether the shell had it, and the render says so when it did not. A non-zero exit now reads
  "❌ Command failed (exit code N)" with `success: false` and the full stdout/stderr, "(no output)" when there
  was none, the signal name when one killed the shell, and a long failing output keeps its head and its tail
  in the preview; exit 141 explains that a later stage such as `head` stopped reading and cut an earlier
  command off. The tool teaches `cmd | { grep pat || true; }` for an acceptable no-match,
  `grep pat >/dev/null` instead of `grep -q` after a pipe, and that output is already previewed (no `| head`).
