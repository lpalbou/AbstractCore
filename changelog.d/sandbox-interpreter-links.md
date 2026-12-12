### Fixed

- **Python starts in the macOS sandbox when its path goes through links** (`tools/sandbox.py`).
  A venv's `python3` is a link to its base interpreter, and a managed runtime (uv, pyenv,
  Homebrew) often reaches its release folder through a version alias such as
  `cpython-3.12-macos-aarch64-none`. The profile made the release folder readable but not the
  links on the way, so under the `allowed_only` posture every command that started the host's
  Python failed with `Operation not permitted`. The profile now allows the metadata (never the
  contents) of each link on the way to `sys.executable`, `sys.prefix` and `sys.base_prefix`.
  Linux (bubblewrap, Landlock) is unchanged.
