# forest_engine: the code of the forest engine, version 1.5.1

This folder is not part of the plugin ZIP. It holds the forest tools of
version 1.5.1 and what is needed to make the package the plugin downloads at
the first run of its Forest inventory tool.

- `plugin_ready/` and `port/`: the tool code. Version 1.5.1 is the 1.5.0
  code as handed over on 8 December 2026 plus the corrections listed in
  `CHANGES_1.5.1.md` (four files of `plugin_ready/`; `port/` is unchanged).
  **Do not edit these files without a new engine version:** every change
  gets a new version number, a line in a `CHANGES_<version>.md`, a new
  `MANIFEST.json` and new pins in `core/forest_config.py`.
  `tests/test_forest_engine_files.py` fails when a file differs from the
  hash recorded in `MANIFEST.json`.
- `port/weights/SHA256SUMS.json`: the engine's own list of its model files
  (the model files themselves are never in this repository).
- `MANIFEST.json`: path, size and SHA-256 of every file of the tool code.
- `NOTICE.md`: the notices and licence terms that go with the package.
- `CHANGES_1.5.1.md`: what changed from 1.5.0, finding by finding.

## The package

    python build_forest_engine.py

writes `dist/forest_engine_v1.5.1.zip` (the files above, fixed dates, the
same bytes on every computer) and prints its size, its SHA-256 and the
digest of its file tree. The three values are pinned in
`core/forest_config.py`; `tests/test_forest_engine_files.py` builds the
package again and compares.

The package and the two model files are published together; the plugin
checks each of them against `core/forest_config.py` before it installs
anything (`utils/forest_engine.py`).
