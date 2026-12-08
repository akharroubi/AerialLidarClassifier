# forest_engine: the code of the forest engine, version 1.5.0

This folder is not part of the plugin ZIP. It holds the forest tools as
they were handed over (version 1.5.0), byte for byte, and what is needed to
make the package the plugin downloads at the first run of its Forest
inventory tool.

- `plugin_ready/` and `port/`: the tool code, unchanged. **Do not edit
  these files here.** A fix belongs in the forest tools project; the files
  are then copied again and `MANIFEST.json` is written again.
  `tests/test_forest_engine_files.py` fails when a file differs from the
  hash recorded at copy time.
- `port/weights/SHA256SUMS.json`: the engine's own list of its model files
  (the model files themselves are never in this repository).
- `MANIFEST.json`: path, size and SHA-256 of every copied file, recorded
  when it was copied.
- `NOTICE.md`: the notices and licence terms that go with the package.

## The package

    python build_forest_engine.py

writes `dist/forest_engine_v1.5.0.zip` (the files above, fixed dates, the
same bytes on every computer) and prints its size, its SHA-256 and the
digest of its file tree. The three values are pinned in
`core/forest_config.py`; `tests/test_forest_engine_files.py` builds the
package again and compares.

The package and the two model files are published together; the plugin
checks each of them against `core/forest_config.py` before it installs
anything (`utils/forest_engine.py`).
