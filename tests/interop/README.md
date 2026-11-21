# Interop Verification Harness (`tests/interop/`)

This directory contains the DAWproject 1.0 interoperability harness for `deluge2daw` (WS0.3 / WS6.2).

## Oracles Checked by `run_interop.py`

| Oracle | Kind | Source / Version | Behaviour When Absent |
|---|---|---|---|
| `xmlschema` (`Project.xsd` + `MetaData.xsd`) | Required (Python dev dep) | `xmlschema` 4.3.2 against vendored `bitwig/dawproject@2c45c63` XSDs | Fails (`ERROR`) |
| `reader.py` (`assert_song_plan_roundtrip`) | Required (stdlib) | Built-in `deluge2daw.dawproject.reader` structural & musical round-trip verifier | Fails (`ERROR`) |
| `dawproject-py` | Optional Python oracle | `roex-audio/dawproject-py` (`DawProject.load_project` / `load_metadata`) | Marked `SKIP` |
| `xmllint` | Optional CLI oracle | `libxml2-utils` (`xmllint --noout --schema`) | Marked `SKIP` |
| `DawVert` (`-> midi`, `-> reaper`, `-> ableton`) | Optional CLI oracle (subprocess only, GPL-3.0) | `DawVert/DawVert` (`dawvert_cmd.py -i <in.dawproject> -it dawproject -o <out> -ot <type>`) | Marked `SKIP` |
| `ProjectConverter` (`ConvertWithMoss`) | Optional CLI oracle (LGPL-3.0) | `git-moss/ProjectConverter` | Marked `SKIP` |

## Usage

Run the interop matrix across all 20 fixtures (10 synthetic + 10 real Deluge songs):

```bash
python3 tests/interop/run_interop.py
```

Regenerate `tests/interop/RESULTS.md`:

```bash
python3 tests/interop/run_interop.py --write-results
```
