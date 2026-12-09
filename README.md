# deluge2daw

`deluge2daw` converts a Synthstrom Deluge song file (`SONG.XML`) into a DAWproject 1.0 archive (`.dawproject`). It also writes a Markdown report (`<out_stem>.conversion-report.md`) next to the archive.

The converter uses only the Python standard library at runtime (Python 3.10 or newer).

## 1. Installation

1. Create a virtual environment in the repository directory:
   ```bash
   python3 -m venv .venv
   ```
2. Install the package and the optional test dependencies:
   ```bash
   .venv/bin/pip install -e ".[dev]"
   ```

## 2. Command-Line Usage

Run the converter as a Python module or with the `deluge2daw` command:

```bash
python3 -m deluge2daw path/to/SONG.XML -o path/to/output.dawproject
```

### Command-Line Flags

| Flag | Default | Description |
|---|---|---|
| `-o`, `--out <PATH>` | `<SONG_STEM>.dawproject` | Set the output `.dawproject` archive path. |
| `--format {dawproject}` | `dawproject` | Select the output format. The `.als` backend is planned next. |
| `--sd-root <DIR>` | Auto-detected | Set the Deluge SD root directory. If `SONG.XML` is in `SONGS/`, the parent of `SONGS/` is the default. |
| `--kit-mode {both,group-audio,group-notes}` | `both` | Select the kit structure: audio child tracks, a MIDI notes child track, or both. |
| `--synth-plugin {deluge-vst,none}` | `deluge-vst` | Map synth tracks to `DelugeSynth` VST3 with embedded `.vstpreset` files, or `none` for silent notes tracks with DAWproject EQ/Comp/sends. |
| `--fx-plugin {deluge-fx,native}` | `deluge-fx` | Map non-neutral Audio/Kit/Master (and silent-synth) FX chains to `DelugeFX` VST3 with embedded `.vstpreset` files, or `native` for DAWproject EQ/Comp/return sends. |
| `--prob-mode {keep,seed}` | `keep` | Keep probabilistic notes at 100% or expand 8 bars with a deterministic PRNG seed. |
| `--prob-seed <INT>` | `0` | Set the integer seed for `--prob-mode seed`. |
| `--fill-mode {companion-clip,fill-scene,omit}` | `companion-clip` | Emit disabled companion clips, add a `[FILL]` scene, or omit `FILL` notes. |
| `--max-unroll-bars <INT>` | `64` | Set the maximum unrolled loop length in 4/4 bars. |
| `--no-bundle-audio` | `False` | Emit `external="true"` sample references instead of bundling WAV files in the archive. |
| `--report <PATH>` | `<out_stem>.conversion-report.md` | Set a custom path for the Markdown conversion report. |
| `--no-report` | `False` | Do not write the Markdown conversion report. |
| `--validate` | `False` | Validate `project.xml` and `metadata.xml` against the vendored XSD files. |
| `--strict` | `False` | Exit with a non-zero status if a warning notice occurs or if XSD validation fails. |

## 3. Mapping Summary

- **Session and Arrangement**: Deluge sections become Clip Launcher scenes (`<Scenes>`). Arranger instances become timeline clips (`<Arrangement>`).
- **Synths (`SoundOutput`)**: By default (`--synth-plugin deluge-vst`), synth tracks attach a `DelugeSynth` `<Vst3Plugin>` instrument with an embedded `plugins/<id>.vstpreset` state file and neutral channel mixer/FX (avoiding double-processing). Use `--synth-plugin none` for silent `notes` tracks with DAWproject EQ/Comp/sends. `conversion-report.md` lists the oscillator, filter, ADSR, and arpeggiator values.
- **Kits (`KitOutput`)**: In `both` mode, a group track holds one audio child track per sample drum and one muted `notes` child track (`key = 36 + drumIndex`). Overlapping hits on `polyphonic="choke"` drums are truncated.
- **Audio Clips (`AudioOutput`)**: Audio clips use `<Warps>` in beats mapped to sample time in seconds. AIFF files are converted to WAV, and reversed clips render a reversed WAV file.
- **Devices and Sends**: By default (`--fx-plugin deluge-fx`), non-neutral FX chains on audio tracks, kit buses, master, and silent-synth tracks (`--synth-plugin none`) map to `DelugeFX` `<Vst3Plugin>` instances without duplicating EQ/Comp/sends. With `--fx-plugin native`, non-neutral EQ/filters map to `<Equalizer>`, compressor settings map to `<Compressor>`, and reverb/delay sends route to effect return tracks.

## 4. Verification

1. Run the test suite:
   ```bash
   .venv/bin/pytest -v
   ```
2. Run static analysis on `src` and `tests`:
   ```bash
   .venv/bin/python -m pyflakes src tests
   ```
