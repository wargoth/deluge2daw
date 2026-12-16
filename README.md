# deluge2daw

`deluge2daw` converts a Synthstrom Deluge song file (`SONG.XML`) into a DAWproject 1.0 archive (`.dawproject`) or an Ableton Live 11/12 project folder (`<Song> Project/<Song>.als`). It also writes a Markdown report (`<out_stem>.conversion-report.md`) next to the output file.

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

Run the converter as a Python module, with `deluge2daw`, or with `deluge2ableton` (shorthand for `deluge2daw --format als`):

```bash
python3 -m deluge2daw path/to/SONG.XML -o path/to/output.dawproject
deluge2ableton path/to/SONG.XML --als-template path/to/DefaultLiveSet.als --validate
```

### Command-Line Flags

| Flag | Default | Description |
|---|---|---|
| `-o`, `--out <PATH>` | `<SONG_STEM>.dawproject` / `<SONG_STEM> Project/<SONG_STEM>.als` | Set the output `.dawproject` archive or `.als` project path (normalized to `<Stem> Project/<Stem>.als` for `.als`). |
| `--format {dawproject,als}` | `dawproject` | Select the output format (`als` also accepts alias `ableton`). |
| `--als-template <PATH>` | Auto-discovered on macOS/Windows or `DELUGE2DAW_ALS_TEMPLATE` | Path to a clean Ableton Live 11/12 `.als` template (required for `--format als` on Linux/WSL). |
| `--live-edition {suite,standard,intro,lite}` | `suite` | Target Ableton Live edition for track/scene limit warnings. |
| `--sd-root <DIR>` | Auto-detected | Set the Deluge SD root directory. If `SONG.XML` is in `SONGS/`, the parent of `SONGS/` is the default. |
| `--kit-mode {both,group-audio,group-notes}` | `both` | Select the kit structure: audio child tracks, a MIDI notes child track, or both. |
| `--synth-plugin {deluge-vst,none}` | `deluge-vst` | Map synth tracks to `DelugeSynth` VST3 (`DVST` v2 state + `.vstpreset` for DAWproject or `ProcessorState` hex for `.als`), or `none` for silent notes tracks with EQ/Comp/sends. |
| `--fx-plugin {deluge-fx,native}` | `deluge-fx` | Map non-neutral Audio/Kit/Master (and silent-synth) FX chains to `DelugeFX` VST3, or `native` for EQ (`Eq8`)/Comp (`Compressor2`)/return sends (`Reverb`/`Delay`). |
| `--prob-mode {keep,seed}` | `keep` | Keep probabilistic notes at 100% or expand 8 bars with a deterministic PRNG seed. |
| `--prob-seed <INT>` | `0` | Set the integer seed for `--prob-mode seed`. |
| `--fill-mode {companion-clip,fill-scene,omit}` | `companion-clip` | Emit disabled companion clips, add a `[FILL]` scene, or omit `FILL` notes. |
| `--max-unroll-bars <INT>` | `64` | Set the maximum unrolled loop length in 4/4 bars. |
| `--no-bundle-audio` | `False` | Emit external sample references instead of bundling WAV files in `.dawproject` or `<Song> Project/Samples/Imported/`. |
| `--report <PATH>` | `<out_stem>.conversion-report.md` | Set a custom path for the Markdown conversion report. |
| `--no-report` | `False` | Do not write the Markdown conversion report. |
| `--validate` | `False` | Validate `.dawproject` against vendored XSDs, or validate `.als` structural invariants (`validate_als_file`). |
| `--strict` | `False` | Exit with a non-zero status if a warning notice occurs or if validation fails. |

## 3. Mapping Summary

- **Output Layout**: `--format dawproject` writes a self-contained `.dawproject` ZIP (`audio/...`, `plugins/...`). `--format als` (`deluge2ableton`) writes an isolated `<Song> Project/` folder containing `<Song>.als`, `<Song>.conversion-report.md`, and `Samples/Imported/` (preserving existing `Backup/`, `Ableton Project Info/`, and `*.asd` files on re-export).
- **Session and Arrangement**: Deluge sections become Clip Launcher scenes (`<Scenes>`). Arranger instances become timeline clips (`<Arrangement>` / `ArrangerAutomation`).
- **Synths (`SoundOutput`)**: By default (`--synth-plugin deluge-vst`), synth tracks attach a `DelugeSynth` VST3 instrument (`<Vst3Plugin>` with `plugins/<id>.vstpreset` in `.dawproject`; `<PluginDevice>` with raw `DVST` v2 hex in `Vst3Preset/ProcessorState` and 128-slot `ParameterList` in `.als`) and neutral channel mixer/FX. Use `--synth-plugin none` for silent MIDI/notes tracks with EQ/Comp/sends.
- **Kits (`KitOutput`)**: In `both` mode (Option K1 in `.als`), a parent group track (`GroupTrack`) holds one audio child track (`AudioTrack`) per sample drum and one muted MIDI/notes child track (`MidiTrack`, `key = 36 + drumIndex`). Overlapping hits on `polyphonic="choke"` drums are truncated; in `.als`, Arrangement uses per-hit `<AudioClip>`s and Session stitches per-drum looped WAVs under `Samples/Imported/kit_loops/`.
- **Audio Clips (`AudioOutput`)**: Audio clips map beats to sample time in seconds (`<Warps>` / `<WarpMarkers>`). AIFF files are converted to WAV, and reversed clips render a reversed WAV file.
- **Devices and Sends**: By default (`--fx-plugin deluge-fx`), non-neutral FX chains on audio tracks, kit buses, master, and silent-synth tracks (`--synth-plugin none`) map to `DelugeFX` VST3 without duplicating EQ/Comp/sends. With `--fx-plugin native`, non-neutral EQ/filters map to `Equalizer` / `Eq8`, compressor settings map to `Compressor` / `Compressor2`, and reverb/delay sends route to `ReturnTrack`s (carrying `Reverb` / `Delay` in `.als` when present in the template).

## 4. Verification

1. Run the test suite:
   ```bash
   .venv/bin/pytest -v
   ```
2. Run static analysis on `src` and `tests`:
   ```bash
   .venv/bin/python -m pyflakes src tests
   ```
