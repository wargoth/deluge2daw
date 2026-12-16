# Manual DAW & Interop Verification Checklist

Use this procedure to verify generated `.dawproject` archives in Bitwig Studio, PreSonus Studio One, ConvertWithMoss (`ProjectConverter`), and `DawVert`.

## 1. Preparation Procedure

1. Generate the test archives from the synthetic and real fixtures:
   ```bash
   .venv/bin/python -m deluge2daw tests/fixtures/synthetic/08_kit_drumindex_and_choke.xml \
     -o /tmp/08_kit.dawproject --sd-root tests/fixtures/sd_root --validate
   .venv/bin/python -m deluge2daw tests/fixtures/synthetic/09_synth_multi_clip_params_and_mpe.xml \
     -o /tmp/09_synth.dawproject --sd-root tests/fixtures/sd_root --validate
   .venv/bin/python -m deluge2daw tests/fixtures/synthetic/10_audio_clip_and_arranger.xml \
     -o /tmp/10_audio.dawproject --sd-root tests/fixtures/sd_root --validate
   ```
2. Open each `.dawproject` file in Bitwig Studio 5.0.9 or newer.
3. Compare the loaded project with the generated `<stem>.conversion-report.md` file.

## 2. Milestone Gates (M1 - M7)

| Gate | Fixture | Check | Expected Result | Status |
|---|---|---|---|---|
| **M1** | `01_notedata_20hex.xml`, `07_iterance_and_row_lengths.xml` | Tempo, scenes, arrangement, note velocities | BPM is 120.00. Clip Launcher scenes match Deluge sections. Arrangement clips match the timeline. | Automated XSD + round-trip verified; ready for manual Bitwig UI check |
| **M2** | `08_kit_drumindex_and_choke.xml`, `10_audio_clip_and_arranger.xml` | Kit playback, choke truncation, audio warp bounds | Sample drum children play immediately. Closed hat cuts open hat at beat 1.0. Audio clip plays `loop1.wav` over 4 beats. | Automated XSD + round-trip verified; ready for manual Bitwig UI check |
| **M3** | `09_synth_multi_clip_params_and_mpe.xml`, `MODULATION_SONG.xml` | MPE expressions, Equalizer, Compressor, FX sends | Per-note pitch bend, timbre, and pressure load on notes. Clip CC1 loads. EQ, Compressor, and Return sends load. | Automated XSD + round-trip verified; ready for manual Bitwig UI check |
| **M4** | All 10 synthetic + 10 real fixtures | CLI flags and `conversion-report.md` | Every fixture converts with `--validate`. Report lists synth patch parameters and categorized notices. | Automated M4 test suite passing |
| **M5** | `MODULATION_SONG.xml`, `09_synth_multi_clip_params_and_mpe.xml` | `DelugeSynth` VST3 auto-loading & audio playback in Bitwig Studio | With `DelugeSynth.vst3` installed, Bitwig loads `DelugeSynth` on each synth track with the converted patch name and settings, plays audio without duplicate EQ/Comp/Reverb/Delay devices, and receives MPE on fixture 09. | Automated XSD + round-trip + `.vstpreset` codec verified; ready for manual Bitwig UI check |
| **M6** | `MODULATION_SONG.xml`, `Test 2.XML`, `Doot.XML` | `DelugeFX` VST3 auto-loading on Audio, Kit submix, and Master tracks in Bitwig Studio | With `DelugeFX.vst3` installed, Bitwig loads `DelugeFX` (`deviceRole="audioFX"`) on non-neutral Audio tracks, Kit group submix buses, and Master (e.g. `MODULATION_SONG.xml` Master delay, `Test 2.XML` `AUDIO1` + Master LPF) while keeping dry tracks clean and preserving Channel faders/pan without double-FX. | Automated XSD + round-trip + `.vstpreset` codec verified; ready for manual Bitwig UI check |
| **M7** | `09_synth_multi_clip_params_and_mpe.xml`, `SONG001.XML` | VST3 `<Parameters><RealParameter parameterID="..."/>` automation curves on `DelugeSynth` & `DelugeFX` in Bitwig Studio | With `DelugeSynth.vst3` and `DelugeFX.vst3` installed, Bitwig binds `<Points unit="normalized"><Target parameter="..."/></Points>` to `DelugeSynth`/`DelugeFX` parameters via `parameterID` (e.g., `LPF Frequency` `724695349` on fixture 09 at beats `0.0`/`4.0` and `Sound Volume` `1336600346` on `SONG001.XML`) while keeping `DelugeFX` track volume/pan automation on DAW mixer channels. | Automated XSD + round-trip + `dawproject-py` + real VST3 binary automation verified; ready for manual Bitwig UI check |

## 3. Schema and Host Interpretation Items

Verify these six host-behavior items when testing in Bitwig Studio:

| ID | Topic | What `deluge2daw` Emits | Verification Step | Fallback if Ignored by Host |
|---|---|---|---|---|
| **U-1** | Master track structure (§3.3) | `<Track id="master" contentType=""><Channel id="master_ch" role="master"/></Track>` | Check that the Master channel fader and master `<Compressor>` appear on the Bitwig Master track. | None required; XSD valid and accepted by `dawproject-py`. |
| **U-2** | Full `<ClipSlot>` rows in `<Scene>` (§3.5) | One `<ClipSlot track="...">` per primary track in every `<Scene>`. | Check that empty slots appear as stop-enabled empty cells in the Bitwig Clip Launcher. | Omit empty `<ClipSlot>` elements if a host treats empty slots as non-empty. |
| **U-3** | Audio clip `transpose` and `gain` `<Points>` (§3.4, §3.8) | `<Lanes>` with `<Audio>` and `<Points unit="semitones"><Target expression="transpose"/></Points>`. | Check pitched drum hits and pitched audio clips in the Bitwig detail editor. | Use `<Warps>` with scaled warp duration and `algorithm="repitch"`. |
| **U-4** | `<Audio algorithm="...">` values (§3.8) | `algorithm="repitch"` when `pitchSpeedIndependent=0`, `algorithm="stretch"` when `1`. | Check the audio stretch mode in the Bitwig clip inspector. | Set the stretch mode manually in the DAW inspector. |
| **U-5** | Per-note MPE `<Points>` time base (§3.7) | Point `time` in beats relative to `0.0` at note start. | Open `09_synth.dawproject` in the Bitwig micro-pitch / expression editor and inspect note curves. | Offset point times by `note.start_beats` if a host expects clip-relative times. |
| **U-6** | Bitwig audio under WSLg (§2.1) | Standard `.dawproject` archive. | Test project loading under WSLg (PulseAudio) or on native Linux / macOS. | Run audio playback verification on native Linux or macOS if WSLg audio crackles. |

## 4. Ableton Live 11/12 Manual Verification Checklist (`ALS-M1` .. `ALS-M3`)

### 4.1 1-Minute Template `.als` Creation Guide
`deluge2daw` never redistributes Ableton-authored `.als` files. To create a reusable template once on macOS or Windows:
1. Open Ableton Live 11 or 12 with an empty default set (keep `1 MIDI` track, `1 Audio` track, and `Return A Reverb` + `Return B Delay`).
2. *(Needed only for `--fx-plugin native`)* Drop `EQ Eight` and `Compressor` onto the Audio track.
3. *(Needed only for `--synth-plugin deluge-vst` / `--fx-plugin deluge-fx`)* Drop `DelugeSynth` (VST3) onto the MIDI track (or any VST3 plugin if none is loaded yet).
4. Save as e.g. `~/Documents/Ableton/deluge2daw_template.als`, or set `export DELUGE2DAW_ALS_TEMPLATE=/path/to/deluge2daw_template.als`.
   - On macOS/Windows without `--als-template`, `deluge2daw` auto-discovers Live's built-in `DefaultLiveSet.als` for basic/`native` conversions that don't require extra VST3 snippets.

### 4.2 Generating Test Live Projects
```bash
PYTHONPATH=src .venv/bin/python -m deluge2daw tests/fixtures/synthetic/08_kit_drumindex_and_choke.xml \
  --format als --als-template /path/to/deluge2daw_template.als -o /tmp/als_checks/08_kit.als --sd-root tests/fixtures/sd_root --validate
PYTHONPATH=src .venv/bin/python -m deluge2daw tests/fixtures/synthetic/09_synth_multi_clip_params_and_mpe.xml \
  --format als --als-template /path/to/deluge2daw_template.als -o /tmp/als_checks/09_synth.als --sd-root tests/fixtures/sd_root --validate
PYTHONPATH=src .venv/bin/python -m deluge2daw tests/fixtures/real/MODULATION_SONG.xml \
  --format als --als-template /path/to/deluge2daw_template.als -o /tmp/als_checks/mod_native.als --synth-plugin none --fx-plugin native --sd-root tests/fixtures/sd_root --validate
PYTHONPATH=src .venv/bin/python -m deluge2daw tests/fixtures/real/Test\ 2.XML \
  --format als --als-template /path/to/deluge2daw_template.als -o /tmp/als_checks/test2.als --sd-root tests/fixtures/sd_root --validate
PYTHONPATH=src .venv/bin/python -m deluge2daw tests/fixtures/real/SONG001.XML \
  --format als --als-template /path/to/deluge2daw_template.als -o /tmp/als_checks/song001.als --sd-root tests/fixtures/sd_root --validate
PYTHONPATH=src .venv/bin/python -m deluge2daw tests/fixtures/real/SONG009.XML \
  --format als --als-template /path/to/deluge2daw_template.als -o /tmp/als_checks/song009.als --sd-root tests/fixtures/sd_root --validate
```

### 4.3 Ableton Live Milestone Gates (`ALS-M1` .. `ALS-M3`)

| Gate | Fixture(s) & Mode | Check | Expected Result | Status |
|---|---|---|---|---|
| **ALS-M1** | `01_notedata_20hex.xml`, `07_iterance_and_row_lengths.xml`, `08_kit_drumindex_and_choke.xml` (`both`/`group-audio`/`group-notes`), `10_audio_clip_and_arranger.xml`, `Test 2.XML` (`--synth-plugin none --fx-plugin native`) | Tempo, time sig, `ScaleInformation`, Session scenes + Option K1 `kit_loops/*.wav`, Arrangement per-hit audio clips, choke truncation, `FIRST` preludes, warps, returns, locators | Live 11/12 opens each `<Song> Project/<Song>.als` cleanly; Session Kit cells loop with `FIRST` prelude and choke-accurate PCM; Arrangement hits play cleanly without `Backup/` or `.asd` loss on re-export. | Automated invariant + 20-fixture round-trip verified; ready for manual Live 11/12 UI check |
| **ALS-M2** | `09_synth_multi_clip_params_and_mpe.xml`, `MODULATION_SONG.xml` (`--synth-plugin none --fx-plugin native`) | Track `AutomationEnvelope`s (volume/pan/sends), `MidiClip` `ClipEnvelope`s (CC1, PitchBend, ChannelPressure), MPE `PerNoteEventStore` (Pitch/Slide/Pressure), step vs linear transitions | Mixer/send automation lanes, clip CC1/PB/pressure curves, and per-note MPE curves render and play back in Live 12 without static-override clip pollution. | Automated invariant + round-trip verified; ready for manual Live 12 UI check |
| **ALS-M3** | `08_kit_drumindex_and_choke.xml` (`both`), `09_synth_multi_clip_params_and_mpe.xml`, `MODULATION_SONG.xml`, `Test 2.XML`, `SONG001.XML`, `SONG009.XML` | `DelugeSynth` & `DelugeFX` VST3 (`Uid` int32, `DVST` v2 `ProcessorState`, `MpeEnabled`, `ParameterList` + track/clip automation, per-drum `DelugeFX` on `SONG009.XML` Kit 0, Master `DelugeFX` on `MainTrack`); native `Eq8` (`Mode=6`/`1`), `Compressor2` (ms/linear), `_effective_track_devices`, Return `Reverb`/`Delay` | With `DelugeSynth.vst3` & `DelugeFX.vst3` installed, Live 12 loads all synth/FX/drum/master VST3 devices with embedded wavetables/samples, MPE routing, and automated parameters (`LPF Frequency`, `Sound Volume`, `Reverb Send`); native mode loads `Eq8`/`Compressor2`/`Reverb`/`Delay`. | Automated invariant + VST3/native round-trip verified; ready for manual Live 12 UI check |

## 5. Optional External CLI Oracles

`tests/test_ws6_cli_and_report_m4.py` runs these checks automatically when the tools are installed:

1. **xmllint**: Set `XMLLINT=/usr/bin/xmllint` or install `libxml2-utils`.
2. **DawVert**: Set `DAWVERT_CMD=/path/to/dawvert_cmd.py`.
3. **ConvertWithMoss (`ProjectConverter`)**: Set `PROJECT_CONVERTER_CMD=/path/to/ConvertWithMoss`.
