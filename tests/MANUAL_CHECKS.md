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

## 4. Optional External CLI Oracles

`tests/test_ws6_cli_and_report_m4.py` runs these checks automatically when the tools are installed:

1. **xmllint**: Set `XMLLINT=/usr/bin/xmllint` or install `libxml2-utils`.
2. **DawVert**: Set `DAWVERT_CMD=/path/to/dawvert_cmd.py`.
3. **ConvertWithMoss (`ProjectConverter`)**: Set `PROJECT_CONVERTER_CMD=/path/to/ConvertWithMoss`.
