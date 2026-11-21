# WS0.3 Test Fixtures

## 1. Real Deluge Firmware Songs (`tests/fixtures/real/`)

Copied from `/home/vmayamsin/tmp/deluge/DelugeFirmware/contrib/audio_export/multi_sample/` and open-source Deluge repositories (`dcower/del2rpp`, `mupaduw/deluge-card`, `trudaine/deluje`):

| File | Firmware | `timePerTimerTick` / `timerTickFraction` / `inputTickMagnitude` | PPQ (`24 << mag`) | Expected BPM | Covered Features |
|---|---|---|---:|---:|---|
| `Multisample_Template_Full_Bar.XML` | `c1.3.0` | `229` / `-1342177280` (`0xB0000000`) / `2` | 96 | **120.00** | Duplicate attributes on `<audioClip>`, co-existing `noteDataWithSplitProb` + `noteDataWithLift`, negative `timerTickFraction`, `<audioTrack>`, `<kit>`, `<sound>`, `<songParams>`, `<instrumentClip>` |
| `Multisample_Template_Half_Bar.XML` | `c1.3.0` | `229` / `-1342177280` (`0xB0000000`) / `2` | 96 | **120.00** | Half-bar multisample export template (`c1.3.0`), duplicate attributes, multi-encoding `<noteRow>` |
| `Multisample_Template_Quarter_Bar.XML` | `c1.3.0` | `229` / `-1342177280` (`0xB0000000`) / `2` | 96 | **120.00** | Quarter-bar multisample export template (`c1.3.0`), duplicate attributes, multi-encoding `<noteRow>` |
| `Doot.XML` | `3.0.4` | `459` / `1610612736` (`0x60000000`) / `1` | 48 | **120.00** | Firmware 3.0 song with `inputTickMagnitude=1` (48 PPQ), `<audioTrack>`, `<sound presetSlot="7">`, `<kit>`, 20-hex `noteData` with legacy iterance probability bytes (`0x15`, `0x16`), `<arrangementOnlyTracks>` |
| `Test 2.XML` | `3.0.4` | `459` / `1610612736` (`0x60000000`) / `1` | 48 | **120.00** | Firmware 3.0 song with `inputTickMagnitude=1` (48 PPQ), `swingAmount=25`, multiple synths/kits/audioClips and arranger instances |
| `SONG001.XML` | `3.1.4` | `287` / `469762048` (`0x1C000000`) / `2` | 96 | **96.00** | Firmware 3.1 song at 96.00 BPM, `presetSlot`/`presetSubSlot` matching, kits and synths |
| `SONG009.XML` | `3.1.5` | `243` / `-361081321` (`0xEA7A8617`) / `2` | 96 | **113.00** | Firmware 3.1 song at 113.00 BPM, negative `timerTickFraction`, `noteData` with linked probability (`0x8F`) and legacy iterance bytes, parameter automation nodes |
| `CAL_SONG.XML` | `c1.3.0` | `229` / `-1342177280` (`0xB0000000`) / `2` | 96 | **120.00** | 40+ calibration synths and session clips, child-tag LFO/unison/delay forms, co-existing `noteDataWithSplitProb` + `noteDataWithLift` |
| `ULTIMATE_SONG.xml` | `c1.3.0` | `229` / `-1342177280` (`0xB0000000`) / `2` | 96 | **120.00** | Synths + synth kit, empty `0x` noteData rows, child-tag `<defaultParams>` |
| `MODULATION_SONG.xml` | `c1.3.0` | `229` / `-1342177280` (`0xB0000000`) / `2` | 96 | **120.00** | Child-tag `<patchCables>` inside `<defaultParams>`, synths + synth kit |

### PPQ Gate Resolution (WS1.4)
The BPM formula `110250 / (timePerTimerTickFloat * 2^inputTickMagnitude)` and tick resolution `PPQ = 24 << inputTickMagnitude` reconcile the apparent discrepancy with `pydel`:
- Firmware 3.0 songs (`Doot.XML`, `Test 2.XML` from `dcower/del2rpp`) have `inputTickMagnitude="1"`, yielding `PPQ = 24 << 1 = 48` (which `pydel` hard-coded) and `459.375 * 2 = 918.75` samples/quarter-tick -> **120.00 BPM**.
- Firmware 3.1+ and `c1.3.0` songs (`SONG001.XML`, `SONG009.XML`, `Multisample_Template_*.XML`, `CAL_SONG.XML`, `ULTIMATE_SONG.xml`, `MODULATION_SONG.xml`) have `inputTickMagnitude="2"`, yielding `PPQ = 24 << 2 = 96` and exact BPMs (**96.00**, **113.00**, **120.00**).

## 2. Synthetic Deluge Song XML Fixtures (`tests/fixtures/synthetic/`)

| File | Expected BPM | Covered Features |
|---|---:|---|
| `01_notedata_20hex.xml` | **120.00** | 20-hex `noteData` (`pos8 len8 vel2 prob2`), subtractive synth, probability 100% (`0x14`) and 50% (`0x0A`) |
| `02_notedata_lift_22hex.xml` | **120.00** | 22-hex `noteDataWithLift` (`pos8 len8 vel2 lift2 prob2`), note-off release velocity (`lift`) |
| `03_notedata_iterance_fill_26hex.xml` | **120.00** | 26-hex `noteDataWithIteranceAndFill`, fill modes (`OFF=0`, `NOT_FILL=1`, `FILL=2`) |
| `04_notedata_splitprob_28hex.xml` | **120.00** | 28-hex `noteDataWithSplitProb` co-existing with `noteDataWithLift` on one `<noteRow>` (precedence test) |
| `05_legacy_tracks_and_instances.xml` | **128.00** | Legacy tag aliases (`<tracks>`, `<arrangementOnlyClips>`, `trackInstances`, `<midi>`), `<defaultParams>`, bit31 arrangement-only instance |
| `06_attribute_vs_child_forms.xml` | **120.00** | Child-element vs attribute key/value representation, plus duplicate attributes on `<audioClip>` |
| `07_iterance_and_row_lengths.xml` | **120.00** | Independent `<noteRow length="...">` (3 vs 4 beats), `pingpong` (`2*L` period) with `1-of-3` iterance (`0x0301`), `reverse`, `FIRST` (`0x0001`), `LAST` (`0x0002`) |
| `08_kit_drumindex_and_choke.xml` | **120.00** | Kit with 4 sample drums, ≥2 `polyphonic="choke"` drums (`HAT_CL`, `HAT_OP`) with overlapping hits, 2 clips with differing per-row `<soundParams>` and unassigned `drumIndex="65535"` |
| `09_synth_multi_clip_params_and_mpe.xml` | **120.00** | Single synth with 2 clips holding different `<soundParams>` and `<arpeggiator>`, plus clip-level and row-level MPE `<expressionData>` (`pitchBend`, `yExpression`, `pressure`) |
| `10_audio_clip_and_arranger.xml` | **120.00** | `<audioTrack>` + `<audioClip>` referencing `SAMPLES/AUDIO/loop1.wav` (`startSamplePos=0`, `endSamplePos=88200`, `pitchSpeedIndependent=1`) |

## 3. Synthetic SD-Root Audio Samples (`tests/fixtures/sd_root/SAMPLES/`)

| Relative Path | Format | Channels | Sample Rate | Bit Depth | Frames (Duration) |
|---|---|---:|---:|---:|---:|
| `SAMPLES/DRUMS/kick.wav` | WAV (PCM) | 1 (mono) | 44100 Hz | 16-bit | 22050 (0.50 s) |
| `SAMPLES/DRUMS/snare.wav` | WAV (PCM) | 2 (stereo) | 44100 Hz | 16-bit | 22050 (0.50 s) |
| `SAMPLES/DRUMS/hat_closed.wav` | WAV (PCM) | 1 (mono) | 44100 Hz | 16-bit | 11025 (0.25 s) |
| `SAMPLES/DRUMS/hat_open.wav` | WAV (PCM) | 1 (mono) | 44100 Hz | 24-bit | 44100 (1.00 s) |
| `SAMPLES/AUDIO/loop1.wav` | WAV (PCM) | 2 (stereo) | 44100 Hz | 16-bit | 88200 (2.00 s) |
| `SAMPLES/SYNTH/pad.aif` | AIFF (PCM) | 1 (mono) | 44100 Hz | 16-bit | 22050 (0.50 s) |
