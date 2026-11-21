"""WS1 unit and integration tests for Deluge XML parser, hex unpackers, tempo math, and IR model."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
import xml.etree.ElementTree as ET

import pytest

from deluge2daw.deluge import (
    CUSTOM_1OF1_ITERANCE,
    DEFAULT_ITERANCE,
    FIRST_ITERANCE,
    LAST_ITERANCE,
    AudioClip,
    AudioOutput,
    CvOutput,
    FillMode,
    GateDrum,
    InstrumentClip,
    IteranceSpec,
    KitOutput,
    MidiDrum,
    MidiOutput,
    NoticeCollector,
    SampleDrum,
    SoundOutput,
    SynthDrum,
    calculate_bpm,
    calculate_bpm_and_ppq,
    hex_to_int32,
    int32_to_bipolar_7bit,
    int32_to_unipolar_7bit,
    iterance_from_legacy_preset_index,
    iterance_from_legacy_probability_byte,
    parse_song_file,
    parse_song_xml,
    sanitize_duplicate_attributes,
    unpack_clip_instances,
    unpack_expression_curve,
    unpack_hex_notes,
    unpack_legacy_xml_notes,
    unpack_note_row_element,
    unpack_param_curve,
)

FIXTURES_DIR = Path(__file__).resolve().parent / "fixtures"
SYNTHETIC_DIR = FIXTURES_DIR / "synthetic"
REAL_DIR = FIXTURES_DIR / "real"


# ---------------------------------------------------------------------------
# WS1.1: Hex Note Encodings, Guards, Precedence, clipInstances, AutoParam, MPE
# ---------------------------------------------------------------------------


def test_ws11_hex_notes_all_four_encodings_and_legacy_xml() -> None:
    """Verify 20, 22, 26, and 28 hex note decoders and legacy <notes><note .../> fallback."""
    # 1. 20-hex `noteData`: pos(8) + len(8) + vel(2) + prob(2)
    # Note 1: pos=0, len=96 (0x60), vel=100 (0x64), prob=20 (0x14, 100%)
    # Note 2: pos=96 (0x60), len=96 (0x60), vel=80 (0x50), prob=10 (0x0A, 50%)
    # Note 3: pos=192 (0xC0), len=48 (0x30), vel=90 (0x5A), prob=0x8F (75% linked to prev)
    notes_20 = unpack_hex_notes(
        "0x000000000000006064140000006000000060500A000000C0000000305A8F",
        encoding="noteData",
    )
    assert len(notes_20) == 3
    assert (notes_20[0].pos_ticks, notes_20[0].length_ticks, notes_20[0].velocity) == (0, 96, 100)
    assert (notes_20[0].lift, notes_20[0].probability, notes_20[0].prob_prev_linked) == (64, 20, False)
    assert (notes_20[1].pos_ticks, notes_20[1].velocity, notes_20[1].probability) == (96, 80, 10)
    assert (notes_20[2].pos_ticks, notes_20[2].probability, notes_20[2].prob_prev_linked) == (192, 15, True)

    # Legacy prob byte in 20-hex: 0x00 -> FILL, 0x80 (128) -> NOT_FILL, 0x15 (21) -> 1of2 iterance
    legacy_prob_20 = unpack_hex_notes(
        "0x000000000000003064000000003000000030648000000060000000306415",
        encoding="noteData",
    )
    assert len(legacy_prob_20) == 3
    assert legacy_prob_20[0].fill == int(FillMode.FILL) and legacy_prob_20[0].probability == 20
    assert legacy_prob_20[1].fill == int(FillMode.NOT_FILL) and legacy_prob_20[1].probability == 20
    assert legacy_prob_20[2].iterance == IteranceSpec(2, 0b01) and legacy_prob_20[2].probability == 20

    # 2. 22-hex `noteDataWithLift`: pos(8) + len(8) + vel(2) + lift(2) + prob(2)
    notes_22 = unpack_hex_notes(
        "0x0000000000000060644014000000C0000000606E5A14",
        encoding="noteDataWithLift",
    )
    assert len(notes_22) == 2
    assert (notes_22[0].pos_ticks, notes_22[0].velocity, notes_22[0].lift) == (0, 100, 64)
    assert (notes_22[1].pos_ticks, notes_22[1].velocity, notes_22[1].lift) == (192, 110, 90)

    # 3. 26-hex `noteDataWithIteranceAndFill`: pos(8) + len(8) + vel(2) + lift(2) + prob(2) + iterPreset(2) + fill(2)
    # preset 0 -> OFF (fill 0), preset 1 -> 1of2 (fill 1 NOT_FILL), preset 36 -> custom 1of1 (fill 2 FILL)
    notes_26 = unpack_hex_notes(
        "0x0000000000000060644014000000000060000000606440140101000000C0000000606440142402",
        encoding="noteDataWithIteranceAndFill",
    )
    assert len(notes_26) == 3
    assert notes_26[0].iterance == DEFAULT_ITERANCE and notes_26[0].fill == int(FillMode.OFF)
    assert notes_26[1].iterance == IteranceSpec(2, 0b01) and notes_26[1].fill == int(FillMode.NOT_FILL)
    assert notes_26[2].iterance == CUSTOM_1OF1_ITERANCE and notes_26[2].fill == int(FillMode.FILL)

    # 4. 28-hex `noteDataWithSplitProb`: pos(8) + len(8) + vel(2) + lift(2) + prob(2) + iterance(4) + fill(2)
    # Note 1: iterance 0x0001 (FIRST), fill 0
    # Note 2: iterance 0x0301 (1 of 3), fill 1
    # Note 3: iterance 0x0002 (LAST), fill 2
    notes_28 = unpack_hex_notes(
        "0x00000000000000606440140001000000006000000060644014030101000000C000000060644014000202",
        encoding="noteDataWithSplitProb",
    )
    assert len(notes_28) == 3
    assert notes_28[0].iterance == FIRST_ITERANCE and notes_28[0].iterance.is_first
    assert notes_28[0].iterance.passes_check(0) is True and notes_28[0].iterance.passes_check(1) is False
    assert notes_28[1].iterance == IteranceSpec(3, 0b001) and notes_28[1].fill == int(FillMode.NOT_FILL)
    assert [notes_28[1].iterance.passes_check(r) for r in range(6)] == [True, False, False, True, False, False]
    assert notes_28[2].iterance == LAST_ITERANCE and notes_28[2].iterance.is_last
    assert notes_28[2].iterance.passes_check(0, ending=False) is False
    assert notes_28[2].iterance.passes_check(3, ending=True) is True

    # 5. Legacy `<notes><note .../>` XML fallback
    legacy_xml = ET.fromstring(
        '<notes><note pos="0" length="96" velocity="100"/><note><pos>96</pos><length>48</length><velocity>80</velocity></note></notes>'
    )
    notes_xml = unpack_legacy_xml_notes(legacy_xml)
    assert len(notes_xml) == 2
    assert (notes_xml[0].pos_ticks, notes_xml[0].length_ticks, notes_xml[0].velocity) == (0, 96, 100)
    assert (notes_xml[1].pos_ticks, notes_xml[1].length_ticks, notes_xml[1].velocity) == (96, 48, 80)


def test_ws11_firmware_note_guards() -> None:
    """Verify firmware validation guards in unpack_hex_notes (note_row.cpp:3485-3501)."""
    # Note 1: pos=96, len=0 (-> clamped to 1), vel=0 (-> 64), lift=0 (-> 64), prob=99 (-> 20), fill=9 (-> 0)
    # Note 2: pos=48 (< min_pos=97 -> skipped!)
    # Note 3: pos=192, len=48, vel=200 (>127 -> 64), lift=255 (>127 -> 64), prob=20, fill=0
    hex_str = (
        "0x"
        "0000006000000000000063000009"
        "0000003000000030644014000000"
        "000000C000000030C8FF14000000"
    )
    notes = unpack_hex_notes(hex_str, encoding="noteDataWithSplitProb")
    assert len(notes) == 2
    assert notes[0].pos_ticks == 96
    assert notes[0].length_ticks == 1
    assert notes[0].velocity == 64
    assert notes[0].lift == 64
    assert notes[0].probability == 20
    assert notes[0].fill == 0

    assert notes[1].pos_ticks == 192
    assert notes[1].velocity == 64
    assert notes[1].lift == 64


def test_ws11_note_row_encoding_precedence() -> None:
    """Verify strict precedence: SplitProb > IteranceAndFill > Lift > noteData > <notes>."""
    # Exact `<noteRow>` from Multisample_Template_Full_Bar.XML:13716-13720
    row_xml = """
    <noteRow
        colourOffset="57"
        noteDataWithSplitProb="0x0000000000000180644014000000"
        noteDataWithLift="0x0000000000000180644014"
        drumIndex="0" />
    """
    encoding, notes = unpack_note_row_element(ET.fromstring(row_xml))
    assert encoding == "noteDataWithSplitProb"
    assert len(notes) == 1
    assert (notes[0].pos_ticks, notes[0].length_ticks, notes[0].velocity, notes[0].lift) == (0, 384, 100, 64)

    # All 5 encodings present simultaneously with distinct note counts/velocities
    all_five = ET.fromstring(
        """
        <noteRow
            noteDataWithSplitProb="0x0000000000000060114014000000"
            noteDataWithIteranceAndFill="0x00000000000000602240140000"
            noteDataWithLift="0x0000000000000060334014"
            noteData="0x00000000000000604414">
            <notes><note pos="0" length="96" velocity="85"/></notes>
        </noteRow>
        """
    )
    enc, evs = unpack_note_row_element(all_five)
    assert enc == "noteDataWithSplitProb" and len(evs) == 1 and evs[0].velocity == 0x11

    del all_five.attrib["noteDataWithSplitProb"]
    enc, evs = unpack_note_row_element(all_five)
    assert enc == "noteDataWithIteranceAndFill" and len(evs) == 1 and evs[0].velocity == 0x22

    del all_five.attrib["noteDataWithIteranceAndFill"]
    enc, evs = unpack_note_row_element(all_five)
    assert enc == "noteDataWithLift" and len(evs) == 1 and evs[0].velocity == 0x33

    del all_five.attrib["noteDataWithLift"]
    enc, evs = unpack_note_row_element(all_five)
    assert enc == "noteData" and len(evs) == 1 and evs[0].velocity == 0x44

    del all_five.attrib["noteData"]
    enc, evs = unpack_note_row_element(all_five)
    assert enc == "notes" and len(evs) == 1 and evs[0].velocity == 85


def test_ws11_clip_instances_and_autoparam_and_expression() -> None:
    """Verify clipInstances (24-hex), AutoParam (16-hex + decimal), and MPE expression unpackers."""
    # clipInstances:
    # 1. pos=0, len=384 (0x180), clip_code=0x00000000 -> session clip 0
    # 2. pos=384 (0x180), len=768 (0x300), clip_code=0x80000002 -> arrangement-only clip 2
    # 3. pos=1152 (0x480), len=384 (0x180), clip_code=0xFFFFFFFF -> null/empty clip instance
    instances = unpack_clip_instances(
        "0x0000000000000180000000000000018000000300800000020000048000000180FFFFFFFF",
        output_index=3,
    )
    assert len(instances) == 3
    assert (instances[0].pos_ticks, instances[0].length_ticks, instances[0].clip_index, instances[0].is_arrangement_only) == (
        0,
        384,
        0,
        False,
    )
    assert (instances[1].pos_ticks, instances[1].length_ticks, instances[1].clip_index, instances[1].is_arrangement_only) == (
        384,
        768,
        2,
        True,
    )
    assert instances[2].clip_index is None and instances[2].raw_clip_code == 0xFFFFFFFF

    # AutoParam hex with current value + 2 nodes (step at pos 0, interpolated at pos 96)
    curve = unpack_param_curve(
        "lpfFrequency",
        "0x4000000080000000000000007FFFFFFF80000060",
    )
    assert curve.current_value == 0x40000000
    assert curve.is_automated is True
    assert len(curve.points) == 2
    assert (curve.points[0].pos_ticks, curve.points[0].value, curve.points[0].is_interpolated) == (
        0,
        -2147483648,
        False,
    )
    assert (curve.points[1].pos_ticks, curve.points[1].value, curve.points[1].is_interpolated) == (
        96,
        2147483647,
        True,
    )

    # Decimal fallback (no 0x prefix)
    dec_curve = unpack_param_curve("volume", "-21474836")
    assert dec_curve.current_value == -21474836
    assert dec_curve.is_automated is False

    # ExpressionData bipolar/unipolar 7-bit unpacking
    expr_curve, mpe_pts = unpack_expression_curve(
        "yExpression",
        "0x00000000000000008000000040000000800000607FFFFFFF800000C0",
        monophonic=False,
    )
    assert len(mpe_pts) == 3
    assert (mpe_pts[0].bipolar_7bit, mpe_pts[0].unipolar_7bit) == (0, 64)
    assert (mpe_pts[1].bipolar_7bit, mpe_pts[1].unipolar_7bit) == (32, 96)
    assert (mpe_pts[2].bipolar_7bit, mpe_pts[2].unipolar_7bit) == (63, 127)

    # Monophonic CC1 yExpression (`value >> 24` clamped 0..127)
    _, mono_pts = unpack_expression_curve(
        "yExpression",
        "0x00000000000000008000000040000000800000607FFFFFFF800000C0",
        monophonic=True,
    )
    assert [p.unipolar_7bit for p in mono_pts] == [0, 64, 127]
    assert int32_to_bipolar_7bit(-2147483648) == -64
    assert int32_to_unipolar_7bit(-2147483648, monophonic=False) == 0

    # Row-level MPE pressure (and mono channel pressure) uses unipolar `clamp(v >> 24, 0, 127)`
    # Golden values: 0 -> 0 (0.0), 64 << 24 (0x40000000) -> 64 (64/127), 127 << 24 (0x7F000000) -> 127 (1.0)
    _, pr_mpe_pts = unpack_expression_curve(
        "pressure",
        "0x00000000000000008000000040000000800000607F000000800000C0",
        monophonic=False,
    )
    assert [p.value for p in pr_mpe_pts] == [0, 64 << 24, 127 << 24]
    assert [p.unipolar_7bit for p in pr_mpe_pts] == [0, 64, 127]
    assert [p.unipolar_7bit / 127.0 for p in pr_mpe_pts] == pytest.approx([0.0, 64.0 / 127.0, 1.0])


# ---------------------------------------------------------------------------
# WS1.2: Duplicate-Attribute Sanitizer & Attribute-vs-Child Equivalence
# ---------------------------------------------------------------------------


def test_ws12_duplicate_attribute_sanitizer_on_real_c130_audioclip() -> None:
    """Verify `<audioClip>` from Multisample_Template_Full_Bar.XML:13538-13558 sanitizes cleanly."""
    raw_audio_clip = """<audioClip
\t\t\ttrackName="AUDIO1"
\t\t\tfilePath=""
\t\t\tstartSamplePos="0"
\t\t\tendSamplePos="9999999"
\t\t\tpitchSpeedIndependent="1"
\t\t\tattack="-2147483648"
\t\t\tpriority="1"
\t\t\toverdubsShouldCloneAudioTrack="1"
\t\t\tisPlaying="1"
\t\t\tisSoloing="0"
\t\t\tisArmedForRecording="0"
\t\t\tlength="384"
\t\t\tcolourOffset="58"
\t\t\tsection="0"
\t\t\tisPlaying="1"
\t\t\tisSoloing="0"
\t\t\tisArmedForRecording="0"
\t\t\tlength="384"
\t\t\tcolourOffset="58"
\t\t\tsection="0" />"""

    # Without sanitizer, Expat raises ParseError: duplicate attribute
    with pytest.raises(ET.ParseError, match="duplicate attribute"):
        ET.fromstring(raw_audio_clip)

    notices = NoticeCollector()
    sanitized = sanitize_duplicate_attributes(raw_audio_clip, notices=notices)
    elem = ET.fromstring(sanitized)
    assert elem.tag == "audioClip"
    assert elem.attrib["trackName"] == "AUDIO1"
    assert elem.attrib["length"] == "384"
    assert elem.attrib["colourOffset"] == "58"
    assert elem.attrib["section"] == "0"
    assert len(notices.warnings) == 0
    assert len(notices.notices) == 6

    # Mismatched duplicate attribute values emit a warning and keep the first occurrence
    mismatch_notices = NoticeCollector()
    mismatch_xml = sanitize_duplicate_attributes(
        '<audioClip trackName="A" length="384" length="768" />',
        notices=mismatch_notices,
    )
    mismatch_elem = ET.fromstring(mismatch_xml)
    assert mismatch_elem.attrib["length"] == "384"
    assert len(mismatch_notices.warnings) == 1
    assert mismatch_notices.warnings[0].code == "DUPLICATE_ATTRIBUTE_MISMATCH"


def test_ws12_attribute_vs_child_form_ir_equality() -> None:
    """Verify attribute-form and child-element-form XML produce identical DelugeSong IRs."""
    attr_xml = """<?xml version="1.0" encoding="UTF-8"?>
<song firmwareVersion="c1.3.0" earliestCompatibleFirmware="4.1.0-alpha"
      timePerTimerTick="229" timerTickFraction="-1342177280"
      rootNote="0" inputTickMagnitude="2" swingAmount="0" swingInterval="7" sessionLayout="1">
    <songParams reverbAmount="0x80000000" volume="0x00000000" pan="0x00000000" tempo="0x00002EE0" />
    <instruments>
        <sound presetName="EQ_SYNT" presetFolder="SYNTHS" polyphonic="poly" mode="subtractive"
               colour="12" isMutedInArrangement="0" clipInstances="0x000000000000018000000000">
            <osc1 type="saw" transpose="0" cents="0" />
        </sound>
    </instruments>
    <sections>
        <section id="0" numRepeats="4" />
    </sections>
    <sessionClips>
        <instrumentClip instrumentPresetName="EQ_SYNT" instrumentPresetFolder="SYNTHS"
                        isPlaying="1" length="384" section="0">
            <soundParams volume="0x4CCCCCA8" pan="0x00000000" />
            <noteRows>
                <noteRow y="60" muted="0" noteDataWithSplitProb="0x0000000000000060644014000000" />
            </noteRows>
        </instrumentClip>
    </sessionClips>
</song>"""

    child_xml = """<?xml version="1.0" encoding="UTF-8"?>
<song>
    <firmwareVersion>c1.3.0</firmwareVersion>
    <earliestCompatibleFirmware>4.1.0-alpha</earliestCompatibleFirmware>
    <timePerTimerTick>229</timePerTimerTick>
    <timerTickFraction>-1342177280</timerTickFraction>
    <rootNote>0</rootNote>
    <inputTickMagnitude>2</inputTickMagnitude>
    <swingAmount>0</swingAmount>
    <swingInterval>7</swingInterval>
    <sessionLayout>1</sessionLayout>
    <songParams>
        <reverbAmount>0x80000000</reverbAmount>
        <volume>0x00000000</volume>
        <pan>0x00000000</pan>
        <tempo>0x00002EE0</tempo>
    </songParams>
    <instruments>
        <sound>
            <presetName>EQ_SYNT</presetName>
            <presetFolder>SYNTHS</presetFolder>
            <polyphonic>poly</polyphonic>
            <mode>subtractive</mode>
            <colour>12</colour>
            <isMutedInArrangement>0</isMutedInArrangement>
            <clipInstances>0x000000000000018000000000</clipInstances>
            <osc1>
                <type>saw</type>
                <transpose>0</transpose>
                <cents>0</cents>
            </osc1>
        </sound>
    </instruments>
    <sections>
        <section>
            <id>0</id>
            <numRepeats>4</numRepeats>
        </section>
    </sections>
    <sessionClips>
        <instrumentClip>
            <instrumentPresetName>EQ_SYNT</instrumentPresetName>
            <instrumentPresetFolder>SYNTHS</instrumentPresetFolder>
            <isPlaying>1</isPlaying>
            <length>384</length>
            <section>0</section>
            <soundParams>
                <volume>0x4CCCCCA8</volume>
                <pan>0x00000000</pan>
            </soundParams>
            <noteRows>
                <noteRow>
                    <y>60</y>
                    <muted>0</muted>
                    <noteDataWithSplitProb>0x0000000000000060644014000000</noteDataWithSplitProb>
                </noteRow>
            </noteRows>
        </instrumentClip>
    </sessionClips>
</song>"""

    song_attr = parse_song_xml(attr_xml)
    song_child = parse_song_xml(child_xml)
    assert song_attr == song_child


# ---------------------------------------------------------------------------
# WS1.4: Tempo Math, Unsigned 32-Bit Mask, and Fixture BPM Gate
# ---------------------------------------------------------------------------


def test_ws14_tempo_mask_vs_unmasked_negative_fraction() -> None:
    """Verify `(hi << 32) | (frac & 0xFFFFFFFF)` vs unmasked sign-extension bug."""
    hi = 229
    frac = -1342177280  # 0xB0000000 as signed int32 (Multisample_Template_Full_Bar.XML:15)
    mag = 2

    bpm, ppq = calculate_bpm_and_ppq(hi, frac, mag)
    assert bpm == pytest.approx(120.0, abs=1e-6)
    assert ppq == 96

    # Without `& 0xFFFFFFFF`, `(hi << 32) | frac` in Python sign-extends negative `frac` over `hi`,
    # producing a negative tick time and negative BPM!
    unmasked_big = (hi << 32) | frac
    assert unmasked_big < 0
    unmasked_bpm = 110250.0 / ((unmasked_big / float(1 << 32)) * (1 << mag))
    assert unmasked_bpm < 0


SYNTHETIC_BPM_EXPECTATIONS: dict[str, tuple[float, int]] = {
    "01_notedata_20hex.xml": (120.00, 96),
    "02_notedata_lift_22hex.xml": (120.00, 96),
    "03_notedata_iterance_fill_26hex.xml": (120.00, 96),
    "04_notedata_splitprob_28hex.xml": (120.00, 96),
    "05_legacy_tracks_and_instances.xml": (128.00, 96),
    "06_attribute_vs_child_forms.xml": (120.00, 96),
    "07_iterance_and_row_lengths.xml": (120.00, 96),
    "08_kit_drumindex_and_choke.xml": (120.00, 96),
    "09_synth_multi_clip_params_and_mpe.xml": (120.00, 96),
    "10_audio_clip_and_arranger.xml": (120.00, 96),
}

REAL_BPM_EXPECTATIONS: dict[str, tuple[float, int]] = {
    "Multisample_Template_Full_Bar.XML": (120.00, 96),
    "Multisample_Template_Half_Bar.XML": (120.00, 96),
    "Multisample_Template_Quarter_Bar.XML": (120.00, 96),
    "Doot.XML": (120.00, 48),
    "Test 2.XML": (120.00, 48),
    "SONG001.XML": (96.00, 96),
    "SONG009.XML": (113.00, 96),
    "CAL_SONG.XML": (120.00, 96),
    "ULTIMATE_SONG.xml": (120.00, 96),
    "MODULATION_SONG.xml": (120.00, 96),
}


@pytest.mark.parametrize(("filename", "expected"), sorted(SYNTHETIC_BPM_EXPECTATIONS.items()))
def test_ws13_ws14_all_synthetic_fixtures_parse_and_match_bpm(
    filename: str,
    expected: tuple[float, int],
) -> None:
    """Verify every synthetic fixture (01-10) parses, matches BPM within ±0.01, and resolves all clips/instances."""
    expected_bpm, expected_ppq = expected
    song = parse_song_file(SYNTHETIC_DIR / filename)
    assert song.bpm == pytest.approx(expected_bpm, abs=0.01)
    assert song.ppq == expected_ppq
    if song.song_params_tempo_bpm is not None:
        assert song.bpm == pytest.approx(song.song_params_tempo_bpm, abs=0.01)

    # Every clip resolves to an output
    for clip in (*song.session_clips, *song.arrangement_only_clips):
        assert clip.output_index is not None
        assert 0 <= clip.output_index < len(song.outputs)

    # Every non-null clipInstance resolves to a clip of the same output
    for out in song.outputs:
        for inst in out.clip_instances:
            if inst.clip_index is not None:
                pool = song.arrangement_only_clips if inst.is_arrangement_only else song.session_clips
                assert 0 <= inst.clip_index < len(pool)
                assert pool[inst.clip_index].output_index == out.output_index


@pytest.mark.parametrize(("filename", "expected"), sorted(REAL_BPM_EXPECTATIONS.items()))
def test_ws13_ws14_all_real_fixtures_parse_and_match_bpm(
    filename: str,
    expected: tuple[float, int],
) -> None:
    """Verify all 10 real Deluge songs parse cleanly, match BPM within ±0.01, and satisfy output/instance invariants."""
    expected_bpm, expected_ppq = expected
    song = parse_song_file(REAL_DIR / filename)
    assert song.bpm == pytest.approx(expected_bpm, abs=0.01)
    assert song.ppq == expected_ppq
    if song.song_params_tempo_bpm is not None:
        assert song.bpm == pytest.approx(song.song_params_tempo_bpm, abs=0.01)

    assert len(song.outputs) > 0
    assert len(song.session_clips) > 0

    for clip in (*song.session_clips, *song.arrangement_only_clips):
        assert clip.output_index is not None, f"Unresolved clip {clip.name!r} in {filename}"
        assert 0 <= clip.output_index < len(song.outputs)

    for out in song.outputs:
        for inst in out.clip_instances:
            if inst.clip_index is not None:
                pool = song.arrangement_only_clips if inst.is_arrangement_only else song.session_clips
                assert 0 <= inst.clip_index < len(pool)
                assert pool[inst.clip_index].output_index == out.output_index


# ---------------------------------------------------------------------------
# WS1.3: Detailed Semantic Checks on Synthetic & Real Fixtures
# ---------------------------------------------------------------------------


def test_ws13_multisample_template_full_bar_active_clip_params_and_drums() -> None:
    """Verify Multisample_Template_Full_Bar.XML resolves active-clip params and all 128 drum sources."""
    song = parse_song_file(REAL_DIR / "Multisample_Template_Full_Bar.XML")
    assert song.bpm == pytest.approx(120.0, abs=0.01)
    assert any(n.code == "DUPLICATE_ATTRIBUTE" for n in song.notices)
    assert song.sidechain is not None and song.sidechain.attack == 327244
    assert song.audio_compressor is not None and song.audio_compressor.ratio == 1073741824

    # Both outputs (AUDIO1 and KIT1) have active clips and non-empty active_params from their clips
    assert len(song.outputs) == 2
    for out in song.outputs:
        assert out.active_clip_index is not None
        assert len(out.active_params) > 0, f"Output {out.name!r} has empty active_params"

    kit = song.outputs[1]
    assert isinstance(kit, KitOutput) and kit.name == "KIT1"
    assert len(kit.drums) == 128
    # Every drum in KIT1 gets non-empty active_params resolved from the active clip's <noteRow><soundParams>
    for drum in kit.drums:
        assert len(drum.active_params) > 0, f"Drum {drum.name!r} has empty active_params"
        assert len(drum.patch_cables) > 0


def test_ws13_fixture_05_legacy_aliases_and_arrangement_only_clips() -> None:
    """Verify 05_legacy_tracks_and_instances.xml (<tracks>, <arrangementOnlyClips>, trackInstances, <midi>)."""
    song = parse_song_file(SYNTHETIC_DIR / "05_legacy_tracks_and_instances.xml")
    assert len(song.outputs) == 2
    synth_out = song.outputs[0]
    midi_out = song.outputs[1]
    assert isinstance(synth_out, SoundOutput) and synth_out.name == "LEGACY_SYNT"
    assert isinstance(midi_out, MidiOutput) and midi_out.channel == 0

    # Active params fell back to <defaultParams> because legacy clips had no <soundParams>
    assert synth_out.active_params["volume"].current_value == 0x4CCCCCA8
    assert len(song.session_clips) == 2
    assert len(song.arrangement_only_clips) == 1

    # synth_out has 2 instances: session clip 0 at pos 0, arrangement-only clip 0 at pos 384 (0x180)
    assert len(synth_out.clip_instances) == 2
    assert synth_out.clip_instances[0].is_arrangement_only is False and synth_out.clip_instances[0].clip_index == 0
    assert synth_out.clip_instances[1].is_arrangement_only is True and synth_out.clip_instances[1].clip_index == 0


def test_ws13_fixture_08_kit_drum_index_choke_and_unassigned_row() -> None:
    """Verify 08_kit_drumindex_and_choke.xml (SampleDrum, choke flags, per-row soundParams, unassigned 65535)."""
    song = parse_song_file(SYNTHETIC_DIR / "08_kit_drumindex_and_choke.xml")
    assert len(song.outputs) == 1
    kit = song.outputs[0]
    assert isinstance(kit, KitOutput)
    assert len(kit.drums) == 4
    assert all(isinstance(d, SampleDrum) for d in kit.drums)
    assert [d.name for d in kit.drums] == ["KICK", "SNARE", "HAT_CL", "HAT_OP"]
    assert [d.choke for d in kit.drums] == [False, False, True, True]

    # Drum 2 and Drum 3 active_params come from Clip A's noteRows
    assert kit.drums[2].active_params["pan"].current_value == 0x10000000
    assert kit.drums[3].active_params["pan"].current_value == hex_to_int32("F0000000")

    # Clip B has drumIndex=1 and unassigned drumIndex=65535
    clip_b = song.session_clips[1]
    assert isinstance(clip_b, InstrumentClip)
    assert len(clip_b.note_rows) == 2
    assert clip_b.note_rows[0].drum_index == 1
    assert clip_b.note_rows[0].sound_params["volume"].current_value == 0x20000000
    assert clip_b.note_rows[1].drum_index is None
    assert clip_b.note_rows[1].raw_drum_index == 65535
    assert any(w.code == "UNASSIGNED_DRUM_INDEX" for w in song.warnings)


def test_ws13_fixture_09_multi_clip_params_arp_and_mpe() -> None:
    """Verify 09_synth_multi_clip_params_and_mpe.xml (active-clip param resolution + clip/row MPE)."""
    song = parse_song_file(SYNTHETIC_DIR / "09_synth_multi_clip_params_and_mpe.xml")
    synth = song.outputs[0]
    assert isinstance(synth, SoundOutput)

    # Active clip is Clip 0: volume=0x4CCCCCA8, lpfFrequency=0x60000000, arp mode="off", num_octaves=1
    assert synth.active_clip_index == 0
    assert synth.active_params["volume"].current_value == 0x4CCCCCA8
    assert synth.active_params["lpfFrequency"].current_value == 0x60000000
    assert synth.arpeggiator is not None
    assert synth.arpeggiator.mode == "off" and synth.arpeggiator.num_octaves == 1

    # Clip 0 and Clip 1 keep their own static soundParams and arpeggiator in the IR
    clip0 = song.session_clips[0]
    clip1 = song.session_clips[1]
    assert isinstance(clip0, InstrumentClip) and isinstance(clip1, InstrumentClip)
    assert clip1.sound_params["volume"].current_value == 0x20000000
    assert clip1.sound_params["lpfFrequency"].current_value == 0x10000000
    assert clip1.arpeggiator is not None
    assert clip1.arpeggiator.mode == "arp" and clip1.arpeggiator.num_octaves == 2

    # Clip-level and row-level MPE expressionData on Clip 0
    assert clip0.bend_range == 2 and clip0.bend_range_mpe == 48
    assert clip0.expression_data is not None
    assert len(clip0.expression_data.y_expression_points) == 2
    assert clip0.expression_data.y_expression_points[1].unipolar_7bit == 127

    row0 = clip0.note_rows[0]
    assert row0.expression_data is not None
    assert len(row0.expression_data.pitch_bend_points) == 2
    assert row0.expression_data.pitch_bend_points[1].bipolar_7bit == 16
    assert [p.unipolar_7bit for p in row0.expression_data.pressure_points] == [0, 96]


def test_ws13_bad_clip_instances_and_unresolved_clips_warn_without_crashing() -> None:
    """Verify out-of-range, mismatched-owner, and duplicate arrangement clipInstances are dropped with warnings."""
    xml = """<?xml version="1.0" encoding="UTF-8"?>
<song firmwareVersion="c1.3.0" timePerTimerTick="229" timerTickFraction="-1342177280" inputTickMagnitude="2">
    <songParams tempo="0x000032C8" />
    <instruments>
        <sound presetName="S1" presetFolder="SYNTHS"
               clipInstances="0x000000000000018000000009000001800000018000000001000003000000018080000000000004800000018080000000" />
        <sound presetName="S2" presetFolder="SYNTHS" />
        <kit presetName="K1" presetFolder="KITS">
            <soundSources>
                <midiOutput channel="9" note="36" />
                <gateOutput channel="2" />
                <sound name="SYN_DRUM" polyphonic="poly" mode="subtractive">
                    <osc1 type="saw" />
                </sound>
            </soundSources>
        </kit>
        <cvChannel channel="0" />
    </instruments>
    <sessionClips>
        <instrumentClip instrumentPresetName="S1" instrumentPresetFolder="SYNTHS" length="384" section="0">
            <soundParams volume="0x40000000" />
        </instrumentClip>
        <instrumentClip instrumentPresetName="S2" instrumentPresetFolder="SYNTHS" length="384" section="0">
            <soundParams volume="0x40000000" />
        </instrumentClip>
        <instrumentClip instrumentPresetName="NON_EXISTENT" instrumentPresetFolder="SYNTHS" length="384" section="0">
            <soundParams volume="0x40000000" />
        </instrumentClip>
    </sessionClips>
    <arrangementOnlyTracks>
        <instrumentClip instrumentPresetName="S1" instrumentPresetFolder="SYNTHS" length="384">
            <soundParams volume="0x40000000" />
        </instrumentClip>
    </arrangementOnlyTracks>
</song>"""
    song = parse_song_xml(xml)
    warning_codes = {w.code for w in song.warnings}
    assert "TEMPO_MISMATCH" in warning_codes
    assert "BAD_CLIP_INSTANCE_INDEX" in warning_codes
    assert "CLIP_INSTANCE_OUTPUT_MISMATCH" in warning_codes
    assert "DUPLICATE_ARRANGEMENT_CLIP_INSTANCE" in warning_codes
    assert "UNRESOLVED_CLIP_OUTPUT" in warning_codes

    # Only the first reference to arrangement-only clip 0 on S1 survived
    s1 = song.outputs[0]
    assert len(s1.clip_instances) == 1
    assert s1.clip_instances[0].is_arrangement_only is True
    assert s1.clip_instances[0].clip_index == 0

    # Verify MidiDrum, GateDrum, SynthDrum, and CvOutput types
    kit = song.outputs[2]
    assert isinstance(kit, KitOutput)
    assert isinstance(kit.drums[0], MidiDrum) and kit.drums[0].channel == 9 and kit.drums[0].note == 36
    assert isinstance(kit.drums[1], GateDrum) and kit.drums[1].channel == 2
    assert isinstance(kit.drums[2], SynthDrum) and kit.drums[2].name == "SYN_DRUM"
    assert isinstance(song.outputs[3], CvOutput) and song.outputs[3].channel == 0
    assert isinstance(song.session_clips[0], InstrumentClip)
    assert calculate_bpm(229, -1342177280, 2) == pytest.approx(120.0)

    # Verify AudioOutput and AudioClip from fixture 10
    song10 = parse_song_file(SYNTHETIC_DIR / "10_audio_clip_and_arranger.xml")
    assert isinstance(song10.outputs[0], AudioOutput)
    assert isinstance(song10.session_clips[0], AudioClip)
    assert song10.session_clips[0].file_path == "SAMPLES/AUDIO/loop1.wav"
    assert replace(song10.sections[0], num_repeats=8).num_repeats == 8
    assert iterance_from_legacy_probability_byte(99) == DEFAULT_ITERANCE
    assert iterance_from_legacy_preset_index(99) == DEFAULT_ITERANCE
