"""WS0, WS1, and WS2 tests for `.vstpreset` codec, XML normalization, DelugeSynth VST3 export, reader, and report."""

from __future__ import annotations

from pathlib import Path
import os
import re
import subprocess
import struct
import sys
import xml.etree.ElementTree as ET
import zipfile

import pytest
from xmlschema import XMLSchemaValidationError

from deluge2daw.dawproject import (
    DELUGE_SYNTH_COMPONENT_CID,
    DELUGE_SYNTH_NAME,
    DELUGE_SYNTH_VENDOR,
    DELUGE_SYNTH_VERSION,
    VSTPRESET_HEADER_SIZE,
    VSTPRESET_MAGIC,
    VSTPRESET_VERSION,
    VstPreset,
    assert_song_plan_roundtrip,
    build_dawproject_bytes,
    build_project_xml,
    build_vstpreset_bytes,
    package_dawproject_bytes,
    parse_vstpreset_bytes,
    read_dawproject,
    validate_dawproject_zip,
    validate_project_xml,
    write_dawproject,
)
from deluge2daw.deluge import (
    DelaySpec,
    DelugeSong,
    InstrumentClip,
    LfoSpec,
    OscSpec,
    ParamCurve,
    SoundOutput,
    UnisonSpec,
    build_deluge_vst_state_xml,
    normalize_sound_xml_for_vst,
    parse_song_file,
    parse_song_xml,
)
from deluge2daw.report import categorize_notice, render_conversion_report
from deluge2daw.semantics import (
    VALID_SYNTH_PLUGINS,
    ConversionNotice,
    NoteClipPlan,
    PluginStateAssetPlan,
    SemanticPolicy,
    build_song_plan,
)

FIXTURES_DIR = Path(__file__).resolve().parent / "fixtures"
SYNTHETIC_DIR = FIXTURES_DIR / "synthetic"
REAL_DIR = FIXTURES_DIR / "real"
SD_ROOT_DIR = FIXTURES_DIR / "sd_root"

SYNTHETIC_FIXTURES = sorted(SYNTHETIC_DIR.glob("*.xml"))
REAL_FIXTURES = sorted(REAL_DIR.glob("*.[xX][mM][lL]"))

_SONG_ONLY_ATTRS = frozenset(
    {
        "clipInstances",
        "trackInstances",
        "colour",
        "isMutedInArrangement",
        "isSoloingInArrangement",
        "isArmedForRecording",
        "activeModFunction",
        "defaultVelocity",
        "presetName",
        "presetFolder",
        "presetSlot",
        "presetSubSlot",
    }
)
_HEX_OVER_10_RE = re.compile(r"^0[xX][0-9A-Fa-f]{9,}$")


def _find_active_clip(song: DelugeSong, out: SoundOutput) -> InstrumentClip | None:
    if out.active_clip_index is None:
        return None
    pool = song.arrangement_only_clips if out.active_clip_is_arrangement_only else song.session_clips
    for clip in pool:
        if (
            isinstance(clip, InstrumentClip)
            and clip.clip_index == out.active_clip_index
            and clip.output_index == out.output_index
        ):
            return clip
    return None


def _clip_uses_mpe(song: DelugeSong, out: SoundOutput) -> bool:
    for clip in (*song.session_clips, *song.arrangement_only_clips):
        if not isinstance(clip, InstrumentClip) or clip.output_index != out.output_index:
            continue
        for row in clip.note_rows:
            expr = row.expression_data
            if expr is not None and (
                expr.pitch_bend_points or expr.y_expression_points or expr.pressure_points
            ):
                return True
    return False


# ---------------------------------------------------------------------------
# Submodule clean-import isolation (no circular imports)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "module_name",
    [
        "deluge2daw.semantics",
        "deluge2daw.dawproject",
        "deluge2daw.deluge",
        "deluge2daw.cli",
    ],
)
def test_ws7_clean_submodule_import_in_fresh_subprocess(module_name: str) -> None:
    """Each public subpackage/module imports cleanly in isolation without circular import errors."""
    proc = subprocess.run(
        [sys.executable, "-c", f"import {module_name}"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, (
        f"Failed to import {module_name} independently:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    )


# ---------------------------------------------------------------------------
# `.vstpreset` binary codec tests (positive + negative)
# ---------------------------------------------------------------------------


def test_ws7_vstpreset_binary_layout_and_roundtrip() -> None:
    """Verify exact 48-byte LE header, Comp chunk offset/size, List footer, and round-trip."""
    assert DELUGE_SYNTH_NAME == "DelugeSynth"
    assert DELUGE_SYNTH_VENDOR == "DelugeVST"
    assert DELUGE_SYNTH_VERSION == "0.1.0"
    assert DELUGE_SYNTH_COMPONENT_CID == "ABCDEF019182FAEB446C7567446C7379"
    assert VSTPRESET_MAGIC == b"VST3"
    assert VSTPRESET_VERSION == 1
    assert VSTPRESET_HEADER_SIZE == 48

    comp_payload = b'<?xml version="1.0" encoding="UTF-8"?>\n<delugeVstState version="1"/>\n'
    n = len(comp_payload)
    preset_bytes = build_vstpreset_bytes(DELUGE_SYNTH_COMPONENT_CID.lower(), comp_payload)

    assert len(preset_bytes) == 76 + n
    assert preset_bytes[0:4] == b"VST3"
    assert struct.unpack_from("<i", preset_bytes, 4)[0] == 1
    assert preset_bytes[8:40] == DELUGE_SYNTH_COMPONENT_CID.encode("ascii")
    assert struct.unpack_from("<q", preset_bytes, 40)[0] == 48 + n
    assert preset_bytes[48 : 48 + n] == comp_payload

    list_off = 48 + n
    assert preset_bytes[list_off : list_off + 4] == b"List"
    assert struct.unpack_from("<i", preset_bytes, list_off + 4)[0] == 1
    assert preset_bytes[list_off + 8 : list_off + 12] == b"Comp"
    assert struct.unpack_from("<q", preset_bytes, list_off + 12)[0] == 48
    assert struct.unpack_from("<q", preset_bytes, list_off + 20)[0] == n

    parsed = parse_vstpreset_bytes(preset_bytes)
    assert isinstance(parsed, VstPreset)
    assert parsed.version == 1
    assert parsed.class_id == DELUGE_SYNTH_COMPONENT_CID
    assert parsed.chunks == {"Comp": comp_payload}


def test_ws7_vstpreset_with_optional_cont_and_info_chunks() -> None:
    """Verify optional Cont and Info chunks preserve order, bounds, and round-trip."""
    comp = b"<state/>"
    cont = b"\x01\x02\x03"
    info = b"<MetaInfo/>"
    raw = build_vstpreset_bytes(
        DELUGE_SYNTH_COMPONENT_CID,
        comp,
        controller_state=cont,
        meta_info=info,
    )
    parsed = parse_vstpreset_bytes(raw)
    assert list(parsed.chunks.keys()) == ["Comp", "Cont", "Info"]
    assert parsed.chunks["Comp"] == comp
    assert parsed.chunks["Cont"] == cont
    assert parsed.chunks["Info"] == info


@pytest.mark.parametrize(
    "bad_cid",
    [
        "",
        "ABCDEF",
        "ABCDEF019182FAEB446C7567446C737",
        "ABCDEF019182FAEB446C7567446C737900",
        "ZZZZEF019182FAEB446C7567446C7379",
        "ABCDEF01-9182-FAEB-446C-7567446C7379",
    ],
)
def test_ws7_vstpreset_rejects_invalid_class_id(bad_cid: str) -> None:
    with pytest.raises(ValueError):
        build_vstpreset_bytes(bad_cid, b"<delugeVstState/>")


def test_ws7_vstpreset_parse_rejects_corrupt_and_out_of_bounds_inputs() -> None:
    valid = build_vstpreset_bytes(DELUGE_SYNTH_COMPONENT_CID, b"hello")

    # Truncated header
    with pytest.raises(ValueError):
        parse_vstpreset_bytes(valid[:20])

    # Bad magic
    with pytest.raises(ValueError):
        parse_vstpreset_bytes(b"NOPE" + valid[4:])

    # Bad version
    bad_ver = valid[:4] + struct.pack("<i", 2) + valid[8:]
    with pytest.raises(ValueError):
        parse_vstpreset_bytes(bad_ver)

    # Non-hex CID in header
    bad_hdr_cid = valid[:8] + b"G" * 32 + valid[40:]
    with pytest.raises(ValueError):
        parse_vstpreset_bytes(bad_hdr_cid)

    # Out-of-bounds list_offset
    bad_list_off = valid[:40] + struct.pack("<q", len(valid) + 10) + valid[48:]
    with pytest.raises(ValueError):
        parse_vstpreset_bytes(bad_list_off)

    # Truncated chunk list tail
    with pytest.raises(ValueError):
        parse_vstpreset_bytes(valid[:-4])

    # Corrupt chunk offset (< 48) and out-of-bounds chunk size (> list_offset)
    list_off = struct.unpack_from("<q", valid, 40)[0]
    bad_chunk_off = bytearray(valid)
    struct.pack_into("<q", bad_chunk_off, list_off + 12, 16)
    with pytest.raises(ValueError):
        parse_vstpreset_bytes(bytes(bad_chunk_off))

    bad_chunk_sz = bytearray(valid)
    struct.pack_into("<q", bad_chunk_sz, list_off + 20, 9999)
    with pytest.raises(ValueError):
        parse_vstpreset_bytes(bytes(bad_chunk_sz))

    # Zero entry count
    zero_entries = bytearray(valid)
    struct.pack_into("<i", zero_entries, list_off + 4, 0)
    with pytest.raises(ValueError):
        parse_vstpreset_bytes(bytes(zero_entries))

    # Duplicate chunk ID
    two_chunks = build_vstpreset_bytes(DELUGE_SYNTH_COMPONENT_CID, b"hello", controller_state=b"ab")
    two_list_off = struct.unpack_from("<q", two_chunks, 40)[0]
    dup_chunk = bytearray(two_chunks)
    dup_chunk[two_list_off + 8 + 20 : two_list_off + 8 + 24] = b"Comp"
    with pytest.raises(ValueError, match="Duplicate chunk ID"):
        parse_vstpreset_bytes(bytes(dup_chunk))


# ---------------------------------------------------------------------------
# Deluge `<sound>` XML normalization tests (Q1-Q9 + all 20 fixtures)
# ---------------------------------------------------------------------------


def test_ws7_sound_xml_synthesizes_fallback_when_raw_xml_empty() -> None:
    """When SoundOutput.raw_sound_xml is empty, synthesize a valid <sound> XML."""
    out = SoundOutput(
        output_index=0,
        name="Synthetic Bass",
        preset_name="Synthetic Bass",
        osc1=OscSpec(index=1, osc_type="saw", transpose=-12),
        osc2=OscSpec(index=2, osc_type="square", oscillator_sync=True),
        lfo1=LfoSpec(index=1, lfo_type="sine", sync_level=0),
        unison=UnisonSpec(num=2, detune=12, spread=4),
        delay=DelaySpec(ping_pong=True, analog=False, sync_level=6),
        default_params={"volume": ParamCurve("volume", 0x30000000)},
    )
    xml_text = build_deluge_vst_state_xml(out)
    root = ET.fromstring(xml_text)
    assert root.tag == "delugeVstState"
    assert root.attrib["version"] == "1"
    assert root.attrib["patchName"] == "Synthetic Bass"

    vst_el = root.find("vstSettings")
    assert vst_el is not None
    assert vst_el.attrib["mpe"] == "0"
    assert vst_el.attrib["reverbModel"] == "1"
    assert vst_el.attrib["reverbRoom"] == "0.6"

    sound_el = root.find("sound")
    assert sound_el is not None
    assert sound_el.attrib["firmwareVersion"] == "c1.3.0"
    assert sound_el.attrib["earliestCompatibleFirmware"] == "4.1.0"
    osc2_el = sound_el.find("osc2")
    assert osc2_el is not None
    assert osc2_el.attrib["oscillatorSync"] == "1"

    dp_el = sound_el.find("defaultParams")
    assert dp_el is not None
    assert dp_el.attrib["volume"] == "0x30000000"
    assert dp_el.attrib["lpfFrequency"] == "0x7FFFFFFF"
    assert dp_el.find("envelope1") is not None


def test_ws7_sound_xml_handles_synth_tag_nested_params_eq_auto_tails_and_arp() -> None:
    """Verify Q1-Q9 normalization on legacy <synth>, <eq>, <lpf>/<hpf>/<delay>, automation tails, and arp."""
    song_xml = """<?xml version="1.0" encoding="UTF-8"?>
<song firmwareVersion="c1.3.0" earliestCompatibleFirmware="c9.9.0" timePerTimerTick="229" timerTickFraction="-1342177280" inputTickMagnitude="2">
    <reverb roomSize="2147483647" dampening="0" width="1073741824" hpf="214748364" lpf="2147483647" model="2" />
    <instruments>
        <synth presetName="Legacy Synth" presetFolder="SYNTHS" clipInstances="0x000000000000018000000000"
               colour="12" isMutedInArrangement="1" activeModFunction="2">
            <osc1 type="saw" />
            <arpeggiator mode="up" arpMode="up" numOctaves="2" />
            <defaultParams volume="0x40000000" bassFreq="0xC0000000">
                <lpfFrequency>0x20000000</lpfFrequency>
                <eq bass="0x10000000" trebleFreq="0x30000000" />
                <envelope1 attack="0x81111111" decay="0x92222222" sustain="0x63333333" release="0x84444444" />
            </defaultParams>
            <midiKnobs></midiKnobs>
        </synth>
    </instruments>
    <sessionClips>
        <instrumentClip instrumentPresetName="Legacy Synth" instrumentPresetFolder="SYNTHS" length="384" section="0">
            <arpeggiator mode="down" arpMode="down" numOctaves="3" />
            <soundParams
                lpfFrequency="0x55555555000000004000000000000060"
                treble="0x20000000">
                <hpf frequency="0x900000000000000080000000" resonance="0x80000000" />
                <delay rate="0x12345678" feedback="0x80000000" />
                <envelope2><attack>0x8000000000000000</attack></envelope2>
            </soundParams>
            <noteRows>
                <noteRow y="60" noteDataWithSplitProb="0x0000000000000060644014000000">
                    <expressionData pitchBend="0x0000000000000000800000002000000080000080" />
                </noteRow>
            </noteRows>
        </instrumentClip>
    </sessionClips>
</song>"""
    song = parse_song_xml(song_xml)
    out = song.outputs[0]
    assert isinstance(out, SoundOutput)
    active_clip = _find_active_clip(song, out)
    assert active_clip is not None

    state_xml = build_deluge_vst_state_xml(
        out,
        song=song,
        active_clip=active_clip,
        mpe_enabled=_clip_uses_mpe(song, out),
    )
    state = ET.fromstring(state_xml)
    assert state.attrib["patchName"] == "Legacy Synth"

    vst = state.find("vstSettings")
    assert vst is not None
    assert vst.attrib["mpe"] == "1"
    assert vst.attrib["reverbModel"] == "2"
    assert vst.attrib["reverbRoom"] == "1"
    assert vst.attrib["reverbDamp"] == "0"
    assert float(vst.attrib["reverbWidth"]) == pytest.approx(0.5, abs=1e-5)

    sound = state.find("sound")
    assert sound is not None
    assert state.find("synth") is None
    for attr in _SONG_ONLY_ATTRS:
        assert attr not in sound.attrib
    assert sound.attrib["firmwareVersion"] == "c1.3.0"
    # c9.9.0 is incompatible with deluge-vst c1.3.0 ceiling, so fallback "4.1.0" is selected
    assert sound.attrib["earliestCompatibleFirmware"] == "4.1.0"

    # Active clip arpeggiator replaces sound default arpeggiator
    arps = sound.findall("arpeggiator")
    assert len(arps) == 1
    assert arps[0].attrib["arpMode"] == "down"
    assert arps[0].attrib["numOctaves"] == "3"

    dp = sound.find("defaultParams")
    assert dp is not None
    # Active clip overrides lpfFrequency (with automation tail stripped) & removes conflicting child tag
    assert dp.attrib["lpfFrequency"] == "0x55555555"
    assert dp.find("lpfFrequency") is None
    assert dp.attrib["volume"] == "0x40000000"
    assert dp.attrib["hpfFrequency"] == "0x90000000"
    assert dp.attrib["hpfResonance"] == "0x80000000"
    assert dp.attrib["delayRate"] == "0x12345678"
    assert dp.attrib["delayFeedback"] == "0x80000000"
    assert dp.find("lpf") is None and dp.find("hpf") is None and dp.find("delay") is None

    # EQ folded into canonical <equalizer>
    assert dp.find("eq") is None
    eq = dp.find("equalizer")
    assert eq is not None
    assert eq.attrib["bass"] == "0x10000000"
    assert eq.attrib["treble"] == "0x20000000"
    assert eq.attrib["bassFrequency"] == "0xC0000000"
    assert eq.attrib["trebleFrequency"] == "0x30000000"

    # Existing envelope1 preserved (not overwritten by defaults!)
    env1 = dp.find("envelope1")
    assert env1 is not None
    assert env1.attrib["attack"] == "0x81111111"
    assert env1.attrib["sustain"] == "0x63333333"

    # Envelope2 child tag normalized and automation tail stripped
    env2 = dp.find("envelope2")
    assert env2 is not None
    assert env2.attrib["attack"] == "0x80000000"

    # Empty <midiKnobs /> stripped (prevents MemoryXMLDeserializer depth failure at tail of <sound>)
    assert sound.find("midiKnobs") is None


def test_ws7_sound_xml_preserves_structured_children_and_top_level_patch_cables() -> None:
    """Verify structured children in defaultParams/soundParams, top-level <patchCables>, and legacy <soundParams>."""
    raw_sound = """<sound presetName="Structured" mode="subtractive" polyphonic="poly">
        <osc1 type="saw" />
        <soundParams volume="0x4000000000000000">
            <stutterRate><customSub val="0x1111111100000000">0x2222222200000000</customSub></stutterRate>
        </soundParams>
        <patchCables>
            <patchCable source="lfo1" destination="volume" amount="0x3333333300000000" />
            <patchCable source="velocity" destination="lpfFrequency">
                <amount>0x4444444400000000</amount>
                <depthControlledBy>
                    <patchCable source="aftertouch" destination="amount" amount="0x5555555500000000" />
                </depthControlledBy>
            </patchCable>
        </patchCables>
    </sound>"""
    out = SoundOutput(output_index=0, name="Structured", preset_name="Structured", raw_sound_xml=raw_sound)
    clip = InstrumentClip(
        clip_index=0,
        output_index=0,
        raw_sound_params_xml="""<soundParams>
            <modFXDepth><nested attr="0x6666666600000000">0x7777777700000000</nested></modFXDepth>
        </soundParams>""",
    )
    sound_el = normalize_sound_xml_for_vst(out, active_clip=clip)
    assert sound_el.find("soundParams") is None

    dp = sound_el.find("defaultParams")
    assert dp is not None
    assert dp.attrib["volume"] == "0x40000000"

    stutter = dp.find("stutterRate/customSub")
    assert stutter is not None
    assert stutter.attrib["val"] == "0x11111111"
    assert stutter.text == "0x22222222"

    mod_fx = dp.find("modFXDepth/nested")
    assert mod_fx is not None
    assert mod_fx.attrib["attr"] == "0x66666666"
    assert mod_fx.text == "0x77777777"

    cables = sound_el.findall("patchCables/patchCable")
    assert len(cables) == 2
    assert cables[0].attrib["amount"] == "0x33333333"
    amt_el = cables[1].find("amount")
    assert amt_el is not None and amt_el.text == "0x44444444"
    depth_cable = cables[1].find("depthControlledBy/patchCable")
    assert depth_cable is not None and depth_cable.attrib["amount"] == "0x55555555"


def test_ws7_pre_v2_embedded_sound_in_instrument_clip_captures_raw_xml() -> None:
    """Pre-V2.0 <instrumentClip><sound> populates SoundOutput.raw_sound_xml and normalizes cleanly."""
    xml = """<?xml version="1.0" encoding="UTF-8"?>
<song firmwareVersion="1.4.0" timePerTimerTick="229" timerTickFraction="-1342177280" inputTickMagnitude="2">
    <tracks>
        <instrumentClip length="384" section="0">
            <sound presetName="OldPatch" polyphonic="poly" mode="subtractive">
                <osc1 type="square" />
                <defaultParams volume="0x38000000" />
            </sound>
            <noteRows>
                <noteRow y="60" noteData="0x00000000000000606414" />
            </noteRows>
        </instrumentClip>
    </tracks>
</song>"""
    song = parse_song_xml(xml)
    sound_outs = [o for o in song.outputs if isinstance(o, SoundOutput)]
    assert len(sound_outs) == 1
    assert sound_outs[0].raw_sound_xml != ""
    sound_el = normalize_sound_xml_for_vst(sound_outs[0], song=song)
    assert sound_el.attrib["firmwareVersion"] == "1.4.0"
    dp_el = sound_el.find("defaultParams")
    assert dp_el is not None
    assert dp_el.attrib["volume"] == "0x38000000"
    assert dp_el.find("envelope1") is not None


@pytest.mark.parametrize("fixture_path", SYNTHETIC_FIXTURES, ids=lambda p: p.name)
def test_ws7_all_synthetic_fixtures_normalize_sound_outputs(fixture_path: Path) -> None:
    """Every SoundOutput in all 10 synthetic fixtures produces valid <delugeVstState> XML."""
    song = parse_song_file(fixture_path)
    sound_outputs = [o for o in song.outputs if isinstance(o, SoundOutput)]
    for out in sound_outputs:
        assert out.raw_sound_xml.strip() != ""
        active_clip = _find_active_clip(song, out)
        state_xml = build_deluge_vst_state_xml(
            out,
            song=song,
            active_clip=active_clip,
            mpe_enabled=_clip_uses_mpe(song, out),
        )
        root = ET.fromstring(state_xml)
        assert root.tag == "delugeVstState"
        sound_el = root.find("sound")
        assert sound_el is not None
        assert "firmwareVersion" in sound_el.attrib
        for attr in _SONG_ONLY_ATTRS:
            assert attr not in sound_el.attrib
        dp_el = sound_el.find("defaultParams")
        assert dp_el is not None
        assert dp_el.find("envelope1") is not None
        for k, v in dp_el.attrib.items():
            assert not _HEX_OVER_10_RE.match(v), f"Unstripped hex tail on {k}={v!r}"


@pytest.mark.parametrize("fixture_path", REAL_FIXTURES, ids=lambda p: p.name)
def test_ws7_all_real_fixtures_normalize_sound_outputs(fixture_path: Path) -> None:
    """Every SoundOutput in all 10 real fixtures produces valid <delugeVstState> XML without tails."""
    song = parse_song_file(fixture_path)
    sound_outputs = [o for o in song.outputs if isinstance(o, SoundOutput)]
    for out in sound_outputs:
        assert out.raw_sound_xml.strip() != ""
        active_clip = _find_active_clip(song, out)
        state_xml = build_deluge_vst_state_xml(
            out,
            song=song,
            active_clip=active_clip,
            mpe_enabled=_clip_uses_mpe(song, out),
        )
        root = ET.fromstring(state_xml)
        assert root.tag == "delugeVstState"
        assert root.find("vstSettings") is not None
        sound_el = root.find("sound")
        assert sound_el is not None
        assert "firmwareVersion" in sound_el.attrib
        for attr in _SONG_ONLY_ATTRS:
            assert attr not in sound_el.attrib
        dp_el = sound_el.find("defaultParams")
        assert dp_el is not None
        assert dp_el.find("envelope1") is not None
        for elem in dp_el.iter():
            for k, v in elem.attrib.items():
                assert not _HEX_OVER_10_RE.match(v), f"Unstripped hex tail in {elem.tag}.{k}={v!r}"
            if elem.text:
                assert not _HEX_OVER_10_RE.match(elem.text.strip()), (
                    f"Unstripped hex tail in <{elem.tag}> text={elem.text!r}"
                )

        # Verify the generated XML also packs cleanly into .vstpreset bytes and round-trips
        preset = build_vstpreset_bytes(DELUGE_SYNTH_COMPONENT_CID, state_xml.encode("utf-8"))
        parsed = parse_vstpreset_bytes(preset)
        assert parsed.chunks["Comp"].decode("utf-8") == state_xml


# ---------------------------------------------------------------------------
# WS1: Semantic Transformation, Double-FX Avoidance & SongPlan Integration
# ---------------------------------------------------------------------------


def test_ws7_policy_synth_plugin_validation() -> None:
    assert VALID_SYNTH_PLUGINS == ("deluge-vst", "none")
    default_pol = SemanticPolicy()
    assert default_pol.synth_plugin == "deluge-vst"
    assert SemanticPolicy(synth_plugin="none").synth_plugin == "none"
    with pytest.raises(ValueError):
        SemanticPolicy(synth_plugin="invalid-plugin")
    with pytest.raises(ValueError):
        build_song_plan(DelugeSong(), synth_plugin="invalid-plugin")


def test_ws7_ws1_deluge_vst_double_fx_avoidance_and_plugin_state() -> None:
    """Verify SoundOutput in deluge-vst mode emits VST3 DevicePlan, PluginStateAssetPlan, and avoids double-FX."""
    xml = """<?xml version="1.0" encoding="UTF-8"?>
<song firmwareVersion="c1.3.0" timePerTimerTick="229" timerTickFraction="-1342177280" inputTickMagnitude="2">
    <instruments>
        <sound presetName="FX_SYNTH" presetFolder="SYNTHS" sideChainSend="1073741824"
               clipInstances="0x000000000000018000000000">
            <osc1 type="saw" transpose="0" cents="0" />
            <audioCompressor attack="0x20000000" release="0x10000000" thresh="0x40000000" ratio="0x30000000" />
        </sound>
    </instruments>
    <sections><section id="0" numRepeats="1" /></sections>
    <sessionClips>
        <instrumentClip instrumentPresetName="FX_SYNTH" instrumentPresetFolder="SYNTHS" isPlaying="1" length="384" section="0">
            <soundParams
                volume="0x20000000"
                pan="0x40000000"
                bass="0x20000000"
                lpfFrequency="0x20000000"
                reverbAmount="0x40000000"
                delayFeedback="0x30000000" />
            <noteRows>
                <noteRow y="60" muted="0" noteDataWithSplitProb="0x0000000000000060644014000000" />
            </noteRows>
        </instrumentClip>
    </sessionClips>
</song>"""
    song = parse_song_xml(xml)
    plan = build_song_plan(song)

    assert plan.synth_plugin == "deluge-vst"
    assert len(plan.tracks) == 1
    trk = plan.tracks[0]
    assert trk.volume_linear == 1.0
    assert trk.pan_norm == 0.0
    assert trk.has_reverb_send is False
    assert trk.reverb_send_linear == 0.0
    assert trk.has_delay_send is False
    assert trk.delay_send_linear == 0.0
    assert plan.return_tracks == ()

    assert len(trk.devices) == 1
    dev = trk.devices[0]
    assert dev.device_id == "t0_synth"
    assert dev.device_type == "vst3"
    assert dev.device_name == DELUGE_SYNTH_NAME
    assert dev.device_role == "instrument"
    assert dev.enabled is True
    assert dev.params["device_id"] == DELUGE_SYNTH_COMPONENT_CID
    assert dev.params["device_vendor"] == DELUGE_SYNTH_VENDOR
    assert dev.params["plugin_version"] == DELUGE_SYNTH_VERSION
    assert dev.params["state_path"] == "plugins/t0_synth.vstpreset"

    assert len(plan.plugin_states) == 1
    ps = plan.plugin_states[0]
    assert isinstance(ps, PluginStateAssetPlan)
    assert ps.device_id == "t0_synth"
    assert ps.track_id == "t0"
    assert ps.archive_path == "plugins/t0_synth.vstpreset"
    assert ps.class_id == DELUGE_SYNTH_COMPONENT_CID
    parsed_preset = parse_vstpreset_bytes(ps.preset_bytes)
    assert parsed_preset.chunks["Comp"].decode("utf-8") == ps.state_xml

    codes = {n.code for n in plan.notices}
    assert "SILENT_SYNTH_TRACK" not in codes
    assert "DELUGE_VST_SYNTH_MAPPED" in codes
    assert "SIDECHAIN_ROUTING_UNSUPPORTED" in codes

    # Notice levels must all be "notice" so --strict succeeds
    for n in plan.notices:
        if n.code in ("DELUGE_VST_SYNTH_MAPPED", "SIDECHAIN_ROUTING_UNSUPPORTED"):
            assert n.level == "notice"


def test_ws7_ws1_sample_osc_notice() -> None:
    """Verify DELUGE_VST_SAMPLE_OSC_UNSUPPORTED notice is emitted for sample/wavetable oscillators."""
    xml = """<?xml version="1.0" encoding="UTF-8"?>
<song firmwareVersion="c1.3.0" timePerTimerTick="229" timerTickFraction="-1342177280" inputTickMagnitude="2">
    <instruments>
        <sound presetName="SMP_SYNTH" presetFolder="SYNTHS" clipInstances="0x000000000000018000000000">
            <osc1 type="sample" fileName="SAMPLES/missing_piano.wav" />
            <osc2 type="wavetable" fileName="SAMPLES/wt.wav" />
        </sound>
    </instruments>
    <sections><section id="0" numRepeats="1" /></sections>
    <sessionClips>
        <instrumentClip instrumentPresetName="SMP_SYNTH" instrumentPresetFolder="SYNTHS" isPlaying="1" length="384" section="0">
            <soundParams volume="0x4CCCCCA8" />
            <noteRows>
                <noteRow y="60" muted="0" noteDataWithSplitProb="0x0000000000000060644014000000" />
            </noteRows>
        </instrumentClip>
    </sessionClips>
</song>"""
    song = parse_song_xml(xml)
    plan = build_song_plan(song)
    sample_notices = [n for n in plan.notices if n.code == "DELUGE_VST_SAMPLE_OSC_UNSUPPORTED"]
    assert len(sample_notices) == 1
    assert sample_notices[0].level == "notice"
    assert sample_notices[0].context == "t0"
    assert len(plan.plugin_states) == 1


def test_ws7_ws1_modulation_song_deluge_vst_and_kit_comp_untouched() -> None:
    """MODULATION_SONG.xml: t0/t1 get DelugeSynth VST3 & no EQ/returns, while t2 Synth Kit keeps Compressor under fx_plugin='native'."""
    song = parse_song_file(REAL_DIR / "MODULATION_SONG.xml")
    plan = build_song_plan(song, title="MODULATION_SONG", fx_plugin="native")

    assert plan.synth_plugin == "deluge-vst"
    assert len(plan.tracks) == 3
    t0, t1, t2 = plan.tracks

    # t0 (Wobble Bass) and t1 (Laser Lead): DelugeSynth VST3 only, no EQ/Comp/sends
    for trk in (t0, t1):
        assert [d.device_type for d in trk.devices] == ["vst3"]
        assert trk.volume_linear == 1.0
        assert trk.pan_norm == 0.0
        assert trk.has_reverb_send is False
        assert trk.has_delay_send is False

    assert plan.return_tracks == ()
    assert [ps.track_id for ps in plan.plugin_states] == ["t0", "t1"]

    # t2 (Synth Kit): still gets its Compressor untouched
    assert any(d.device_type == "compressor" for d in t2.devices)
    assert any(n.code == "SIDECHAIN_ROUTING_UNSUPPORTED" for n in plan.notices)
    assert not any(n.code == "SILENT_SYNTH_TRACK" for n in plan.notices)


def test_ws7_ws1_fixture_09_mpe_preserved_and_vst3_param_diffs_bound() -> None:
    """Fixture 09 in deluge-vst mode: mpe=1, MPE & clip expression kept, 4 synth diffs bound to VST3 params."""
    song = parse_song_file(SYNTHETIC_DIR / "09_synth_multi_clip_params_and_mpe.xml")
    plan = build_song_plan(song)

    assert len(plan.plugin_states) == 1
    state_root = ET.fromstring(plan.plugin_states[0].state_xml)
    vst_el = state_root.find("vstSettings")
    assert vst_el is not None
    assert vst_el.attrib["mpe"] == "1"

    t0 = plan.tracks[0]
    assert [d.device_type for d in t0.devices] == ["vst3"]
    assert [p.apvts_id for p in t0.devices[0].vst3_parameters] == [
        "lpf_freq",
        "lpf_res",
        "pan",
        "volume",
    ]
    assert [e.param_name for e in t0.envelopes] == [
        "vst3:lpf_freq",
        "vst3:lpf_res",
        "vst3:pan",
        "vst3:volume",
    ]
    assert all(e.target_kind == "vst3_param" and e.unit == "normalized" for e in t0.envelopes)

    clip0, clip1 = t0.session_clips
    assert isinstance(clip0, NoteClipPlan) and isinstance(clip1, NoteClipPlan)

    # Clip expression (pitch_bend, cc1, channel_pressure) and per-note MPE preserved
    env_kinds = {e.target_kind for e in clip0.envelopes}
    assert {"pitch_bend", "cc1", "channel_pressure"} <= env_kinds
    assert len(clip0.notes[0].pitch_bend_points) == 2
    assert len(clip0.notes[0].timbre_points) == 2
    assert len(clip0.notes[0].pressure_points) == 2

    # Static diff envelopes use target_kind="vst3_param" + is_static_override=True, and 0 unmapped notices
    assert all(e.target_kind == "vst3_param" and e.is_static_override for e in clip1.envelopes)
    assert not any(n.code == "DELUGE_VST_AUTOMATION_UNMAPPED" for n in plan.notices)
    assert not any(n.code == "UNMAPPED_AUTOMATION_PARAM" for n in plan.notices)


def test_ws7_ws1_unmapped_automation_no_double_reporting_and_keeps_transpose() -> None:
    """Verify mappable synth params bind to VST3 while genuinely unmappable params emit DELUGE_VST_AUTOMATION_UNMAPPED once, keeping transpose."""
    vol_auto = "0x40000000" + "0000000000000000" + "7FFFFFFF80000060"
    pitch_auto = "0x00000000" + "0000000000000000" + "2000000080000060"
    osc_a_auto = "0x40000000" + "0000000000000000" + "7FFFFFFF80000060"
    bass_freq_auto = "0x00000000" + "0000000000000000" + "3000000080000060"
    xml = f"""<?xml version="1.0" encoding="UTF-8"?>
<song firmwareVersion="c1.3.0" timePerTimerTick="229" timerTickFraction="-1342177280" inputTickMagnitude="2">
    <instruments>
        <sound presetName="AUTO_SYNTH" presetFolder="SYNTHS" clipInstances="0x000000000000018000000000">
            <osc1 type="saw" transpose="0" cents="0" />
        </sound>
    </instruments>
    <sections><section id="0" numRepeats="1" /></sections>
    <sessionClips>
        <instrumentClip clipName="Auto Clip" instrumentPresetName="AUTO_SYNTH" instrumentPresetFolder="SYNTHS" isPlaying="1" length="384" section="0">
            <soundParams volume="{vol_auto}" pitch="{pitch_auto}" oscAVolume="{osc_a_auto}" bassFrequency="{bass_freq_auto}" />
            <noteRows>
                <noteRow y="60" muted="0" noteDataWithSplitProb="0x0000000000000060644014000000" />
            </noteRows>
        </instrumentClip>
    </sessionClips>
</song>"""
    song = parse_song_xml(xml)
    plan = build_song_plan(song)

    t0 = plan.tracks[0]
    clip0 = t0.session_clips[0]
    assert isinstance(clip0, NoteClipPlan)
    assert [(e.target_kind, e.param_name) for e in clip0.envelopes] == [
        ("vst3_param", "vst3:volume"),
        ("transpose", "transpose"),
        ("vst3_param", "vst3:osc1_vol"),
    ]
    assert [(e.target_kind, e.param_name) for e in t0.envelopes] == [
        ("transpose", "transpose"),
        ("vst3_param", "vst3:osc1_vol"),
        ("vst3_param", "vst3:volume"),
    ]
    assert [p.apvts_id for p in t0.devices[0].vst3_parameters] == ["osc1_vol", "volume"]

    assert not any(n.code == "UNMAPPED_AUTOMATION_PARAM" for n in plan.notices)
    unmapped = [n for n in plan.notices if n.code == "DELUGE_VST_AUTOMATION_UNMAPPED"]
    assert [(n.context.split(":")[-1], n.level) for n in unmapped] == [("bassFrequency", "notice")]


def test_ws7_ws1_track_level_active_params_unmapped_automation_with_clips() -> None:
    """Verify track-level automated output.active_params binds mapped params and reports unmappable ones once even with clips."""
    vol_auto = "0x40000000" + "0000000000000000" + "7FFFFFFF80000060"
    osc_a_auto = "0x40000000" + "0000000000000000" + "7FFFFFFF80000060"
    pitch_auto = "0x00000000" + "0000000000000000" + "2000000080000060"
    note_prob_auto = "0x7FFFFFFF" + "0000000000000000" + "4000000080000060"
    xml = f"""<?xml version="1.0" encoding="UTF-8"?>
<song firmwareVersion="c1.3.0" timePerTimerTick="229" timerTickFraction="-1342177280" inputTickMagnitude="2">
    <instruments>
        <sound presetName="TRACK_AUTO_SYNTH" presetFolder="SYNTHS" clipInstances="0x000000000000018000000000">
            <osc1 type="saw" transpose="0" cents="0" />
            <defaultParams volume="{vol_auto}" oscAVolume="{osc_a_auto}" pitch="{pitch_auto}" noteProbability="{note_prob_auto}" lpfFrequency="0x40000000" />
        </sound>
    </instruments>
    <sections><section id="0" numRepeats="1" /></sections>
    <sessionClips>
        <instrumentClip clipName="Clean Clip" instrumentPresetName="TRACK_AUTO_SYNTH" instrumentPresetFolder="SYNTHS" isPlaying="1" length="384" section="0">
            <noteRows>
                <noteRow y="60" muted="0" noteDataWithSplitProb="0x0000000000000060644014000000" />
            </noteRows>
        </instrumentClip>
    </sessionClips>
</song>"""
    song = parse_song_xml(xml)
    plan = build_song_plan(song)

    t0 = plan.tracks[0]
    assert [d.device_type for d in t0.devices] == ["vst3"]
    assert [(e.target_kind, e.param_name) for e in t0.envelopes] == [
        ("transpose", "transpose"),
        ("vst3_param", "vst3:osc1_vol"),
        ("vst3_param", "vst3:volume"),
    ]
    assert not any(n.code == "UNMAPPED_AUTOMATION_PARAM" for n in plan.notices)
    unmapped = [n for n in plan.notices if n.code == "DELUGE_VST_AUTOMATION_UNMAPPED"]
    unmapped_keys = {n.context.split(":")[-1] for n in unmapped}
    assert unmapped_keys == {"noteProbability"}
    assert len(unmapped) == 1


def test_ws7_ws1_synth_plugin_none_preserves_legacy_behavior() -> None:
    """Verify synth_plugin='none' + fx_plugin='native' preserves legacy silent-synth + Equalizer/Compressor/Send behavior."""
    song = parse_song_file(REAL_DIR / "MODULATION_SONG.xml")
    plan_kwarg = build_song_plan(
        song, title="MODULATION_SONG", synth_plugin="none", fx_plugin="native"
    )
    plan_policy = build_song_plan(
        song,
        policy=SemanticPolicy(synth_plugin="none", fx_plugin="native"),
        title="MODULATION_SONG",
    )

    for plan in (plan_kwarg, plan_policy):
        assert plan.synth_plugin == "none"
        assert plan.plugin_states == ()
        t0, t1, t2 = plan.tracks
        assert any(d.device_type == "equalizer" for d in t0.devices)
        assert any(d.device_type == "equalizer" for d in t1.devices)
        assert any(d.device_type == "compressor" for d in t2.devices)
        assert not any(d.device_type == "vst3" for trk in plan.tracks for d in trk.devices)
        assert [rt.track_id for rt in plan.return_tracks] == ["reverb_return", "delay_return"]
        assert any(n.code == "SILENT_SYNTH_TRACK" for n in plan.notices)
        assert not any(n.code == "DELUGE_VST_SYNTH_MAPPED" for n in plan.notices)


# ---------------------------------------------------------------------------
# WS2: DAWproject Builder (<Vst3Plugin>), Packager, Reader, XSD & Report
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("synth_plugin", VALID_SYNTH_PLUGINS)
@pytest.mark.parametrize("fixture_path", SYNTHETIC_FIXTURES, ids=lambda p: p.name)
def test_ws7_ws2_all_synthetic_fixtures_xsd_and_roundtrip(
    fixture_path: Path, synth_plugin: str, tmp_path: Path
) -> None:
    """All 10 synthetic fixtures pass XSD validation and reader round-trip in both modes."""
    song = parse_song_file(fixture_path)
    plan = build_song_plan(
        song,
        sd_root=SD_ROOT_DIR,
        title=fixture_path.stem,
        synth_plugin=synth_plugin,
        fx_plugin="native" if synth_plugin == "none" else "deluge-fx",
    )
    out_zip = tmp_path / f"{fixture_path.stem}_{synth_plugin}.dawproject"
    write_dawproject(plan, out_zip)
    validate_dawproject_zip(out_zip)

    read_proj = read_dawproject(out_zip)
    assert_song_plan_roundtrip(plan, read_proj, beat_tol=1e-6, vel_tol=1.0 / 127.0)

    if synth_plugin == "deluge-vst":
        for ps in plan.plugin_states:
            assert ps.archive_path in read_proj.archive_entries
            with zipfile.ZipFile(out_zip, "r") as zf:
                parsed = parse_vstpreset_bytes(zf.read(ps.archive_path))
                assert parsed.chunks["Comp"].decode("utf-8") == ps.state_xml
    else:
        assert not any(e.startswith("plugins/") for e in read_proj.archive_entries)


@pytest.mark.parametrize("synth_plugin", VALID_SYNTH_PLUGINS)
@pytest.mark.parametrize("fixture_path", REAL_FIXTURES, ids=lambda p: p.name)
def test_ws7_ws2_all_real_fixtures_xsd_and_roundtrip(
    fixture_path: Path, synth_plugin: str, tmp_path: Path
) -> None:
    """All 10 real fixtures pass XSD validation and reader round-trip in both modes."""
    song = parse_song_file(fixture_path)
    plan = build_song_plan(
        song,
        sd_root=SD_ROOT_DIR,
        title=fixture_path.stem,
        synth_plugin=synth_plugin,
    )
    out_zip = tmp_path / f"{fixture_path.stem}_{synth_plugin}.dawproject"
    write_dawproject(plan, out_zip)
    validate_dawproject_zip(out_zip)

    read_proj = read_dawproject(out_zip)
    assert_song_plan_roundtrip(plan, read_proj, beat_tol=1e-6, vel_tol=1.0 / 127.0)

    if synth_plugin == "deluge-vst":
        for ps in plan.plugin_states:
            assert ps.archive_path in read_proj.archive_entries
            with zipfile.ZipFile(out_zip, "r") as zf:
                parsed = parse_vstpreset_bytes(zf.read(ps.archive_path))
                assert parsed.chunks["Comp"].decode("utf-8") == ps.state_xml


def test_ws7_ws2_xsd_negative_vst3_mutations() -> None:
    """Negative XSD checks: <State> before <Enabled> and missing deviceName/deviceRole fail Project.xsd."""
    song = parse_song_file(SYNTHETIC_DIR / "01_notedata_20hex.xml")
    plan = build_song_plan(song, title="XSD_Neg", synth_plugin="deluge-vst")
    valid_xml = build_project_xml(plan)
    validate_project_xml(valid_xml)

    # 1. Child sequence violation: <State> placed before <Enabled>
    root_bad_order = ET.fromstring(valid_xml)
    vst_el = root_bad_order.find(".//Vst3Plugin")
    assert vst_el is not None
    enabled_el = vst_el.find("Enabled")
    state_el = vst_el.find("State")
    assert enabled_el is not None and state_el is not None
    vst_el.remove(enabled_el)
    vst_el.remove(state_el)
    vst_el.append(state_el)
    vst_el.append(enabled_el)
    with pytest.raises(XMLSchemaValidationError):
        validate_project_xml(ET.tostring(root_bad_order, encoding="unicode"))

    # 2. Missing required attribute deviceName
    root_no_name = ET.fromstring(valid_xml)
    vst_no_name = root_no_name.find(".//Vst3Plugin")
    assert vst_no_name is not None
    del vst_no_name.attrib["deviceName"]
    with pytest.raises(XMLSchemaValidationError):
        validate_project_xml(ET.tostring(root_no_name, encoding="unicode"))

    # 3. Missing required attribute deviceRole
    root_no_role = ET.fromstring(valid_xml)
    vst_no_role = root_no_role.find(".//Vst3Plugin")
    assert vst_no_role is not None
    del vst_no_role.attrib["deviceRole"]
    with pytest.raises(XMLSchemaValidationError):
        validate_project_xml(ET.tostring(root_no_role, encoding="unicode"))


def test_ws7_ws2_byte_determinism_and_extra_files_security(tmp_path: Path) -> None:
    """Repeated write_dawproject() outputs are byte-identical; unsafe extra_files paths are rejected."""
    song = parse_song_file(REAL_DIR / "MODULATION_SONG.xml")
    plan = build_song_plan(song, title="Det_Test", synth_plugin="deluge-vst")

    out1 = tmp_path / "run1.dawproject"
    out2 = tmp_path / "run2.dawproject"
    write_dawproject(plan, out1)
    write_dawproject(plan, out2)
    assert out1.read_bytes() == out2.read_bytes()

    with pytest.raises(ValueError):
        package_dawproject_bytes("<Project/>", "<MetaData/>", extra_files={"../evil.vstpreset": b"x"})
    with pytest.raises(ValueError):
        package_dawproject_bytes("<Project/>", "<MetaData/>", extra_files={"/abs/path.vstpreset": b"x"})
    with pytest.raises(ValueError):
        package_dawproject_bytes("<Project/>", "<MetaData/>", extra_files={"project.xml": b"x"})


def test_ws7_ws2_bundle_audio_false_still_bundles_vstpreset(tmp_path: Path) -> None:
    """bundle_audio=False omits audio/* entries while keeping plugins/*.vstpreset in the ZIP."""
    song = parse_song_file(REAL_DIR / "MODULATION_SONG.xml")
    plan = build_song_plan(song, sd_root=SD_ROOT_DIR, bundle_audio=False, synth_plugin="deluge-vst")
    raw_bytes = build_dawproject_bytes(plan, bundle_audio=False)

    out_zip = tmp_path / "no_audio.dawproject"
    out_zip.write_bytes(raw_bytes)
    validate_dawproject_zip(out_zip)

    with zipfile.ZipFile(out_zip, "r") as zf:
        names = zf.namelist()
        assert names[0:2] == ["project.xml", "metadata.xml"]
        assert not any(n.startswith("audio/") for n in names)
        assert "plugins/t0_synth.vstpreset" in names
        assert "plugins/t1_synth.vstpreset" in names

    read_proj = read_dawproject(out_zip)
    assert_song_plan_roundtrip(plan, read_proj)


def test_ws7_ws2_builder_guards_vst3_against_auto_fx_and_sends() -> None:
    """Even if a TrackPlan with a vst3 device carries param envelopes/sends, builder emits Vst3Plugin only."""
    from deluge2daw.semantics.ir_plan import (
        DevicePlan,
        EnvelopePlan,
        EnvelopePointPlan,
        SongPlan,
        TrackPlan,
    )

    dummy_preset = build_vstpreset_bytes(DELUGE_SYNTH_COMPONENT_CID, b"<delugeVstState/>")
    vst_dev = DevicePlan(
        device_id="t0_synth",
        device_type="vst3",
        device_name=DELUGE_SYNTH_NAME,
        device_role="instrument",
        enabled=True,
        params={
            "device_id": DELUGE_SYNTH_COMPONENT_CID,
            "device_vendor": DELUGE_SYNTH_VENDOR,
            "plugin_version": DELUGE_SYNTH_VERSION,
            "state_path": "plugins/t0_synth.vstpreset",
            "display_name": "Guarded Synth",
        },
    )
    eq_env = EnvelopePlan(
        target_kind="param",
        param_name="lpfFrequency",
        unit="hertz",
        points=(EnvelopePointPlan(time_beats=0.0, value=1000.0),),
    )
    trk = TrackPlan(
        track_id="t0",
        output_index=0,
        name="Guarded Synth",
        track_type="sound",
        content_type="notes",
        has_reverb_send=True,
        reverb_send_linear=0.5,
        devices=(vst_dev,),
        envelopes=(eq_env,),
    )
    ret = TrackPlan(
        track_id="reverb_return",
        output_index=-1,
        name="Reverb Return",
        track_type="effect",
        content_type="audio",
    )
    plan = SongPlan(
        title="GuardTest",
        tracks=(trk,),
        return_tracks=(ret,),
        plugin_states=(
            PluginStateAssetPlan(
                device_id="t0_synth",
                track_id="t0",
                archive_path="plugins/t0_synth.vstpreset",
                class_id=DELUGE_SYNTH_COMPONENT_CID,
                state_xml="<delugeVstState/>",
                preset_bytes=dummy_preset,
            ),
        ),
    )
    proj_xml = build_project_xml(plan)
    root = ET.fromstring(proj_xml)
    t0_el = root.find("./Structure/Track[@id='t0']")
    assert t0_el is not None
    ch_el = t0_el.find("Channel")
    assert ch_el is not None
    devs_el = ch_el.find("Devices")
    assert devs_el is not None
    assert [child.tag for child in devs_el] == ["Vst3Plugin"]
    assert ch_el.find("Sends") is None


def test_ws7_ws2_dawproject_py_oracle_deserializes_vst3_plugin(tmp_path: Path) -> None:
    """dawproject-py oracle deserializes <Vst3Plugin> into dawproject.Vst3Plugin with expected fields."""
    dawproject_mod = pytest.importorskip("dawproject")
    DawProject = dawproject_mod.DawProject
    Vst3Plugin = dawproject_mod.Vst3Plugin

    song = parse_song_file(REAL_DIR / "MODULATION_SONG.xml")
    plan = build_song_plan(song, title="MODULATION_SONG", synth_plugin="deluge-vst")
    out_zip = tmp_path / "mod_oracle.dawproject"
    write_dawproject(plan, out_zip)

    loaded = DawProject.load_project(str(out_zip))
    synth_tracks = [t for t in loaded.structure if t.id in ("t0", "t1")]
    assert len(synth_tracks) == 2

    for trk, expected_state in zip(
        synth_tracks,
        ("plugins/t0_synth.vstpreset", "plugins/t1_synth.vstpreset"),
    ):
        assert trk.channel is not None
        assert len(trk.channel.devices) == 1
        dev = trk.channel.devices[0]
        assert isinstance(dev, Vst3Plugin)
        assert dev.device_name == DELUGE_SYNTH_NAME
        assert dev.device_id == DELUGE_SYNTH_COMPONENT_CID
        assert dev.device_vendor == DELUGE_SYNTH_VENDOR
        assert dev.plugin_version == DELUGE_SYNTH_VERSION
        assert dev.loaded is True
        assert dev.state is not None
        assert dev.state.path == expected_state
        assert dev.state.external is False


def test_ws7_ws2_report_deluge_vst_formatting_and_notices() -> None:
    """Verify report.py formats DelugeSynth VST3 tracks, devices, metadata, and notice categories."""
    song = parse_song_file(REAL_DIR / "MODULATION_SONG.xml")
    plan = build_song_plan(song, title="MODULATION_SONG", synth_plugin="deluge-vst")
    md = render_conversion_report(plan, song=song)

    assert "synth_plugin=deluge-vst" in md
    assert "DelugeSynth VST3" in md
    assert "DelugeSynth (VST3, plugins/t0_synth.vstpreset)" in md
    assert "DelugeSynth (VST3, plugins/t1_synth.vstpreset)" in md
    assert "(silent notes track)" not in md
    assert "DELUGE_VST_SYNTH_MAPPED" in md

    assert (
        categorize_notice(ConversionNotice(code="DELUGE_VST_SYNTH_MAPPED", message="mapped"))
        == "Approximations & Instrument Mapping"
    )
    assert (
        categorize_notice(
            ConversionNotice(code="DELUGE_VST_SAMPLE_OSC_UNSUPPORTED", message="sample osc")
        )
        == "Approximations & Instrument Mapping"
    )
    assert (
        categorize_notice(
            ConversionNotice(code="DELUGE_VST_AUTOMATION_UNMAPPED", message="auto unmapped")
        )
        == "Unmapped Automation & Multi-Clip Params"
    )

    # Legacy none mode preserves silent notes track wording
    plan_none = build_song_plan(
        song, title="MODULATION_SONG", synth_plugin="none", fx_plugin="native"
    )
    md_none = render_conversion_report(plan_none, song=song)
    assert "synth_plugin=none" in md_none
    assert "(silent notes track)" in md_none


# ---------------------------------------------------------------------------
# WS4: Real DelugeSynth.vst3 Binary End-to-End Integration Check
# ---------------------------------------------------------------------------


def _resolve_deluge_vst_binaries() -> tuple[Path | None, Path | None, str | None]:
    env_dir = os.environ.get("DELUGE_VST_BUILD_DIR")
    if env_dir:
        build_dir = Path(env_dir)
    else:
        build_dir = Path(__file__).resolve().parents[2] / "deluge-vst" / "build" / "linux-release"
    smoke_host = build_dir / "tests" / "vst3_smoke_host" / "deluge_vst3_smoke_host"
    vst3_bundle = (
        build_dir
        / "plugins"
        / "deluge_synth"
        / "DelugeSynth_artefacts"
        / "Release"
        / "VST3"
        / "DelugeSynth.vst3"
    )
    missing: list[str] = []
    if not smoke_host.is_file():
        missing.append(str(smoke_host))
        smoke_host_opt: Path | None = None
    else:
        smoke_host_opt = smoke_host
    if not vst3_bundle.exists():
        missing.append(str(vst3_bundle))
        vst3_bundle_opt: Path | None = None
    else:
        vst3_bundle_opt = vst3_bundle
    if env_dir and missing:
        return (
            smoke_host_opt,
            vst3_bundle_opt,
            f"DELUGE_VST_BUILD_DIR={env_dir!r} is set but missing binary/bundle: {', '.join(missing)}",
        )
    return smoke_host_opt, vst3_bundle_opt, None


_SMOKE_HOST_BIN, _DELUGE_SYNTH_VST3, _DELUGE_VST_ENV_ERROR = _resolve_deluge_vst_binaries()
_PRESET_OK_RE = re.compile(
    r'^PRESET_OK file="([^"]+)" patchName="([^"]*)" sampleOsc=([01]) rms=([^\s]+) peak=([^\s]+)$'
)


@pytest.mark.skipif(
    _DELUGE_VST_ENV_ERROR is None and (_SMOKE_HOST_BIN is None or _DELUGE_SYNTH_VST3 is None),
    reason="DelugeSynth.vst3 or deluge_vst3_smoke_host binary not built",
)
def test_ws7_ws4_real_deluge_synth_vst3_loads_and_renders_all_presets(tmp_path: Path) -> None:
    """Convert real + MPE Deluge songs and verify every .vstpreset loads and renders in DelugeSynth.vst3."""
    if _DELUGE_VST_ENV_ERROR is not None:
        pytest.fail(_DELUGE_VST_ENV_ERROR)
    assert _SMOKE_HOST_BIN is not None and _DELUGE_SYNTH_VST3 is not None

    target_fixtures = [
        REAL_DIR / "MODULATION_SONG.xml",
        REAL_DIR / "Doot.XML",
        REAL_DIR / "SONG001.XML",
        REAL_DIR / "CAL_SONG.XML",
        REAL_DIR / "ULTIMATE_SONG.xml",
        SYNTHETIC_DIR / "09_synth_multi_clip_params_and_mpe.xml",
    ]

    extracted_presets: list[Path] = []
    expected_by_filename: dict[str, tuple[str, bool]] = {}

    for fixture_path in target_fixtures:
        song = parse_song_file(fixture_path)
        plan = build_song_plan(song, sd_root=SD_ROOT_DIR, title=fixture_path.stem)
        assert plan.plugin_states, f"Expected at least one synth preset for {fixture_path.name}"

        daw_zip = tmp_path / f"{fixture_path.stem}.dawproject"
        write_dawproject(plan, daw_zip)

        out_dir = tmp_path / fixture_path.stem
        out_dir.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(daw_zip, "r") as zf:
            for ps in plan.plugin_states:
                if ps.class_id != DELUGE_SYNTH_COMPONENT_CID:
                    continue
                preset_root = ET.fromstring(ps.state_xml)
                expected_patch_name = preset_root.attrib["patchName"]
                sound_el = preset_root.find("sound")
                assert sound_el is not None
                uses_sample_osc = any(
                    (osc_el := sound_el.find(tag)) is not None
                    and ((osc_el.get("type") or "").lower() in ("sample", "wavetable"))
                    for tag in ("osc1", "osc2")
                )

                local_name = f"{fixture_path.stem}__{Path(ps.archive_path).name}"
                dest_path = out_dir / local_name
                dest_path.write_bytes(zf.read(ps.archive_path))
                extracted_presets.append(dest_path)
                expected_by_filename[local_name] = (expected_patch_name, uses_sample_osc)

    cmd = [
        str(_SMOKE_HOST_BIN),
        "--no-gui",
        "--verify-vstpreset",
        str(_DELUGE_SYNTH_VST3),
        *(str(p) for p in extracted_presets),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False, timeout=180)
    assert proc.returncode == 0, (
        f"deluge_vst3_smoke_host failed (rc={proc.returncode}):\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    )

    seen_files: set[str] = set()
    for line in proc.stdout.splitlines():
        m = _PRESET_OK_RE.match(line.strip())
        if m is None:
            continue
        fname, actual_patch_name, sample_flag, rms_str, peak_str = m.groups()
        seen_files.add(fname)
        expected_patch_name, expected_sample_osc = expected_by_filename[fname]
        assert actual_patch_name == expected_patch_name, (
            f"{fname}: expected patchName={expected_patch_name!r}, got {actual_patch_name!r}"
        )
        assert actual_patch_name != "Init Default Synth"
        assert (sample_flag == "1") == expected_sample_osc
        rms_val = float(rms_str)
        peak_val = float(peak_str)
        assert peak_val <= 4.0
        if not expected_sample_osc:
            assert rms_val > 1e-4, f"{fname} ({actual_patch_name}) rendered silent audio rms={rms_val}"

    assert seen_files == set(expected_by_filename.keys())
