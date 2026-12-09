"""WS-FX0..WS-FX3 tests for DelugeFX VST3 conversion, XML normalization (Q-FX1..Q-FX9), and real DelugeFX.vst3 verification."""

from __future__ import annotations

import copy
import os
from pathlib import Path
import re
import subprocess
import sys
import xml.etree.ElementTree as ET
import zipfile

import pytest
from xmlschema import XMLSchemaValidationError

from deluge2daw.cli import main
from deluge2daw.dawproject import (
    DELUGE_FX_COMPONENT_CID,
    DELUGE_FX_NAME,
    DELUGE_FX_VENDOR,
    DELUGE_FX_VERSION,
    assert_song_plan_roundtrip,
    build_project_element,
    build_vstpreset_bytes,
    parse_vstpreset_bytes,
    read_dawproject,
    serialize_xml_element,
    validate_dawproject_zip,
    validate_project_xml,
    write_dawproject,
)
from deluge2daw.deluge import (
    AudioOutput,
    CompressorSpec,
    DelaySpec,
    DelugeSong,
    KitOutput,
    ParamCurve,
    ReverbSpec,
    SidechainSpec,
    SoundOutput,
    StutterSpec,
    build_deluge_fx_preset_xml,
    deluge_file_sync_level_to_internal,
    deluge_sync_type_to_index,
    has_active_deluge_fx,
    has_active_song_deluge_fx,
    internal_sync_level_to_vst_file,
    merged_output_params,
    normalize_mod_fx_type,
    parse_song_file,
    parse_song_xml,
)
from deluge2daw.report import categorize_notice, default_report_path, render_conversion_report
from deluge2daw.semantics import (
    VALID_FX_PLUGINS,
    ConversionNotice,
    DevicePlan,
    SemanticPolicy,
    build_song_plan,
)

FIXTURES_DIR = Path(__file__).resolve().parent / "fixtures"
SYNTHETIC_DIR = FIXTURES_DIR / "synthetic"
REAL_DIR = FIXTURES_DIR / "real"
SD_ROOT_DIR = FIXTURES_DIR / "sd_root"

SYNTHETIC_FIXTURES = sorted(SYNTHETIC_DIR.glob("*.xml"))
REAL_FIXTURES = sorted(REAL_DIR.glob("*.[xX][mM][lL]"))


def _pc(name: str, val: int) -> ParamCurve:
    return ParamCurve(name=name, current_value=val)


# ---------------------------------------------------------------------------
# Submodule clean-import isolation & constants
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "module_name",
    [
        "deluge2daw.vstpreset",
        "deluge2daw.deluge",
        "deluge2daw.semantics",
        "deluge2daw.dawproject",
        "deluge2daw.cli",
    ],
)
def test_ws8_clean_submodule_import_in_fresh_subprocess(module_name: str) -> None:
    """Every public module imports cleanly in isolation without circular import errors."""
    proc = subprocess.run(
        [sys.executable, "-c", f"import {module_name}"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, (
        f"Failed to import {module_name} independently:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    )


def test_ws8_deluge_fx_vstpreset_constants_and_binary_roundtrip() -> None:
    """DELUGE_FX_* constants match compiled DelugeFX.vst3 moduleinfo.json and round-trip in .vstpreset."""
    assert DELUGE_FX_NAME == "DelugeFX"
    assert DELUGE_FX_VENDOR == "DelugeVST"
    assert DELUGE_FX_VERSION == "0.1.0"
    assert DELUGE_FX_COMPONENT_CID == "ABCDEF019182FAEB446C7567446C6678"

    xml_str = build_deluge_fx_preset_xml(None, DelugeSong(), is_master=True)
    raw = build_vstpreset_bytes(DELUGE_FX_COMPONENT_CID.lower(), xml_str.encode("utf-8"))
    parsed = parse_vstpreset_bytes(raw)
    assert parsed.class_id == DELUGE_FX_COMPONENT_CID
    assert parsed.chunks["Comp"].decode("utf-8") == xml_str


# ---------------------------------------------------------------------------
# WS-FX0: Parser & IR extensions (StutterSpec, clipping_amount, Song FX)
# ---------------------------------------------------------------------------


def test_ws8_ir_and_parser_stutter_and_song_fx_fields() -> None:
    """Parser extracts <stutter> on AudioOutput/KitOutput/DelugeSong and Song FX attrs."""
    song_ms = parse_song_file(REAL_DIR / "Multisample_Template_Full_Bar.XML")
    assert song_ms.lpf_mode == "24dB"
    assert song_ms.hpf_mode == "HPLadder"
    assert song_ms.filter_route == "H2L"
    assert song_ms.mod_fx_type == "none"
    assert song_ms.stutter == StutterSpec(quantized=True, reversed=False, ping_pong=False)

    audio_out = song_ms.outputs[0]
    assert isinstance(audio_out, AudioOutput)
    assert audio_out.stutter == StutterSpec(quantized=True, reversed=False, ping_pong=False)

    xml = """<?xml version="1.0" encoding="UTF-8"?>
<song firmwareVersion="c1.3.0" lpfMode="24dBDrive" hpfMode="SVF_Notch" filterRoute="L2H"
      modFXType="TapeWarble" clippingAmount="7">
    <stutter quantized="0" reverse="1" pingPong="1" />
    <instruments>
        <audioTrack name="DirtAudio" clippingAmount="5" modFXType="chorus">
            <stutter quantized="0" reverse="1" pingPong="0" />
        </audioTrack>
    </instruments>
</song>"""
    song = parse_song_xml(xml)
    assert song.lpf_mode == "24dBDrive"
    assert song.hpf_mode == "SVF_Notch"
    assert song.filter_route == "L2H"
    assert song.mod_fx_type == "TapeWarble"
    assert song.clipping_amount == 7
    assert song.stutter == StutterSpec(quantized=False, reversed=True, ping_pong=True)
    out0 = song.outputs[0]
    assert isinstance(out0, AudioOutput)
    assert out0.clipping_amount == 5
    assert out0.stutter == StutterSpec(quantized=False, reversed=True, ping_pong=False)


# ---------------------------------------------------------------------------
# WS-FX0: Q-FX1..Q-FX9 XML normalization & Neutrality tests
# ---------------------------------------------------------------------------


def test_ws8_qfx1_nested_params_and_qfx4_unity_volume_pan() -> None:
    """Q-FX1 & Q-FX4: nested <delay>/<lpf>/<hpf>/<equalizer> inside <defaultParams> and unity volume/pan."""
    out = AudioOutput(
        output_index=0,
        name="FilteredAudio",
        default_params={
            "volume": _pc("volume", -536870912),
            "pan": _pc("pan", 0x30000000),
            "lpfFrequency": _pc("lpfFrequency", 0x20000000),
            "lpfResonance": _pc("lpfResonance", 0x00000000),
            "hpfFrequency": _pc("hpfFrequency", -0x40000000),
            "bass": _pc("bass", 0x10000000),
            "treble": _pc("treble", -0x10000000),
            "bassFreq": _pc("bassFreq", 0x20000000),
            "delayRate": _pc("delayRate", 0x10000000),
            "delayFeedback": _pc("delayFeedback", -0x20000000),
        },
        active_params={
            "volume": _pc("volume", -536870912),
            "pan": _pc("pan", 0x30000000),
            "lpfFrequency": _pc("lpfFrequency", 0x20000000),
            "lpfResonance": _pc("lpfResonance", 0x00000000),
            "hpfFrequency": _pc("hpfFrequency", -0x40000000),
            "bass": _pc("bass", 0x10000000),
            "treble": _pc("treble", -0x10000000),
            "bassFreq": _pc("bassFreq", 0x20000000),
            "delayRate": _pc("delayRate", 0x10000000),
            "delayFeedback": _pc("delayFeedback", -0x20000000),
        },
    )
    xml_str = build_deluge_fx_preset_xml(out, DelugeSong())
    root = ET.fromstring(xml_str)
    assert root.tag == "delugeFxPreset"
    ge = root.find("globalEffectable")
    assert ge is not None
    dp = ge.find("defaultParams")
    assert dp is not None

    # Q-FX4: volume & pan always zeroed inside DelugeFX
    assert dp.attrib["volume"] == "0x00000000"
    assert dp.attrib["pan"] == "0x00000000"

    # Q-FX1: nested tags present, no flat lpfFrequency/delayFeedback/bass/eq
    for forbidden in ("lpfFrequency", "lpfResonance", "hpfFrequency", "delayRate", "delayFeedback", "bass", "treble"):
        assert forbidden not in dp.attrib
    assert dp.find("eq") is None

    lpf_el = dp.find("lpf")
    assert lpf_el is not None
    assert lpf_el.attrib["frequency"] == "0x20000000"
    assert lpf_el.attrib["resonance"] == "0x00000000"

    hpf_el = dp.find("hpf")
    assert hpf_el is not None
    assert hpf_el.attrib["frequency"] == "0xC0000000"

    dly_el = dp.find("delay")
    assert dly_el is not None
    assert dly_el.attrib["rate"] == "0x10000000"
    assert dly_el.attrib["feedback"] == "0xE0000000"

    eq_el = dp.find("equalizer")
    assert eq_el is not None
    assert eq_el.attrib["bass"] == "0x10000000"
    assert eq_el.attrib["treble"] == "0xF0000000"
    assert eq_el.attrib["bassFrequency"] == "0x20000000"
    assert eq_el.attrib["trebleFrequency"] == "0x00000000"


def test_ws8_qfx2_legacy_flanger_vs_chorus_normalization() -> None:
    """Q-FX2: legacy flanger with feedback=-2^31 normalizes to none; chorus with absent depth stays chorus."""
    assert (
        normalize_mod_fx_type("flanger", {"modFXFeedback": _pc("modFXFeedback", -2147483648)})
        == "none"
    )
    assert normalize_mod_fx_type("flanger", {}) == "none"
    assert (
        normalize_mod_fx_type("flanger", {"modFXFeedback": _pc("modFXFeedback", 0)})
        == "flanger"
    )
    assert (
        normalize_mod_fx_type(
            "flanger",
            {"modFXFeedback": _pc("modFXFeedback", -2147483648)},
            automated_params={"modFXFeedback"},
        )
        == "flanger"
    )
    # Chorus/StereoChorus/Dimension/Grain default modFXDepth to 0 (50%) when omitted
    assert normalize_mod_fx_type("chorus", {}) == "chorus"
    assert normalize_mod_fx_type("StereoChorus", {}) == "StereoChorus"
    assert (
        normalize_mod_fx_type("chorus", {"modFXDepth": _pc("modFXDepth", -2147483648)})
        == "none"
    )


def test_ws8_qfx3_compressor_decimal_and_hex_sync() -> None:
    """Q-FX3: <audioCompressor> uses decimal attrs and syncs thresh with hex compressorThreshold."""
    out = AudioOutput(
        output_index=0,
        name="CompAudio",
        audio_compressor=CompressorSpec(
            attack=83886080,
            release=41943040,
            thresh=0x30000000,
            ratio=1073741824,
            comp_hpf=100,
            comp_blend=2147483647,
        ),
    )
    root = ET.fromstring(build_deluge_fx_preset_xml(out, DelugeSong()))
    dp = root.find("./globalEffectable/defaultParams")
    ac = root.find("./globalEffectable/audioCompressor")
    assert dp is not None and ac is not None
    assert dp.attrib["compressorThreshold"] == "0x30000000"
    assert ac.attrib["thresh"] == str(0x30000000)
    assert ac.attrib["attack"] == "83886080"
    assert ac.attrib["release"] == "41943040"
    assert ac.attrib["ratio"] == "1073741824"
    for v in ac.attrib.values():
        assert not v.startswith("0x"), f"Expected decimal attr on <audioCompressor>, got {v!r}"

    # Also test param-only compressorThreshold overriding thresh=0
    out_param = AudioOutput(
        output_index=1,
        name="ParamComp",
        audio_compressor=CompressorSpec(thresh=0),
        active_params={"compressorThreshold": _pc("compressorThreshold", 0x20000000)},
    )
    root2 = ET.fromstring(build_deluge_fx_preset_xml(out_param, DelugeSong()))
    dp2 = root2.find("./globalEffectable/defaultParams")
    ac2 = root2.find("./globalEffectable/audioCompressor")
    assert dp2 is not None and ac2 is not None
    assert dp2.attrib["compressorThreshold"] == "0x20000000"
    assert ac2.attrib["thresh"] == str(0x20000000)


def test_ws8_qfx5_merged_params_and_wavefold_and_qfx6_reverb() -> None:
    """Q-FX5 & Q-FX6: active partial params merge with default_params, waveFold defaults to 0, reverb populated."""
    out = KitOutput(
        output_index=0,
        name="MergedKit",
        default_params={"bass": _pc("bass", 0x20000000), "volume": _pc("volume", 0)},
        active_params={"volume": _pc("volume", 0x7FFFFFFF), "pan": _pc("pan", 0x40000000)},
    )
    merged = merged_output_params(out)
    assert set(merged.keys()) == {"bass", "volume", "pan"}
    assert has_active_deluge_fx(out) is True

    song = DelugeSong(reverb=ReverbSpec(model=2, room_size=1073741824, dampening=536870912, width=2147483647, hpf=0, lpf=2147483647))
    root = ET.fromstring(build_deluge_fx_preset_xml(out, song))
    assert root.attrib["wavefold"] == "0"
    eq = root.find("./globalEffectable/defaultParams/equalizer")
    assert eq is not None and eq.attrib["bass"] == "0x20000000"

    rev_el = root.find("reverb")
    assert rev_el is not None
    assert rev_el.attrib["model"] == "2"
    assert float(rev_el.attrib["room"]) == pytest.approx(0.5, abs=1e-4)
    assert float(rev_el.attrib["damp"]) == pytest.approx(0.25, abs=1e-4)

    # Present waveFold scales via q31_to_norm01
    out_wf = SoundOutput(
        output_index=1,
        name="FoldSynth",
        active_params={"waveFold": _pc("waveFold", 0)},
    )
    assert has_active_deluge_fx(out_wf) is True
    root_wf = ET.fromstring(build_deluge_fx_preset_xml(out_wf, song))
    assert float(root_wf.attrib["wavefold"]) == pytest.approx(0.5, abs=1e-5)


def test_ws8_qfx7_sync_level_and_sync_type_conversions() -> None:
    """Q-FX7: inputTickMagnitude=1/2 syncLevel and SyncType (0/10/19 -> 0/1/2) conversions."""
    assert deluge_file_sync_level_to_internal(0, 1) == 0
    assert deluge_file_sync_level_to_internal(7, 1) == 7
    assert deluge_file_sync_level_to_internal(6, 1) == 6
    assert deluge_file_sync_level_to_internal(7, 2) == 6
    assert internal_sync_level_to_vst_file(0) == 0
    assert internal_sync_level_to_vst_file(7) == 8
    assert internal_sync_level_to_vst_file(6) == 7
    assert deluge_sync_type_to_index(0) == 0
    assert deluge_sync_type_to_index(10) == 1
    assert deluge_sync_type_to_index(19) == 2

    song_tm1 = DelugeSong(input_tick_magnitude=1)
    out = AudioOutput(
        output_index=0,
        name="SyncAudio",
        delay=DelaySpec(ping_pong=True, analog=True, sync_level=6, sync_type=10),
        sidechain=SidechainSpec(attack=327244, release=936, sync_level=6, sync_type=19, volume=1073741824),
        active_params={"delayFeedback": _pc("delayFeedback", 0)},
    )
    root = ET.fromstring(build_deluge_fx_preset_xml(out, song_tm1))
    # tickMag=1, file syncLevel=6 -> internal 6 -> DelugeFX (tickMag=2) file syncLevel=7
    assert root.attrib["sidechainSyncLevel"] == "6"
    assert root.attrib["sidechainSyncType"] == "2"  # Dotted (19 -> 2)
    ge = root.find("globalEffectable")
    assert ge is not None
    dly = ge.find("delay")
    sc = ge.find("sidechain")
    assert dly is not None and dly.attrib["syncLevel"] == "7" and dly.attrib["syncType"] == "10"
    assert sc is not None and sc.attrib["syncLevel"] == "7" and sc.attrib["syncType"] == "19"


def test_ws8_qfx8_master_reverb_and_sidechain_neutralized() -> None:
    """Q-FX8: Master DelugeFX always neutralizes songParams reverbAmount and sidechain."""
    song = DelugeSong(
        song_params={
            "reverbAmount": _pc("reverbAmount", 0),
            "sidechainCompressorVolume": _pc("sidechainCompressorVolume", 0x40000000),
            "delayFeedback": _pc("delayFeedback", -0x0CCCCD00),
        }
    )
    assert has_active_song_deluge_fx(song) is True
    root = ET.fromstring(build_deluge_fx_preset_xml(None, song, is_master=True))
    assert root.attrib["sidechainDuck"] == "0"
    assert root.attrib["sidechainMidiTrig"] == "0"
    assert root.attrib["sidechainSyncLevel"] == "0"
    assert root.attrib["sidechainSyncType"] == "0"
    dp = root.find("./globalEffectable/defaultParams")
    assert dp is not None
    assert dp.attrib["reverbAmount"] == "0x80000000"


def test_ws8_neutrality_rules_synthetic_and_real_fixtures() -> None:
    """Neutrality rules match FxProcessor.cpp:329-354 across synthetic and real fixtures."""
    # lpfFrequency=0x7FFFFFFF + lpfResonance=0x00000000 (unengaged!) -> neutral
    dry_res = AudioOutput(
        output_index=0,
        name="DryWithRes",
        active_params={
            "lpfFrequency": _pc("lpfFrequency", 2147483647),
            "lpfResonance": _pc("lpfResonance", 0),
        },
    )
    assert has_active_deluge_fx(dry_res) is False
    assert has_active_deluge_fx(dry_res, {"lpfResonance"}) is True

    # Stutter config alone does NOT trigger DelugeFX; automating stutterRate DOES
    dry_stutter = AudioOutput(
        output_index=1,
        name="DryStutter",
        stutter=StutterSpec(quantized=False, reversed=True, ping_pong=True),
    )
    assert has_active_deluge_fx(dry_stutter) is False
    assert has_active_deluge_fx(dry_stutter, {"stutterRate"}) is True

    # Multisample_Template_Full_Bar.XML: thresh=0 -> neutral
    song_ms = parse_song_file(REAL_DIR / "Multisample_Template_Full_Bar.XML")
    assert has_active_song_deluge_fx(song_ms) is False
    assert all(not has_active_deluge_fx(o) for o in song_ms.outputs)

    # Test 2.XML: AUDIO1 & Master are active
    song_t2 = parse_song_file(REAL_DIR / "Test 2.XML")
    assert has_active_song_deluge_fx(song_t2) is True
    audio1 = [o for o in song_t2.outputs if isinstance(o, AudioOutput) and o.name == "AUDIO1"][0]
    assert has_active_deluge_fx(audio1) is True

    # MODULATION_SONG.xml: Master is active (delayFeedback), Synth Kit is neutral
    song_mod = parse_song_file(REAL_DIR / "MODULATION_SONG.xml")
    assert has_active_song_deluge_fx(song_mod) is True
    kit = [o for o in song_mod.outputs if isinstance(o, KitOutput)][0]
    assert has_active_deluge_fx(kit) is False


# ---------------------------------------------------------------------------
# WS-FX1 & WS-FX2: SemanticPolicy, SongPlan, Builder, Reader, CLI, Report
# ---------------------------------------------------------------------------


def test_ws8_policy_fx_plugin_validation() -> None:
    """SemanticPolicy and build_song_plan validate fx_plugin cleanly."""
    assert VALID_FX_PLUGINS == ("deluge-fx", "native")
    assert SemanticPolicy().fx_plugin == "deluge-fx"
    with pytest.raises(ValueError, match="fx_plugin"):
        SemanticPolicy(fx_plugin="invalid")
    with pytest.raises(ValueError, match="fx_plugin"):
        build_song_plan(DelugeSong(), fx_plugin="invalid")


def test_ws8_audio_kit_sound_none_master_placement_and_double_fx_avoidance(tmp_path: Path) -> None:
    """DelugeFX attaches to Audio, Kit submix, Sound(--synth-plugin none), Master; skips neutral & DelugeSynth."""
    lpf_auto = "0x30000000" + "0000000000000000" + "6000000080000060"
    vol_auto = "0x4CCCCCA8" + "4000000000000000" + "7FFFFFFF80000060"
    xml = f"""<?xml version="1.0" encoding="UTF-8"?>
<song firmwareVersion="c1.3.0" timePerTimerTick="229" timerTickFraction="-1342177280" inputTickMagnitude="2">
    <audioCompressor attack="83886080" release="83886080" thresh="100000000" ratio="1073741824" />
    <instruments>
        <audioTrack name="WetAudio" clipInstances="0x000000000000018000000000">
            <defaultParams volume="0x40000000" pan="0x20000000" reverbAmount="0x00000000" bass="0x20000000" />
        </audioTrack>
        <audioTrack name="DryAudio" />
        <kit presetName="FxKit" presetFolder="KITS">
            <defaultParams volume="{vol_auto}" pan="0x00000000" lpfFrequency="{lpf_auto}" />
            <soundSources>
                <sound name="KICK" polyphonic="auto">
                    <osc1 type="sample" fileName="SAMPLES/KITS/kick.wav" loopMode="1" />
                </sound>
            </soundSources>
        </kit>
        <sound presetName="WetSynth" presetFolder="SYNTHS" lpfMode="24dBDrive">
            <osc1 type="saw" />
            <arpeggiator mode="arp" numOctaves="2" />
            <defaultParams volume="0x4CCCCCA8" lpfFrequency="0x30000000" />
        </sound>
        <midiChannel channel="0" />
        <cvChannel channel="0" />
    </instruments>
    <sections><section id="0" numRepeats="1" /></sections>
    <sessionClips>
        <audioClip trackName="WetAudio" filePath="SAMPLES/AUDIO/loop1.wav" startSamplePos="0" endSamplePos="44100" length="384" section="0">
            <params volume="{vol_auto}" pan="0x20000000" reverbAmount="0x00000000" bass="0x20000000" lpfFrequency="{lpf_auto}" />
        </audioClip>
    </sessionClips>
</song>"""
    song = parse_song_xml(xml)

    # Default synth_plugin='deluge-vst', fx_plugin='deluge-fx'
    plan = build_song_plan(song, sd_root=SD_ROOT_DIR, title="FX Placement")
    assert plan.fx_plugin == "deluge-fx"
    t0, t1, t2, t3, t4, t5 = plan.tracks

    # t0: WetAudio -> DelugeFX, keeps volume on Channel and binds lpf_freq to DelugeFX, NO Equalizer/Compressor/Sends, NO UNMAPPED_AUTOMATION_PARAM
    assert [d.device_id for d in t0.devices] == ["t0_fx"]
    assert t0.devices[0].device_role == "audioFX"
    assert t0.devices[0].device_name == DELUGE_FX_NAME
    assert t0.has_reverb_send is False
    assert t0.has_delay_send is False
    assert t0.volume_linear != 1.0
    assert t0.pan_norm != 0.0
    assert [e.param_name for e in t0.envelopes] == ["volume", "vst3:lpf_freq"]
    assert [p.apvts_id for p in t0.devices[0].vst3_parameters] == ["lpf_freq"]
    assert not any(n.code == "UNMAPPED_AUTOMATION_PARAM" for n in plan.notices)
    assert not any(n.code == "DELUGE_FX_AUTOMATION_UNMAPPED" and n.context.endswith("lpfFrequency") for n in plan.notices)

    # t1: DryAudio -> neutral, no devices
    assert t1.devices == ()

    # t2: FxKit -> DelugeFX on parent submix bus, keeps track volume automation and binds lpf_freq to DelugeFX
    assert [d.device_id for d in t2.devices] == ["t2_fx"]
    assert [e.param_name for e in t2.envelopes] == ["volume", "vst3:lpf_freq"]
    assert [p.apvts_id for p in t2.devices[0].vst3_parameters] == ["lpf_freq"]

    # t3: WetSynth with deluge-vst -> DelugeSynth ONLY (never stacked with DelugeFX!)
    assert [d.device_id for d in t3.devices] == ["t3_synth"]
    assert [d.device_role for d in t3.devices] == ["instrument"]

    # t4 Midi, t5 CV -> no DelugeFX
    assert t4.devices == ()
    assert t5.devices == ()

    # Master -> song_fx replaces song_comp
    assert [d.device_id for d in plan.devices] == ["song_fx"]
    assert plan.return_tracks == ()
    assert any(ps.archive_path == "plugins/song_fx.vstpreset" for ps in plan.plugin_states)

    out_zip = write_dawproject(plan, tmp_path / "fx_placement.dawproject")
    validate_dawproject_zip(out_zip)
    read_proj = read_dawproject(out_zip)
    assert_song_plan_roundtrip(plan, read_proj)
    assert read_proj.master_track is not None
    assert len(read_proj.master_track.devices) == 1
    assert read_proj.master_track.devices[0].id == "song_fx"

    # Now with synth_plugin='none', fx_plugin='deluge-fx' -> WetSynth gets arp + DelugeFX + SILENT_SYNTH_TRACK
    plan_silent = build_song_plan(song, sd_root=SD_ROOT_DIR, synth_plugin="none", fx_plugin="deluge-fx")
    t3_silent = plan_silent.tracks[3]
    assert [d.device_id for d in t3_silent.devices] == ["t3_arp", "t3_fx"]
    assert any(n.code == "SILENT_SYNTH_TRACK" and n.context == "t3" for n in plan_silent.notices)
    rep_silent = render_conversion_report(plan_silent, song=song)
    assert "(silent notes track)" in rep_silent
    assert "DelugeSynth VST3" not in rep_silent
    assert "fx_plugin=deluge-fx" in rep_silent
    assert "DelugeFX (VST3, plugins/song_fx.vstpreset)" in rep_silent


def test_ws8_builder_orders_vst3_instrument_before_audiofx_without_id_collision() -> None:
    """Builder orders vst3 instrument before vst3 audioFX with unique IDs on one Channel."""
    song = parse_song_file(SYNTHETIC_DIR / "01_notedata_20hex.xml")
    plan = build_song_plan(song, title="DualVst3")
    t0 = plan.tracks[0]
    fx_dev = DevicePlan(
        device_id="t0_fx",
        device_type="vst3",
        device_name=DELUGE_FX_NAME,
        device_role="audioFX",
        enabled=True,
        params={
            "device_id": DELUGE_FX_COMPONENT_CID,
            "device_vendor": DELUGE_FX_VENDOR,
            "plugin_version": DELUGE_FX_VERSION,
            "state_path": "plugins/t0_fx.vstpreset",
            "display_name": "Dual FX",
        },
    )
    # Deliberately place audioFX before instrument in TrackPlan.devices to verify builder sorting
    from dataclasses import replace

    t0_dual = replace(t0, devices=(fx_dev, *t0.devices))
    plan_dual = replace(plan, tracks=(t0_dual,))

    proj_el, _ = build_project_element(plan_dual)
    validate_project_xml(serialize_xml_element(proj_el))
    vst_els = proj_el.findall("./Structure/Track[@id='t0']/Channel/Devices/Vst3Plugin")
    assert len(vst_els) == 2
    assert [el.attrib["deviceRole"] for el in vst_els] == ["instrument", "audioFX"]
    assert [el.attrib["id"] for el in vst_els] == ["t0_synth", "t0_fx"]


def test_ws8_cli_and_report_fx_plugin_modes(tmp_path: Path) -> None:
    """CLI --fx-plugin {deluge-fx,native} and report categorization work end-to-end."""
    xml_path = REAL_DIR / "MODULATION_SONG.xml"
    out_fx = tmp_path / "mod_fx.dawproject"
    out_native = tmp_path / "mod_native.dawproject"

    assert main([str(xml_path), "-o", str(out_fx), "--fx-plugin", "deluge-fx", "--validate"]) == 0
    validate_dawproject_zip(out_fx)
    with zipfile.ZipFile(out_fx, "r") as zf:
        assert "plugins/song_fx.vstpreset" in zf.namelist()
        proj_root = ET.fromstring(zf.read("project.xml"))
        master_vst = proj_root.find("./Structure/Track[@id='master']/Channel/Devices/Vst3Plugin")
        assert master_vst is not None
        assert master_vst.attrib["deviceName"] == "DelugeFX"
        assert master_vst.attrib["deviceRole"] == "audioFX"

    rep_fx = default_report_path(out_fx).read_text(encoding="utf-8")
    assert "fx_plugin=deluge-fx" in rep_fx
    assert "DELUGE_FX_MAPPED" in rep_fx

    assert main([str(xml_path), "-o", str(out_native), "--fx-plugin", "native", "--validate"]) == 0
    validate_dawproject_zip(out_native)
    with zipfile.ZipFile(out_native, "r") as zf:
        assert "plugins/song_fx.vstpreset" not in zf.namelist()

    rep_native = default_report_path(out_native).read_text(encoding="utf-8")
    assert "fx_plugin=native" in rep_native

    assert (
        categorize_notice(ConversionNotice(code="DELUGE_FX_MAPPED", message="fx mapped"))
        == "Approximations & Instrument Mapping"
    )
    assert (
        categorize_notice(ConversionNotice(code="DELUGE_FX_AUTOMATION_UNMAPPED", message="fx auto"))
        == "Unmapped Automation & Multi-Clip Params"
    )


@pytest.mark.parametrize("fx_plugin", VALID_FX_PLUGINS)
@pytest.mark.parametrize("fixture_path", [*SYNTHETIC_FIXTURES, *REAL_FIXTURES], ids=lambda p: p.name)
def test_ws8_all_20_fixtures_xsd_and_roundtrip(
    fixture_path: Path, fx_plugin: str, tmp_path: Path
) -> None:
    """All 20 synthetic & real fixtures pass XSD and roundtrip in both deluge-fx and native modes."""
    song = parse_song_file(fixture_path)
    plan = build_song_plan(
        song,
        sd_root=SD_ROOT_DIR,
        title=fixture_path.stem,
        fx_plugin=fx_plugin,
    )
    out_zip = write_dawproject(plan, tmp_path / f"{fixture_path.stem}_{fx_plugin}.dawproject")
    validate_dawproject_zip(out_zip)
    read_proj = read_dawproject(out_zip)
    assert_song_plan_roundtrip(plan, read_proj, beat_tol=1e-6, vel_tol=1.0 / 127.0)


def test_ws8_negative_xsd_vst3_audiofx_mutation() -> None:
    """Negative XSD check: swapping <State> before <Enabled> on audioFX <Vst3Plugin> fails Project.xsd."""
    song = parse_song_file(REAL_DIR / "MODULATION_SONG.xml")
    plan = build_song_plan(song, title="NegFX", fx_plugin="deluge-fx")
    proj_el, _ = build_project_element(plan)
    validate_project_xml(serialize_xml_element(proj_el))

    bad_el = copy.deepcopy(proj_el)
    master_vst = bad_el.find("./Structure/Track[@id='master']/Channel/Devices/Vst3Plugin")
    assert master_vst is not None
    en_el = master_vst.find("Enabled")
    st_el = master_vst.find("State")
    assert en_el is not None and st_el is not None
    master_vst.remove(en_el)
    master_vst.remove(st_el)
    master_vst.append(st_el)
    master_vst.append(en_el)
    with pytest.raises(XMLSchemaValidationError):
        validate_project_xml(serialize_xml_element(bad_el))


def test_ws8_dawproject_py_oracle_loads_deluge_fx_tracks(tmp_path: Path) -> None:
    """Third-party dawproject-py oracle deserializes DelugeFX <Vst3Plugin> on tracks & Master."""
    dawproject = pytest.importorskip("dawproject")
    song = parse_song_file(REAL_DIR / "Test 2.XML")
    plan = build_song_plan(song, sd_root=SD_ROOT_DIR, title="Test2FX", fx_plugin="deluge-fx")
    out_zip = write_dawproject(plan, tmp_path / "test2_fx.dawproject")

    loaded = dawproject.DawProject.load_project(str(out_zip))
    assert loaded is not None
    master_devs = loaded.structure[0].channel.devices
    assert any(getattr(d, "device_id", None) == DELUGE_FX_COMPONENT_CID for d in master_devs)


# ---------------------------------------------------------------------------
# WS-FX3: Real DelugeFX.vst3 Binary End-to-End Verification (Capability-Probed)
# ---------------------------------------------------------------------------


def _resolve_deluge_fx_binaries() -> tuple[Path | None, Path | None, str | None]:
    env_dir = os.environ.get("DELUGE_VST_BUILD_DIR")
    if env_dir:
        build_dir = Path(env_dir)
    else:
        build_dir = Path(__file__).resolve().parents[2] / "deluge-vst" / "build" / "linux-release"
    smoke_host = build_dir / "tests" / "vst3_smoke_host" / "deluge_vst3_smoke_host"
    vst3_bundle = (
        build_dir
        / "plugins"
        / "deluge_fx"
        / "DelugeFX_artefacts"
        / "Release"
        / "VST3"
        / "DelugeFX.vst3"
    )
    missing: list[str] = []
    smoke_host_opt = smoke_host if smoke_host.is_file() else None
    if smoke_host_opt is None:
        missing.append(str(smoke_host))
    vst3_opt = vst3_bundle if vst3_bundle.exists() else None
    if vst3_opt is None:
        missing.append(str(vst3_bundle))
    if env_dir and missing:
        return (
            smoke_host_opt,
            vst3_opt,
            f"DELUGE_VST_BUILD_DIR={env_dir!r} is set but missing binary/bundle: {', '.join(missing)}",
        )
    if smoke_host_opt is not None:
        # Capability probe for --verify-fx-vstpreset
        probe = subprocess.run(
            [str(smoke_host_opt), "--verify-fx-vstpreset"],
            capture_output=True,
            text=True,
            check=False,
            timeout=15,
        )
        if "--verify-fx-vstpreset" not in (probe.stdout + probe.stderr):
            if env_dir:
                return (
                    smoke_host_opt,
                    vst3_opt,
                    "deluge_vst3_smoke_host in DELUGE_VST_BUILD_DIR does not support --verify-fx-vstpreset",
                )
            return None, vst3_opt, None
    return smoke_host_opt, vst3_opt, None


_FX_SMOKE_HOST, _DELUGE_FX_VST3, _DELUGE_FX_ENV_ERROR = _resolve_deluge_fx_binaries()
_FX_PRESET_OK_RE = re.compile(
    r'^FX_PRESET_OK file="([^"]+)" lowRms=([^\s]+) highRms=([^\s]+) peak=([^\s]+)$'
)


@pytest.mark.skipif(
    _DELUGE_FX_ENV_ERROR is None and (_FX_SMOKE_HOST is None or _DELUGE_FX_VST3 is None),
    reason="DelugeFX.vst3 or deluge_vst3_smoke_host (--verify-fx-vstpreset) not built",
)
def test_ws8_real_deluge_fx_vst3_loads_and_processes_all_fx_presets(tmp_path: Path) -> None:
    """Verify every generated DelugeFX .vstpreset across real & synthetic songs loads and processes in DelugeFX.vst3."""
    if _DELUGE_FX_ENV_ERROR is not None:
        pytest.fail(_DELUGE_FX_ENV_ERROR)
    assert _FX_SMOKE_HOST is not None and _DELUGE_FX_VST3 is not None

    extracted_presets: list[Path] = []
    # 1. Real songs with Master/Audio FX
    for fixture_path in (
        REAL_DIR / "MODULATION_SONG.xml",
        REAL_DIR / "Test 2.XML",
        REAL_DIR / "Doot.XML",
        REAL_DIR / "CAL_SONG.XML",
    ):
        song = parse_song_file(fixture_path)
        plan = build_song_plan(song, sd_root=SD_ROOT_DIR, title=fixture_path.stem)
        daw_zip = write_dawproject(plan, tmp_path / f"{fixture_path.stem}.dawproject")
        with zipfile.ZipFile(daw_zip, "r") as zf:
            for ps in plan.plugin_states:
                if ps.class_id != DELUGE_FX_COMPONENT_CID:
                    continue
                dest = tmp_path / f"{fixture_path.stem}__{Path(ps.archive_path).name}"
                dest.write_bytes(zf.read(ps.archive_path))
                extracted_presets.append(dest)

    # 2. Synthetic Kit + Sound(none) + Audio FX song covering LPF, EQ, comp, delay, modfx, clipping, wavefold
    synth_xml = """<?xml version="1.0" encoding="UTF-8"?>
<song firmwareVersion="c1.3.0" inputTickMagnitude="1" lpfMode="24dBDrive" clippingAmount="4">
    <reverb roomSize="1500000000" dampening="800000000" width="2147483647" model="1" />
    <audioCompressor attack="83886080" release="83886080" thresh="268435456" ratio="1073741824" />
    <instruments>
        <audioTrack name="FxAudio" modFXType="chorus">
            <delay pingPong="1" analog="1" syncLevel="6" syncType="10" />
            <defaultParams lpfFrequency="0xF0000000" reverbAmount="0x80000000">
                <equalizer bass="0x18000000" treble="0xF0000000" />
                <delay rate="0x00000000" feedback="0xC0000000" />
            </defaultParams>
        </audioTrack>
        <kit presetName="FxKit" presetFolder="KITS" modFXType="flanger">
            <defaultParams modFXFeedback="0x20000000" bitCrush="0xA0000000" />
            <soundSources>
                <sound name="KICK"><osc1 type="sample" fileName="SAMPLES/KITS/kick.wav" /></sound>
            </soundSources>
        </kit>
        <sound presetName="FxSound" presetFolder="SYNTHS" lpfMode="12db" hpfMode="SVFNotch" filterRoute="para">
            <osc1 type="saw" />
            <defaultParams waveFold="0x40000000" bass="0x10000000" />
        </sound>
    </instruments>
</song>"""
    syn_plan = build_song_plan(
        parse_song_xml(synth_xml),
        sd_root=SD_ROOT_DIR,
        title="SynthFX",
        synth_plugin="none",
        fx_plugin="deluge-fx",
    )
    syn_zip = write_dawproject(syn_plan, tmp_path / "synth_fx.dawproject")
    with zipfile.ZipFile(syn_zip, "r") as zf:
        for ps in syn_plan.plugin_states:
            if ps.class_id != DELUGE_FX_COMPONENT_CID:
                continue
            dest = tmp_path / f"SynthFX__{Path(ps.archive_path).name}"
            dest.write_bytes(zf.read(ps.archive_path))
            extracted_presets.append(dest)

    assert len(extracted_presets) >= 7
    assert any(p.name == "SynthFX__t0_fx.vstpreset" for p in extracted_presets)
    assert any(p.name == "SynthFX__t1_fx.vstpreset" for p in extracted_presets)
    assert any(p.name == "SynthFX__t2_fx.vstpreset" for p in extracted_presets)
    assert any(p.name == "SynthFX__song_fx.vstpreset" for p in extracted_presets)
    assert any(p.name == "MODULATION_SONG__song_fx.vstpreset" for p in extracted_presets)
    assert any(p.name == "Test 2__song_fx.vstpreset" for p in extracted_presets)
    # Test 2.XML has active AUDIO1 (track t5) + Master FX
    test2_track_fx = [p for p in extracted_presets if p.name.startswith("Test 2__t") and p.name.endswith("_fx.vstpreset")]
    assert len(test2_track_fx) >= 1
    cmd = [
        str(_FX_SMOKE_HOST),
        "--no-gui",
        "--verify-fx-vstpreset",
        str(_DELUGE_FX_VST3),
        *(str(p) for p in extracted_presets),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False, timeout=180)
    assert proc.returncode == 0, (
        f"deluge_vst3_smoke_host --verify-fx-vstpreset failed (rc={proc.returncode}):\n"
        f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    )

    seen: set[str] = set()
    for line in proc.stdout.splitlines():
        m = _FX_PRESET_OK_RE.match(line.strip())
        if m is None:
            continue
        fname, low_rms, high_rms, peak = m.groups()
        seen.add(fname)
        assert float(low_rms) > 1e-4
        assert float(peak) <= 4.0
        # Verify SynthFX FxAudio LPF (0xF0000000) actually rolled off 9 kHz relative to 120 Hz!
        if fname.startswith("SynthFX__t0_fx"):
            assert float(low_rms) > float(high_rms) * 2.0
    assert seen == {p.name for p in extracted_presets}


def test_ws8_filter_mode_route_canonicalization_and_sidechain_sync_gating() -> None:
    """FilterMode/FilterRoute canonicalization matches C++ filter_config.cpp; sidechainSyncLevel gated by ducking."""
    song = DelugeSong(input_tick_magnitude=2)

    # FilterMode & FilterRoute case/alias normalization + effective_master with output=None
    out_filters = AudioOutput(
        output_index=0,
        name="FilterAlias",
        lpf_mode="24dbdrive",
        hpf_mode="SVFNotch",
        filter_route="para",
    )
    assert has_active_deluge_fx(out_filters) is True
    root_f = ET.fromstring(build_deluge_fx_preset_xml(out_filters, song))
    ge_f = root_f.find("globalEffectable")
    assert ge_f is not None
    assert ge_f.attrib["lpfMode"] == "24dBDrive"
    assert ge_f.attrib["hpfMode"] == "SVF_Notch"
    assert ge_f.attrib["filterRoute"] == "PARA"

    # Also test remaining aliases on Song (output=None, is_master=False -> effective_master=True)
    song_aliases = DelugeSong(
        lpf_mode="12db",
        hpf_mode="svf_band",
        filter_route="l2h",
        song_params={
            "reverbAmount": _pc("reverbAmount", 0),
            "sidechainCompressorVolume": _pc("sidechainCompressorVolume", 0x40000000),
        },
    )
    root_m = ET.fromstring(build_deluge_fx_preset_xml(None, song_aliases, is_master=False))
    assert root_m.attrib["sidechainDuck"] == "0"
    assert root_m.attrib["sidechainSyncLevel"] == "0"
    assert root_m.attrib["sidechainSyncType"] == "0"
    ge_m = root_m.find("globalEffectable")
    dp_m = root_m.find("./globalEffectable/defaultParams")
    assert ge_m is not None and dp_m is not None
    assert ge_m.attrib["lpfMode"] == "12dB"
    assert ge_m.attrib["hpfMode"] == "SVF_Band"
    assert ge_m.attrib["filterRoute"] == "L2H"
    assert dp_m.attrib["reverbAmount"] == "0x80000000"

    # Non-ducking track with SidechainSpec: <delugeFxPreset> forces syncLevel=0/syncType=0 while preserving <sidechain>
    out_no_duck = AudioOutput(
        output_index=1,
        name="NoDuck",
        sidechain=SidechainSpec(attack=111, release=222, sync_level=7, sync_type=10, volume=0),
    )
    root_nd = ET.fromstring(build_deluge_fx_preset_xml(out_no_duck, song))
    assert root_nd.attrib["sidechainDuck"] == "0"
    assert root_nd.attrib["sidechainSyncLevel"] == "0"
    assert root_nd.attrib["sidechainSyncType"] == "0"
    sc_nd = root_nd.find("./globalEffectable/sidechain")
    assert sc_nd is not None
    # tickMag=2, file syncLevel=7 -> internal=6 -> DelugeFX vst file=7
    assert sc_nd.attrib["syncLevel"] == "7"
    assert sc_nd.attrib["syncType"] == "10"

    # Active ducking via sidechainCompressorVolume with sc_spec=None -> default file syncLevel=6
    out_duck_no_spec = AudioOutput(
        output_index=2,
        name="DuckNoSpec",
        sidechain=None,
        active_params={"sidechainCompressorVolume": _pc("sidechainCompressorVolume", 0x40000000)},
    )
    root_dns = ET.fromstring(build_deluge_fx_preset_xml(out_duck_no_spec, DelugeSong(input_tick_magnitude=1)))
    assert float(root_dns.attrib["sidechainDuck"]) > 0.5
    assert root_dns.attrib["sidechainSyncLevel"] == "6"
    assert root_dns.attrib["sidechainSyncType"] == "0"


def test_ws8_master_automation_unmapped_and_aliased_dedup_and_multi_clip_diffs() -> None:
    """Verify master unmapped automation, zero double-reporting for unmappable FX params, VST3 FX binding vs vol/pan, and merged vol_curve."""
    auto_curve = "0x40000000" + "0000000000000000" + "7FFFFFFF80000060"
    vol_a = "0x20000000"
    vol_b = "0x60000000"
    xml = f"""<?xml version="1.0" encoding="UTF-8"?>
<song firmwareVersion="c1.3.0" timePerTimerTick="229" timerTickFraction="-1342177280" inputTickMagnitude="2">
    <songParams delayFeedback="{auto_curve}" lpfFrequency="{auto_curve}" />
    <instruments>
        <audioTrack name="AliasAudio" clipInstances="0x000000000000018000000000000001800000018000000001">
            <defaultParams volume="{vol_a}" delayRate="{auto_curve}" sidechainCompressorVolume="{auto_curve}" noteProbability="{auto_curve}" />
        </audioTrack>
        <kit name="ArpKit" presetName="ArpKit" presetFolder="KITS" clipInstances="0x000000000000018000000002">
            <arpeggiator mode="arp" numOctaves="2" />
            <defaultParams bass="0x20000000" />
            <soundSources>
                <sound name="KICK"><osc1 type="sample" fileName="SAMPLES/KITS/kick.wav" /></sound>
            </soundSources>
        </kit>
    </instruments>
    <sections><section id="0" numRepeats="1" /></sections>
    <sessionClips>
        <audioClip trackName="AliasAudio" filePath="SAMPLES/AUDIO/loop1.wav" startSamplePos="0" endSamplePos="44100" length="384" section="0">
            <params pan="0x20000000" lpfFrequency="0x40000000" delayRate="{auto_curve}" sidechainCompressorVolume="{auto_curve}" noteProbability="{auto_curve}" />
        </audioClip>
        <audioClip trackName="AliasAudio" filePath="SAMPLES/AUDIO/loop1.wav" startSamplePos="0" endSamplePos="44100" length="384" section="0">
            <params volume="{vol_b}" pan="-0x20000000" lpfFrequency="0x10000000" delayRate="0x10000000" />
        </audioClip>
        <instrumentClip instrumentPresetName="ArpKit" instrumentPresetFolder="KITS" isPlaying="1" length="384" section="0">
            <noteRows>
                <noteRow y="0" muted="0" noteDataWithSplitProb="0x0000000000000060644014000000" />
            </noteRows>
        </instrumentClip>
    </sessionClips>
</song>"""
    song = parse_song_xml(xml)
    plan = build_song_plan(song, sd_root=SD_ROOT_DIR, title="FX Edge Cases")

    # 1. Master automated songParams emit DELUGE_FX_AUTOMATION_UNMAPPED with context="master:<pname>"
    master_unmapped = [
        n for n in plan.notices if n.code == "DELUGE_FX_AUTOMATION_UNMAPPED" and n.context.startswith("master:")
    ]
    assert {n.context for n in master_unmapped} == {"master:delayFeedback", "master:lpfFrequency"}

    # 2. Unmappable noteProbability on t0 reports DELUGE_FX_AUTOMATION_UNMAPPED once, while delayRate & sidechainCompressorVolume bind to DelugeFX
    t0_fx_unmapped = [
        n for n in plan.notices if n.code == "DELUGE_FX_AUTOMATION_UNMAPPED" and n.context.startswith("t0:")
    ]
    assert len(t0_fx_unmapped) == 1
    assert t0_fx_unmapped[0].context.endswith(":noteProbability")

    # 3. Multi-clip static FX diffs & automated FX params bind to DelugeFX vst3_param, while volume & pan stay on Channel
    t0 = plan.tracks[0]
    assert {(e.target_kind, e.param_name) for e in t0.envelopes} == {
        ("param", "volume"),
        ("param", "pan"),
        ("vst3_param", "vst3:delay_rate"),
        ("vst3_param", "vst3:lpf_freq"),
        ("vst3_param", "vst3:sidechain_duck"),
    }
    vol_env = next(e for e in t0.envelopes if e.param_name == "volume")
    assert [p.raw_value for p in vol_env.points] == [0x20000000, 0x60000000]
    for clip in t0.session_clips:
        assert all(
            e.target_kind == "vst3_param" or e.param_name in ("volume", "pan")
            for e in clip.envelopes
        )

    # 4. vol_curve read from merged_output_params when clip0 only specifies partial active params (pan/lpf, not volume)
    from deluge2daw.semantics.unroll import deluge_volume_to_linear

    assert t0.volume_linear == pytest.approx(deluge_volume_to_linear(0x20000000), abs=1e-6)
    assert t0.volume_linear != pytest.approx(0.8, abs=1e-6)

    # 5. KitOutput with arpeggiator preserves t1_arp alongside t1_fx
    t1 = plan.tracks[1]
    assert [d.device_id for d in t1.devices] == ["t1_arp", "t1_fx"]

    # 6. Roundtrip assertion rejects unexpected extra Vst3Plugin
    from dataclasses import replace as dc_replace
    from deluge2daw.dawproject import build_dawproject_bytes
    from deluge2daw.dawproject.reader import ReadDevice

    read_proj = read_dawproject(build_dawproject_bytes(plan))
    assert_song_plan_roundtrip(plan, read_proj)
    assert read_proj.master_track is not None
    stray_vst = ReadDevice(
        id="stray_fx",
        device_tag="Vst3Plugin",
        device_name="Stray",
        device_role="audioFX",
        enabled=True,
    )
    bad_master = dc_replace(read_proj.master_track, devices=(*read_proj.master_track.devices, stray_vst))
    bad_proj = dc_replace(read_proj, master_track=bad_master)
    with pytest.raises(AssertionError, match="Vst3Plugin ID mismatch"):
        assert_song_plan_roundtrip(plan, bad_proj)
