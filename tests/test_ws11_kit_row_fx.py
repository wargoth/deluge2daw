"""WS11: Kit row FX to DelugeFX VST3 conversion, automation, and live VST3 verification."""

from __future__ import annotations

import copy
import os
from pathlib import Path
import re
import subprocess
import xml.etree.ElementTree as ET
import zipfile

import pytest
from xmlschema import XMLSchemaValidationError

from deluge2daw.dawproject import (
    DELUGE_FX_COMPONENT_CID,
    IdAllocator,
    assert_song_plan_roundtrip,
    build_dawproject_bytes,
    build_project_element,
    read_dawproject,
    serialize_xml_element,
    validate_dawproject_zip,
    validate_project_xml,
    write_dawproject,
)
from deluge2daw.deluge import (
    CompressorSpec,
    DelaySpec,
    DelugeSong,
    KitOutput,
    ParamCurve,
    PatchCable,
    SampleDrum,
    SidechainSpec,
    SynthDrum,
    build_drum_deluge_fx_preset_xml,
    drum_sidechain_duck_amount,
    has_active_drum_deluge_fx,
    merged_drum_params,
    parse_song_file,
    parse_song_xml,
)
from deluge2daw.report import render_conversion_report
from deluge2daw.semantics import (
    DELUGE_FX_PARAM_MAP,
    DevicePlan,
    EnvelopePlan,
    EnvelopePointPlan,
    KitDrumPlan,
    SongPlan,
    TrackPlan,
    build_song_plan,
    resolve_drum_vst3_param_baseline_norm,
    resolve_vst3_param_spec,
    scale_deluge_q31_to_vst3_norm,
)
from deluge2daw.semantics.unroll import deluge_volume_to_linear

FIXTURES_DIR = Path(__file__).resolve().parent / "fixtures"
SYNTHETIC_DIR = FIXTURES_DIR / "synthetic"
REAL_DIR = FIXTURES_DIR / "real"
SD_ROOT_DIR = FIXTURES_DIR / "sd_root"


def test_ws11_step1_parse_kit_sound_drum_mod_controllable_fx_fields() -> None:
    """Step 1: Parse filter_route, clipping_amount, delay, sidechain, audio_compressor, stutter on Kit <sound> rows."""
    # 1. SONG009.XML: Kit 0 SampleDrum rows have delay & sidechain (without spurious audio_compressor);
    #    Kit 1 SynthDrum rows have clipping_amount in 2..5.
    song009 = parse_song_file(REAL_DIR / "SONG009.XML")
    kit0 = song009.outputs[0]
    assert isinstance(kit0, KitOutput)
    d9 = kit0.drums[9]
    assert isinstance(d9, SampleDrum)
    assert d9.delay is not None
    assert d9.sidechain is not None
    assert d9.audio_compressor is None

    kit1 = song009.outputs[1]
    assert isinstance(kit1, KitOutput)
    synth_clips = [d.clipping_amount for d in kit1.drums if isinstance(d, SynthDrum)]
    assert any(2 <= c <= 5 for c in synth_clips)

    # 2. Multisample_Template_Full_Bar.XML: Kit drums with audio_compressor, stutter, sidechain
    ms_song = parse_song_file(REAL_DIR / "Multisample_Template_Full_Bar.XML")
    all_drums = [d for out in ms_song.outputs if isinstance(out, KitOutput) for d in out.drums]
    assert any(getattr(d, "audio_compressor", None) is not None for d in all_drums)
    assert any(getattr(d, "stutter", None) is not None for d in all_drums)
    assert any(getattr(d, "sidechain", None) is not None for d in all_drums)

    # 3. Synthetic SampleDrum with all 6 FX fields
    syn_xml = """<?xml version="1.0" encoding="UTF-8"?>
<song firmwareVersion="c1.3.0" inputTickMagnitude="2">
    <instruments>
        <kit presetName="FX_DRUM" presetFolder="KITS">
            <soundSources>
                <sound name="FX_KICK" filterRoute="PARA" clippingAmount="6">
                    <osc1 type="sample" fileName="SAMPLES/KITS/kick.wav" />
                    <delay pingPong="1" analog="1" syncLevel="7" syncType="10" />
                    <sidechain attack="100" release="200" syncLevel="6" syncType="19" volume="536870912" />
                    <audioCompressor attack="83886080" release="83886080" thresh="268435456" ratio="1073741824" compHPF="100" compBlend="2147483647" />
                    <stutter quantized="0" reverse="1" pingPong="1" />
                </sound>
            </soundSources>
        </kit>
    </instruments>
</song>"""
    syn_song = parse_song_xml(syn_xml)
    kit_syn = syn_song.outputs[0]
    assert isinstance(kit_syn, KitOutput)
    sd = kit_syn.drums[0]
    assert isinstance(sd, SampleDrum)
    assert sd.filter_route == "PARA"
    assert sd.clipping_amount == 6
    assert sd.delay is not None and sd.delay.analog is True and sd.delay.sync_type == 10
    assert sd.sidechain is not None and sd.sidechain.volume == 536870912 and sd.sidechain.sync_type == 19
    assert sd.audio_compressor is not None and sd.audio_compressor.thresh == 268435456
    assert sd.stutter is not None and sd.stutter.reversed is True and sd.stutter.ping_pong is True


def _pc(name: str, val: int) -> ParamCurve:
    return ParamCurve(name=name, current_value=val)


def test_ws11_step2_neutrality_qfx_and_compressor_cable_ducking() -> None:
    """Step 2: Neutral rows skipped, Q-FX1..Q-FX9 & compressor patch cables honored, baseline matches preset XML."""
    # Neutral real fixtures -> zero active SampleDrum rows
    for fname in ("Doot.XML", "Test 2.XML"):
        s = parse_song_file(REAL_DIR / fname)
        for out in s.outputs:
            if isinstance(out, KitOutput):
                for d in out.drums:
                    if isinstance(d, SampleDrum):
                        assert has_active_drum_deluge_fx(d) is False, f"{fname} drum {d.name} unexpectedly active"

    s08 = parse_song_file(SYNTHETIC_DIR / "08_kit_drumindex_and_choke.xml")
    assert isinstance(s08.outputs[0], KitOutput)
    for d in s08.outputs[0].drums:
        if isinstance(d, SampleDrum):
            assert has_active_drum_deluge_fx(d) is False

    # SONG001.XML: t3_d4 (CABA) & t4_d6 (CLAV) active; t4_d0 (KICK) & t4_d1 (SNARE) neutral despite volume automation
    s001 = parse_song_file(REAL_DIR / "SONG001.XML")
    kit3 = s001.outputs[3]
    kit4 = s001.outputs[4]
    assert isinstance(kit3, KitOutput) and isinstance(kit4, KitOutput)
    assert isinstance(kit3.drums[4], SampleDrum) and has_active_drum_deluge_fx(kit3.drums[4]) is True
    assert isinstance(kit4.drums[0], SampleDrum) and has_active_drum_deluge_fx(kit4.drums[0], {"volume"}) is False
    assert isinstance(kit4.drums[1], SampleDrum) and has_active_drum_deluge_fx(kit4.drums[1], {"volume"}) is False
    clav = kit4.drums[6]
    assert isinstance(clav, SampleDrum)
    assert has_active_drum_deluge_fx(clav) is True
    assert drum_sidechain_duck_amount(clav) == pytest.approx(0x04800000 / 2147483647.0, abs=1e-6)

    # SONG009.XML: t0_d9 (META) active
    s009 = parse_song_file(REAL_DIR / "SONG009.XML")
    assert isinstance(s009.outputs[0], KitOutput)
    assert isinstance(s009.outputs[0].drums[9], SampleDrum)
    assert has_active_drum_deluge_fx(s009.outputs[0].drums[9]) is True

    # Synthetic SampleDrum whose ONLY active FX is <patchCable source="compressor" destination="volumePostReverbSend">
    cable_only_drum = SampleDrum(
        drum_index=0,
        name="CableDuck",
        patch_cables=(
            PatchCable(source="compressor", destination="volumePostReverbSend", amount=0x20000000),
        ),
    )
    assert has_active_drum_deluge_fx(cable_only_drum) is True
    cable_root = ET.fromstring(build_drum_deluge_fx_preset_xml(cable_only_drum, DelugeSong(input_tick_magnitude=1)))
    assert float(cable_root.attrib["sidechainDuck"]) == pytest.approx(0x20000000 / 2147483647.0, abs=1e-5)
    assert int(cable_root.attrib["sidechainSyncLevel"]) > 0
    assert cable_root.attrib["sidechainSyncType"] == "0"

    # Q-FX1..Q-FX9 & baseline agreement on rich SampleDrum
    rich_drum = SampleDrum(
        drum_index=0,
        name="RichDrum",
        lpf_mode="12db",
        hpf_mode="SVFNotch",
        filter_route="para",
        delay=DelaySpec(sync_level=7, sync_type=10, analog=True),
        audio_compressor=CompressorSpec(thresh=0x20000000),
        sidechain=SidechainSpec(sync_level=6, sync_type=19, volume=0),
        patch_cables=(PatchCable(source="compressor", destination="volumePostReverbSend", amount=0x10000000),),
        default_params={
            "volume": _pc("volume", 0x30000000),
            "pan": _pc("pan", -0x20000000),
            "lpfFrequency": _pc("lpfFrequency", 0x10000000),
            "bass": _pc("bass", 0x18000000),
            "compressorShape": _pc("compressorShape", -0x10000000),
        },
        active_params={
            "lpfFrequency": _pc("lpfFrequency", 0x20000000),
        },
    )
    # Q-FX5 partial overlay preserves bass & compressorShape from default_params
    merged = merged_drum_params(rich_drum)
    assert merged["bass"].current_value == 0x18000000
    assert merged["lpfFrequency"].current_value == 0x20000000

    preset_xml = build_drum_deluge_fx_preset_xml(rich_drum, DelugeSong(input_tick_magnitude=1))
    root = ET.fromstring(preset_xml)
    assert root.attrib["wavefold"] == "0"
    assert float(root.attrib["sidechainDuck"]) == pytest.approx(0x10000000 / 2147483647.0, abs=1e-5)
    assert root.attrib["sidechainSyncLevel"] == "6"
    assert root.attrib["sidechainSyncType"] == "2"

    ge = root.find("globalEffectable")
    dp = root.find("./globalEffectable/defaultParams")
    ac = root.find("./globalEffectable/audioCompressor")
    assert ge is not None and dp is not None and ac is not None
    assert ge.attrib["lpfMode"] == "12dB"
    assert ge.attrib["hpfMode"] == "SVF_Notch"
    assert ge.attrib["filterRoute"] == "PARA"
    # Q-FX4: unity volume & center pan
    assert dp.attrib["volume"] == "0x00000000"
    assert dp.attrib["pan"] == "0x00000000"
    # Q-FX5/6: compressorShape -> sidechainCompressorShape
    assert dp.attrib["sidechainCompressorShape"] == "0xF0000000"
    # Q-FX3: decimal <audioCompressor> synced with hex compressorThreshold
    assert ac.attrib["thresh"] == str(0x20000000)
    assert dp.attrib["compressorThreshold"] == "0x20000000"

    # Baseline agreement for VST3 specs
    for pname in ("lpfFrequency", "bass", "compressorThreshold", "compressorShape", "waveFold", "reverbAmount"):
        spec = resolve_vst3_param_spec("deluge-fx", pname)
        assert spec is not None
        baseline = resolve_drum_vst3_param_baseline_norm(spec, rich_drum)
        if pname in merged:
            expected = scale_deluge_q31_to_vst3_norm(merged[pname].current_value, spec.scaling)
        elif pname == "compressorThreshold":
            expected = scale_deluge_q31_to_vst3_norm(0x20000000, "q31_positive")
        elif pname == "waveFold":
            expected = 0.0
        else:
            expected = 0.0
        assert baseline == pytest.approx(expected, abs=1e-6)

    duck_spec = resolve_vst3_param_spec("deluge-fx", "sidechainCompressorVolume")
    assert duck_spec is not None
    assert resolve_drum_vst3_param_baseline_norm(duck_spec, rich_drum) == pytest.approx(
        float(root.attrib["sidechainDuck"]), abs=1e-6
    )
    assert "volume" not in DELUGE_FX_PARAM_MAP


def test_ws11_step3_and_step5_real_song001_and_song009_kit_row_fx(tmp_path: Path) -> None:
    """Real fixtures SONG001.XML & SONG009.XML attach row DelugeFX, channel volume envelopes, and report entries."""
    # 1. SONG001.XML
    s001 = parse_song_file(REAL_DIR / "SONG001.XML")
    p001 = build_song_plan(s001, sd_root=SD_ROOT_DIR, title="SONG001")
    z001 = write_dawproject(p001, tmp_path / "song001.dawproject")
    validate_dawproject_zip(z001)
    r001 = read_dawproject(z001)
    assert_song_plan_roundtrip(p001, r001)

    t3 = next(t for t in p001.tracks if t.track_id == "t3")
    t4 = next(t for t in p001.tracks if t.track_id == "t4")
    # Parent Kit buses remain dry (no DelugeFX)
    assert not any(d.device_name == "DelugeFX" for d in t3.devices)
    assert not any(d.device_name == "DelugeFX" for d in t4.devices)

    t3_children = {c.track_id: c for c in t3.child_tracks}
    t4_children = {c.track_id: c for c in t4.child_tracks}

    # t3_d4 (CABA) & t4_d6 (CLAV) receive DelugeFX
    assert [d.device_id for d in t3_children["t3_d4"].devices] == ["t3_d4_fx"]
    assert [d.device_id for d in t4_children["t4_d6"].devices] == ["t4_d6_fx"]
    t4_d6_ps = next(ps for ps in p001.plugin_states if ps.device_id == "t4_d6_fx")
    t4_d6_root = ET.fromstring(t4_d6_ps.state_xml)
    assert float(t4_d6_root.attrib["sidechainDuck"]) == pytest.approx(0x04800000 / 2147483647.0, abs=1e-5)
    assert any(
        n.code == "SIDECHAIN_ROUTING_UNSUPPORTED" and n.context == "t4_d6"
        for n in p001.notices
    )

    # Dry rows with volume automation (t4_d0, t4_d1) get NO DelugeFX but DO get volume EnvelopePlan
    assert t4_children["t4_d0"].devices == ()
    assert t4_children["t4_d1"].devices == ()
    assert [e.param_name for e in t4_children["t4_d0"].envelopes] == ["volume"]
    assert [e.param_name for e in t4_children["t4_d1"].envelopes] == ["volume"]
    assert [e.param_name for e in t4_children["t4_d6"].envelopes] == ["volume"]

    # 2. SONG009.XML
    s009 = parse_song_file(REAL_DIR / "SONG009.XML")
    p009 = build_song_plan(s009, sd_root=SD_ROOT_DIR, title="SONG009")
    z009 = write_dawproject(p009, tmp_path / "song009.dawproject")
    validate_dawproject_zip(z009)
    r009 = read_dawproject(z009)
    assert_song_plan_roundtrip(p009, r009)

    t0 = next(t for t in p009.tracks if t.track_id == "t0")
    assert not any(d.device_name == "DelugeFX" for d in t0.devices)
    t0_d9 = next(c for c in t0.child_tracks if c.track_id == "t0_d9")
    assert [d.device_id for d in t0_d9.devices] == ["t0_d9_fx"]
    assert [p.apvts_id for p in t0_d9.devices[0].vst3_parameters] == ["reverb_amount"]
    assert [(e.target_kind, e.param_name) for e in t0_d9.envelopes] == [
        ("vst3_param", "vst3:reverb_amount")
    ]

    # Step 5: Report surfaces row DelugeFX in ### Kit Drum Inventory (and omits in group-notes / native)
    rep_both = render_conversion_report(p009, song=s009)
    assert "DelugeFX (VST3, plugins/t0_d9_fx.vstpreset, 1 automated params)" in rep_both

    p009_notes = build_song_plan(s009, sd_root=SD_ROOT_DIR, kit_mode="group-notes")
    assert "plugins/t0_d9_fx.vstpreset" not in render_conversion_report(p009_notes, song=s009)
    p009_native = build_song_plan(s009, sd_root=SD_ROOT_DIR, fx_plugin="native")
    assert "plugins/t0_d9_fx.vstpreset" not in render_conversion_report(p009_native, song=s009)


def test_ws11_bus_and_row_simultaneous_fx_and_automation_no_wipeout(tmp_path: Path) -> None:
    """Critical regression guard: active parent bus DelugeFX re-bind MUST NOT erase child row envelopes."""
    c_lpf = "0x10000000" + "1000000000000000" + "6000000080000060"
    c_vol = "0x30000000" + "2000000000000000" + "7000000080000060"
    c_delay = "0x10000000" + "2000000000000000" + "5000000080000060"
    xml = f"""<?xml version="1.0" encoding="UTF-8"?>
<song firmwareVersion="c1.3.0" timePerTimerTick="229" timerTickFraction="-1342177280" inputTickMagnitude="2">
    <instruments>
        <kit presetName="BUS_AND_ROW_KIT" presetFolder="KITS" modFXType="chorus" clipInstances="0x000000000000018000000000">
            <audioCompressor attack="83886080" release="83886080" thresh="268435456" ratio="1073741824" />
            <defaultParams modFXDepth="0x30000000" delayFeedback="{c_delay}" />
            <soundSources>
                <sound name="KICK_FX">
                    <osc1 type="sample" fileName="SAMPLES/KITS/kick.wav" />
                    <defaultParams lpfFrequency="{c_lpf}" reverbAmount="0xA0000000" bass="0x18000000" volume="{c_vol}" />
                </sound>
                <sound name="DRY_SNARE">
                    <osc1 type="sample" fileName="SAMPLES/KITS/snare.wav" />
                </sound>
            </soundSources>
        </kit>
    </instruments>
    <sections><section id="0" numRepeats="1" /></sections>
    <sessionClips>
        <instrumentClip instrumentPresetName="BUS_AND_ROW_KIT" instrumentPresetFolder="KITS" isPlaying="1" length="384" section="0">
            <kitParams modFXDepth="0x30000000" delayFeedback="{c_delay}" />
            <noteRows>
                <noteRow drumIndex="0" muted="0" noteDataWithSplitProb="0x0000000000000060644014000000">
                    <soundParams lpfFrequency="{c_lpf}" reverbAmount="0xA0000000" bass="0x18000000" volume="{c_vol}" />
                </noteRow>
                <noteRow drumIndex="1" muted="0" noteDataWithSplitProb="0x0000006000000060644014000000" />
            </noteRows>
        </instrumentClip>
    </sessionClips>
</song>"""
    plan = build_song_plan(parse_song_xml(xml), sd_root=SD_ROOT_DIR, title="BusAndRow")
    out_zip = write_dawproject(plan, tmp_path / "bus_and_row.dawproject")
    validate_dawproject_zip(out_zip)
    read_proj = read_dawproject(out_zip)
    assert_song_plan_roundtrip(plan, read_proj)

    t0 = plan.tracks[0]
    assert [d.device_id for d in t0.devices] == ["t0_fx"]
    assert [(e.target_kind, e.param_name) for e in t0.envelopes] == [
        ("vst3_param", "vst3:delay_amount")
    ]

    children = {c.track_id: c for c in t0.child_tracks}
    d0 = children["t0_d0"]
    d1 = children["t0_d1"]
    assert [d.device_id for d in d0.devices] == ["t0_d0_fx"]
    assert d1.devices == ()
    assert {(e.target_kind, e.param_name) for e in d0.envelopes} == {
        ("param", "volume"),
        ("vst3_param", "vst3:lpf_freq"),
    }
    # Verify neither preset bakes non-unity volume/pan
    for dev_id in ("t0_fx", "t0_d0_fx"):
        ps = next(p for p in plan.plugin_states if p.device_id == dev_id)
        dp = ET.fromstring(ps.state_xml).find("./globalEffectable/defaultParams")
        assert dp is not None
        assert dp.attrib["volume"] == "0x00000000"
        assert dp.attrib["pan"] == "0x00000000"


def test_ws11_row_automation_polyrhythm_last_iterance_absent_diff_dedup_and_no_leak(tmp_path: Path) -> None:
    """Cover row length_ticks + LAST iterance, 7-bit simplification, absent-from-baseline diff, unmapped dedup, and no session leak."""
    # Staircase 7-bit linear automation on row length=192 ticks (2 beats), plus unmappable env1Decay & pitchAdjust
    # 5 points across 0..144 ticks with a collinear middle point so simplification keeps endpoints accurately
    c_lpf = (
        "0x10000000"
        + "1000000000000000"
        + "2000000080000030"
        + "3000000080000060"
        + "4000000080000090"
    )
    c_rev = "0x00000000" + "0000000000000000" + "6000000080000060"
    c_vol = "0x20000000" + "2000000000000000" + "7000000080000060"
    c_pan = "0xC0000000" + "C000000000000000" + "4000000080000060"
    c_dfb = "0x90000000" + "9000000000000000" + "E000000080000060"
    c_bass = "0xE0000000" + "E000000000000000" + "2000000080000060"
    c_shape = "0xA0000000" + "A000000000000000" + "5000000080000060"
    c_unmap = "0x10000000" + "1000000000000000" + "6000000080000060"

    # 1. Polyrhythmic row (length=192=2 beats inside 384=4 beat clip) with LAST iterance (preset 37 = 0x25),
    #    12-beat arrangement placement (Clip 0 @ [0, 8), Clip 1 @ [8, 12)) where Clip 1 introduces absent hpfFrequency
    #    and resets automated params back to baseline!
    xml = f"""<?xml version="1.0" encoding="UTF-8"?>
<song firmwareVersion="c1.3.0" timePerTimerTick="229" timerTickFraction="-1342177280" inputTickMagnitude="2">
    <instruments>
        <kit presetName="POLY_KIT" presetFolder="KITS"
             clipInstances="0x000000000000030000000000000003000000018000000001">
            <soundSources>
                <sound name="LEAD_DRUM">
                    <osc1 type="sample" fileName="SAMPLES/KITS/kick.wav" />
                    <defaultParams volume="0x20000000" pan="0x00000000" lpfFrequency="0x40000000" />
                </sound>
            </soundSources>
        </kit>
    </instruments>
    <sections><section id="0" numRepeats="1" /><section id="1" numRepeats="1" /></sections>
    <sessionClips>
        <instrumentClip instrumentPresetName="POLY_KIT" instrumentPresetFolder="KITS" isPlaying="1" length="384" section="0">
            <noteRows>
                <noteRow drumIndex="0" length="192" muted="0"
                         noteDataWithIteranceAndFill="0x0000000000000030644014000000000060000000306440142500">
                    <soundParams
                        volume="{c_vol}"
                        pan="{c_pan}"
                        lpfFrequency="{c_lpf}"
                        reverbAmount="{c_rev}"
                        delayFeedback="{c_dfb}"
                        bass="{c_bass}"
                        compressorShape="{c_shape}"
                        env1Decay="{c_unmap}"
                        pitchAdjust="{c_unmap}" />
                </noteRow>
            </noteRows>
        </instrumentClip>
        <instrumentClip instrumentPresetName="POLY_KIT" instrumentPresetFolder="KITS" isPlaying="0" length="384" section="1">
            <noteRows>
                <noteRow drumIndex="0" muted="0" noteDataWithSplitProb="0x0000000000000030644014000000">
                    <soundParams hpfFrequency="0x00000000" />
                </noteRow>
            </noteRows>
        </instrumentClip>
    </sessionClips>
</song>"""
    plan = build_song_plan(parse_song_xml(xml), sd_root=SD_ROOT_DIR, title="PolyLast")
    out_zip = write_dawproject(plan, tmp_path / "poly_last.dawproject")
    validate_dawproject_zip(out_zip)
    read_proj = read_dawproject(out_zip)
    assert_song_plan_roundtrip(plan, read_proj)

    # Unmapped notices for env1Decay and pitchAdjust emitted EXACTLY ONCE each (no double report from active_params)
    unmapped = [n for n in plan.notices if n.code == "DELUGE_FX_AUTOMATION_UNMAPPED"]
    assert sorted(n.context.split(":")[-1] for n in unmapped) == ["env1Decay", "pitchAdjust"]

    d0 = next(c for c in plan.tracks[0].child_tracks if c.track_id == "t0_d0")
    envs = {e.param_name: e for e in d0.envelopes}
    assert set(envs.keys()) == {
        "volume",
        "pan",
        "vst3:bass",
        "vst3:delay_amount",
        "vst3:hpf_freq",
        "vst3:lpf_freq",
        "vst3:reverb_amount",
        "vst3:sidechain_shape",
    }

    # Check row loop length tiling (2 beats across [0, 8) = 4 cycles) AND baseline reset at t=8.0
    assert any(
        abs(p.value - deluge_volume_to_linear(0x70000000)) < 1e-4
        for p in envs["volume"].points
    )
    lpf_pts = envs["vst3:lpf_freq"].points
    assert any(abs(p.time_beats - 2.0) < 1e-6 for p in lpf_pts)
    assert any(abs(p.time_beats - 4.0) < 1e-6 for p in lpf_pts)
    assert any(abs(p.time_beats - 6.0) < 1e-6 for p in lpf_pts)
    assert any(abs(p.time_beats - 8.0) < 1e-6 for p in lpf_pts)
    # Check hpf_freq absent from Clip 0 & defaultParams still triggers DelugeFX diff at t=8.0
    hpf_pts = envs["vst3:hpf_freq"].points
    assert [(p.time_beats, p.is_interpolated) for p in hpf_pts] == [(0.0, False), (8.0, False)]
    assert hpf_pts[0].value == pytest.approx(0.0, abs=1e-6)
    assert hpf_pts[1].value == pytest.approx(0.5, abs=1e-6)

    # 2. Session Clip 0 automation must NOT leak onto Arrangement that only plays dry Clip 1
    leak_xml = f"""<?xml version="1.0" encoding="UTF-8"?>
<song firmwareVersion="c1.3.0" timePerTimerTick="229" timerTickFraction="-1342177280" inputTickMagnitude="2">
    <instruments>
        <kit presetName="NO_LEAK_KIT" presetFolder="KITS" clipInstances="0x000000000000018000000001">
            <soundSources>
                <sound name="KICK">
                    <osc1 type="sample" fileName="SAMPLES/KITS/kick.wav" />
                </sound>
            </soundSources>
        </kit>
    </instruments>
    <sections><section id="0" numRepeats="1" /><section id="1" numRepeats="1" /></sections>
    <sessionClips>
        <instrumentClip instrumentPresetName="NO_LEAK_KIT" instrumentPresetFolder="KITS" isPlaying="1" length="384" section="0">
            <noteRows>
                <noteRow drumIndex="0" muted="0" noteDataWithSplitProb="0x0000000000000030644014000000">
                    <soundParams volume="{c_vol}" lpfFrequency="{c_lpf}" env1Decay="{c_unmap}" />
                </noteRow>
            </noteRows>
        </instrumentClip>
        <instrumentClip instrumentPresetName="NO_LEAK_KIT" instrumentPresetFolder="KITS" isPlaying="0" length="384" section="1">
            <noteRows>
                <noteRow drumIndex="0" muted="0" noteDataWithSplitProb="0x0000000000000030644014000000" />
            </noteRows>
        </instrumentClip>
    </sessionClips>
</song>"""
    leak_plan = build_song_plan(parse_song_xml(leak_xml), sd_root=SD_ROOT_DIR, title="NoLeak")
    leak_d0 = next(c for c in leak_plan.tracks[0].child_tracks if c.track_id == "t0_d0")
    assert leak_d0.envelopes == ()


@pytest.mark.parametrize("kit_mode", ["both", "group-audio", "group-notes"])
@pytest.mark.parametrize("fx_plugin", ["deluge-fx", "native"])
def test_ws11_kit_mode_fx_plugin_matrix_and_packaging_override(
    kit_mode: str,
    fx_plugin: str,
    tmp_path: Path,
) -> None:
    """Matrix over kit_mode x fx_plugin plus packaging-time kit_mode='group-notes' override drops orphan presets."""
    song = parse_song_file(REAL_DIR / "SONG009.XML")
    plan = build_song_plan(song, sd_root=SD_ROOT_DIR, kit_mode=kit_mode, fx_plugin=fx_plugin)
    out_zip = write_dawproject(plan, tmp_path / f"s009_{kit_mode}_{fx_plugin}.dawproject", kit_mode=kit_mode)
    validate_dawproject_zip(out_zip)
    assert_song_plan_roundtrip(plan, read_dawproject(out_zip))

    with zipfile.ZipFile(out_zip, "r") as zf:
        names = set(zf.namelist())
    if fx_plugin == "deluge-fx" and kit_mode in ("both", "group-audio"):
        assert "plugins/t0_d9_fx.vstpreset" in names
    else:
        assert not any("_d" in n and n.endswith("_fx.vstpreset") for n in names)
        assert not any("_d" in ps.archive_path for ps in plan.plugin_states)

    # Packaging-time override: plan built with kit_mode="both", packaged with kit_mode="group-notes"
    if kit_mode == "both" and fx_plugin == "deluge-fx":
        override_bytes = build_dawproject_bytes(plan, kit_mode="group-notes")
        override_zip = tmp_path / "override_group_notes.dawproject"
        override_zip.write_bytes(override_bytes)
        validate_dawproject_zip(override_zip)
        with zipfile.ZipFile(override_zip, "r") as zf:
            ov_names = set(zf.namelist())
        assert not any("_d" in n and n.endswith("_fx.vstpreset") for n in ov_names)


def test_ws11_negative_xsd_fail_fast_keyerror_and_dawproject_py_oracle(tmp_path: Path) -> None:
    """Red-then-green negative XSD, fail-fast KeyError on unresolved child vst3_param, and dawproject-py oracle."""
    song = parse_song_file(REAL_DIR / "SONG009.XML")
    plan = build_song_plan(song, sd_root=SD_ROOT_DIR, title="SONG009")
    proj_el, _ = build_project_element(plan)
    validate_project_xml(serialize_xml_element(proj_el))

    # 1. Negative XSD: move <Parameters> after <Enabled> on child track t0_d9's <Vst3Plugin>
    bad_el = copy.deepcopy(proj_el)
    child_vst = bad_el.find(".//Track[@id='t0_d9']/Channel/Devices/Vst3Plugin")
    assert child_vst is not None
    params_el = child_vst.find("Parameters")
    assert params_el is not None
    child_vst.remove(params_el)
    child_vst.append(params_el)
    with pytest.raises(XMLSchemaValidationError):
        validate_project_xml(serialize_xml_element(bad_el))

    # 2. Fail-fast KeyError when child TrackPlan has vst3_param envelope without matching Vst3ParameterPlan
    broken_plan = SongPlan(
        title="BrokenChildVst",
        tracks=(
            TrackPlan(
                track_id="t0",
                output_index=0,
                name="Kit",
                track_type="kit",
                content_type="tracks",
                kit_drums=(KitDrumPlan(drum_index=0, pad_note=36, name="KICK", drum_type="sample"),),
                child_tracks=(
                    TrackPlan(
                        track_id="t0_d0",
                        output_index=0,
                        name="KICK",
                        track_type="kit_drum_audio",
                        content_type="audio",
                        devices=(
                            DevicePlan(
                                device_id="t0_d0_fx",
                                device_type="vst3",
                                device_name="DelugeFX",
                                device_role="audioFX",
                                params={"state_path": "plugins/t0_d0_fx.vstpreset"},
                                vst3_parameters=(),
                            ),
                        ),
                        envelopes=(
                            EnvelopePlan(
                                param_name="vst3:lpf_freq",
                                target_kind="vst3_param",
                                unit="normalized",
                                points=(EnvelopePointPlan(time_beats=0.0, value=0.5),),
                            ),
                        ),
                    ),
                ),
            ),
        ),
    )
    with pytest.raises(KeyError, match="vst3:lpf_freq"):
        build_project_element(broken_plan, ids=IdAllocator())

    # 3. dawproject-py oracle
    dawproject = pytest.importorskip("dawproject")
    out_zip = write_dawproject(plan, tmp_path / "s009_oracle.dawproject")
    loaded = dawproject.DawProject.load_project(str(out_zip))
    assert loaded is not None
    kit_trk = next(t for t in loaded.structure if getattr(t, "name", None) == "014")
    d9_trk = next(ct for ct in kit_trk.tracks if getattr(ct, "name", None) == "META")
    d9_devs = d9_trk.channel.devices
    assert any(getattr(d, "device_name", None) == "DelugeFX" for d in d9_devs)


def _resolve_live_fx_binaries() -> tuple[Path | None, Path | None, str | None]:
    env_dir = os.environ.get("DELUGE_VST_BUILD_DIR")
    build_dir = (
        Path(env_dir)
        if env_dir
        else Path(__file__).resolve().parents[2] / "deluge-vst" / "build" / "linux-release"
    )
    smoke_host = build_dir / "tests" / "vst3_smoke_host" / "deluge_vst3_smoke_host"
    fx_vst3 = (
        build_dir / "plugins" / "deluge_fx" / "DelugeFX_artefacts" / "Release" / "VST3" / "DelugeFX.vst3"
    )
    missing = [str(p) for p in (smoke_host, fx_vst3) if not p.exists()]
    if missing:
        if env_dir:
            return None, None, f"DELUGE_VST_BUILD_DIR={env_dir!r} missing: {', '.join(missing)}"
        return None, None, None
    return smoke_host, fx_vst3, None


_LIVE_SMOKE_HOST, _LIVE_FX_VST3, _LIVE_ENV_ERR = _resolve_live_fx_binaries()
_FX_PRESET_OK_RE = re.compile(
    r'^FX_PRESET_OK file="([^"]+)" lowRms=([^\s]+) highRms=([^\s]+) peak=([^\s]+)$'
)
_AUTO_OK_RE = re.compile(
    r"^AUTO_OK kind=(synth|fx) paramID=(\d+) rmsA=([^\s]+) rmsB=([^\s]+) diffRms=([^\s]+) maxDiff=([^\s]+)$"
)


@pytest.mark.skipif(
    _LIVE_ENV_ERR is None and (_LIVE_SMOKE_HOST is None or _LIVE_FX_VST3 is None),
    reason="DelugeFX.vst3 or deluge_vst3_smoke_host not built",
)
def test_ws11_live_deluge_fx_vst3_kit_row_presets_and_automation(tmp_path: Path) -> None:
    """Verify every generated Kit row t*_d*_fx.vstpreset loads, processes, and automates in live DelugeFX.vst3."""
    if _LIVE_ENV_ERR is not None:
        pytest.fail(_LIVE_ENV_ERR)
    assert _LIVE_SMOKE_HOST is not None and _LIVE_FX_VST3 is not None

    extracted: list[Path] = []
    t0_d9_preset: Path | None = None
    for fname in ("SONG001.XML", "SONG009.XML"):
        song = parse_song_file(REAL_DIR / fname)
        plan = build_song_plan(song, sd_root=SD_ROOT_DIR, title=fname)
        dz = write_dawproject(plan, tmp_path / f"{fname}.dawproject")
        with zipfile.ZipFile(dz, "r") as zf:
            for ps in plan.plugin_states:
                if ps.class_id == DELUGE_FX_COMPONENT_CID and "_d" in ps.device_id:
                    out_p = tmp_path / f"{Path(fname).stem}__{Path(ps.archive_path).name}"
                    out_p.write_bytes(zf.read(ps.archive_path))
                    extracted.append(out_p)
                    if out_p.name == "SONG009__t0_d9_fx.vstpreset":
                        t0_d9_preset = out_p

    # Synthetic multi-FX Kit row (LPF + EQ + delay + reverb + clipping + comp)
    syn_xml = """<?xml version="1.0" encoding="UTF-8"?>
<song firmwareVersion="c1.3.0" inputTickMagnitude="1">
    <reverb roomSize="1500000000" dampening="800000000" width="2147483647" model="1" />
    <instruments>
        <kit presetName="MultiRowFX" presetFolder="KITS">
            <soundSources>
                <sound name="LPF_ROW" clippingAmount="4">
                    <osc1 type="sample" fileName="SAMPLES/KITS/kick.wav" />
                    <delay pingPong="1" analog="1" syncLevel="6" syncType="10" />
                    <audioCompressor attack="83886080" release="83886080" thresh="268435456" ratio="1073741824" />
                    <defaultParams lpfFrequency="0xF0000000" reverbAmount="0x80000000">
                        <equalizer bass="0x18000000" treble="0xF0000000" />
                        <delay rate="0x00000000" feedback="0xC0000000" />
                    </defaultParams>
                </sound>
            </soundSources>
        </kit>
    </instruments>
</song>"""
    syn_plan = build_song_plan(parse_song_xml(syn_xml), sd_root=SD_ROOT_DIR, title="MultiRowFX")
    syn_zip = write_dawproject(syn_plan, tmp_path / "multi_row_fx.dawproject")
    with zipfile.ZipFile(syn_zip, "r") as zf:
        for ps in syn_plan.plugin_states:
            if ps.class_id == DELUGE_FX_COMPONENT_CID and "_d" in ps.device_id:
                out_p = tmp_path / f"MultiRowFX__{Path(ps.archive_path).name}"
                out_p.write_bytes(zf.read(ps.archive_path))
                extracted.append(out_p)

    assert len(extracted) >= 4
    assert t0_d9_preset is not None

    proc = subprocess.run(
        [
            str(_LIVE_SMOKE_HOST),
            "--no-gui",
            "--verify-fx-vstpreset",
            str(_LIVE_FX_VST3),
            *(str(p) for p in extracted),
        ],
        capture_output=True,
        text=True,
        check=False,
        timeout=180,
    )
    assert proc.returncode == 0, f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    seen: set[str] = set()
    for line in proc.stdout.splitlines():
        m = _FX_PRESET_OK_RE.match(line.strip())
        if m is None:
            continue
        fname, low_rms, high_rms, peak = m.groups()
        seen.add(fname)
        assert float(low_rms) > 1e-4
        assert float(peak) <= 4.0
        if fname.startswith("MultiRowFX__t0_d0_fx"):
            assert float(low_rms) > float(high_rms) * 2.0
    assert seen == {p.name for p in extracted}

    # Verify live automation on t0_d9_fx.vstpreset (reverb_amount paramID 1504318309)
    auto_proc = subprocess.run(
        [
            str(_LIVE_SMOKE_HOST),
            "--no-gui",
            "--verify-vst3-automation",
            "fx",
            str(_LIVE_FX_VST3),
            str(t0_d9_preset),
            "1504318309",
            "0.0",
            "0.9",
        ],
        capture_output=True,
        text=True,
        check=False,
        timeout=60,
    )
    assert auto_proc.returncode == 0, f"STDOUT:\n{auto_proc.stdout}\nSTDERR:\n{auto_proc.stderr}"
    matches = [_AUTO_OK_RE.match(ln.strip()) for ln in auto_proc.stdout.splitlines()]
    ok_match = next((m for m in matches if m is not None), None)
    assert ok_match is not None, f"Missing AUTO_OK line in output:\n{auto_proc.stdout}"
    assert float(ok_match.group(5)) > 1e-4
