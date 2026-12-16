"""Slice 3 tests: VST3 DelugeSynth/DelugeFX hosting, native Eq8/Compressor2/Returns, and red-then-green checks."""

from __future__ import annotations

from dataclasses import replace
import gzip
from pathlib import Path
import xml.etree.ElementTree as ET

import pytest

from deluge2daw.ableton import (
    AlsTemplateLibrary,
    AlsValidationError,
    TemplateError,
    assert_song_plan_als_roundtrip,
    build_als_element,
    cid_hex_to_signed_int32_fields,
    db_to_live_linear_gain,
    read_als,
    validate_als_file,
    validate_als_tree,
    write_als_project,
)
from deluge2daw.deluge import parse_song_file, parse_song_xml
from deluge2daw.semantics import (
    EnvelopePlan,
    EnvelopePointPlan,
    SemanticPolicy,
    build_song_plan,
)
from deluge2daw.vstpreset import (
    DELUGE_FX_COMPONENT_CID,
    DELUGE_SYNTH_COMPONENT_CID,
    parse_deluge_synth_comp_state,
)
from tests.helpers.faux_live import write_faux_live_als

FIXTURES_DIR = Path(__file__).resolve().parent / "fixtures"
SYNTHETIC_DIR = FIXTURES_DIR / "synthetic"
REAL_DIR = FIXTURES_DIR / "real"
SD_ROOT_DIR = FIXTURES_DIR / "sd_root"


@pytest.fixture(scope="module")
def full_template(tmp_path_factory: pytest.TempPathFactory) -> AlsTemplateLibrary:
    tpl_path = tmp_path_factory.mktemp("als_ws3_full") / "faux_full.als"
    return AlsTemplateLibrary.from_als_path(
        write_faux_live_als(tpl_path, live_version=12, include_devices=True)
    )


@pytest.fixture(scope="module")
def minimal_template_no_devices(tmp_path_factory: pytest.TempPathFactory) -> AlsTemplateLibrary:
    tpl_path = tmp_path_factory.mktemp("als_ws3_min") / "faux_min.als"
    return AlsTemplateLibrary.from_als_path(
        write_faux_live_als(tpl_path, live_version=12, include_devices=False)
    )


def test_ws3_red_then_green_missing_plugin_device_and_invalid_uid(
    full_template: AlsTemplateLibrary,
    minimal_template_no_devices: AlsTemplateLibrary,
    tmp_path: Path,
) -> None:
    """Red-then-green: missing plugin_device raises TemplateError; invalid VST3 UID/DeviceType fails validate_als_tree."""
    song = parse_song_file(SYNTHETIC_DIR / "09_synth_multi_clip_params_and_mpe.xml")
    plan_vst = build_song_plan(song, title="WS3_Neg")

    # 1. Red: template lacking plugin_device snippet fails with TemplateError; Green: full_template succeeds
    with pytest.raises(TemplateError, match="plugin_device"):
        write_als_project(plan_vst, tmp_path / "fail_no_vst.als", minimal_template_no_devices)

    ok_path, notices = write_als_project(plan_vst, tmp_path / "ok_vst.als", full_template)
    validate_als_file(ok_path)
    assert not any(n.code == "ALS_VST3_NOT_YET_SUPPORTED" for n in notices)

    # 2. Red: missing eq8 / compressor2 snippets in native mode raise TemplateError; Green: full_template succeeds
    song_mod = parse_song_file(REAL_DIR / "MODULATION_SONG.xml")
    plan_nat = build_song_plan(
        song_mod,
        sd_root=SD_ROOT_DIR,
        policy=SemanticPolicy(synth_plugin="none", fx_plugin="native"),
    )
    with pytest.raises(TemplateError, match="eq8"):
        write_als_project(plan_nat, tmp_path / "fail_no_eq8.als", minimal_template_no_devices)

    ok_nat, _ = write_als_project(plan_nat, tmp_path / "ok_nat.als", full_template)
    validate_als_file(ok_nat)

    # 3. Red-then-green validator mutation on generated VST3 PluginDevice UID, DeviceType & ProcessorState
    root, _, _ = build_als_element(plan_vst, full_template)
    validate_als_tree(root)

    proc_state = root.find(".//PluginDevice/PluginDesc/Vst3PluginInfo/Preset/Vst3Preset/ProcessorState")
    assert proc_state is not None
    assert "Value" not in proc_state.attrib
    assert (proc_state.text or "").strip() != ""
    orig_proc_text = proc_state.text
    proc_state.set("Value", orig_proc_text or "")
    proc_state.text = None
    with pytest.raises(AlsValidationError, match="ProcessorState must store hex as element text"):
        validate_als_tree(root)
    proc_state.attrib.pop("Value", None)
    proc_state.text = orig_proc_text
    validate_als_tree(root)

    uid_f0 = root.find(".//PluginDevice/PluginDesc/Vst3PluginInfo/Uid/Fields.0")
    assert uid_f0 is not None
    orig_f0 = uid_f0.attrib["Value"]
    uid_f0.set("Value", "2882400001")  # > int32 max
    with pytest.raises(AlsValidationError, match="out of signed int32 range"):
        validate_als_tree(root)
    uid_f0.set("Value", orig_f0)
    validate_als_tree(root)

    preset_dt = root.find(".//PluginDevice/PluginDesc/Vst3PluginInfo/Preset/Vst3Preset/DeviceType")
    assert preset_dt is not None
    orig_dt = preset_dt.attrib["Value"]
    preset_dt.set("Value", "2")  # mismatch with Vst3PluginInfo/DeviceType=1
    with pytest.raises(AlsValidationError, match="DeviceType mismatch"):
        validate_als_tree(root)
    preset_dt.set("Value", orig_dt)
    validate_als_tree(root)


def test_ws3_deluge_synth_vst3_mpe_params_automation_and_dvst_v2_embedded_assets(
    full_template: AlsTemplateLibrary,
    tmp_path: Path,
) -> None:
    """Verify DelugeSynth UID, MpeEnabled, DVST v2 ProcessorState, ParameterList, and track/clip automation."""
    # 1. Fixture 09: MpeEnabled="true", 4 automated VST3 params, track AutomationEnvelopes
    song09 = parse_song_file(SYNTHETIC_DIR / "09_synth_multi_clip_params_and_mpe.xml")
    plan09 = build_song_plan(song09, title="WS3_09")
    als09, _ = write_als_project(plan09, tmp_path / "f09.als", full_template)
    validate_als_file(als09)

    read09 = read_als(als09)
    assert_song_plan_als_roundtrip(plan09, read09, als09.parent)

    trk0 = read09.tracks[0]
    assert len(trk0.devices) == 1
    synth_dev = trk0.devices[0]
    assert synth_dev.tag == "PluginDevice"
    assert synth_dev.name == "DelugeSynth"
    assert synth_dev.device_type == 1
    assert synth_dev.mpe_enabled is True
    assert synth_dev.preset_mpe_enabled == 1
    assert synth_dev.uid_fields == cid_hex_to_signed_int32_fields(DELUGE_SYNTH_COMPONENT_CID)
    assert synth_dev.uid_fields == (-1412567295, -1853687061, 1147958631, 1147958137)
    assert synth_dev.controller_state_hex == ""
    assert [p.name for p in synth_dev.parameters] == [
        "LPF Frequency",
        "LPF Resonance",
        "Pan",
        "Sound Volume",
    ]
    assert [p.parameter_id for p in synth_dev.parameters] == [
        724695349,
        369756739,
        110749,
        1336600346,
    ]
    env_targets = {e.target_name for e in trk0.envelopes}
    assert env_targets == {"vst3:lpf_freq", "vst3:lpf_res", "vst3:pan", "vst3:volume"}

    # Verify ParameterList emits >= 128 slots with 4 configured params and unconfigured padding
    raw09 = ET.fromstring(gzip.decompress(als09.read_bytes()))
    p_nodes = raw09.findall(".//PluginDevice/ParameterList/PluginFloatParameter")
    assert len(p_nodes) >= 128
    configured_nodes = [
        p for p in p_nodes if (pn := p.find("ParameterName")) is not None and pn.attrib.get("Value")
    ]
    assert len(configured_nodes) == 4
    pad_node = p_nodes[4]
    pad_name = pad_node.find("ParameterName")
    pad_id = pad_node.find("ParameterId")
    pad_vis = pad_node.find("VisualIndex")
    pad_lur_first = pad_node.find("LastUserRange/First")
    pad_lur_last = pad_node.find("LastUserRange/Last")
    assert pad_name is not None and pad_name.attrib["Value"] == ""
    assert pad_id is not None and pad_id.attrib["Value"] == "-1"
    assert pad_vis is not None and pad_vis.attrib["Value"] == "1073741823"
    assert pad_lur_first is not None and pad_lur_first.attrib["Value"] == "Invalid"
    assert pad_lur_last is not None and pad_lur_last.attrib["Value"] == "Invalid"
    # Configured parameters also use LastUserRange First="Invalid" Last="Invalid" (matching real Live)
    cfg_lur_first = configured_nodes[0].find("LastUserRange/First")
    cfg_lur_last = configured_nodes[0].find("LastUserRange/Last")
    assert cfg_lur_first is not None and cfg_lur_first.attrib["Value"] == "Invalid"
    assert cfg_lur_last is not None and cfg_lur_last.attrib["Value"] == "Invalid"

    # Verify stale template PluginDevice fields (SourceContext, LastPresetRef, PresetRef, OverwriteProtectionNumber, ProcessorState) are cleared
    pd09 = raw09.find(".//PluginDevice")
    assert pd09 is not None
    sc_val = pd09.find("SourceContext/Value")
    lpr_val = pd09.find("LastPresetRef/Value")
    ow_num = pd09.find(".//Vst3Preset/OverwriteProtectionNumber")
    p_ref = pd09.find(".//Vst3Preset/PresetRef")
    assert sc_val is not None and len(list(sc_val)) == 0
    assert lpr_val is not None and len(list(lpr_val)) == 0
    assert ow_num is not None and ow_num.attrib["Value"] == "0"
    assert p_ref is not None and len(list(p_ref)) == 0
    ps09 = pd09.find(".//Vst3Preset/ProcessorState")
    assert ps09 is not None and "Value" not in ps09.attrib and (ps09.text or "").strip() != ""

    # 2. SONG001.XML: DelugeSynth ProcessorState XML + Session ClipEnvelope VST3 binding +
    #    DVST v2 embedded wavetables/samples when sd_root resolves synth sample/wavetable assets.
    song001 = parse_song_file(REAL_DIR / "SONG001.XML")
    plan001 = build_song_plan(song001, sd_root=SD_ROOT_DIR, title="WS3_001")
    als001, _ = write_als_project(plan001, tmp_path / "song001.als", full_template)
    validate_als_file(als001)

    read001 = read_als(als001)
    assert_song_plan_als_roundtrip(plan001, read001, als001.parent)

    # t0 Session slot 0 binds vst3:volume & vst3:pan ClipEnvelopes to DelugeSynth PluginFloatParameter AutomationTargets
    t0_sc0_clip = read001.tracks[0].session_slots[0].clip
    assert t0_sc0_clip is not None
    assert {e.target_name for e in t0_sc0_clip.envelopes} == {"vst3:volume", "vst3:pan"}

    # 3. Synthetic DVST v2 embedded sample + wavetable patch with sd_root -> ProcessorState carries raw DVST v2 bytes
    #    and avoids duplicating the embedded-only synth sample into Samples/Imported/.
    from deluge2daw.ableton.kit_audio import encode_float_frames_to_wav

    custom_sd = tmp_path / "custom_sd"
    wt_path = custom_sd / "SAMPLES" / "Wavetables" / "Saw.wav"
    wt_path.parent.mkdir(parents=True, exist_ok=True)
    wt_bytes = encode_float_frames_to_wav([[0.1], [-0.1], [0.2], [-0.2]], 1, 44100)
    wt_path.write_bytes(wt_bytes)

    dvst_xml = """<?xml version="1.0" encoding="UTF-8"?>
<song firmwareVersion="c1.3.0" timePerTimerTick="229" timerTickFraction="-1342177280" inputTickMagnitude="2">
    <instruments>
        <sound presetName="WT_PATCH" presetFolder="SYNTHS" mode="subtractive">
            <osc1 type="wavetable" fileName="SAMPLES/Wavetables/Saw.wav" />
        </sound>
    </instruments>
    <sections><section id="0" numRepeats="0" /></sections>
    <sessionClips>
        <instrumentClip instrumentPresetName="WT_PATCH" instrumentPresetFolder="SYNTHS" isPlaying="1" length="384" section="0">
            <noteRows>
                <noteRow y="60" muted="0" noteDataWithSplitProb="0x0000000000000060644014000000" />
            </noteRows>
        </instrumentClip>
    </sessionClips>
</song>"""
    plan_dvst = build_song_plan(parse_song_xml(dvst_xml), sd_root=custom_sd, title="DVSTv2")
    als_dvst, _ = write_als_project(plan_dvst, tmp_path / "dvst_v2.als", full_template)
    validate_als_file(als_dvst)
    read_dvst = read_als(als_dvst)
    assert_song_plan_als_roundtrip(plan_dvst, read_dvst, als_dvst.parent)

    dvst_dev = read_dvst.tracks[0].devices[0]
    assert dvst_dev.processor_state_bytes.startswith(b"DVST")
    decoded_xml, decoded_assets = parse_deluge_synth_comp_state(dvst_dev.processor_state_bytes)
    assert "<delugeVstState" in decoded_xml
    assert len(decoded_assets) == 1
    assert decoded_assets[0].key == "SAMPLES/Wavetables/Saw.wav"
    assert decoded_assets[0].data == wt_bytes
    assert not (als_dvst.parent / "Samples" / "Imported").exists()


def test_ws3_deluge_fx_on_kit_child_audio_tracks_audio_tracks_and_master(
    full_template: AlsTemplateLibrary,
    tmp_path: Path,
) -> None:
    """Verify DelugeFX attaches to SONG009.XML Kit 0 per-drum child AudioTracks, AudioTracks, and MainTrack."""
    # 1. SONG009.XML: Kit 0 drum[9] child AudioTrack carries DelugeFX + vst3:reverb_amount automation
    song009 = parse_song_file(REAL_DIR / "SONG009.XML")
    plan009 = build_song_plan(song009, sd_root=SD_ROOT_DIR, title="WS3_009")
    als009, _ = write_als_project(plan009, tmp_path / "song009.als", full_template)
    validate_als_file(als009)
    read009 = read_als(als009)
    assert_song_plan_als_roundtrip(plan009, read009, als009.parent)

    kit0 = read009.tracks[0]
    assert kit0.tag == "GroupTrack"
    drum9 = kit0.child_tracks[9]
    assert drum9.tag == "AudioTrack"
    assert len(drum9.devices) == 1
    d9_fx = drum9.devices[0]
    assert d9_fx.name == "DelugeFX"
    assert d9_fx.device_type == 2
    assert d9_fx.uid_fields == cid_hex_to_signed_int32_fields(DELUGE_FX_COMPONENT_CID)
    assert d9_fx.uid_fields == (-1412567295, -1853687061, 1147958631, 1147954808)
    assert [p.name for p in d9_fx.parameters] == ["Reverb Send"]
    assert {e.target_name for e in drum9.envelopes} == {"vst3:reverb_amount"}

    # 2. Test 2.XML: AudioTrack t8 DelugeFX + Master DelugeFX on MainTrack
    song_t2 = parse_song_file(REAL_DIR / "Test 2.XML")
    plan_t2 = build_song_plan(song_t2, sd_root=SD_ROOT_DIR, title="WS3_Test2")
    als_t2, _ = write_als_project(plan_t2, tmp_path / "test2.als", full_template)
    validate_als_file(als_t2)
    read_t2 = read_als(als_t2)
    assert_song_plan_als_roundtrip(plan_t2, read_t2, als_t2.parent)

    assert len(read_t2.master_devices) == 1
    master_fx = read_t2.master_devices[0]
    assert master_fx.name == "DelugeFX"
    assert master_fx.device_type == 2
    assert master_fx.processor_state_bytes.decode("utf-8").startswith("<?xml")

    t8 = read_t2.tracks[8]
    assert t8.tag == "AudioTrack"
    assert len(t8.devices) == 1
    assert t8.devices[0].name == "DelugeFX"
    assert [p.name for p in t8.devices[0].parameters] == ["Delay Feedback", "LPF Frequency"]
    assert {e.target_name for e in t8.envelopes} == {"vst3:delay_amount", "vst3:lpf_freq"}


def test_ws3_native_fx_eq8_compressor2_effective_devices_and_returns(
    full_template: AlsTemplateLibrary,
    minimal_template_no_devices: AlsTemplateLibrary,
    tmp_path: Path,
) -> None:
    """Verify --fx-plugin native: Eq8 modes/clamping/automation, Compressor2 linear/ms, _effective_track_devices, Returns."""
    # 1. Automation-only EQ + Comp from neutral (exercises _effective_track_devices on a neutral track)
    neutral_xml = """<?xml version="1.0" encoding="UTF-8"?>
<song firmwareVersion="c1.3.0" timePerTimerTick="229" timerTickFraction="-1342177280" inputTickMagnitude="2">
    <instruments>
        <sound presetName="AUTO_ONLY" presetFolder="SYNTHS">
            <osc1 type="saw" />
        </sound>
    </instruments>
    <sections><section id="0" numRepeats="0" /></sections>
    <sessionClips>
        <instrumentClip instrumentPresetName="AUTO_ONLY" instrumentPresetFolder="SYNTHS" isPlaying="1" length="384" section="0">
            <noteRows>
                <noteRow y="60" muted="0" noteDataWithSplitProb="0x0000000000000060644014000000" />
            </noteRows>
        </instrumentClip>
    </sessionClips>
</song>"""
    base_plan = build_song_plan(
        parse_song_xml(neutral_xml),
        policy=SemanticPolicy(synth_plugin="none", fx_plugin="native"),
        title="AutoOnly",
    )
    assert base_plan.tracks[0].devices == ()

    eq_auto_env = EnvelopePlan(
        param_name="lpfFrequency",
        target_kind="param",
        unit="hertz",
        points=(
            EnvelopePointPlan(time_beats=0.0, value=15.0, is_interpolated=True),       # clamped -> 30.0
            EnvelopePointPlan(time_beats=2.0, value=25000.0, is_interpolated=False),  # clamped -> 22000.0
        ),
    )
    comp_auto_env = EnvelopePlan(
        param_name="compressorThreshold",
        target_kind="param",
        unit="decibel",
        points=(
            EnvelopePointPlan(time_beats=0.0, value=-24.0, is_interpolated=True),
            EnvelopePointPlan(time_beats=2.0, value=-6.0, is_interpolated=False),
        ),
    )
    auto_plan = replace(
        base_plan,
        tracks=(replace(base_plan.tracks[0], envelopes=(eq_auto_env, comp_auto_env)),),
    )
    als_auto, _ = write_als_project(auto_plan, tmp_path / "auto_only.als", full_template)
    validate_als_file(als_auto)
    read_auto = read_als(als_auto)
    assert_song_plan_als_roundtrip(auto_plan, read_auto, als_auto.parent)

    trk_auto = read_auto.tracks[0]
    assert [d.tag for d in trk_auto.devices] == ["Eq8", "Compressor2"]
    eq_dev, comp_dev = trk_auto.devices
    assert [b.mode for b in eq_dev.eq8_bands[:4]] == [2, 5, 6, 1]
    assert [b.param_b_mode for b in eq_dev.eq8_bands[:4]] == [2, 5, 6, 1]
    assert comp_dev.comp_attack_ms == pytest.approx(10.0, abs=1e-4)
    assert comp_dev.comp_release_ms == pytest.approx(100.0, abs=1e-4)
    assert comp_dev.comp_threshold_linear == pytest.approx(db_to_live_linear_gain(-18.0), abs=1e-6)

    envs_by_t = {e.target_name: e for e in trk_auto.envelopes}
    assert set(envs_by_t) == {"lpfFrequency", "compressorThreshold"}
    assert [ev.value for ev in envs_by_t["lpfFrequency"].events] == pytest.approx([30.0, 22000.0], abs=1e-4)
    assert [ev.value for ev in envs_by_t["compressorThreshold"].events] == pytest.approx(
        [db_to_live_linear_gain(-24.0), db_to_live_linear_gain(-6.0)], abs=1e-5
    )

    # 2. MODULATION_SONG.xml in native mode: ReturnTracks carry Reverb + Delay (DryWet/MixDirect=1.0),
    #    and missing return device snippets emit explicit ALS_RETURN_DEVICE_SKIPPED notice cleanly.
    song_mod = parse_song_file(REAL_DIR / "MODULATION_SONG.xml")
    plan_mod = build_song_plan(
        song_mod,
        sd_root=SD_ROOT_DIR,
        policy=SemanticPolicy(synth_plugin="none", fx_plugin="native"),
        title="ModNative",
    )
    als_mod, _ = write_als_project(plan_mod, tmp_path / "mod_native.als", full_template)
    validate_als_file(als_mod)
    read_mod = read_als(als_mod)
    assert_song_plan_als_roundtrip(plan_mod, read_mod, als_mod.parent)
    assert [d.tag for rt in read_mod.return_tracks for d in rt.devices] == ["Reverb", "Delay"]

    # Track-only plan with return tracks on a template missing reverb/delay snippets emits ALS_RETURN_DEVICE_SKIPPED
    plan_ret_only = replace(plan_mod, tracks=(), devices=(), scenes=(), arrangement_clips=())
    als_no_ret_dev, ret_notices = write_als_project(
        plan_ret_only, tmp_path / "no_ret_dev.als", minimal_template_no_devices
    )
    validate_als_file(als_no_ret_dev)
    assert [n.code for n in ret_notices] == [
        "ALS_RETURN_DEVICE_SKIPPED",
        "ALS_RETURN_DEVICE_SKIPPED",
    ]
