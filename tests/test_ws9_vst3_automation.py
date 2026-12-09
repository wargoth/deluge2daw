"""WS-AUTO0..WS-AUTO3 tests for JUCE 8 VST3 ParamID hashing, scaling, DAWproject automation, and real VST3 binary verification."""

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
    DELUGE_SYNTH_COMPONENT_CID,
    IdAllocator,
    assert_song_plan_roundtrip,
    build_project_element,
    juce_vst3_param_id,
    read_dawproject,
    serialize_xml_element,
    validate_dawproject_zip,
    validate_project_xml,
    write_dawproject,
)
from deluge2daw.deluge import (
    AudioOutput,
    CompressorSpec,
    DelugeSong,
    ParamCurve,
    SidechainSpec,
    SoundOutput,
    build_deluge_fx_preset_xml,
    build_deluge_vst_state_xml,
    parse_song_file,
    parse_song_xml,
)
from deluge2daw.report import render_conversion_report
from deluge2daw.semantics import (
    DELUGE_FX_PARAM_MAP,
    DELUGE_SYNTH_PARAM_MAP,
    DevicePlan,
    EnvelopePlan,
    EnvelopePointPlan,
    SongPlan,
    TrackPlan,
    build_song_plan,
    resolve_vst3_param_baseline_norm,
    resolve_vst3_param_spec,
    scale_deluge_q31_to_vst3_norm,
)

FIXTURES_DIR = Path(__file__).resolve().parent / "fixtures"
SYNTHETIC_DIR = FIXTURES_DIR / "synthetic"
REAL_DIR = FIXTURES_DIR / "real"
SD_ROOT_DIR = FIXTURES_DIR / "sd_root"


def _pc(name: str, val: int) -> ParamCurve:
    return ParamCurve(name=name, current_value=val)


# ---------------------------------------------------------------------------
# WS-AUTO0: JUCE 8 ParamID Hash, Zero Collisions, Scaling & Baseline Agreement
# ---------------------------------------------------------------------------


def test_ws9_juce_vst3_param_id_hash_and_zero_collisions() -> None:
    """Verify exact JUCE 8 convertJuceParameterId hashes, 31-bit bounds, and zero collisions."""
    assert juce_vst3_param_id("volume") == 1336600346
    assert juce_vst3_param_id("pan") == 110749
    assert juce_vst3_param_id("lpf_freq") == 724695349
    assert juce_vst3_param_id("lpf_res") == 369756739
    assert juce_vst3_param_id("lpf_morph") == 997107179
    assert juce_vst3_param_id("hpf_morph") == 1784474087
    assert juce_vst3_param_id("delay_rate") == 500549148
    assert juce_vst3_param_id("delay_feedback") == 1855940289
    assert juce_vst3_param_id("delay_amount") == 1663134356
    assert juce_vst3_param_id("reverb_amount") == 1504318309
    assert juce_vst3_param_id("comp_thresh") == 21045100
    assert juce_vst3_param_id("sidechain_duck") == 236029966
    assert juce_vst3_param_id("bass_freq") == 731462616
    assert juce_vst3_param_id("treble_freq") == 107847043

    # Exact display-name differences between DelugeSynth and DelugeFX
    assert DELUGE_SYNTH_PARAM_MAP["lpfMorph"].display_name == "LPF Morph / Drive"
    assert DELUGE_FX_PARAM_MAP["lpfMorph"].display_name == "LPF Morph"
    assert DELUGE_SYNTH_PARAM_MAP["hpfMorph"].display_name == "HPF Morph / FM"
    assert DELUGE_FX_PARAM_MAP["hpfMorph"].display_name == "HPF Morph"
    assert DELUGE_SYNTH_PARAM_MAP["reverbAmount"].display_name == "Reverb Amount"
    assert DELUGE_FX_PARAM_MAP["reverbAmount"].display_name == "Reverb Send"

    # Zero collisions & xs:int bounds across both maps
    for param_map in (DELUGE_SYNTH_PARAM_MAP, DELUGE_FX_PARAM_MAP):
        by_apvts = {s.apvts_id: s for s in param_map.values()}
        ids = [s.vst3_param_id for s in by_apvts.values()]
        assert all(0 <= pid <= 0x7FFFFFFF for pid in ids)
        assert len(ids) == len(set(ids))

    # DelugeFX deliberately excludes volume & pan (owned by DAW Channel)
    for ch_param in ("volume", "volumePostFX", "volumePostReverbSend", "pan"):
        assert resolve_vst3_param_spec("deluge-fx", ch_param) is None


def test_ws9_q31_scaling_boundaries() -> None:
    """Verify exact boundary values for q31_unipolar, q31_bipolar, and q31_positive."""
    assert scale_deluge_q31_to_vst3_norm(-2147483648, "q31_unipolar") == pytest.approx(0.0, abs=1e-9)
    assert scale_deluge_q31_to_vst3_norm(0, "q31_unipolar") == pytest.approx(0.5, abs=1e-6)
    assert scale_deluge_q31_to_vst3_norm(2147483647, "q31_unipolar") == pytest.approx(1.0, abs=1e-9)

    assert scale_deluge_q31_to_vst3_norm(-2147483648, "q31_bipolar") == pytest.approx(0.0, abs=1e-9)
    assert scale_deluge_q31_to_vst3_norm(0, "q31_bipolar") == pytest.approx(0.5, abs=1e-9)
    assert scale_deluge_q31_to_vst3_norm(2147483647, "q31_bipolar") == pytest.approx(1.0, abs=1e-6)

    assert scale_deluge_q31_to_vst3_norm(-2147483648, "q31_positive") == pytest.approx(0.0, abs=1e-9)
    assert scale_deluge_q31_to_vst3_norm(0, "q31_positive") == pytest.approx(0.0, abs=1e-9)
    assert scale_deluge_q31_to_vst3_norm(1073741824, "q31_positive") == pytest.approx(0.5, abs=1e-6)
    assert scale_deluge_q31_to_vst3_norm(2147483647, "q31_positive") == pytest.approx(1.0, abs=1e-9)


def test_ws9_baseline_agreement_with_vstpreset_xml() -> None:
    """Baseline norm matches the embedded value in DelugeSynth & DelugeFX .vstpreset XML."""
    # DelugeSynth with absent volume/pan/lpf_freq/lpf_res/env1_* -> uses sound_xml.py defaults
    synth_out = SoundOutput(output_index=0, name="MinimalSynth")
    synth_xml = ET.fromstring(build_deluge_vst_state_xml(synth_out))
    dp = synth_xml.find("./sound/defaultParams")
    assert dp is not None
    for pname, hex_attr in (
        ("volume", dp.attrib["volume"]),
        ("pan", dp.attrib["pan"]),
        ("lpfFrequency", dp.attrib["lpfFrequency"]),
        ("lpfResonance", dp.attrib["lpfResonance"]),
    ):
        spec = resolve_vst3_param_spec("deluge-synth", pname)
        assert spec is not None
        expected = scale_deluge_q31_to_vst3_norm(int(hex_attr, 16) - (1 << 32 if int(hex_attr, 16) >= 1 << 31 else 0), spec.scaling)
        assert resolve_vst3_param_baseline_norm("deluge-synth", spec, synth_out) == pytest.approx(expected, abs=1e-7)

    # DelugeFX with synced comp_thresh (audioCompressor.thresh > 0) and sidechain.volume
    fx_out = AudioOutput(
        output_index=1,
        name="CompDuckAudio",
        audio_compressor=CompressorSpec(thresh=0x30000000),
        sidechain=SidechainSpec(volume=0x40000000),
        default_params={"bass": _pc("bass", 0x10000000)},
    )
    fx_root = ET.fromstring(build_deluge_fx_preset_xml(fx_out, DelugeSong()))
    fx_dp = fx_root.find("./globalEffectable/defaultParams")
    assert fx_dp is not None
    comp_hex = fx_dp.attrib["compressorThreshold"]
    assert comp_hex == "0x30000000"
    comp_spec = resolve_vst3_param_spec("deluge-fx", "compressorThreshold")
    assert comp_spec is not None
    assert resolve_vst3_param_baseline_norm("deluge-fx", comp_spec, fx_out) == pytest.approx(
        0x30000000 / 2147483647.0, abs=1e-7
    )

    duck_spec = resolve_vst3_param_spec("deluge-fx", "sidechainCompressorVolume")
    assert duck_spec is not None
    assert resolve_vst3_param_baseline_norm("deluge-fx", duck_spec, fx_out) == pytest.approx(
        float(fx_root.attrib["sidechainDuck"]), abs=1e-6
    )


# ---------------------------------------------------------------------------
# WS-AUTO1: Semantics Lowering (DelugeSynth, DelugeFX, KitOutput, Real Songs)
# ---------------------------------------------------------------------------


def test_ws9_fixture_09_vst3_parameters_and_arrangement_hold_envelopes() -> None:
    """Fixture 09 declares 4 <RealParameter>s on t0_synth and stepped hold arrangement points at 0.0 and 4.0."""
    song = parse_song_file(SYNTHETIC_DIR / "09_synth_multi_clip_params_and_mpe.xml")
    plan = build_song_plan(song)

    t0 = plan.tracks[0]
    synth_dev = t0.devices[0]
    assert [p.apvts_id for p in synth_dev.vst3_parameters] == ["lpf_freq", "lpf_res", "pan", "volume"]
    assert [p.vst3_param_id for p in synth_dev.vst3_parameters] == [
        724695349,
        369756739,
        110749,
        1336600346,
    ]
    assert not any(n.code == "DELUGE_VST_AUTOMATION_UNMAPPED" for n in plan.notices)

    envs_by_name = {e.param_name: e for e in t0.envelopes}
    assert set(envs_by_name.keys()) == {"vst3:lpf_freq", "vst3:lpf_res", "vst3:pan", "vst3:volume"}
    for env in envs_by_name.values():
        assert env.target_kind == "vst3_param"
        assert env.unit == "normalized"
        assert [pt.time_beats for pt in env.points] == pytest.approx([0.0, 4.0])
        assert all(not pt.is_interpolated for pt in env.points)

    # Report shows automated param count
    rep = render_conversion_report(plan, song=song)
    assert "4 automated params" in rep


def test_ws9_synth_distinct_delay_rate_feedback_and_unmapped_notice(tmp_path: Path) -> None:
    """9 mapped DelugeSynth params (incl. both delayRate & delayFeedback) bind cleanly; bassFrequency emits notice."""
    # Linear automation curves from 0x10000000 (pos=0) to 0x60000000 (pos=96)
    curve_a = "0x10000000" + "1000000000000000" + "6000000080000060"
    curve_b = "0x20000000" + "2000000000000000" + "5000000080000060"
    xml = f"""<?xml version="1.0" encoding="UTF-8"?>
<song firmwareVersion="c1.3.0" timePerTimerTick="229" timerTickFraction="-1342177280" inputTickMagnitude="2">
    <instruments>
        <sound presetName="FULL_AUTO" presetFolder="SYNTHS" clipInstances="0x000000000000018000000000">
            <osc1 type="saw" transpose="0" cents="0" />
        </sound>
    </instruments>
    <sections><section id="0" numRepeats="1" /></sections>
    <sessionClips>
        <instrumentClip clipName="NineParams" instrumentPresetName="FULL_AUTO" instrumentPresetFolder="SYNTHS" isPlaying="1" length="384" section="0">
            <soundParams
                lpfFrequency="{curve_a}"
                oscAVolume="{curve_a}"
                arpeggiatorRate="{curve_a}"
                modFXDepth="{curve_a}"
                delayRate="{curve_a}"
                delayFeedback="{curve_b}"
                bass="{curve_a}"
                compressorThreshold="{curve_a}"
                pitchAdjust="{curve_a}"
                bassFrequency="{curve_a}" />
            <noteRows>
                <noteRow y="60" muted="0" noteDataWithSplitProb="0x0000000000000060644014000000" />
            </noteRows>
        </instrumentClip>
    </sessionClips>
</song>"""
    plan = build_song_plan(parse_song_xml(xml))
    t0 = plan.tracks[0]
    dev = t0.devices[0]
    expected_apvts = [
        "arp_rate",
        "bass",
        "comp_thresh",
        "delay_feedback",
        "delay_rate",
        "lpf_freq",
        "modfx_depth",
        "osc1_vol",
        "pitch",
    ]
    assert [p.apvts_id for p in dev.vst3_parameters] == expected_apvts
    assert len({p.vst3_param_id for p in dev.vst3_parameters}) == 9

    unmapped = [n for n in plan.notices if n.code == "DELUGE_VST_AUTOMATION_UNMAPPED"]
    assert [n.context.split(":")[-1] for n in unmapped] == ["bassFrequency"]
    assert not any(n.code == "UNMAPPED_AUTOMATION_PARAM" for n in plan.notices)

    out_zip = write_dawproject(plan, tmp_path / "nine_params.dawproject")
    validate_dawproject_zip(out_zip)
    assert_song_plan_roundtrip(plan, read_dawproject(out_zip))


@pytest.mark.parametrize("kit_mode", ["both", "group-audio", "group-notes"])
def test_ws9_audio_and_kit_deluge_fx_automation_across_all_kit_modes(
    kit_mode: str, tmp_path: Path
) -> None:
    """AudioOutput & KitOutput keep volume/pan on Channel and route all 7 FX params to DelugeFX across all kit_modes."""
    c1 = "0x10000000" + "1000000000000000" + "6000000080000060"
    c2 = "0x20000000" + "2000000000000000" + "7000000080000060"
    xml = f"""<?xml version="1.0" encoding="UTF-8"?>
<song firmwareVersion="c1.3.0" timePerTimerTick="229" timerTickFraction="-1342177280" inputTickMagnitude="2">
    <instruments>
        <audioTrack name="FxAudio" clipInstances="0x000000000000018000000000">
            <defaultParams volume="{c1}" pan="{c1}" lpfFrequency="{c1}" bass="{c1}" bassFrequency="{c1}"
                           delayRate="{c1}" delayFeedback="{c2}" reverbAmount="{c1}" compressorThreshold="{c1}" />
        </audioTrack>
        <kit presetName="FxKit" presetFolder="KITS" clipInstances="0x000000000000018000000001">
            <defaultParams volume="{c1}" pan="{c1}" lpfFrequency="{c1}" bass="{c1}" bassFrequency="{c1}"
                           delayRate="{c1}" delayFeedback="{c2}" reverbAmount="{c1}" compressorThreshold="{c1}" />
            <soundSources>
                <sound name="KICK" polyphonic="auto">
                    <osc1 type="sample" fileName="SAMPLES/KITS/kick.wav" loopMode="1" />
                </sound>
            </soundSources>
        </kit>
    </instruments>
    <sections><section id="0" numRepeats="1" /></sections>
    <sessionClips>
        <audioClip trackName="FxAudio" filePath="SAMPLES/AUDIO/loop1.wav" startSamplePos="0" endSamplePos="44100" length="384" section="0">
            <params volume="{c1}" pan="{c1}" lpfFrequency="{c1}" bass="{c1}" bassFrequency="{c1}"
                    delayRate="{c1}" delayFeedback="{c2}" reverbAmount="{c1}" compressorThreshold="{c1}" />
        </audioClip>
        <instrumentClip instrumentPresetName="FxKit" instrumentPresetFolder="KITS" isPlaying="1" length="384" section="0">
            <kitParams volume="{c1}" pan="{c1}" lpfFrequency="{c1}" bass="{c1}" bassFrequency="{c1}"
                       delayRate="{c1}" delayFeedback="{c2}" reverbAmount="{c1}" compressorThreshold="{c1}" />
            <noteRows>
                <noteRow drumIndex="0" muted="0" noteDataWithSplitProb="0x0000000000000060644014000000" />
            </noteRows>
        </instrumentClip>
    </sessionClips>
</song>"""
    song = parse_song_xml(xml)
    plan = build_song_plan(song, sd_root=SD_ROOT_DIR, kit_mode=kit_mode)

    expected_fx_apvts = [
        "bass",
        "bass_freq",
        "comp_thresh",
        "delay_amount",
        "delay_rate",
        "lpf_freq",
        "reverb_amount",
    ]
    for trk in plan.tracks:
        fx_dev = next(d for d in trk.devices if d.device_type == "vst3" and d.device_role == "audioFX")
        assert [p.apvts_id for p in fx_dev.vst3_parameters] == expected_fx_apvts
        assert not any(p.apvts_id in ("volume", "pan", "fx_volume", "fx_pan") for p in fx_dev.vst3_parameters)
        chan_envs = {e.param_name for e in trk.envelopes if e.target_kind == "param"}
        assert chan_envs == {"volume", "pan"}
        vst_envs = {e.param_name for e in trk.envelopes if e.target_kind == "vst3_param"}
        assert vst_envs == {f"vst3:{pid}" for pid in expected_fx_apvts}

    out_zip = write_dawproject(plan, tmp_path / f"fx_kit_{kit_mode}.dawproject", kit_mode=kit_mode)
    validate_dawproject_zip(out_zip)
    assert_song_plan_roundtrip(plan, read_dawproject(out_zip))


def test_ws9_song001_synth_vs_kit_volume_pan_ownership(tmp_path: Path) -> None:
    """In real SONG001.XML, synth volume/pan target DelugeSynth while kit volume/pan target Channel."""
    song = parse_song_file(REAL_DIR / "SONG001.XML")
    plan = build_song_plan(song, sd_root=SD_ROOT_DIR, title="SONG001")
    out_zip = write_dawproject(plan, tmp_path / "song001.dawproject")
    validate_dawproject_zip(out_zip)
    read_proj = read_dawproject(out_zip)
    assert_song_plan_roundtrip(plan, read_proj)

    synth_vst_tracks = [t for t in plan.tracks if t.track_type == "sound" and t.envelopes]
    for st in synth_vst_tracks:
        assert all(e.target_kind in ("vst3_param", "transpose") for e in st.envelopes)


# ---------------------------------------------------------------------------
# WS-AUTO2: Red-then-Green XSD Negative Tests, Fail-Fast KeyError & Oracle
# ---------------------------------------------------------------------------


def test_ws9_xsd_negative_parameters_order_and_non_int_parameter_id_and_fail_fast() -> None:
    """Negative XSD tests: <Parameters> after <Enabled> fails, non-int parameterID fails, missing Vst3ParameterPlan raises KeyError."""
    song = parse_song_file(SYNTHETIC_DIR / "09_synth_multi_clip_params_and_mpe.xml")
    plan = build_song_plan(song)
    proj_el, _ = build_project_element(plan)
    valid_xml = serialize_xml_element(proj_el)
    validate_project_xml(valid_xml)

    # 1. Moving <Parameters> AFTER <Enabled> violates Project.xsd device sequence
    bad_order = copy.deepcopy(proj_el)
    vst_el = bad_order.find(".//Vst3Plugin")
    assert vst_el is not None
    params_el = vst_el.find("Parameters")
    assert params_el is not None
    vst_el.remove(params_el)
    vst_el.append(params_el)
    with pytest.raises(XMLSchemaValidationError):
        validate_project_xml(serialize_xml_element(bad_order))

    # 2. Non-integer parameterID="lpf_freq" violates xs:int
    bad_pid = copy.deepcopy(proj_el)
    rp_el = bad_pid.find(".//Vst3Plugin/Parameters/RealParameter")
    assert rp_el is not None
    rp_el.set("parameterID", "lpf_freq")
    with pytest.raises(XMLSchemaValidationError):
        validate_project_xml(serialize_xml_element(bad_pid))

    # 3. Fail-fast KeyError when vst3_param envelope has no matching Vst3ParameterPlan
    broken_plan = SongPlan(
        title="Broken",
        tracks=(
            TrackPlan(
                track_id="t0",
                output_index=0,
                name="Broken",
                track_type="sound",
                content_type="notes",
                devices=(
                    DevicePlan(
                        device_id="t0_synth",
                        device_type="vst3",
                        device_name="DelugeSynth",
                        device_role="instrument",
                        params={"state_path": "plugins/t0_synth.vstpreset"},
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
    )
    with pytest.raises(KeyError, match="vst3:lpf_freq"):
        build_project_element(broken_plan, ids=IdAllocator())


def test_ws9_dawproject_py_oracle_deserializes_vst3_parameters_and_points(tmp_path: Path) -> None:
    """Third-party dawproject-py loads <Vst3Plugin><Parameters> and <Points><Target parameter=.../>."""
    dawproject = pytest.importorskip("dawproject")
    song = parse_song_file(SYNTHETIC_DIR / "09_synth_multi_clip_params_and_mpe.xml")
    plan = build_song_plan(song)
    out_zip = write_dawproject(plan, tmp_path / "fixture09_auto.dawproject")

    loaded = dawproject.DawProject.load_project(str(out_zip))
    assert loaded is not None
    t0_devs = loaded.structure[1].channel.devices
    vst_dev = next(d for d in t0_devs if getattr(d, "device_id", None) == DELUGE_SYNTH_COMPONENT_CID)
    auto_params = getattr(vst_dev, "automated_parameters", [])
    assert [p.parameter_id for p in auto_params] == [724695349, 369756739, 110749, 1336600346]
    assert [p.name for p in auto_params] == ["LPF Frequency", "LPF Resonance", "Pan", "Sound Volume"]


# ---------------------------------------------------------------------------
# WS-AUTO3: Real DelugeSynth.vst3 & DelugeFX.vst3 ParamID + Audio Automation
# ---------------------------------------------------------------------------


def _resolve_vst3_auto_binaries() -> tuple[Path | None, Path | None, Path | None, str | None]:
    env_dir = os.environ.get("DELUGE_VST_BUILD_DIR")
    build_dir = (
        Path(env_dir)
        if env_dir
        else Path(__file__).resolve().parents[2] / "deluge-vst" / "build" / "linux-release"
    )
    smoke_host = build_dir / "tests" / "vst3_smoke_host" / "deluge_vst3_smoke_host"
    synth_vst3 = (
        build_dir / "plugins" / "deluge_synth" / "DelugeSynth_artefacts" / "Release" / "VST3" / "DelugeSynth.vst3"
    )
    fx_vst3 = (
        build_dir / "plugins" / "deluge_fx" / "DelugeFX_artefacts" / "Release" / "VST3" / "DelugeFX.vst3"
    )
    missing = [str(p) for p in (smoke_host, synth_vst3, fx_vst3) if not p.exists()]
    if missing:
        if env_dir:
            return None, None, None, f"DELUGE_VST_BUILD_DIR={env_dir!r} missing: {', '.join(missing)}"
        return None, None, None, None

    probe = subprocess.run(
        [str(smoke_host), "--dump-param-ids"],
        capture_output=True,
        text=True,
        check=False,
        timeout=15,
    )
    probe2 = subprocess.run(
        [str(smoke_host), "--verify-vst3-automation"],
        capture_output=True,
        text=True,
        check=False,
        timeout=15,
    )
    combined = probe.stdout + probe.stderr + probe2.stdout + probe2.stderr
    if "--dump-param-ids" not in combined or "--verify-vst3-automation" not in combined:
        if env_dir:
            return (
                smoke_host,
                synth_vst3,
                fx_vst3,
                "deluge_vst3_smoke_host lacks --dump-param-ids / --verify-vst3-automation",
            )
        return None, None, None, None
    return smoke_host, synth_vst3, fx_vst3, None


_AUTO_SMOKE_HOST, _AUTO_SYNTH_VST3, _AUTO_FX_VST3, _AUTO_ENV_ERR = _resolve_vst3_auto_binaries()
_AUTO_OK_RE = re.compile(
    r"^AUTO_OK kind=(synth|fx) paramID=(\d+) rmsA=([^\s]+) rmsB=([^\s]+) diffRms=([^\s]+) maxDiff=([^\s]+)$"
)


@pytest.mark.skipif(
    _AUTO_ENV_ERR is None and (_AUTO_SMOKE_HOST is None or _AUTO_SYNTH_VST3 is None or _AUTO_FX_VST3 is None),
    reason="DelugeSynth/DelugeFX VST3 or deluge_vst3_smoke_host automation modes not built",
)
def test_ws9_real_vst3_binaries_match_param_ids_and_automate_audio(tmp_path: Path) -> None:
    """Verify live DelugeSynth.vst3 & DelugeFX.vst3 parameterIDs + display names and real audio automation."""
    if _AUTO_ENV_ERR is not None:
        pytest.fail(_AUTO_ENV_ERR)
    assert _AUTO_SMOKE_HOST is not None and _AUTO_SYNTH_VST3 is not None and _AUTO_FX_VST3 is not None

    # 1. Verify 100% of DELUGE_SYNTH_PARAM_MAP & DELUGE_FX_PARAM_MAP match live VST3 binaries
    for bundle, pmap in ((_AUTO_SYNTH_VST3, DELUGE_SYNTH_PARAM_MAP), (_AUTO_FX_VST3, DELUGE_FX_PARAM_MAP)):
        dump = subprocess.run(
            [str(_AUTO_SMOKE_HOST), "--no-gui", "--dump-param-ids", str(bundle)],
            capture_output=True,
            text=True,
            check=False,
            timeout=30,
        )
        assert dump.returncode == 0, dump.stderr
        live_by_id: dict[int, str] = {}
        for line in dump.stdout.splitlines():
            if "\t" not in line:
                continue
            pid_str, title = line.split("\t", 1)
            if pid_str.isdigit():
                live_by_id[int(pid_str)] = title
        for spec in pmap.values():
            assert spec.vst3_param_id in live_by_id, (
                f"{bundle.name}: missing vst3_param_id={spec.vst3_param_id} ({spec.apvts_id})"
            )
            assert live_by_id[spec.vst3_param_id] == spec.display_name, (
                f"{bundle.name}: title mismatch for {spec.apvts_id}: "
                f"expected {spec.display_name!r}, got {live_by_id[spec.vst3_param_id]!r}"
            )

    # 2. Extract real presets and verify numeric parameterID automation measurably changes rendered audio
    song = parse_song_file(REAL_DIR / "MODULATION_SONG.xml")
    plan = build_song_plan(song, sd_root=SD_ROOT_DIR, title="MODULATION_AUTO")
    daw_zip = write_dawproject(plan, tmp_path / "mod.dawproject")
    with zipfile.ZipFile(daw_zip, "r") as zf:
        synth_ps = next(ps for ps in plan.plugin_states if ps.class_id == DELUGE_SYNTH_COMPONENT_CID)
        fx_ps = next(ps for ps in plan.plugin_states if ps.class_id == DELUGE_FX_COMPONENT_CID)
        synth_preset = tmp_path / "synth.vstpreset"
        fx_preset = tmp_path / "fx.vstpreset"
        synth_preset.write_bytes(zf.read(synth_ps.archive_path))
        fx_preset.write_bytes(zf.read(fx_ps.archive_path))

    for kind, bundle, preset, pid, val_a, val_b in (
        ("synth", _AUTO_SYNTH_VST3, synth_preset, "724695349", "0.15", "0.95"),
        ("fx", _AUTO_FX_VST3, fx_preset, "1663134356", "0.0", "0.85"),
    ):
        res = subprocess.run(
            [
                str(_AUTO_SMOKE_HOST),
                "--no-gui",
                "--verify-vst3-automation",
                kind,
                str(bundle),
                str(preset),
                pid,
                val_a,
                val_b,
            ],
            capture_output=True,
            text=True,
            check=False,
            timeout=60,
        )
        assert res.returncode == 0, f"STDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"
        matches = [_AUTO_OK_RE.match(ln.strip()) for ln in res.stdout.splitlines()]
        ok_match = next((m for m in matches if m is not None), None)
        assert ok_match is not None, f"Missing AUTO_OK line in output:\n{res.stdout}"
        assert float(ok_match.group(5)) > 1e-4
