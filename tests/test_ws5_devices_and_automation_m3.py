"""WS5 (Built-in Devices <Equalizer> & <Compressor>, Sends, and Parameter Automation -> M3) tests."""

from __future__ import annotations

import copy
from pathlib import Path

import pytest

from deluge2daw.dawproject import (
    assert_song_plan_roundtrip,
    build_dawproject_bytes,
    build_metadata_xml,
    build_project_element,
    build_project_xml,
    read_dawproject,
    serialize_xml_element,
    validate_dawproject_zip,
    validate_metadata_xml,
    validate_project_xml,
    write_dawproject,
)
from deluge2daw.dawproject.validate import _import_xmlschema
from deluge2daw.deluge import parse_song_file, parse_song_xml
from deluge2daw.semantics import (
    SemanticPolicy,
    build_song_plan,
    deluge_comp_attack_to_sec,
    deluge_comp_ratio,
    deluge_comp_release_to_sec,
    deluge_comp_threshold_to_db,
    deluge_eq_gain_to_db,
    deluge_freq_to_hz,
    deluge_pitch_to_semitones,
    deluge_resonance_to_q,
    deluge_volume_to_linear,
)

FIXTURES_DIR = Path(__file__).resolve().parent / "fixtures"
SYNTHETIC_DIR = FIXTURES_DIR / "synthetic"
REAL_DIR = FIXTURES_DIR / "real"
SD_ROOT_DIR = FIXTURES_DIR / "sd_root"


# ---------------------------------------------------------------------------
# WS5.1: <Equalizer> Mapping, Parameter Scaling, and XSD Validation
# ---------------------------------------------------------------------------


def test_ws51_parameter_scaling_formulas_hz_db_q_and_semitones() -> None:
    """Verify Deluge int32 scaling to Hz (20..20000), dB (-24..+24), Q (0.1..20.0), and semitones."""
    # Frequency: 20 Hz at min (-2147483648), geometric midpoint ~632.46 Hz at 0, 20000 Hz at max (2147483647)
    assert deluge_freq_to_hz(-2147483648) == pytest.approx(20.0)
    assert deluge_freq_to_hz(0) == pytest.approx(20.0 * (1000.0**0.5), rel=1e-5)
    assert deluge_freq_to_hz(2147483647) == pytest.approx(20000.0)

    # EQ Gain: -24 dB at min, 0 dB at 0, +24 dB at max
    assert deluge_eq_gain_to_db(-2147483648) == pytest.approx(-24.0)
    assert deluge_eq_gain_to_db(0) == pytest.approx(0.0)
    assert deluge_eq_gain_to_db(2147483647) == pytest.approx(24.0)

    # Filter Resonance -> Q: 0.1 at min, 20.0 at max
    assert deluge_resonance_to_q(-2147483648) == pytest.approx(0.1)
    assert deluge_resonance_to_q(0) == pytest.approx(10.05)
    assert deluge_resonance_to_q(2147483647) == pytest.approx(20.0)

    # Pitch -> semitones: -12 at min, 0 at 0, +12 at max
    assert deluge_pitch_to_semitones(-2147483648) == pytest.approx(-12.0)
    assert deluge_pitch_to_semitones(0) == pytest.approx(0.0)
    assert deluge_pitch_to_semitones(2147483647) == pytest.approx(12.0)


def test_ws51_neutral_track_emits_no_devices() -> None:
    """Verify a neutral track (no active EQ/filter/compressor) emits no <Devices> element."""
    song = parse_song_file(SYNTHETIC_DIR / "02_notedata_lift_22hex.xml")
    plan = build_song_plan(song, policy=SemanticPolicy(synth_plugin="none", fx_plugin="native"))
    assert len(plan.tracks[0].devices) == 0

    proj_el, _ = build_project_element(plan)
    validate_project_xml(serialize_xml_element(proj_el))
    ch_el = proj_el.find("./Structure/Track[@id='t0']/Channel")
    assert ch_el is not None
    assert ch_el.find("Devices") is None
    assert ch_el.find("Sends") is None


def test_ws51_equalizer_four_bands_sequence_order_and_xsd() -> None:
    """Verify <Equalizer> with lowShelf, highShelf, lowPass, highPass bands in exact Project.xsd order."""
    xml = """<?xml version="1.0" encoding="UTF-8"?>
<song firmwareVersion="c1.3.0" timePerTimerTick="229" timerTickFraction="-1342177280" inputTickMagnitude="2">
    <instruments>
        <sound presetName="EQ_SYNTH" presetFolder="SYNTHS" lpfMode="24dB" hpfMode="12dB"
               clipInstances="0x000000000000018000000000">
            <osc1 type="saw" transpose="0" cents="0" />
        </sound>
    </instruments>
    <sections><section id="0" numRepeats="1" /></sections>
    <sessionClips>
        <instrumentClip instrumentPresetName="EQ_SYNTH" instrumentPresetFolder="SYNTHS" isPlaying="1" length="384" section="0">
            <soundParams
                volume="0x4CCCCCA8"
                pan="0x00000000"
                bass="0x20000000"
                treble="0xE0000000"
                bassFreq="0xC0000000"
                trebleFreq="0x40000000"
                lpfFrequency="0x20000000"
                lpfResonance="0x00000000"
                hpfFrequency="0xC0000000"
                hpfResonance="0x20000000" />
            <noteRows>
                <noteRow y="60" muted="0" noteDataWithSplitProb="0x0000000000000060644014000000" />
            </noteRows>
        </instrumentClip>
    </sessionClips>
</song>"""
    song = parse_song_xml(xml)
    plan = build_song_plan(
        song, policy=SemanticPolicy(synth_plugin="none", fx_plugin="native"), title="EQ Test"
    )

    proj_el, alloc = build_project_element(plan)
    proj_xml = serialize_xml_element(proj_el)
    validate_project_xml(proj_xml)

    eq_el = proj_el.find("./Structure/Track[@id='t0']/Channel/Devices/Equalizer")
    assert eq_el is not None
    assert eq_el.attrib["id"] == "t0_eq"
    assert eq_el.attrib["deviceName"] == "Equalizer"
    assert eq_el.attrib["deviceRole"] == "audioFX"

    # Verify exact child tag sequence of <Equalizer>: Enabled, Band x 4, InputGain, OutputGain
    eq_child_tags = [child.tag for child in list(eq_el)]
    assert eq_child_tags == [
        "Enabled",
        "Band",
        "Band",
        "Band",
        "Band",
        "InputGain",
        "OutputGain",
    ]

    band_els = eq_el.findall("Band")
    assert [b.attrib["type"] for b in band_els] == [
        "lowShelf",
        "highShelf",
        "lowPass",
        "highPass",
    ]
    assert [b.attrib["order"] for b in band_els] == ["2", "2", "4", "2"]

    # Every <Band> must have children in exact Project.xsd eqBand order: Freq, Gain, Q, Enabled
    for b_el in band_els:
        assert [c.tag for c in list(b_el)] == ["Freq", "Gain", "Q", "Enabled"]
        f_el = b_el.find("Freq")
        g_el = b_el.find("Gain")
        q_el = b_el.find("Q")
        en_el = b_el.find("Enabled")
        assert f_el is not None and f_el.attrib["unit"] == "hertz" and f_el.attrib.get("id")
        assert g_el is not None and g_el.attrib["unit"] == "decibel" and g_el.attrib.get("id")
        assert q_el is not None and q_el.attrib["unit"] == "linear" and q_el.attrib.get("id")
        assert en_el is not None and en_el.attrib["value"] == "true"

    # Verify scaled values on ReadDawProject round-trip
    read_proj = read_dawproject(build_dawproject_bytes(plan))
    assert_song_plan_roundtrip(plan, read_proj)
    r_eq = read_proj.tracks[0].devices[0]
    assert r_eq.device_tag == "Equalizer"
    assert r_eq.bands[0].freq_hz == pytest.approx(deluge_freq_to_hz(-0x40000000), rel=1e-4)
    assert r_eq.bands[0].gain_db == pytest.approx(deluge_eq_gain_to_db(0x20000000), rel=1e-4)
    assert r_eq.bands[1].freq_hz == pytest.approx(deluge_freq_to_hz(0x40000000), rel=1e-4)
    assert r_eq.bands[1].gain_db == pytest.approx(deluge_eq_gain_to_db(-0x20000000), rel=1e-4)
    assert r_eq.bands[2].freq_hz == pytest.approx(deluge_freq_to_hz(0x20000000), rel=1e-4)
    assert r_eq.bands[2].q == pytest.approx(deluge_resonance_to_q(0), rel=1e-4)
    assert r_eq.bands[3].freq_hz == pytest.approx(deluge_freq_to_hz(-0x40000000), rel=1e-4)
    assert r_eq.bands[3].q == pytest.approx(deluge_resonance_to_q(0x20000000), rel=1e-4)

    # Negative XSD mutation: swapping <Gain> before <Freq> inside <Band> must fail Project.xsd
    xmlschema = _import_xmlschema()
    bad_eq_proj = copy.deepcopy(proj_el)
    b0 = bad_eq_proj.find("./Structure/Track[@id='t0']/Channel/Devices/Equalizer/Band")
    assert b0 is not None
    children = list(b0)
    b0.clear()
    b0.attrib.update({"type": "lowShelf", "order": "2"})
    # Put Gain before Freq
    b0.append(children[1])
    b0.append(children[0])
    b0.append(children[2])
    b0.append(children[3])
    with pytest.raises(xmlschema.XMLSchemaValidationError):
        validate_project_xml(serialize_xml_element(bad_eq_proj))


# ---------------------------------------------------------------------------
# WS5.2: <Compressor>, Negative XSD Mutations, and Reverb/Delay Return Sends
# ---------------------------------------------------------------------------


def test_ws52_compressor_element_sequence_and_negative_xsd_mutations() -> None:
    """Verify <Compressor> child sequence order and negative XSD mutations (missing deviceName, Threshold before Attack)."""
    xml = """<?xml version="1.0" encoding="UTF-8"?>
<song firmwareVersion="c1.3.0" timePerTimerTick="229" timerTickFraction="-1342177280" inputTickMagnitude="2">
    <instruments>
        <sound presetName="COMP_SYNTH" presetFolder="SYNTHS" sideChainSend="1073741824"
               clipInstances="0x000000000000018000000000">
            <osc1 type="saw" transpose="0" cents="0" />
            <audioCompressor attack="0x20000000" release="0x10000000" thresh="0x40000000" ratio="0x30000000" />
        </sound>
    </instruments>
    <audioCompressor attack="0x10000000" release="0x20000000" thresh="0x50000000" ratio="0x20000000" />
    <sections><section id="0" numRepeats="1" /></sections>
    <sessionClips>
        <instrumentClip instrumentPresetName="COMP_SYNTH" instrumentPresetFolder="SYNTHS" isPlaying="1" length="384" section="0">
            <soundParams volume="0x4CCCCCA8" pan="0x00000000" />
            <noteRows>
                <noteRow y="48" muted="0" noteDataWithSplitProb="0x0000000000000060644014000000" />
            </noteRows>
        </instrumentClip>
    </sessionClips>
</song>"""
    song = parse_song_xml(xml)
    plan = build_song_plan(
        song,
        policy=SemanticPolicy(synth_plugin="none", fx_plugin="native"),
        title="Compressor Test",
    )

    assert any(n.code == "SIDECHAIN_ROUTING_UNSUPPORTED" for n in plan.notices)
    proj_el, _ = build_project_element(plan)
    validate_project_xml(serialize_xml_element(proj_el))

    # Track compressor and master compressor
    comp_el = proj_el.find("./Structure/Track[@id='t0']/Channel/Devices/Compressor")
    assert comp_el is not None
    assert comp_el.attrib["deviceName"] == "Compressor"
    assert comp_el.attrib["deviceRole"] == "audioFX"

    master_comp_el = proj_el.find("./Structure/Track[@id='master']/Channel/Devices/Compressor")
    assert master_comp_el is not None
    assert master_comp_el.attrib["deviceName"] == "Compressor"
    assert master_comp_el.attrib["deviceRole"] == "audioFX"

    # Verify exact child order: Enabled (base device), then Attack, AutoMakeup, InputGain, OutputGain, Ratio, Release, Threshold
    comp_child_tags = [c.tag for c in list(comp_el)]
    assert comp_child_tags == [
        "Enabled",
        "Attack",
        "AutoMakeup",
        "InputGain",
        "OutputGain",
        "Ratio",
        "Release",
        "Threshold",
    ]

    read_proj = read_dawproject(build_dawproject_bytes(plan))
    assert_song_plan_roundtrip(plan, read_proj)
    r_comp = read_proj.tracks[0].devices[0]
    assert r_comp.device_tag == "Compressor"
    assert r_comp.attack_sec == pytest.approx(deluge_comp_attack_to_sec(0x20000000), rel=1e-4)
    assert r_comp.release_sec == pytest.approx(deluge_comp_release_to_sec(0x10000000), rel=1e-4)
    assert r_comp.ratio == pytest.approx(deluge_comp_ratio(0x30000000), rel=1e-4)
    assert r_comp.threshold_db == pytest.approx(deluge_comp_threshold_to_db(0x40000000), rel=1e-4)

    xmlschema = _import_xmlschema()

    # Negative Mutation 1: Omitting required deviceName attribute on <Compressor> must fail Project.xsd
    missing_name_el = copy.deepcopy(proj_el)
    c1 = missing_name_el.find("./Structure/Track[@id='t0']/Channel/Devices/Compressor")
    assert c1 is not None
    del c1.attrib["deviceName"]
    with pytest.raises(xmlschema.XMLSchemaValidationError):
        validate_project_xml(serialize_xml_element(missing_name_el))

    # Negative Mutation 2: Swapping child order (Threshold before Attack) on <Compressor> must fail Project.xsd
    swapped_order_el = copy.deepcopy(proj_el)
    c2 = swapped_order_el.find("./Structure/Track[@id='t0']/Channel/Devices/Compressor")
    assert c2 is not None
    c2_children = list(c2)
    c2_attrs = dict(c2.attrib)
    c2.clear()
    c2.attrib.update(c2_attrs)
    # c2_children: [Enabled, Attack, AutoMakeup, InputGain, OutputGain, Ratio, Release, Threshold]
    # Place Threshold (index 7) before Attack (index 1)
    c2.append(c2_children[0])
    c2.append(c2_children[7])
    for ch in c2_children[1:7]:
        c2.append(ch)
    with pytest.raises(xmlschema.XMLSchemaValidationError):
        validate_project_xml(serialize_xml_element(swapped_order_el))


def test_ws52_reverb_and_delay_return_tracks_and_sends_sequence() -> None:
    """Verify Reverb Return and Delay Return <Channel role='effect'> tracks and per-track <Send> child order."""
    xml = """<?xml version="1.0" encoding="UTF-8"?>
<song firmwareVersion="c1.3.0" timePerTimerTick="229" timerTickFraction="-1342177280" inputTickMagnitude="2">
    <instruments>
        <sound presetName="WET_SYNTH" presetFolder="SYNTHS" clipInstances="0x000000000000018000000000">
            <osc1 type="saw" transpose="0" cents="0" />
        </sound>
        <sound presetName="DRY_SYNTH" presetFolder="SYNTHS" clipInstances="0x000000000000018000000001">
            <osc1 type="square" transpose="0" cents="0" />
        </sound>
    </instruments>
    <sections><section id="0" numRepeats="1" /></sections>
    <sessionClips>
        <instrumentClip instrumentPresetName="WET_SYNTH" instrumentPresetFolder="SYNTHS" isPlaying="1" length="384" section="0">
            <soundParams
                volume="0x4CCCCCA8"
                pan="0x00000000"
                reverbAmount="0x20000000"
                delayFeedback="0x00000000"
                delayRate="0x10000000" />
            <noteRows>
                <noteRow y="60" muted="0" noteDataWithSplitProb="0x0000000000000060644014000000" />
            </noteRows>
        </instrumentClip>
        <instrumentClip instrumentPresetName="DRY_SYNTH" instrumentPresetFolder="SYNTHS" isPlaying="1" length="384" section="0">
            <soundParams
                volume="0x4CCCCCA8"
                pan="0x00000000"
                reverbAmount="0x80000000"
                delayFeedback="0x80000000"
                delayRate="0x00000000" />
            <noteRows>
                <noteRow y="64" muted="0" noteDataWithSplitProb="0x0000000000000060644014000000" />
            </noteRows>
        </instrumentClip>
    </sessionClips>
</song>"""
    song = parse_song_xml(xml)
    plan = build_song_plan(
        song,
        policy=SemanticPolicy(synth_plugin="none", fx_plugin="native"),
        title="Reverb Delay Sends",
    )

    assert len(plan.return_tracks) == 2
    assert [rt.name for rt in plan.return_tracks] == ["Reverb Return", "Delay Return"]
    assert any(n.code == "REVERB_RETURN_TRACK" for n in plan.notices)
    assert any(n.code == "DELAY_RETURN_TRACK" for n in plan.notices)

    proj_el, _ = build_project_element(plan)
    validate_project_xml(serialize_xml_element(proj_el))

    # Verify return tracks in <Structure>
    rev_trk_el = proj_el.find("./Structure/Track[@id='reverb_return']")
    dly_trk_el = proj_el.find("./Structure/Track[@id='delay_return']")
    assert rev_trk_el is not None and rev_trk_el.attrib["name"] == "Reverb Return"
    assert rev_trk_el.attrib["contentType"] == "audio"
    rev_ch_el = rev_trk_el.find("Channel")
    assert rev_ch_el is not None
    assert rev_ch_el.attrib["id"] == "reverb_return_ch"
    assert rev_ch_el.attrib["role"] == "effect"
    assert rev_ch_el.attrib["destination"] == "master_ch"

    assert dly_trk_el is not None and dly_trk_el.attrib["name"] == "Delay Return"
    dly_ch_el = dly_trk_el.find("Channel")
    assert dly_ch_el is not None
    assert dly_ch_el.attrib["id"] == "delay_return_ch"
    assert dly_ch_el.attrib["role"] == "effect"
    assert dly_ch_el.attrib["destination"] == "master_ch"

    # Track 0 (WET_SYNTH) has <Sends> between <Pan> and <Volume>
    t0_ch_el = proj_el.find("./Structure/Track[@id='t0']/Channel")
    assert t0_ch_el is not None
    assert [c.tag for c in list(t0_ch_el)] == ["Mute", "Pan", "Sends", "Volume"]
    send_els = t0_ch_el.findall("./Sends/Send")
    assert len(send_els) == 2
    assert [s.attrib["destination"] for s in send_els] == ["reverb_return_ch", "delay_return_ch"]
    assert [s.attrib["type"] for s in send_els] == ["post", "post"]

    # Every <Send> has child sequence Enable, Pan, Volume per Project.xsd
    for s_el in send_els:
        assert [c.tag for c in list(s_el)] == ["Enable", "Pan", "Volume"]

    # Track 1 (DRY_SYNTH) has no <Sends>
    t1_ch_el = proj_el.find("./Structure/Track[@id='t1']/Channel")
    assert t1_ch_el is not None
    assert t1_ch_el.find("Sends") is None

    read_proj = read_dawproject(build_dawproject_bytes(plan))
    assert_song_plan_roundtrip(plan, read_proj)
    assert len(read_proj.return_tracks) == 2
    assert len(read_proj.tracks[0].sends) == 2
    assert len(read_proj.tracks[1].sends) == 0
    assert read_proj.tracks[0].sends[0].volume_linear == pytest.approx(
        deluge_volume_to_linear(0x20000000), abs=1e-5
    )
    assert read_proj.tracks[0].sends[1].volume_linear == pytest.approx(
        deluge_volume_to_linear(0), abs=1e-5
    )

    # Negative XSD mutation: swapping <Volume> before <Enable> inside <Send> must fail Project.xsd
    xmlschema = _import_xmlschema()
    bad_send_proj = copy.deepcopy(proj_el)
    s0 = bad_send_proj.find("./Structure/Track[@id='t0']/Channel/Sends/Send")
    assert s0 is not None
    s0_children = list(s0)
    s0_attrs = dict(s0.attrib)
    s0.clear()
    s0.attrib.update(s0_attrs)
    # Put Volume (index 2) before Enable (index 0)
    s0.append(s0_children[2])
    s0.append(s0_children[0])
    s0.append(s0_children[1])
    with pytest.raises(xmlschema.XMLSchemaValidationError):
        validate_project_xml(serialize_xml_element(bad_send_proj))


# ---------------------------------------------------------------------------
# WS5.3: <Points> Parameter Automation (Hold vs Linear) & Unmapped Notices
# ---------------------------------------------------------------------------


def test_ws53_parameter_automation_hold_vs_linear_and_unmapped_notices() -> None:
    """Verify stepped (hold) and interpolated (linear) <RealPoint> automation on Volume, Pan, Equalizer Freq, and AudioClip."""
    # AutoParam hex format: "0x" + current_val(8 hex) + [node_val(8 hex) + pos_with_interp_flag(8 hex)]*
    # Node 1: pos = 0 ticks (0x00000000 -> stepped / hold)
    # Node 2: pos = 96 ticks = 1.0 beat with bit31 set (0x80000060 -> interpolated / linear)
    # Node 3: pos = 192 ticks = 2.0 beats stepped (0x000000C0 -> hold)
    vol_auto = "0x40000000" + "0000000000000000" + "4000000080000060" + "7FFFFFFF000000C0"
    pan_auto = "0x00000000" + "C000000000000000" + "4000000080000060"
    lpf_auto = "0x20000000" + "0000000000000000" + "60000000800000C0"
    bass_auto = "0x10000000" + "0000000000000000" + "2000000080000060"
    rev_auto = "0x00000000" + "8000000000000000" + "4000000080000060"
    pitch_auto = "0x00000000" + "0000000000000000" + "2000000080000060"
    # Unmappable synth params: oscAVolume (2 pts), arpRate (3 pts), modFXDepth (2 pts)
    osc_a_auto = "0x40000000" + "0000000000000000" + "7FFFFFFF80000060"
    arp_rate_auto = "0x00000000" + "0000000000000000" + "2000000000000060" + "40000000800000C0"
    mod_fx_auto = "0x00000000" + "1000000000000000" + "5000000000000060"

    xml = f"""<?xml version="1.0" encoding="UTF-8"?>
<song firmwareVersion="c1.3.0" timePerTimerTick="229" timerTickFraction="-1342177280" inputTickMagnitude="2">
    <instruments>
        <sound presetName="AUTO_SYNTH" presetFolder="SYNTHS" clipInstances="0x000000000000018000000000">
            <osc1 type="saw" transpose="0" cents="0" />
        </sound>
        <audioTrack name="AUTO_AUDIO" clipInstances="0x000000000000018000000001" />
    </instruments>
    <sections><section id="0" numRepeats="1" /></sections>
    <sessionClips>
        <instrumentClip clipName="Auto Synth Clip" instrumentPresetName="AUTO_SYNTH" instrumentPresetFolder="SYNTHS" isPlaying="1" length="384" section="0">
            <soundParams
                volume="{vol_auto}"
                pan="{pan_auto}"
                lpfFrequency="{lpf_auto}"
                bass="{bass_auto}"
                reverbAmount="{rev_auto}"
                pitch="{pitch_auto}"
                oscAVolume="{osc_a_auto}"
                arpRate="{arp_rate_auto}"
                modFXDepth="{mod_fx_auto}" />
            <noteRows>
                <noteRow y="60" muted="0" noteDataWithSplitProb="0x0000000000000060644014000000" />
            </noteRows>
        </instrumentClip>
        <audioClip clipName="Auto Audio Clip" trackName="AUTO_AUDIO" filePath="SAMPLES/AUDIO/loop1.wav"
                   startSamplePos="0" endSamplePos="88200" pitchSpeedIndependent="1" isPlaying="1" length="384" section="0">
            <params volume="{vol_auto}" lpfFrequency="{lpf_auto}" />
        </audioClip>
    </sessionClips>
</song>"""
    song = parse_song_xml(xml)
    plan = build_song_plan(
        song,
        policy=SemanticPolicy(synth_plugin="none", fx_plugin="native"),
        sd_root=SD_ROOT_DIR,
        title="Automation Test",
    )

    # Verify structured notices for unmappable synth parameters with parameter name and point count
    unmapped_notices = [n for n in plan.notices if n.code == "UNMAPPED_AUTOMATION_PARAM"]
    assert len(unmapped_notices) == 3
    notice_msgs = "\n".join(n.message for n in unmapped_notices)
    assert "'oscAVolume' (2 points)" in notice_msgs
    assert "'arpRate' (3 points)" in notice_msgs
    assert "'modFXDepth' (2 points)" in notice_msgs

    proj_el, _ = build_project_element(plan)
    proj_xml = serialize_xml_element(proj_el)
    validate_project_xml(proj_xml)

    # Verify Session Clip 0 (<NoteClipPlan>) wraps <Notes> and 6 parameter/expression <Points> inside <Lanes>
    sc_synth_clip = proj_el.find("./Scenes/Scene/Lanes/ClipSlot[@track='t0']/Clip")
    assert sc_synth_clip is not None
    assert len(list(sc_synth_clip)) == 1
    sc_synth_lanes = sc_synth_clip.find("Lanes")
    assert sc_synth_lanes is not None
    assert sc_synth_lanes.find("Notes") is not None
    sc_synth_pts = sc_synth_lanes.findall("Points")
    assert len(sc_synth_pts) == 6

    # Verify Session Clip 1 (<AudioClipPlan>) wraps <Warps> and 2 parameter <Points> inside <Lanes>
    sc_audio_clip = proj_el.find("./Scenes/Scene/Lanes/ClipSlot[@track='t1']/Clip")
    assert sc_audio_clip is not None
    assert len(list(sc_audio_clip)) == 1
    sc_audio_lanes = sc_audio_clip.find("Lanes")
    assert sc_audio_lanes is not None
    assert sc_audio_lanes.find("Warps") is not None
    assert len(sc_audio_lanes.findall("Points")) == 2

    # Round-trip via reader.py and inspect both Session clip envelopes and Arrangement track-level envelopes
    read_proj = read_dawproject(build_dawproject_bytes(plan))
    assert_song_plan_roundtrip(plan, read_proj)

    t0_arr_envs = {
        (e.parameter or e.expression): e
        for e in read_proj.arrangement_envelopes_by_track["t0"]
    }
    assert "t0_ch_vol" in t0_arr_envs
    assert "t0_ch_pan" in t0_arr_envs
    assert "t0_eq_lpf_freq" in t0_arr_envs
    assert "t0_eq_low_gain" in t0_arr_envs
    assert "t0_ch_send_reverb_vol" in t0_arr_envs
    assert "transpose" in t0_arr_envs

    # Check Volume points: Deluge node[1] is linear (0->1), node[2] is hold (1->2) -> outgoing ["linear", "hold", "hold"]
    vol_env = t0_arr_envs["t0_ch_vol"]
    assert vol_env.unit == "linear"
    assert [p.time for p in vol_env.points] == pytest.approx([0.0, 1.0, 2.0])
    assert [p.interpolation for p in vol_env.points] == ["linear", "hold", "hold"]
    assert vol_env.points[0].value == pytest.approx(deluge_volume_to_linear(0), abs=1e-5)
    assert vol_env.points[1].value == pytest.approx(deluge_volume_to_linear(0x40000000), abs=1e-5)
    assert vol_env.points[2].value == pytest.approx(deluge_volume_to_linear(0x7FFFFFFF), abs=1e-5)

    # Check Equalizer LPF Freq points: Deluge node[1] is linear (0->2) -> outgoing ["linear", "hold"]
    lpf_env = t0_arr_envs["t0_eq_lpf_freq"]
    assert lpf_env.unit == "hertz"
    assert [p.time for p in lpf_env.points] == pytest.approx([0.0, 2.0])
    assert [p.interpolation for p in lpf_env.points] == ["linear", "hold"]
    assert lpf_env.points[0].value == pytest.approx(deluge_freq_to_hz(0), rel=1e-4)
    assert lpf_env.points[1].value == pytest.approx(deluge_freq_to_hz(0x60000000), rel=1e-4)


# ---------------------------------------------------------------------------
# WS5.4: Verification on Synthetic Fixture 09 and Real Fixture MODULATION_SONG.xml
# ---------------------------------------------------------------------------


def test_ws5_synthetic_fixture_09_equalizer_and_multi_clip_arrangement_automation() -> None:
    """Verify synthetic fixture 09 attaches <Equalizer> and emits arrangement <Points> for multi-clip param diffs."""
    song = parse_song_file(SYNTHETIC_DIR / "09_synth_multi_clip_params_and_mpe.xml")
    plan = build_song_plan(
        song,
        policy=SemanticPolicy(synth_plugin="none", fx_plugin="native"),
        title="Fixture 09 WS5",
    )

    proj_xml = build_project_xml(plan)
    meta_xml = build_metadata_xml(plan)
    validate_project_xml(proj_xml)
    validate_metadata_xml(meta_xml)

    read_proj = read_dawproject(build_dawproject_bytes(plan))
    assert_song_plan_roundtrip(plan, read_proj)

    # Track t0 has <Equalizer> because lpfFrequency is non-neutral (0x60000000) and differs in Clip 1 (0x10000000)
    t0 = read_proj.tracks[0]
    assert len(t0.devices) == 1
    assert t0.devices[0].device_tag == "Equalizer"
    assert t0.devices[0].id == "t0_eq"

    # Arrangement track t0 has stepped (hold) <Points> at beat 0.0 (Clip 0) and beat 4.0 (Clip 1)
    # for volume, pan, lpfFrequency, and lpfResonance
    t0_envs = {e.parameter: e for e in read_proj.arrangement_envelopes_by_track["t0"]}
    assert set(t0_envs.keys()) == {
        "t0_ch_vol",
        "t0_ch_pan",
        "t0_eq_lpf_freq",
        "t0_eq_lpf_q",
    }

    lpf_freq_env = t0_envs["t0_eq_lpf_freq"]
    assert lpf_freq_env.unit == "hertz"
    assert [p.time for p in lpf_freq_env.points] == pytest.approx([0.0, 4.0])
    assert [p.interpolation for p in lpf_freq_env.points] == ["hold", "hold"]
    assert lpf_freq_env.points[0].value == pytest.approx(deluge_freq_to_hz(0x60000000), rel=1e-4)
    assert lpf_freq_env.points[1].value == pytest.approx(deluge_freq_to_hz(0x10000000), rel=1e-4)

    vol_env = t0_envs["t0_ch_vol"]
    assert vol_env.unit == "linear"
    assert [p.time for p in vol_env.points] == pytest.approx([0.0, 4.0])
    assert vol_env.points[0].value == pytest.approx(deluge_volume_to_linear(0x4CCCCCA8), abs=1e-5)
    assert vol_env.points[1].value == pytest.approx(deluge_volume_to_linear(0x20000000), abs=1e-5)


def test_ws5_real_fixture_modulation_song_devices_sends_and_roundtrip(tmp_path: Path) -> None:
    """Verify MODULATION_SONG.xml maps Equalizers, Compressor (sidechain), Reverb & Delay returns/sends, and passes XSD."""
    song = parse_song_file(REAL_DIR / "MODULATION_SONG.xml")
    plan = build_song_plan(
        song,
        policy=SemanticPolicy(synth_plugin="none", fx_plugin="native"),
        title="MODULATION_SONG",
    )

    out_zip = write_dawproject(plan, tmp_path / "MODULATION_SONG.dawproject")
    validate_dawproject_zip(out_zip)

    read_proj = read_dawproject(out_zip)
    assert_song_plan_roundtrip(plan, read_proj)

    # Track 0 (Wobble Bass) and Track 1 (Laser Lead) have Equalizer devices
    t0, t1, t2 = read_proj.tracks
    assert any(d.device_tag == "Equalizer" for d in t0.devices)
    assert any(d.device_tag == "Equalizer" for d in t1.devices)

    # Track 2 (Synth Kit) has Compressor device (from Kick sideChainSend="2147483647")
    assert any(d.device_tag == "Compressor" for d in t2.devices)
    assert any(n.code == "SIDECHAIN_ROUTING_UNSUPPORTED" for n in plan.notices)

    # Track 1 (Laser Lead) has non-neutral reverbAmount and delayRate -> feeds Reverb Return and Delay Return
    assert [rt.id for rt in read_proj.return_tracks] == ["reverb_return", "delay_return"]
    assert all(rt.role == "effect" for rt in read_proj.return_tracks)
    assert [s.destination for s in t1.sends] == ["reverb_return_ch", "delay_return_ch"]
    assert any(n.code == "REVERB_RETURN_TRACK" for n in plan.notices)
    assert any(n.code == "DELAY_RETURN_TRACK" for n in plan.notices)
