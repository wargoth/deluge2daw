"""Slice 2 tests: Track Automation Envelopes, Clip Envelopes (MIDI Controllers), and Per-Note MPE."""

from __future__ import annotations

from dataclasses import replace
import gzip
from pathlib import Path
import xml.etree.ElementTree as ET

import pytest

from deluge2daw.ableton import (
    AlsTemplateLibrary,
    AlsValidationError,
    ReadAlsMidiClip,
    assert_song_plan_als_roundtrip,
    build_als_element,
    read_als,
    validate_als_file,
    validate_als_tree,
    write_als_project,
)
from deluge2daw.deluge import parse_song_file, parse_song_xml
from deluge2daw.semantics import (
    AudioClipPlan,
    EnvelopePlan,
    EnvelopePointPlan,
    MpePointPlan,
    NoteClipPlan,
    NotePlan,
    SemanticPolicy,
    build_song_plan,
    deluge_pan_to_norm,
    deluge_volume_to_linear,
)
from tests.helpers.faux_live import write_faux_live_als

FIXTURES_DIR = Path(__file__).resolve().parent / "fixtures"
SYNTHETIC_DIR = FIXTURES_DIR / "synthetic"
REAL_DIR = FIXTURES_DIR / "real"
SD_ROOT_DIR = FIXTURES_DIR / "sd_root"


@pytest.fixture(scope="module")
def live12_template(tmp_path_factory: pytest.TempPathFactory) -> AlsTemplateLibrary:
    tpl_path = tmp_path_factory.mktemp("als_ws2_tpl12") / "faux_live12.als"
    return AlsTemplateLibrary.from_als_path(write_faux_live_als(tpl_path, live_version=12))


def test_ws2_fixture_09_track_automation_clip_envelopes_mpe_and_static_filter(
    live12_template: AlsTemplateLibrary,
    tmp_path: Path,
) -> None:
    """Verify fixture 09 emits track Volume/Pan AutomationEnvelopes, MIDI ClipEnvelopes, and MPE PerNoteEventList."""
    song = parse_song_file(SYNTHETIC_DIR / "09_synth_multi_clip_params_and_mpe.xml")
    plan = build_song_plan(
        song,
        policy=SemanticPolicy(synth_plugin="none", fx_plugin="native"),
        title="WS2 Fixture 09",
    )
    als_path, _ = write_als_project(plan, tmp_path / "fixture09.als", live12_template)
    validate_als_file(als_path)

    read_proj = read_als(als_path)
    assert_song_plan_als_roundtrip(plan, read_proj, als_path.parent)

    trk = read_proj.tracks[0]
    env_by_target = {e.target_name: e for e in trk.envelopes}
    assert {"volume", "pan"} <= set(env_by_target)

    # Volume AutomationEnvelope has sentinel + stepped hold jump from Clip 0 -> Clip 1 at beat 4.0
    vol_env = env_by_target["volume"]
    assert vol_env.sentinel_value is not None
    v0 = deluge_volume_to_linear(0x4CCCCCA8)
    v1 = deluge_volume_to_linear(0x20000000)
    assert [ev.time for ev in vol_env.events] == pytest.approx([0.0, 4.0, 4.0], abs=1e-4)
    assert [ev.value for ev in vol_env.events] == pytest.approx([v0, v0, v1], abs=1e-4)

    # Pan AutomationEnvelope converts SongPlan normalized [0, 1] (0.5 center) -> Live [-1, 1] (0.0 center)
    pan_env = env_by_target["pan"]
    p0 = deluge_pan_to_norm(0x00000000)
    p1 = deluge_pan_to_norm(0x20000000)
    assert [ev.time for ev in pan_env.events] == pytest.approx([0.0, 4.0, 4.0], abs=1e-4)
    assert [ev.value for ev in pan_env.events] == pytest.approx([p0, p0, p1], abs=1e-4)

    # Session Clip 0: expression ClipEnvelopes (CC1, PitchBend, ChannelPressure) + PerNoteEventStore MPE
    sc0_clip = trk.session_slots[0].clip
    assert isinstance(sc0_clip, ReadAlsMidiClip)
    assert len(sc0_clip.envelopes) == 3
    sc0_env_by_ctrl = {e.controller_index: e for e in sc0_clip.envelopes}
    assert set(sc0_env_by_ctrl) == {1, 128, 129}
    # Fixture 09 Clip 0 pitchBend uses bendRange=2 (0x40000000 = +0.5 full range = +4096 in Live +/-8192)
    assert [ev.value for ev in sc0_env_by_ctrl[128].events] == pytest.approx([0.0, 4096.0], abs=1e-2)
    assert [ev.value for ev in sc0_env_by_ctrl[1].events] == pytest.approx([0.0, 127.0], abs=1e-2)
    assert [ev.value for ev in sc0_env_by_ctrl[129].events] == pytest.approx([0.0, 64.0], abs=1e-2)

    note0 = sc0_clip.notes[0]
    assert len(note0.pitch_bend_events) == 2
    assert len(note0.timbre_events) == 2
    assert len(note0.pressure_events) == 2
    assert [ev.value for ev in note0.pitch_bend_events] == pytest.approx([0.0, 12.0], abs=1e-2)
    assert [ev.value for ev in note0.timbre_events] == pytest.approx([64.0, 104.0], abs=1e-2)
    assert [ev.value for ev in note0.pressure_events] == pytest.approx([0.0, 96.0], abs=1e-2)

    # Session Clip 1: is_static_override diffs MUST be filtered out (0 ClipEnvelopes)
    sc1_clip = trk.session_slots[1].clip
    assert isinstance(sc1_clip, ReadAlsMidiClip)
    assert sc1_clip.envelopes == ()

    # Arrangement Clip 0 retains MPE and MIDI expression ClipEnvelopes, but suppresses param/vst3 ClipEnvelopes
    arr0_clip = trk.arrangement_clips[0]
    assert isinstance(arr0_clip, ReadAlsMidiClip)
    assert len(arr0_clip.envelopes) == 3
    assert len(arr0_clip.notes[0].pitch_bend_events) == 2

    # Verify FloatEvent/EnumEvent use envelope-local sequential IDs (0..N-1) and do NOT inflate NextPointeeId
    raw_root = ET.fromstring(gzip.decompress(als_path.read_bytes()))
    ls_raw = raw_root.find("LiveSet")
    assert ls_raw is not None
    np_raw = ls_raw.find("NextPointeeId")
    assert np_raw is not None
    next_pt = int(np_raw.attrib["Value"])
    from deluge2daw.ableton.ids import max_existing_pointee_id
    max_pt = max_existing_pointee_id(ls_raw)
    assert next_pt == max_pt + 1
    for ev_container in raw_root.findall(".//Automation/Events"):
        ev_ids = [el.attrib["Id"] for el in ev_container if el.tag in ("FloatEvent", "EnumEvent")]
        assert ev_ids == [str(i) for i in range(len(ev_ids))]

    # Raw XML check for PerNoteEventStore structure & CurveControl defaults
    root = ET.fromstring(gzip.decompress(als_path.read_bytes()))
    pne_lists = root.findall(".//MidiClip/Notes/PerNoteEventStore/EventLists/PerNoteEventList")
    assert len(pne_lists) >= 6  # 3 MPE dims on Session clip0 + 3 MPE dims on Arrangement clip0
    ccs = {int(el.attrib["CC"]) for el in pne_lists}
    assert ccs == {-2, 74, -1}
    first_pne = pne_lists[0].find("Events/PerNoteEvent")
    assert first_pne is not None
    assert first_pne.attrib["CurveControl1X"] == "0.5"
    assert first_pne.attrib["CurveControl2Y"] == "0.5"


def test_ws2_modulation_song_track_sends_and_mixer_automation(
    live12_template: AlsTemplateLibrary,
    tmp_path: Path,
) -> None:
    """Verify MODULATION_SONG.xml validates & round-trips sends/returns + tracks in --synth-plugin none --fx-plugin native mode."""
    song = parse_song_file(REAL_DIR / "MODULATION_SONG.xml")
    plan = build_song_plan(
        song,
        sd_root=SD_ROOT_DIR,
        policy=SemanticPolicy(synth_plugin="none", fx_plugin="native"),
        title="WS2 Modulation Song",
    )
    als_path, _ = write_als_project(plan, tmp_path / "mod_song.als", live12_template)
    validate_als_file(als_path)

    read_proj = read_als(als_path)
    assert_song_plan_als_roundtrip(plan, read_proj, als_path.parent)
    assert [rt.name for rt in read_proj.return_tracks] == ["Reverb Return", "Delay Return"]
    assert read_proj.tracks[1].sends[0].send_linear > 0.01
    assert read_proj.tracks[1].sends[1].send_linear > 0.01


def test_ws2_step_vs_linear_transitions_and_send_automation(
    live12_template: AlsTemplateLibrary,
    tmp_path: Path,
) -> None:
    """Verify linear (is_interpolated=True) vs step (is_interpolated=False) FloatEvents on mixer & sends + MIDI CC."""
    # Node format: val(8 hex) + (pos_ticks | (is_interpolated << 31))(8 hex)
    # 0x00000000 = 0 ticks (0.0 beats), 0x80000060 = 96 ticks (1.0 beat, linear incoming), 0x000000C0 = 192 ticks (2.0 beats, hold incoming)
    vol_curve = "0x00000000" + "0000000000000000" + "4000000080000060" + "7FFFFFFF000000C0"
    rev_curve = "0x00000000" + "0000000000000000" + "60000000000000C0"
    cc1_curve = "0x00000000" + "0000000000000000" + "4000000080000060" + "7F000000000000C0"
    xml = f"""<?xml version="1.0" encoding="UTF-8"?>
<song firmwareVersion="c1.3.0" timePerTimerTick="229" timerTickFraction="-1342177280" inputTickMagnitude="2">
    <instruments>
        <sound presetName="STEP_LIN" presetFolder="SYNTHS" clipInstances="0x000000000000018000000000">
            <osc1 type="saw" />
        </sound>
    </instruments>
    <sections><section id="0" numRepeats="1" /></sections>
    <sessionClips>
        <instrumentClip instrumentPresetName="STEP_LIN" instrumentPresetFolder="SYNTHS" isPlaying="1" length="384" section="0">
            <soundParams volume="{vol_curve}" reverbAmount="{rev_curve}" />
            <expressionData yExpression="{cc1_curve}" />
            <noteRows>
                <noteRow y="60" muted="0" noteDataWithSplitProb="0x0000000000000060644014000000" />
            </noteRows>
        </instrumentClip>
    </sessionClips>
</song>"""
    song = parse_song_xml(xml)
    plan = build_song_plan(
        song,
        policy=SemanticPolicy(synth_plugin="none", fx_plugin="native", automation_simplify_eps=0.0),
        title="StepLinear",
    )
    als_path, _ = write_als_project(plan, tmp_path / "step_linear.als", live12_template)
    validate_als_file(als_path)

    read_proj = read_als(als_path)
    assert_song_plan_als_roundtrip(plan, read_proj, als_path.parent)

    t0 = read_proj.tracks[0]
    envs = {e.target_name: e for e in t0.envelopes}
    assert "volume" in envs
    assert "send:0" in envs  # reverb_return send AutomationEnvelope

    # Volume: 0 -> 1.0 (linear ramp, 1 event at 1.0) then 1.0 -> 2.0 (hold jump -> 2 events at 2.0)
    vol_pts = envs["volume"].events
    assert len(vol_pts) == 4
    assert [p.time for p in vol_pts] == pytest.approx([0.0, 1.0, 2.0, 2.0])
    assert vol_pts[2].value == pytest.approx(vol_pts[1].value, abs=1e-6)
    assert vol_pts[3].value > vol_pts[2].value

    # Send: 0 -> 2.0 is a hold jump -> 2 events at time 2.0
    send_pts = envs["send:0"].events
    assert [p.time for p in send_pts] == pytest.approx([0.0, 2.0, 2.0])

    # MIDI Clip CC1: linear ramp 0 -> 1.0, then hold jump at 2.0
    sc_clip = t0.session_slots[0].clip
    assert isinstance(sc_clip, ReadAlsMidiClip)
    cc1_env = sc_clip.envelopes[0]
    assert cc1_env.controller_index == 1
    assert [p.time for p in cc1_env.events] == pytest.approx([0.0, 1.0, 2.0, 2.0])


def test_ws2_midi_track_custom_cc_kit_child_envelopes_and_audio_clip_envelopes(
    live12_template: AlsTemplateLibrary,
    tmp_path: Path,
) -> None:
    """Verify arbitrary MIDI CCs, AudioClip ClipEnvelopes, and kit GroupTrack + child AudioTrack envelopes."""
    song = parse_song_file(SYNTHETIC_DIR / "10_audio_clip_and_arranger.xml")
    base_plan = build_song_plan(
        song,
        sd_root=SD_ROOT_DIR,
        policy=SemanticPolicy(synth_plugin="none", fx_plugin="native"),
        title="AudioAndCustom",
    )

    # Inject a Session AudioClip Volume envelope + static override, plus a MIDI track with custom CC74 & MPE
    orig_aclip = base_plan.tracks[0].session_clips[0]
    assert isinstance(orig_aclip, AudioClipPlan)
    vol_env = EnvelopePlan(
        param_name="volume",
        target_kind="param",
        unit="linear",
        points=(
            EnvelopePointPlan(time_beats=0.0, value=0.5, is_interpolated=True),
            EnvelopePointPlan(time_beats=2.0, value=1.0, is_interpolated=False),
        ),
    )
    static_pan_env = EnvelopePlan(
        param_name="pan",
        target_kind="static_diff",
        unit="normalized",
        points=(EnvelopePointPlan(time_beats=0.0, value=0.25, is_interpolated=False),),
        is_static_override=True,
    )
    updated_aclip = replace(orig_aclip, envelopes=(vol_env, static_pan_env))
    updated_slot0 = replace(base_plan.scenes[0].slots[0], clip=updated_aclip)
    updated_scene0 = replace(base_plan.scenes[0], slots=(updated_slot0,))

    midi_clip = NoteClipPlan(
        clip_id="m0",
        name="MidiCC",
        track_id="t0",
        output_index=0,
        source_clip_index=0,
        notes=(
            NotePlan(
                pitch=64,
                start_beats=0.0,
                duration_beats=2.0,
                velocity=100,
                lift=64,
                pitch_bend_points=(
                    MpePointPlan(time_beats=0.0, value=0.0, is_interpolated=True),
                    MpePointPlan(time_beats=1.0, value=2.5, is_interpolated=False),
                ),
            ),
        ),
        envelopes=(
            EnvelopePlan(
                param_name="cc74",
                target_kind="cc1",
                unit="normalized",
                controller=74,
                points=(
                    EnvelopePointPlan(time_beats=0.0, value=0.2, is_interpolated=False),
                    EnvelopePointPlan(time_beats=1.0, value=0.8, is_interpolated=False),
                ),
            ),
        ),
    )

    # Verify AudioClip ClipEnvelope round-trip (static_diff filtered, volume kept)
    audio_plan = replace(
        base_plan,
        tracks=(replace(base_plan.tracks[0], session_clips=(updated_aclip,)),),
        scenes=(updated_scene0,),
    )
    als_audio_path, _ = write_als_project(audio_plan, tmp_path / "audio_env.als", live12_template)
    validate_als_file(als_audio_path)
    read_audio = read_als(als_audio_path)
    assert_song_plan_als_roundtrip(audio_plan, read_audio, als_audio_path.parent)
    r_aclip = read_audio.tracks[0].session_slots[0].clip
    assert r_aclip is not None
    assert [e.target_name for e in r_aclip.envelopes] == ["volume"]

    # Verify MIDI CC74 + MPE on a MIDI track
    song_midi = parse_song_file(SYNTHETIC_DIR / "01_notedata_20hex.xml")
    midi_plan = build_song_plan(song_midi, title="MidiCC")
    midi_plan = replace(
        midi_plan,
        tracks=(replace(midi_plan.tracks[0], session_clips=(midi_clip,)),),
        scenes=(replace(midi_plan.scenes[0], slots=(replace(midi_plan.scenes[0].slots[0], clip=midi_clip),)),),
    )
    als_midi_path, _ = write_als_project(midi_plan, tmp_path / "midi_cc74.als", live12_template)
    validate_als_file(als_midi_path)
    read_midi = read_als(als_midi_path)
    assert_song_plan_als_roundtrip(midi_plan, read_midi, als_midi_path.parent)
    r_midi_clip = read_midi.tracks[0].session_slots[0].clip
    assert isinstance(r_midi_clip, ReadAlsMidiClip)
    assert r_midi_clip.envelopes[0].controller_index == 74

    # Verify Kit GroupTrack + SampleDrum child AudioTrack mixer envelopes round-trip
    kit_song = parse_song_file(SYNTHETIC_DIR / "08_kit_drumindex_and_choke.xml")
    kit_plan = build_song_plan(
        kit_song,
        sd_root=SD_ROOT_DIR,
        policy=SemanticPolicy(synth_plugin="none", fx_plugin="native"),
        title="KitEnvelopes",
    )
    kit_trk = kit_plan.tracks[0]
    kit_vol_env = EnvelopePlan(
        param_name="volume",
        target_kind="param",
        unit="linear",
        points=(
            EnvelopePointPlan(time_beats=0.0, value=0.6, is_interpolated=True),
            EnvelopePointPlan(time_beats=4.0, value=1.0, is_interpolated=False),
        ),
    )
    child0 = kit_trk.child_tracks[0]
    child_pan_env = EnvelopePlan(
        param_name="pan",
        target_kind="param",
        unit="normalized",
        points=(
            EnvelopePointPlan(time_beats=0.0, value=0.25, is_interpolated=False),
            EnvelopePointPlan(time_beats=2.0, value=0.75, is_interpolated=False),
        ),
    )
    kit_plan = replace(
        kit_plan,
        tracks=(
            replace(
                kit_trk,
                envelopes=(kit_vol_env,),
                child_tracks=(replace(child0, envelopes=(child_pan_env,)), *kit_trk.child_tracks[1:]),
            ),
            *kit_plan.tracks[1:],
        ),
    )
    als_kit_path, _ = write_als_project(kit_plan, tmp_path / "kit_env.als", live12_template)
    validate_als_file(als_kit_path)
    read_kit = read_als(als_kit_path)
    assert_song_plan_als_roundtrip(kit_plan, read_kit, als_kit_path.parent)
    assert [e.target_name for e in read_kit.tracks[0].envelopes] == ["volume"]
    assert [e.target_name for e in read_kit.tracks[0].child_tracks[0].envelopes] == ["pan"]

    # Verify Session MidiClip emits non-static param envelopes (mixer volume/pan/sends) while Arrangement MidiClip suppresses them
    vol_param_env = EnvelopePlan(
        param_name="volume",
        target_kind="param",
        unit="linear",
        points=(
            EnvelopePointPlan(time_beats=0.0, value=0.4, is_interpolated=True),
            EnvelopePointPlan(time_beats=2.0, value=0.9, is_interpolated=False),
        ),
    )
    pan_param_env = EnvelopePlan(
        param_name="pan",
        target_kind="param",
        unit="normalized",
        points=(
            EnvelopePointPlan(time_beats=0.0, value=0.25, is_interpolated=False),
            EnvelopePointPlan(time_beats=2.0, value=0.75, is_interpolated=False),
        ),
    )
    session_param_clip = replace(midi_clip, envelopes=(vol_param_env, pan_param_env, *midi_clip.envelopes))
    from deluge2daw.semantics.ir_plan import ArrangerClipPlan
    arr_inst = ArrangerClipPlan(
        instance_id="arr0",
        track_id=midi_plan.tracks[0].track_id,
        output_index=0,
        start_beats=0.0,
        length_beats=4.0,
        end_beats=4.0,
        play_start_beats=0.0,
        loop_start_beats=0.0,
        loop_end_beats=4.0,
        is_looped=True,
        clip=session_param_clip,
    )
    sess_param_plan = replace(
        midi_plan,
        tracks=(replace(midi_plan.tracks[0], session_clips=(session_param_clip,)),),
        scenes=(replace(midi_plan.scenes[0], slots=(replace(midi_plan.scenes[0].slots[0], clip=session_param_clip),)),),
        arrangement_clips=(arr_inst,),
    )
    als_sp_path, _ = write_als_project(sess_param_plan, tmp_path / "midi_sess_param.als", live12_template)
    validate_als_file(als_sp_path)
    read_sp = read_als(als_sp_path)
    assert_song_plan_als_roundtrip(sess_param_plan, read_sp, als_sp_path.parent)
    sc_clip_sp = read_sp.tracks[0].session_slots[0].clip
    arr_clip_sp = read_sp.tracks[0].arrangement_clips[0]
    assert isinstance(sc_clip_sp, ReadAlsMidiClip)
    assert isinstance(arr_clip_sp, ReadAlsMidiClip)
    assert {e.target_name for e in sc_clip_sp.envelopes} == {"cc:74", "volume", "pan"}
    assert {e.target_name for e in arr_clip_sp.envelopes} == {"cc:74"}


def test_ws2_red_then_green_dangling_envelope_pointee_and_note_id(
    live12_template: AlsTemplateLibrary,
) -> None:
    """Red-then-green mutation checks on generated Slice 2 output for envelope PointeeId and PerNoteEventList/@NoteId."""
    song = parse_song_file(SYNTHETIC_DIR / "09_synth_multi_clip_params_and_mpe.xml")
    plan = build_song_plan(
        song,
        policy=SemanticPolicy(synth_plugin="none", fx_plugin="native"),
        title="WS2 Neg",
    )
    root, _, _ = build_als_element(plan, live12_template)
    validate_als_tree(root)

    # 1. Track AutomationEnvelope dangling PointeeId -> fail; restore -> pass
    trk_pid = root.find("LiveSet/Tracks/MidiTrack/AutomationEnvelopes/Envelopes/AutomationEnvelope/EnvelopeTarget/PointeeId")
    assert trk_pid is not None
    orig_trk_pid = trk_pid.attrib["Value"]
    trk_pid.set("Value", "777777")
    with pytest.raises(AlsValidationError, match="Dangling <PointeeId"):
        validate_als_tree(root)
    trk_pid.set("Value", orig_trk_pid)
    validate_als_tree(root)

    # 2. MidiClip ClipEnvelope dangling PointeeId -> fail; restore -> pass
    clip_pid = root.find(".//MidiClip/Envelopes/Envelopes/ClipEnvelope/EnvelopeTarget/PointeeId")
    assert clip_pid is not None
    orig_clip_pid = clip_pid.attrib["Value"]
    clip_pid.set("Value", "888888")
    with pytest.raises(AlsValidationError, match="Dangling <PointeeId"):
        validate_als_tree(root)
    clip_pid.set("Value", orig_clip_pid)
    validate_als_tree(root)

    # 3. PerNoteEventList dangling NoteId -> fail; restore -> pass
    pne_list = root.find(".//MidiClip/Notes/PerNoteEventStore/EventLists/PerNoteEventList")
    assert pne_list is not None
    orig_nid = pne_list.attrib["NoteId"]
    pne_list.set("NoteId", "9999")
    with pytest.raises(AlsValidationError, match="PerNoteEventList references missing NoteId=9999"):
        validate_als_tree(root)
    pne_list.set("NoteId", orig_nid)
    validate_als_tree(root)
