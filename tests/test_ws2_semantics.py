"""WS2 unit and integration tests for semantic transformation, unrolling, session, arrangement, and policy."""

from __future__ import annotations

from fractions import Fraction
from pathlib import Path

import pytest

from deluge2daw.deluge import (
    DEFAULT_ITERANCE,
    FIRST_ITERANCE,
    LAST_ITERANCE,
    FillMode,
    InstrumentClip,
    IteranceSpec,
    NoteEvent,
    NoteRow,
    Section,
    parse_song_file,
    parse_song_xml,
)
from deluge2daw.semantics import (
    AudioClipPlan,
    NoteClipPlan,
    NotePlan,
    SemanticPolicy,
    SongPlan,
    TrackPlan,
    WHITE_CLIP_COLOUR_HEX,
    apply_probability,
    apply_probability_to_clip,
    build_scenes,
    build_song_plan,
    choke_truncate,
    deluge_colour_to_hex,
    deluge_hue_to_hex,
    deluge_int32_to_knob_pos,
    effective_row_period_beats,
    effective_row_period_ticks,
    format_scene_name,
    format_section_repeat_annotation,
    inspect_audio_file,
    int32_to_pitch_bend_semitones,
    is_pass_reversed,
    iterance_effective_probability,
    iterance_passes_check,
    kit_drum_to_midi_key,
    order_section_ids,
    resolve_row_direction,
    resolve_sd_path,
    split_fill,
    ticks_to_beats,
    ticks_to_fraction_beats,
    transform_note_position_in_pass,
    unroll_instrument_clip,
)

FIXTURES_DIR = Path(__file__).resolve().parent / "fixtures"
SYNTHETIC_DIR = FIXTURES_DIR / "synthetic"
REAL_DIR = FIXTURES_DIR / "real"
SD_ROOT_DIR = FIXTURES_DIR / "sd_root"


def _assert_song_plan_invariants(plan: SongPlan) -> None:
    """Verify core SongPlan structural invariants required by WS2."""
    track_ids = {t.track_id for t in plan.tracks}
    assert len(track_ids) == len(plan.tracks)

    for scene in plan.scenes:
        assert len(scene.slots) == len(plan.tracks)
        for slot in scene.slots:
            assert slot.track_id in track_ids
            if slot.clip is not None:
                assert slot.clip.track_id == slot.track_id
                if isinstance(slot.clip, NoteClipPlan):
                    assert slot.clip.loop_end_beats > slot.clip.loop_start_beats
                    for n in slot.clip.notes:
                        assert 0 <= n.pitch <= 127
                        assert n.start_beats >= -1e-9
                        assert n.duration_beats > 0.0
                        assert 0.0 <= n.vel_norm <= 1.0
                        assert 0.0 <= n.rel_norm <= 1.0

    for arr in plan.arrangement_clips:
        assert arr.track_id in track_ids
        assert arr.length_beats > 0.0
        assert arr.end_beats == pytest.approx(arr.start_beats + arr.length_beats)
        assert arr.clip is not None


# ---------------------------------------------------------------------------
# WS2.1: Tick-to-Beat Conversion, Row Loop Lengths, and Sequence Directions
# ---------------------------------------------------------------------------


def test_ws21_ticks_to_beats_and_row_periods() -> None:
    """Verify tick-to-beat conversion (96 PPQ and 48 PPQ) and LCM row period math."""
    assert ticks_to_beats(96, ppq=96) == pytest.approx(1.0)
    assert ticks_to_beats(384, ppq=96) == pytest.approx(4.0)
    assert ticks_to_beats(48, ppq=48) == pytest.approx(1.0)
    assert ticks_to_fraction_beats(288, ppq=96) == Fraction(3, 1)

    # Row length 3 vs 4 beats -> 12 beats
    row_3 = NoteRow(
        row_index=0,
        y=60,
        length_ticks=288,
        sequence_direction="forward",
        notes=(NoteEvent(pos_ticks=0, length_ticks=96),),
    )
    row_4 = NoteRow(
        row_index=1,
        y=64,
        length_ticks=384,
        sequence_direction="forward",
        notes=(NoteEvent(pos_ticks=0, length_ticks=96),),
    )
    clip_3_vs_4 = InstrumentClip(
        clip_index=0,
        name="LCM_3_4",
        length_ticks=384,
        note_rows=(row_3, row_4),
    )
    plan_3_4, _ = unroll_instrument_clip(clip_3_vs_4, ppq=96)
    assert plan_3_4.loop_end_beats == pytest.approx(12.0)
    assert len([n for n in plan_3_4.notes if n.pitch == 60]) == 4  # 12 / 3 = 4 passes
    assert len([n for n in plan_3_4.notes if n.pitch == 64]) == 3  # 12 / 4 = 3 passes

    # Pingpong row length 3 (effective period 2*3=6) vs forward row length 4 -> lcm(6, 4) = 12 beats
    row_3_pp = NoteRow(
        row_index=0,
        y=60,
        length_ticks=288,
        sequence_direction="pingpong",
        notes=(NoteEvent(pos_ticks=0, length_ticks=96),),
    )
    clip_pp_vs_4 = InstrumentClip(
        clip_index=1,
        name="LCM_PP3_4",
        length_ticks=384,
        note_rows=(row_3_pp, row_4),
    )
    plan_pp_4, _ = unroll_instrument_clip(clip_pp_vs_4, ppq=96)
    assert effective_row_period_beats(3.0, "pingpong") == pytest.approx(6.0)
    assert effective_row_period_ticks(288, "pingpong") == 576
    assert plan_pp_4.loop_end_beats == pytest.approx(12.0)

    # Pingpong note positions across passes 0, 1, 2, 3 of length 3 beats:
    # pass 0 (fwd): 0.0; pass 1 (rev): 3 + (3 - 0 - 1) = 5.0; pass 2 (fwd): 6.0; pass 3 (rev): 9 + 2 = 11.0
    pp_starts = [n.start_beats for n in plan_pp_4.notes if n.pitch == 60]
    assert pp_starts == pytest.approx([0.0, 5.0, 6.0, 11.0])


def test_ws21_sequence_direction_resolution_and_reverse_positions() -> None:
    """Verify sequenceDirection inheritance, independentPlayDirection override, and reverse note positions."""
    assert resolve_row_direction("obey_parent", "reverse") == "reverse"
    assert resolve_row_direction("none", "pingpong") == "pingpong"
    assert resolve_row_direction("reverse", "forward") == "reverse"
    assert resolve_row_direction("reverse", "forward", independent_play_direction=False) == "forward"

    assert [is_pass_reversed("forward", r) for r in range(4)] == [False, False, False, False]
    assert [is_pass_reversed("reverse", r) for r in range(4)] == [True, True, True, True]
    assert [is_pass_reversed("pingpong", r) for r in range(4)] == [False, True, False, True]

    # Hand-computed reverse positions in a 4-beat (384-tick) row:
    # Note at pos=0, dur=96 (beat 0..1) -> reversed to 384 - 0 - 96 = 288 (beat 3..4)
    # Note at pos=96, dur=192 (beat 1..3) -> reversed to 384 - 96 - 192 = 96 (beat 1..3)
    assert transform_note_position_in_pass(0, 96, 384, reversing_now=True) == (288, 96)
    assert transform_note_position_in_pass(96, 192, 384, reversing_now=True) == (96, 192)
    assert transform_note_position_in_pass(0, 96, 384, reversing_now=False) == (0, 96)


# ---------------------------------------------------------------------------
# WS2.2: Iterance Unrolling, Cap Fallback, FIRST Prelude, and LAST Resolution
# ---------------------------------------------------------------------------


def test_ws22_pingpong_with_iterance_1of3_and_passes_check_enumeration() -> None:
    """Verify passesCheck enumeration for 0..lcm-1 and pingpong row (L=3) with 1-of-3 iterance."""
    iter_1of3 = IteranceSpec(divisor=3, step_bits=0b001)
    row = NoteRow(
        row_index=0,
        y=60,
        length_ticks=288,  # 3 beats
        sequence_direction="pingpong",
        notes=(NoteEvent(pos_ticks=0, length_ticks=96, iterance=iter_1of3),),
    )
    clip = InstrumentClip(
        clip_index=0,
        name="PP_1OF3",
        length_ticks=288,
        note_rows=(row,),
    )
    plan, notices = unroll_instrument_clip(clip, ppq=96)
    assert not notices

    # lcm(2 * 3, 3 * 3) = 18 beats = 6 passes of 3 beats (passes 0..5)
    assert plan.loop_end_beats == pytest.approx(18.0)
    expected_passes = [r for r in range(6) if iterance_passes_check(iter_1of3, r)]
    assert expected_passes == [0, 3]

    # Pass 0 is forward -> beat 0.0; Pass 3 is odd (reversed) -> 3*3 + (3 - 0 - 1) = 11.0
    assert [n.start_beats for n in plan.notes] == pytest.approx([0.0, 11.0])
    assert [n.duration_beats for n in plan.notes] == pytest.approx([1.0, 1.0])


def test_ws22_iterance_cap_fallback_above_64_bars() -> None:
    """Verify unrolling above max_unroll_bars=64 keeps clip.length and converts iterance to popcount/divisor."""
    # Row 1: 11 beats (1056 ticks) pingpong + 3-of-7 iterance -> period 2 * 11 * 7 = 154 beats
    # Row 2: 13 beats (1248 ticks) forward + 1-of-5 iterance -> period 13 * 5 = 65 beats
    # Combined LCM = lcm(154, 65) = 10010 beats >> 256 beats (64 bars)
    iter_3of7 = IteranceSpec(divisor=7, step_bits=0b0000111)  # popcount 3 / 7
    iter_2of5 = IteranceSpec(divisor=5, step_bits=0b00101)    # popcount 2 / 5
    assert iterance_effective_probability(iter_3of7) == pytest.approx(3.0 / 7.0)
    assert iterance_effective_probability(iter_2of5) == pytest.approx(2.0 / 5.0)

    r1 = NoteRow(
        row_index=0,
        y=60,
        length_ticks=11 * 96,
        sequence_direction="pingpong",
        notes=(NoteEvent(pos_ticks=0, length_ticks=96, iterance=iter_3of7),),
    )
    r2 = NoteRow(
        row_index=1,
        y=64,
        length_ticks=13 * 96,
        sequence_direction="forward",
        notes=(NoteEvent(pos_ticks=0, length_ticks=96, iterance=iter_2of5),),
    )
    clip = InstrumentClip(
        clip_index=0,
        name="CAPPED_CLIP",
        length_ticks=4 * 96,
        note_rows=(r1, r2),
    )
    plan, notices = unroll_instrument_clip(clip, ppq=96, max_unroll_bars=64)
    assert plan.was_capped is True
    assert plan.loop_end_beats == pytest.approx(4.0)
    assert any(n.code == "UNROLL_CAP_EXCEEDED" for n in notices)

    by_pitch = {n.pitch: n for n in plan.notes}
    assert by_pitch[60].probability == pytest.approx(3.0 / 7.0)
    assert by_pitch[64].probability == pytest.approx(2.0 / 5.0)


def test_ws22_first_iterance_prelude_and_last_iterance_session_vs_arrangement() -> None:
    """Verify FIRST pre-loop prelude ([0, L) + [L, 2*L)) and LAST resolution in 3x and 2.5x arrangement instances."""
    row = NoteRow(
        row_index=0,
        y=60,
        length_ticks=384,  # 4 beats
        sequence_direction="forward",
        notes=(
            NoteEvent(pos_ticks=0, length_ticks=96, iterance=DEFAULT_ITERANCE),   # beat 0 (normal loop)
            NoteEvent(pos_ticks=96, length_ticks=96, iterance=FIRST_ITERANCE),    # beat 1 (FIRST only)
            NoteEvent(pos_ticks=288, length_ticks=96, iterance=LAST_ITERANCE),    # beat 3 (LAST only)
        ),
    )
    clip = InstrumentClip(
        clip_index=0,
        name="FIRST_LAST_CLIP",
        length_ticks=384,
        note_rows=(row,),
    )

    # 1. Open-ended Session clip: FIRST creates [0, 4) prelude + [4, 8) loop; LAST is omitted with notice
    sess_plan, sess_notices = unroll_instrument_clip(clip, ppq=96)
    assert sess_plan.has_first_prelude is True
    assert sess_plan.had_last_iterance is True
    assert sess_plan.play_start_beats == pytest.approx(0.0)
    assert sess_plan.loop_start_beats == pytest.approx(4.0)
    assert sess_plan.loop_end_beats == pytest.approx(8.0)
    assert any(n.code == "ITERANCE_LAST_OMITTED_IN_SESSION" for n in sess_notices)

    # Normal note appears at 0.0 and 4.0; FIRST note appears only at 1.0; LAST note is absent
    assert [n.start_beats for n in sess_plan.notes] == pytest.approx([0.0, 1.0, 4.0])
    assert len(sess_plan.last_iterance_notes) == 1
    assert sess_plan.last_iterance_notes[0].start_beats == pytest.approx(3.0)

    # 2. Arrangement instance of exact 3x length (12 beats = 1152 ticks): LAST lands in [(3-1)*4, 3*4) at beat 11.0
    arr_3x, _ = unroll_instrument_clip(clip, ppq=96, arrangement_length_ticks=3 * 384)
    assert arr_3x.duration_beats == pytest.approx(12.0)
    assert [n.start_beats for n in arr_3x.notes] == pytest.approx([0.0, 1.0, 4.0, 8.0, 11.0])

    # 3. Arrangement instance of fractional 2.5x length (10 beats = 960 ticks):
    # Normal notes at 0.0, 4.0, 8.0; FIRST at 1.0; LAST (local pos 3.0) in last pass reaching beat 3 before 10 -> beat 7.0
    arr_2_5x, _ = unroll_instrument_clip(clip, ppq=96, arrangement_length_ticks=int(2.5 * 384))
    assert arr_2_5x.duration_beats == pytest.approx(10.0)
    assert [n.start_beats for n in arr_2_5x.notes] == pytest.approx([0.0, 1.0, 4.0, 7.0, 8.0])


# ---------------------------------------------------------------------------
# WS2.3 & WS2.4: Session Scenes, Collision Spill, Layout Order & Arrangement
# ---------------------------------------------------------------------------


def test_ws23_session_scene_annotations_collision_spill_and_layout_order() -> None:
    """Verify scene naming S{k}, [x{N}]/[SOLO]/[SHARE], collision spill into S{k}.1/S{k}.2, and sessionLayout ordering."""
    assert format_section_repeat_annotation(4) == "[x4]"
    assert format_section_repeat_annotation(0) == ""
    assert format_section_repeat_annotation(-1) == "[SHARE]"
    assert format_section_repeat_annotation(-2) == "[SOLO]"

    assert format_scene_name(0, sub_index=0, num_repeats=4) == ("S0 [x4]", "S0", "[x4]")
    assert format_scene_name(0, sub_index=1, num_repeats=-2) == ("S0.1 [SOLO]", "S0.1", "[SOLO]")
    assert format_scene_name(2, sub_index=2, num_repeats=-1) == ("S2.2 [SHARE]", "S2.2", "[SHARE]")

    t0 = TrackPlan(track_id="t0", output_index=0, name="Synth 1", track_type="sound", content_type="notes")
    t1 = TrackPlan(track_id="t1", output_index=1, name="Synth 2", track_type="sound", content_type="notes")

    # Section 1 appears before Section 0 in clip list; Section 0 has 3 colliding clips on t0
    c_sec1_t0 = NoteClipPlan(
        clip_id="c0", name="Sec1_A", track_id="t0", output_index=0, source_clip_index=0, section_index=1
    )
    c_sec0_t0_a = NoteClipPlan(
        clip_id="c1", name="Sec0_A", track_id="t0", output_index=0, source_clip_index=1, section_index=0, colour_offset=20
    )
    c_sec0_t0_b = NoteClipPlan(
        clip_id="c2", name="Sec0_B", track_id="t0", output_index=0, source_clip_index=2, section_index=0
    )
    c_sec0_t0_c = NoteClipPlan(
        clip_id="c3", name="Sec0_C", track_id="t0", output_index=0, source_clip_index=3, section_index=0
    )
    c_sec0_t1 = NoteClipPlan(
        clip_id="c4", name="Sec0_T1", track_id="t1", output_index=1, source_clip_index=4, section_index=0
    )

    clips = (c_sec1_t0, c_sec0_t0_a, c_sec0_t0_b, c_sec0_t0_c, c_sec0_t1)
    sections = (Section(id=0, num_repeats=4), Section(id=1, num_repeats=-2))

    # Layout 0 (rows): appearance order [1, 0]
    assert order_section_ids(clips, session_layout=0) == [1, 0]
    scenes_rows, notices_rows = build_scenes(
        tracks=(t0, t1), session_clips=clips, sections=sections, session_layout=0
    )
    assert [s.base_name for s in scenes_rows] == ["S1", "S0", "S0.1", "S0.2"]
    assert [s.name for s in scenes_rows] == ["S1 [SOLO]", "S0 [x4]", "S0.1 [x4]", "S0.2 [x4]"]
    assert any(n.code == "SECTION_CLIP_COLLISION_SPILL" for n in notices_rows)

    # Layout 1 (grid): ascending section index [0, 1]
    assert order_section_ids(clips, session_layout=1) == [0, 1]
    scenes_grid, _ = build_scenes(
        tracks=(t0, t1), session_clips=clips, sections=sections, session_layout=1
    )
    assert [s.base_name for s in scenes_grid] == ["S0", "S0.1", "S0.2", "S1"]
    for sc in scenes_grid:
        assert len(sc.slots) == 2

    # Colour mapping from colourOffset=20 on S0
    assert scenes_grid[0].colour_hex == deluge_hue_to_hex(20)
    assert deluge_colour_to_hex(0, section_id=0).startswith("#")


def test_ws24_arrangement_white_clips_mute_and_loop_markers() -> None:
    """Verify arrangement clip instances (session refs vs white clips), isMutedInArrangement, and loop markers."""
    xml = """<?xml version="1.0" encoding="UTF-8"?>
<song firmwareVersion="c1.3.0" timePerTimerTick="229" timerTickFraction="-1342177280" inputTickMagnitude="2"
      arrangerLoopStart="384" arrangerLoopEnd="1152" arrangerLoopActive="1" swingAmount="15">
    <instruments>
        <sound presetName="LEAD" presetFolder="SYNTHS" isMutedInArrangement="1"
               clipInstances="0x000000000000018000000000000001800000030080000000" />
    </instruments>
    <sections>
        <section id="0" numRepeats="2" />
    </sections>
    <sessionClips>
        <instrumentClip instrumentPresetName="LEAD" instrumentPresetFolder="SYNTHS" length="384" section="0">
            <noteRows>
                <noteRow y="60" noteDataWithSplitProb="0x0000000000000060644014000000" />
            </noteRows>
        </instrumentClip>
    </sessionClips>
    <arrangementOnlyTracks>
        <instrumentClip instrumentPresetName="LEAD" instrumentPresetFolder="SYNTHS" length="384">
            <noteRows>
                <noteRow y="67" noteDataWithSplitProb="0x0000000000000060644014000000" />
            </noteRows>
        </instrumentClip>
    </arrangementOnlyTracks>
</song>"""
    song = parse_song_xml(xml)
    plan = build_song_plan(song)
    _assert_song_plan_invariants(plan)

    assert plan.arranger_loop_active is True
    assert plan.arranger_loop_start_beats == pytest.approx(4.0)
    assert plan.arranger_loop_end_beats == pytest.approx(12.0)
    assert any(m.kind == "loop_start" and m.time_beats == pytest.approx(4.0) for m in plan.markers)
    assert any(m.kind == "loop_end" and m.time_beats == pytest.approx(12.0) for m in plan.markers)
    assert any(n.code == "ARRANGER_LOOP_RANGE" for n in plan.notices)
    assert any(n.code == "SWING_NOT_BAKED" for n in plan.notices)

    assert len(plan.tracks) == 1
    trk = plan.tracks[0]
    assert trk.is_muted is True
    assert len(trk.session_clips) == 1
    assert len(trk.arrangement_only_clips) == 1

    assert len(plan.arrangement_clips) == 2
    inst0, inst1 = plan.arrangement_clips
    assert inst0.is_arrangement_only is False and inst0.is_white_clip is False
    assert inst0.start_beats == pytest.approx(0.0) and inst0.length_beats == pytest.approx(4.0)
    assert inst0.is_looped is False
    assert inst0.is_muted_in_arrangement is True

    assert inst1.is_arrangement_only is True and inst1.is_white_clip is True
    assert inst1.start_beats == pytest.approx(4.0) and inst1.length_beats == pytest.approx(8.0)
    assert inst1.is_looped is True
    assert inst1.clip is not None and inst1.clip.colour_hex == WHITE_CLIP_COLOUR_HEX


# ---------------------------------------------------------------------------
# WS2.5: Policy (Probability keep/seed, Fill modes, Choke Truncation)
# ---------------------------------------------------------------------------


def test_ws25_choke_truncate_dict_and_flat_sequence() -> None:
    """Verify choke_truncate: drum A at 0 (dur 2) cut by choke drum B at 1 -> dur 1; non-choke C at 0.5 ignored."""
    note_a = NotePlan(pitch=36, start_beats=0.0, duration_beats=2.0, drum_index=0)
    note_b = NotePlan(pitch=37, start_beats=1.0, duration_beats=1.0, drum_index=1)
    note_c = NotePlan(pitch=38, start_beats=0.5, duration_beats=1.0, drum_index=2)

    # 1. Dict mapping form
    events_by_drum = {"A": [note_a], "B": [note_b], "C": [note_c]}
    truncated_map = choke_truncate(events_by_drum, choke_set={"A", "B"})
    assert truncated_map["A"][0].duration_beats == pytest.approx(1.0)
    assert truncated_map["B"][0].duration_beats == pytest.approx(1.0)
    assert truncated_map["C"][0].duration_beats == pytest.approx(1.0)

    # 2. Flat sequence form
    truncated_flat = choke_truncate([note_a, note_b, note_c], choke_set={0, 1})
    assert truncated_flat[0].duration_beats == pytest.approx(1.0)
    assert truncated_flat[1].duration_beats == pytest.approx(1.0)
    assert truncated_flat[2].duration_beats == pytest.approx(1.0)


def test_ws25_probability_keep_and_deterministic_seed_400_notes() -> None:
    """Verify apply_probability deterministically filters notes with ratio in 0.4..0.6 for p=10/20 over 400 notes."""
    notes_400 = [
        NotePlan(pitch=60, start_beats=float(i), duration_beats=0.5, probability=10 / 20.0)
        for i in range(400)
    ]

    kept_keep = apply_probability(notes_400, mode="keep", seed=123)
    assert len(kept_keep) == 400
    assert kept_keep[0].probability == pytest.approx(0.5)

    kept_seed_a1 = apply_probability(notes_400, mode="seed", seed=42)
    kept_seed_a2 = apply_probability(notes_400, mode="seed", seed=42)
    kept_seed_b = apply_probability(notes_400, mode="seed", seed=99)

    assert kept_seed_a1 == kept_seed_a2
    assert kept_seed_a1 != kept_seed_b
    ratio = len(kept_seed_a1) / 400.0
    assert 0.4 <= ratio <= 0.6
    assert all(n.probability == pytest.approx(1.0) for n in kept_seed_a1)

    # Verify prob_prev_linked honours previous outcome of same bucket
    linked_notes = [
        NotePlan(pitch=60, start_beats=0.0, duration_beats=0.5, probability=0.5, prob_prev_linked=False),
        NotePlan(pitch=62, start_beats=1.0, duration_beats=0.5, probability=0.5, prob_prev_linked=True),
    ]
    for s in range(20):
        res = apply_probability(linked_notes, mode="seed", seed=s)
        assert len(res) in (0, 2)

    # Verify apply_probability_to_clip tiles a 4-beat clip across seed_bars=8 (32 beats)
    clip_1bar = NoteClipPlan(
        clip_id="c_prob",
        name="ProbClip",
        track_id="t0",
        output_index=0,
        source_clip_index=0,
        base_length_beats=4.0,
        loop_end_beats=4.0,
        loop_length_beats=4.0,
        duration_beats=4.0,
        notes=(NotePlan(pitch=60, start_beats=0.0, duration_beats=1.0, probability=0.5),),
    )
    baked_clip, notices = apply_probability_to_clip(
        clip_1bar, SemanticPolicy(prob_mode="seed", seed=7, seed_bars=8)
    )
    assert baked_clip.loop_length_beats == pytest.approx(32.0)
    assert 1 <= len(baked_clip.notes) <= 8
    assert any(n.code == "PROBABILITY_SEED_BAKED" for n in notices)


def test_ws25_fill_modes_companion_clip_fill_scene_and_omit() -> None:
    """Verify split_fill and fill_mode ('companion-clip', 'fill-scene', 'omit') on fixture 03."""
    song = parse_song_file(SYNTHETIC_DIR / "03_notedata_iterance_fill_26hex.xml")

    # 1. Default fill_mode="companion-clip": emits primary scene + companion scene with enable=False
    plan_comp = build_song_plan(song, policy=SemanticPolicy(fill_mode="companion-clip"))
    assert len(plan_comp.scenes) == 2
    assert plan_comp.scenes[0].name == "S0 [x4]"
    assert plan_comp.scenes[1].name == "S0 [x4] [FILL Companion]"
    slot = plan_comp.scenes[0].slots[0]
    assert isinstance(slot.clip, NoteClipPlan)
    assert slot.clip.enable is True
    assert len(slot.clip.notes) == 2  # OFF and NOT_FILL notes
    assert len(slot.clip.fill_notes) == 1  # FILL note preserved in fill_notes
    assert slot.companion_clip is not None
    assert slot.companion_clip.enable is False
    assert slot.companion_clip.is_fill_companion is True
    # Companion fill clip holds OFF + FILL (NOT_FILL removed), emitted in companion scene
    assert [n.start_beats for n in slot.companion_clip.notes] == pytest.approx([0.0, 2.0])
    comp_scene_clip = plan_comp.scenes[1].slots[0].clip
    assert isinstance(comp_scene_clip, NoteClipPlan)
    assert comp_scene_clip.enable is False
    assert comp_scene_clip.is_fill_companion is True
    assert [n.start_beats for n in comp_scene_clip.notes] == pytest.approx([0.0, 2.0])
    assert any(n.code == "FILL_COMPANION_CLIP" for n in plan_comp.notices)

    # 2. fill_mode="fill-scene"
    plan_scene = build_song_plan(song, policy=SemanticPolicy(fill_mode="fill-scene"))
    assert len(plan_scene.scenes) == 2
    assert plan_scene.scenes[0].name == "S0 [x4]"
    assert plan_scene.scenes[1].name == "S0 [FILL]"
    assert plan_scene.scenes[1].is_fill_scene is True
    fill_sc_clip = plan_scene.scenes[1].slots[0].clip
    assert isinstance(fill_sc_clip, NoteClipPlan)
    assert fill_sc_clip.enable is True
    assert [n.start_beats for n in fill_sc_clip.notes] == pytest.approx([0.0, 2.0])
    assert any(n.code == "FILL_SCENE_CREATED" for n in plan_scene.notices)

    # 3. fill_mode="omit"
    plan_omit = build_song_plan(song, policy=SemanticPolicy(fill_mode="omit"))
    assert len(plan_omit.scenes) == 1
    assert plan_omit.scenes[0].slots[0].companion_clip is None
    assert any(n.code == "FILL_NOTES_OMITTED" for n in plan_omit.notices)

    # Direct split_fill check
    n_off = NotePlan(pitch=60, start_beats=0.0, duration_beats=1.0, fill_mode=int(FillMode.OFF))
    n_fill = NotePlan(pitch=60, start_beats=1.0, duration_beats=1.0, fill_mode=int(FillMode.FILL), is_fill=True)
    norm, fill_only = split_fill([n_off, n_fill])
    assert len(norm) == 1 and len(fill_only) == 1


# ---------------------------------------------------------------------------
# Synthetic Fixtures 07, 08, 09, 10 End-to-End Verification
# ---------------------------------------------------------------------------


def test_ws2_synthetic_fixture_07_iterance_and_row_lengths() -> None:
    """Verify fixture 07 (independent row lengths 3 vs 4, pingpong 1-of-3, reverse FIRST/LAST)."""
    song = parse_song_file(SYNTHETIC_DIR / "07_iterance_and_row_lengths.xml")
    plan = build_song_plan(song)
    _assert_song_plan_invariants(plan)

    sess_clip = plan.tracks[0].session_clips[0]
    assert isinstance(sess_clip, NoteClipPlan)
    # Row 1 period = lcm(6, 9) = 18 beats; Row 2 period = 4 beats -> lcm(18, 4) = 36 beats
    # With FIRST prelude: play_start=0, loop_start=36, loop_end=72
    assert sess_clip.has_first_prelude is True
    assert sess_clip.had_last_iterance is True
    assert sess_clip.play_start_beats == pytest.approx(0.0)
    assert sess_clip.loop_start_beats == pytest.approx(36.0)
    assert sess_clip.loop_end_beats == pytest.approx(72.0)
    assert any(n.code == "ITERANCE_LAST_OMITTED_IN_SESSION" for n in plan.notices)

    # Arrangement instance is 1152 ticks = 12.0 beats (K=3 passes of Row 2's 4-beat length)
    assert len(plan.arrangement_clips) == 1
    arr_inst = plan.arrangement_clips[0]
    assert arr_inst.length_beats == pytest.approx(12.0)
    assert isinstance(arr_inst.clip, NoteClipPlan)

    arr_row1 = [n for n in arr_inst.clip.notes if n.pitch == 60]
    arr_row2 = [n for n in arr_inst.clip.notes if n.pitch == 64]
    # Row 1 (pingpong, len 3, 1-of-3): pass 0 at 0.0, pass 3 (reversed) at 11.0
    assert [n.start_beats for n in arr_row1] == pytest.approx([0.0, 11.0])
    # Row 2 (reverse, len 4): FIRST in pass 0 [0,4) at 3.0; LAST in pass 2 [8,12) at 8.0
    assert [n.start_beats for n in arr_row2] == pytest.approx([3.0, 8.0])


def test_ws2_synthetic_fixture_08_kit_drumindex_choke_and_diffs() -> None:
    """Verify fixture 08 (kit drum pads, choke truncation, unassigned 65535 row, per-drum param diffs)."""
    song = parse_song_file(SYNTHETIC_DIR / "08_kit_drumindex_and_choke.xml")
    plan = build_song_plan(song, sd_root=SD_ROOT_DIR)
    _assert_song_plan_invariants(plan)

    kit_trk = plan.tracks[0]
    assert kit_trk.track_type == "kit"
    assert len(kit_trk.kit_drums) == 4
    assert [d.pad_note for d in kit_trk.kit_drums] == [36, 37, 38, 39]
    assert [d.choke for d in kit_trk.kit_drums] == [False, False, True, True]
    assert all(d.sample_asset is not None and d.sample_asset.exists for d in kit_trk.kit_drums)

    # Clip A: Drum 3 (HAT_OP, choke, pitch 39) starts at beat 0 with raw length 2.0 beats (192 ticks),
    # and is choked at beat 1.0 by Drum 2 (HAT_CL, choke, pitch 38) -> truncated to 1.0 beat!
    clip_a = kit_trk.session_clips[0]
    assert isinstance(clip_a, NoteClipPlan)
    hat_op_notes = [n for n in clip_a.notes if n.pitch == 39]
    assert len(hat_op_notes) == 1
    assert hat_op_notes[0].start_beats == pytest.approx(0.0)
    assert hat_op_notes[0].duration_beats == pytest.approx(1.0)

    # Clip B: has only Drum 1 (pitch 37, not 36!), unassigned 65535 row skipped, and drum[1] volume diff recorded
    clip_b = kit_trk.session_clips[1]
    assert isinstance(clip_b, NoteClipPlan)
    assert [n.pitch for n in clip_b.notes] == [37]
    assert 1 in clip_b.drum_param_diffs
    assert "volume" in clip_b.drum_param_diffs[1]
    assert any(n.code == "UNASSIGNED_DRUM_INDEX" for n in plan.notices)
    assert any(n.code == "MULTI_CLIP_DRUM_PARAM_DIFF" for n in plan.notices)


def test_ws2_synthetic_fixture_09_multi_clip_params_arp_and_mpe() -> None:
    """Verify fixture 09 (multi-clip soundParams/arp diffs, clip CC1 yExpression, per-note MPE) in legacy none/native mode."""
    song = parse_song_file(SYNTHETIC_DIR / "09_synth_multi_clip_params_and_mpe.xml")
    plan = build_song_plan(song, synth_plugin="none", fx_plugin="native")
    _assert_song_plan_invariants(plan)

    trk = plan.tracks[0]
    clip0, clip1 = trk.session_clips
    assert isinstance(clip0, NoteClipPlan) and isinstance(clip1, NoteClipPlan)

    # Clip 0 has clip-level expression envelopes (including yExpression -> CC1) and per-note MPE
    env_by_kind = {e.target_kind: e for e in clip0.envelopes}
    assert "pitch_bend" in env_by_kind and env_by_kind["pitch_bend"].unit == "semitones"
    assert "cc1" in env_by_kind and env_by_kind["cc1"].controller == 1
    assert "channel_pressure" in env_by_kind

    note0 = clip0.notes[0]
    assert len(note0.pitch_bend_points) == 2
    assert len(note0.timbre_points) == 2
    assert len(note0.pressure_points) == 2

    # Clip 1 has static param diffs and arpeggiator diff vs active Clip 0
    assert clip1.arp_differs_from_track is True
    assert set(clip1.param_diffs.keys()) == {"volume", "pan", "lpfFrequency", "lpfResonance"}
    assert any(e.is_static_override for e in clip1.envelopes)
    assert any(n.code == "MULTI_CLIP_PARAM_DIFF" for n in plan.notices)
    assert any(n.code == "MULTI_CLIP_ARP_DIFF" for n in plan.notices)


def test_ws2_synthetic_fixture_10_audio_clip_and_sample_resolution() -> None:
    """Verify fixture 10 (AudioClipPlan, case-insensitive sd_root sample resolution, WAV/AIFF inspection)."""
    song = parse_song_file(SYNTHETIC_DIR / "10_audio_clip_and_arranger.xml")
    plan = build_song_plan(song, sd_root=SD_ROOT_DIR)
    _assert_song_plan_invariants(plan)

    assert len(plan.samples) == 1
    sample = plan.samples[0]
    assert sample.exists is True
    assert sample.channels == 2
    assert sample.sample_rate == 44100
    assert sample.num_frames == 88200
    assert sample.duration_sec == pytest.approx(2.0)

    aclip = plan.tracks[0].session_clips[0]
    assert isinstance(aclip, AudioClipPlan)
    assert aclip.zone_start_sec == pytest.approx(0.0)
    assert aclip.zone_end_sec == pytest.approx(2.0)
    assert aclip.warp_algorithm == "stretch"

    # Case-insensitive lookup and AIFF header inspection on pad.aif
    resolved_aif = resolve_sd_path("samples/synth/PAD.AIF", SD_ROOT_DIR)
    assert resolved_aif is not None and resolved_aif.exists()
    ch, sr, frames, bps, fmt = inspect_audio_file(resolved_aif)
    assert (ch, sr, frames, bps, fmt) == (1, 44100, 22050, 16, "aiff")
    assert deluge_int32_to_knob_pos(0) == 0


def test_ws2_mpe_unipolar_pressure_high_res_pitch_bend_and_out_of_range_drum_index() -> None:
    """Verify unipolar MPE pressure (0, 64<<24, 127<<24), high-res pitch-bend (0.5 st, 12.3 st), and drumIndex=100 skip."""
    # 1. High-resolution pitch-bend scaling without 7-bit quantization loss (0.5 st and 12.3 st @ bendRangeMPE=48)
    raw_05_st = round((0.5 / 48.0) * float(1 << 31))
    raw_123_st = round((12.3 / 48.0) * float(1 << 31))
    assert int32_to_pitch_bend_semitones(raw_05_st, 48.0) == pytest.approx(0.5, abs=1e-6)
    assert int32_to_pitch_bend_semitones(raw_123_st, 48.0) == pytest.approx(12.3, abs=1e-6)

    pb_hex = (
        "0x00000000"
        f"{raw_05_st & 0xFFFFFFFF:08X}80000000"
        f"{raw_123_st & 0xFFFFFFFF:08X}80000060"
    )
    pr_hex = (
        "0x00000000"
        f"{0:08X}80000000"
        f"{64 << 24:08X}80000030"
        f"{127 << 24:08X}80000060"
    )
    xml = f"""<?xml version="1.0" encoding="UTF-8"?>
<song firmwareVersion="c1.3.0" timePerTimerTick="229" timerTickFraction="-1342177280" inputTickMagnitude="2">
    <instruments>
        <sound presetName="MPE_PREC" presetFolder="SYNTHS" />
    </instruments>
    <sections><section id="0" numRepeats="1" /></sections>
    <sessionClips>
        <instrumentClip instrumentPresetName="MPE_PREC" instrumentPresetFolder="SYNTHS"
                        isPlaying="1" length="384" section="0" bendRange="2" bendRangeMPE="48">
            <noteRows>
                <noteRow y="60" muted="0" noteDataWithSplitProb="0x0000000000000100644014000000">
                    <expressionData pitchBend="{pb_hex}" pressure="{pr_hex}" />
                </noteRow>
            </noteRows>
        </instrumentClip>
    </sessionClips>
</song>"""
    song = parse_song_xml(xml)
    plan = build_song_plan(song, policy=SemanticPolicy(automation_simplify_eps=0.0))
    clip = plan.tracks[0].session_clips[0]
    assert isinstance(clip, NoteClipPlan)
    n0 = clip.notes[0]
    assert [p.value for p in n0.pitch_bend_points] == pytest.approx([0.5, 12.3], abs=1e-6)
    assert [p.value for p in n0.pressure_points] == pytest.approx([0.0, 64.0 / 127.0, 1.0], abs=1e-6)

    # 2. Out-of-range kit drumIndex=100 (36 + 100 > 127) is skipped with a warning (never wrapped via % 128)
    assert kit_drum_to_midi_key(0) == 36
    assert kit_drum_to_midi_key(91) == 127
    assert kit_drum_to_midi_key(92) is None
    assert kit_drum_to_midi_key(100) is None
    assert kit_drum_to_midi_key(-1) is None

    kit_clip = InstrumentClip(
        clip_index=0,
        name="KIT_OOR",
        target_output_type="kit",
        length_ticks=384,
        note_rows=(
            NoteRow(
                row_index=0,
                drum_index=0,
                raw_drum_index=0,
                notes=(NoteEvent(pos_ticks=0, length_ticks=96),),
            ),
            NoteRow(
                row_index=1,
                drum_index=100,
                raw_drum_index=100,
                notes=(NoteEvent(pos_ticks=96, length_ticks=96),),
            ),
        ),
    )
    unrolled_kit, kit_notices = unroll_instrument_clip(kit_clip, ppq=96, is_kit=True)
    assert [n.pitch for n in unrolled_kit.notes] == [36]
    assert any(
        n.code == "UNASSIGNED_DRUM_INDEX" and n.level == "warning" and "drumIndex=100" in n.message
        for n in kit_notices
    )


# ---------------------------------------------------------------------------
# All Synthetic and Real Deluge XML Fixtures -> SongPlan Invariants
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("xml_path", sorted(SYNTHETIC_DIR.glob("*.xml")))
def test_ws2_all_synthetic_fixtures_build_valid_song_plan(xml_path: Path) -> None:
    """Verify build_song_plan succeeds and satisfies all invariants across all 10 synthetic fixtures."""
    song = parse_song_file(xml_path)
    plan = build_song_plan(song, sd_root=SD_ROOT_DIR, title=xml_path.stem)
    _assert_song_plan_invariants(plan)


@pytest.mark.parametrize(
    "filename",
    [
        "CAL_SONG.XML",
        "ULTIMATE_SONG.xml",
        "Doot.XML",
        "Test 2.XML",
        "Multisample_Template_Full_Bar.XML",
        "Multisample_Template_Half_Bar.XML",
        "Multisample_Template_Quarter_Bar.XML",
        "MODULATION_SONG.xml",
        "SONG001.XML",
        "SONG009.XML",
    ],
)
def test_ws2_all_real_fixtures_build_valid_song_plan(filename: str) -> None:
    """Verify build_song_plan succeeds and satisfies all invariants across all 10 real Deluge XML fixtures."""
    song = parse_song_file(REAL_DIR / filename)
    plan = build_song_plan(song, title=filename)
    _assert_song_plan_invariants(plan)
    assert len(plan.tracks) == len(song.outputs)
    assert len(plan.scenes) >= 1
