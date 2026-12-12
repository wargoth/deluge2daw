"""WS10: Regression, property, and oracle tests for automation conversion fixes (Defects 1, 2, 3)."""

from __future__ import annotations

import math
from pathlib import Path
import xml.etree.ElementTree as ET
import zipfile

import pytest

from deluge2daw.dawproject import (
    assert_song_plan_roundtrip,
    build_project_element,
    read_dawproject,
    serialize_xml_element,
    validate_dawproject_zip,
    validate_project_xml,
    write_dawproject,
)
from deluge2daw.deluge import (
    InstrumentClip,
    MpePoint,
    ParamCurve,
    ParamPoint,
    parse_song_file,
    parse_song_xml,
)
from deluge2daw.deluge.hex_unpack import (
    int32_to_bipolar_7bit,
    int32_to_unipolar_7bit,
)
from deluge2daw.semantics import (
    DEFAULT_AUTOMATION_SIMPLIFY_EPS,
    EnvelopePointPlan,
    NoteClipPlan,
    SemanticPolicy,
    build_param_curve_envelopes,
    build_song_plan,
    deluge_volume_to_linear,
    evaluate_outgoing_curve,
    shift_incoming_to_outgoing_flags,
    simplify_envelope_points,
    slice_outgoing_mpe_window,
    tile_clip_envelope_for_instance,
)

FIXTURES_DIR = Path(__file__).resolve().parent / "fixtures"
REAL_DIR = FIXTURES_DIR / "real"
SD_ROOT_DIR = FIXTURES_DIR / "sd_root"


def _deluge_auto_param_get_value_at_pos(
    nodes: list[tuple[int, float, bool]],
    pos_ticks: int,
) -> float:
    """Reference Python port of Deluge `AutoParam::getValueAtPos` (`auto_param.cpp:1485-1533`)."""
    assert nodes, "nodes must be non-empty"
    if len(nodes) == 1:
        return nodes[0][1]

    # Nodes strictly sorted by pos_ticks; find first node with node.pos > pos_ticks
    right_idx = None
    for idx, (npos, _, _) in enumerate(nodes):
        if npos > pos_ticks:
            right_idx = idx
            break

    if right_idx is None:
        # pos >= last node's pos: hold last node value (unless wrapping across clip end)
        return nodes[-1][1]
    if right_idx == 0:
        # Wrap around from last node when pos < nodes[0].pos (hold unless node[0] interpolates)
        return nodes[-1][1]

    left_pos, left_val, _ = nodes[right_idx - 1]
    right_pos, right_val, right_interp = nodes[right_idx]
    if right_interp and right_pos > left_pos:
        alpha = (pos_ticks - left_pos) / float(right_pos - left_pos)
        return left_val + alpha * (right_val - left_val)
    return left_val


# ---------------------------------------------------------------------------
# Defect 1: Incoming -> Outgoing Interpolation Shift & MPE Boundary Slicing
# ---------------------------------------------------------------------------


def test_ws10_defect1_incoming_to_outgoing_vs_deluge_oracle_red_then_green() -> None:
    """Verify raw unshifted flags fail Deluge oracle (red) and shifted outgoing flags match with 0.0 error (green)."""
    assert shift_incoming_to_outgoing_flags(()) == ()
    assert shift_incoming_to_outgoing_flags((True,)) == (False,)
    assert shift_incoming_to_outgoing_flags((False, True, False, True)) == (True, False, True, False)

    curves: list[list[tuple[int, float, bool]]] = [
        [(0, 0.25, False)],
        [(0, 0.0, False), (96, 1.0, True)],
        [(0, 0.0, True), (96, 1.0, False), (192, 0.2, True), (288, 0.8, True)],
        [(0, 0.1, False), (48, 0.9, True), (96, 0.9, False), (144, 0.2, False), (240, 0.7, True)],
    ]
    ppq = 96

    # Red: naive unshifted flags diverge on multi-node mixed hold/linear curves
    multi_curve = curves[2]
    naive_pts = [
        EnvelopePointPlan(time_beats=pos / ppq, value=val, is_interpolated=interp)
        for pos, val, interp in multi_curve
    ]
    naive_errors = [
        abs(evaluate_outgoing_curve(naive_pts, t / ppq) - _deluge_auto_param_get_value_at_pos(multi_curve, t))
        for t in range(0, 289, 12)
    ]
    assert max(naive_errors) > 0.25, "Unshifted flags must fail against Deluge AutoParam oracle"

    # Green: shifted flags agree with Deluge AutoParam::getValueAtPos at every tick
    for curve in curves:
        out_flags = shift_incoming_to_outgoing_flags([c[2] for c in curve])
        shifted_pts = [
            EnvelopePointPlan(time_beats=pos / ppq, value=val, is_interpolated=out_interp)
            for (pos, val, _), out_interp in zip(curve, out_flags)
        ]
        max_tick = curve[-1][0]
        for t in range(0, max_tick + 1):
            expected = _deluge_auto_param_get_value_at_pos(curve, t)
            actual = evaluate_outgoing_curve(shifted_pts, t / ppq)
            assert actual == pytest.approx(expected, abs=1e-12)


def test_ws10_mpe_window_entry_exit_boundaries_forward_and_reversed() -> None:
    """Verify MPE slicing shifts full curve first, synthesizes entry/exit boundaries, and handles reverse passes."""
    # Full row curve: 0 (0.0) -> 96 (1.0, linear) -> 192 (0.5, hold) -> 288 (1.0, linear)
    # Note covers [48, 240] (dur=192): entry cuts 0->96 ramp at 0.5; exit cuts 192->288 ramp at 0.75.
    raw_0 = 0
    raw_1 = 127 << 24
    raw_mid = 64 << 24
    pts = (
        MpePoint(pos_ticks=0, value=raw_0, bipolar_7bit=int32_to_bipolar_7bit(raw_0), unipolar_7bit=0, is_interpolated=False),
        MpePoint(pos_ticks=96, value=raw_1, bipolar_7bit=int32_to_bipolar_7bit(raw_1), unipolar_7bit=127, is_interpolated=True),
        MpePoint(pos_ticks=192, value=raw_mid, bipolar_7bit=int32_to_bipolar_7bit(raw_mid), unipolar_7bit=64, is_interpolated=False),
        MpePoint(pos_ticks=288, value=raw_1, bipolar_7bit=int32_to_bipolar_7bit(raw_1), unipolar_7bit=127, is_interpolated=True),
    )

    fwd = slice_outgoing_mpe_window(
        pts,
        note_pos_ticks=48,
        note_dur_ticks=192,
        ppq=96,
        mode="pressure",
        bend_range_mpe=48,
        monophonic=True,
        reversing_now=False,
        simplify_eps=0.0,
    )
    # Points at relative beats: 0.0 (t=48), 0.5 (t=96), 1.5 (t=192), 2.0 (t=240)
    assert [p.time_beats for p in fwd] == pytest.approx([0.0, 0.5, 1.5, 2.0])
    assert [p.is_interpolated for p in fwd] == [True, False, True, False]
    assert fwd[0].value == pytest.approx(63.0 / 127.0, abs=1e-6)
    assert fwd[1].value == pytest.approx(1.0, abs=1e-6)
    assert fwd[2].value == pytest.approx(64.0 / 127.0, abs=1e-6)
    expected_exit = 95.0 / 127.0
    assert fwd[3].value == pytest.approx(expected_exit, abs=1e-6)
    assert fwd[-1].is_interpolated is False
    assert fwd[0].unipolar_7bit == int32_to_unipolar_7bit(fwd[0].raw_value, monophonic=True)
    assert fwd[3].unipolar_7bit == int32_to_unipolar_7bit(fwd[3].raw_value, monophonic=True)

    # Reversed pass maps note_end (240) -> 0.0, 192 -> 0.5, 96 -> 1.5, 48 -> 2.0
    # Segments: [0.0->0.5] was [192->240] (linear), [0.5->1.5] was [96->192] (hold), [1.5->2.0] was [48->96] (linear)
    rev = slice_outgoing_mpe_window(
        pts,
        note_pos_ticks=48,
        note_dur_ticks=192,
        ppq=96,
        mode="pressure",
        bend_range_mpe=48,
        monophonic=True,
        reversing_now=True,
        simplify_eps=0.0,
    )
    assert [p.time_beats for p in rev] == pytest.approx([0.0, 0.5, 1.5, 2.0])
    assert [p.is_interpolated for p in rev] == [True, False, True, False]
    assert rev[0].value == pytest.approx(expected_exit, abs=1e-6)
    assert rev[1].value == pytest.approx(64.0 / 127.0, abs=1e-6)
    assert rev[2].value == pytest.approx(1.0, abs=1e-6)
    assert rev[3].value == pytest.approx(63.0 / 127.0, abs=1e-6)


def test_ws10_mpe_window_unsorted_single_spanning_ramp_held_pre_note_and_pitch_bend() -> None:
    """Verify unsorted input sorting, single spanning linear ramp, held-before-note omission, and pitch_bend boundary interp."""
    # 1. Single linear segment spanning entire note [48, 144] with zero interior nodes; passed out-of-order
    raw_0 = 0
    raw_1 = 127 << 24
    span_pts = (
        MpePoint(pos_ticks=192, value=raw_1, bipolar_7bit=int32_to_bipolar_7bit(raw_1), unipolar_7bit=127, is_interpolated=True),
        MpePoint(pos_ticks=0, value=raw_0, bipolar_7bit=int32_to_bipolar_7bit(raw_0), unipolar_7bit=0, is_interpolated=False),
    )
    spanned = slice_outgoing_mpe_window(
        span_pts,
        note_pos_ticks=48,
        note_dur_ticks=96,
        ppq=96,
        mode="pressure",
        bend_range_mpe=48,
        monophonic=True,
        reversing_now=False,
        simplify_eps=0.0,
    )
    assert [p.time_beats for p in spanned] == pytest.approx([0.0, 1.0])
    assert [p.is_interpolated for p in spanned] == [True, False]
    assert spanned[0].value == pytest.approx(32.0 / 127.0, abs=1e-2)
    assert spanned[1].value == pytest.approx(95.0 / 127.0, abs=1e-2)
    assert spanned[0].unipolar_7bit == int32_to_unipolar_7bit(spanned[0].raw_value, monophonic=True)
    assert spanned[1].unipolar_7bit == int32_to_unipolar_7bit(spanned[1].raw_value, monophonic=True)

    # 2. Hold segment preceding note_pos_ticks with zero interior nodes emits ()
    held_only = (
        MpePoint(pos_ticks=0, value=raw_1, bipolar_7bit=int32_to_bipolar_7bit(raw_1), unipolar_7bit=127, is_interpolated=False),
        MpePoint(pos_ticks=192, value=raw_0, bipolar_7bit=int32_to_bipolar_7bit(raw_0), unipolar_7bit=0, is_interpolated=False),
    )
    assert (
        slice_outgoing_mpe_window(
            held_only,
            note_pos_ticks=48,
            note_dur_ticks=96,
            ppq=96,
            mode="pressure",
            bend_range_mpe=48,
            monophonic=True,
            reversing_now=False,
            simplify_eps=0.0,
        )
        == ()
    )

    # 3. mode="pitch_bend" boundary interpolation consistency (semitones + bipolar_7bit)
    raw_pb_start = 0
    raw_pb_end = 1 << 30  # +0.5 * bend_range_mpe = +24.0 st
    pb_pts = (
        MpePoint(pos_ticks=0, value=raw_pb_start, bipolar_7bit=int32_to_bipolar_7bit(raw_pb_start), unipolar_7bit=64, is_interpolated=False),
        MpePoint(pos_ticks=192, value=raw_pb_end, bipolar_7bit=int32_to_bipolar_7bit(raw_pb_end), unipolar_7bit=96, is_interpolated=True),
    )
    pb_sliced = slice_outgoing_mpe_window(
        pb_pts,
        note_pos_ticks=48,
        note_dur_ticks=96,
        ppq=96,
        mode="pitch_bend",
        bend_range_mpe=48,
        monophonic=False,
        reversing_now=False,
        simplify_eps=0.0,
    )
    assert [p.time_beats for p in pb_sliced] == pytest.approx([0.0, 1.0])
    assert [p.is_interpolated for p in pb_sliced] == [True, False]
    assert pb_sliced[0].value == pytest.approx(6.0, abs=1e-6)
    assert pb_sliced[1].value == pytest.approx(18.0, abs=1e-6)
    assert pb_sliced[0].bipolar_7bit == int32_to_bipolar_7bit(pb_sliced[0].raw_value)
    assert pb_sliced[1].bipolar_7bit == int32_to_bipolar_7bit(pb_sliced[1].raw_value)


# ---------------------------------------------------------------------------
# Defect 2: Breakpoint Simplification Properties & Unit/Range Scaling
# ---------------------------------------------------------------------------


def _make_staircase_s_curve(ppq: int = 96) -> list[EnvelopePointPlan]:
    staircase_pts: list[EnvelopePointPlan] = [EnvelopePointPlan(time_beats=0.0, value=0.0, is_interpolated=False)]
    prev_q = 0
    for tick in range(1, 385):
        s_val = 0.5 - 0.5 * math.cos(math.pi * tick / 384.0)
        q = int(round(s_val * 128.0))
        if q != prev_q:
            if tick - 1 > int(round(staircase_pts[-1].time_beats * ppq)):
                staircase_pts.append(
                    EnvelopePointPlan(
                        time_beats=(tick - 1) / ppq,
                        value=prev_q / 128.0,
                        is_interpolated=True,
                    )
                )
            else:
                staircase_pts[-1] = EnvelopePointPlan(
                    time_beats=staircase_pts[-1].time_beats,
                    value=staircase_pts[-1].value,
                    is_interpolated=True,
                )
            staircase_pts.append(
                EnvelopePointPlan(
                    time_beats=tick / ppq,
                    value=q / 128.0,
                    is_interpolated=False,
                )
            )
            prev_q = q
    return staircase_pts


def test_ws10_defect2_staircase_collapse_and_eps_zero() -> None:
    """Verify 7-bit staircase collapse (>85%), uniform LSB collapse, and eps=0.0 exact pass-through."""
    ppq = 96
    staircase_pts = _make_staircase_s_curve(ppq)

    simp = simplify_envelope_points(staircase_pts, unit="normalized", eps=DEFAULT_AUTOMATION_SIMPLIFY_EPS)
    max_err = max(
        abs(evaluate_outgoing_curve(simp, pt.time_beats) - pt.value) for pt in staircase_pts
    )
    assert max_err <= DEFAULT_AUTOMATION_SIMPLIFY_EPS + 1e-12
    assert len(simp) <= 15
    reduction = 1.0 - (len(simp) / float(len(staircase_pts)))
    assert reduction > 0.85, f"Expected >85% reduction, got {reduction:.1%} ({len(staircase_pts)} -> {len(simp)})"

    lsb_stair: list[EnvelopePointPlan] = [EnvelopePointPlan(time_beats=0.0, value=0.0, is_interpolated=False)]
    for s in range(1, 33):
        t_tick = s * 12
        val = s / 128.0
        lsb_stair.append(EnvelopePointPlan(time_beats=(t_tick - 1) / ppq, value=lsb_stair[-1].value, is_interpolated=True))
        lsb_stair.append(EnvelopePointPlan(time_beats=t_tick / ppq, value=val, is_interpolated=False))
    simp_lsb = simplify_envelope_points(lsb_stair, unit="normalized", eps=DEFAULT_AUTOMATION_SIMPLIFY_EPS)
    assert len(simp_lsb) == 2
    assert (1.0 - len(simp_lsb) / float(len(lsb_stair))) > 0.95

    exact_only = simplify_envelope_points(staircase_pts, unit="normalized", eps=0.0)
    assert len(exact_only) > len(simp)


def test_ws10_defect2_holds_spikes_and_flat_ramp_corner_preservation() -> None:
    """Verify intentional hold steps, sharp spikes, ramp-start corners, and post-cleanup flat-hold collapse."""
    ppq = 96

    square = [
        EnvelopePointPlan(time_beats=i * 0.5, value=(0.8 if i % 2 == 0 else 0.2), is_interpolated=False)
        for i in range(8)
    ]
    simp_sq = simplify_envelope_points(square, unit="normalized")
    assert len(simp_sq) == len(square)
    assert [p.is_interpolated for p in simp_sq] == [False] * 8

    spike = [
        EnvelopePointPlan(time_beats=0.0, value=0.0, is_interpolated=False),
        EnvelopePointPlan(time_beats=1.0, value=0.0, is_interpolated=True),
        EnvelopePointPlan(time_beats=1.0 + 4.0 / ppq, value=1.0, is_interpolated=True),
        EnvelopePointPlan(time_beats=1.0 + 8.0 / ppq, value=0.0, is_interpolated=False),
        EnvelopePointPlan(time_beats=4.0, value=0.0, is_interpolated=False),
    ]
    simp_spike = simplify_envelope_points(spike, unit="normalized")
    assert any(abs(p.value - 1.0) < 1e-12 for p in simp_spike)
    for pt in spike:
        assert evaluate_outgoing_curve(simp_spike, pt.time_beats) == pytest.approx(pt.value, abs=1e-12)

    flat_ramp = [
        EnvelopePointPlan(time_beats=0.0, value=0.2, is_interpolated=False),
        EnvelopePointPlan(time_beats=2.0, value=0.2, is_interpolated=True),
        EnvelopePointPlan(time_beats=4.0, value=0.9, is_interpolated=False),
    ]
    simp_fr = simplify_envelope_points(flat_ramp, unit="normalized")
    assert [p.time_beats for p in simp_fr] == pytest.approx([0.0, 2.0, 4.0])
    assert [p.is_interpolated for p in simp_fr] == [False, True, False]

    # Interior flat linear segment turned to hold collapses any redundant flat-hold middle point
    flat_linear_collapse = [
        EnvelopePointPlan(time_beats=0.0, value=0.2, is_interpolated=False),
        EnvelopePointPlan(time_beats=1.0, value=0.2, is_interpolated=True),
        EnvelopePointPlan(time_beats=2.0, value=0.201, is_interpolated=True),
        EnvelopePointPlan(time_beats=3.0, value=0.2, is_interpolated=False),
        EnvelopePointPlan(time_beats=4.0, value=0.8, is_interpolated=False),
    ]
    simp_flat = simplify_envelope_points(flat_linear_collapse, unit="normalized")
    assert [p.time_beats for p in simp_flat] == pytest.approx([0.0, 4.0])
    assert [p.is_interpolated for p in simp_flat] == [False, False]

    # When an intermediate point stays (e.g., hold at 0.2 -> flat linear 0.2..0.201..0.2 -> ramp to 0.8),
    # redundant interior flat-hold middle points collapse while preserving the ramp corner at 3.0
    flat_linear_to_ramp = [
        EnvelopePointPlan(time_beats=0.0, value=0.2, is_interpolated=False),
        EnvelopePointPlan(time_beats=1.0, value=0.2, is_interpolated=True),
        EnvelopePointPlan(time_beats=2.0, value=0.201, is_interpolated=True),
        EnvelopePointPlan(time_beats=3.0, value=0.2, is_interpolated=True),
        EnvelopePointPlan(time_beats=4.0, value=0.8, is_interpolated=False),
    ]
    simp_flat_ramp = simplify_envelope_points(flat_linear_to_ramp, unit="normalized")
    assert [p.time_beats for p in simp_flat_ramp] == pytest.approx([0.0, 3.0, 4.0])
    assert [p.is_interpolated for p in simp_flat_ramp] == [False, True, False]


def test_ws10_defect2_unit_scaling_q_semitones_and_hertz() -> None:
    """Verify Q (19.9), native transpose semitones (6.25 span), and perceptual hertz scaling + <=0 guard."""
    # Native lpfResonance [0.1, 20.0] Q with value_scale=19.9
    q_ramp = [
        EnvelopePointPlan(
            time_beats=i / 16.0,
            value=0.1 + (round((i / 64.0) * 128.0) / 128.0) * 19.9,
            is_interpolated=(i < 64),
        )
        for i in range(65)
    ]
    simp_q = simplify_envelope_points(q_ramp, unit="linear", value_scale=19.9)
    assert len(simp_q) <= 4
    max_q_err = max(abs(evaluate_outgoing_curve(simp_q, p.time_beats) - p.value) for p in q_ramp)
    assert max_q_err <= 0.008 * 19.9 + 1e-9

    # Native transpose (unit="semitones"): 6.25 span (vs 1.0 if unit default were shadowed).
    # At eps=0.02, tolerance is 0.02 * 6.25 = 0.125 st (vs 0.02 st if span were 1.0).
    # A 3-point curve whose midpoint deviates by 0.09375 st (0.5 knob step) collapses to 2 points
    # under span=6.25 (0.09375 / 6.25 = 0.015 < 0.02), whereas span=1.0 would keep all 3 points.
    raw_k0 = 0
    raw_k1 = 1 << 25  # knob +1 -> 0.1875 st
    raw_k3 = 3 << 25  # knob +3 -> 0.5625 st (midpoint 0.28125 st, dev = 0.09375 st)
    pitch_curve = ParamCurve(
        name="pitch",
        current_value=raw_k0,
        points=(
            ParamPoint(pos_ticks=0, value=raw_k0, is_interpolated=False),
            ParamPoint(pos_ticks=96, value=raw_k1, is_interpolated=True),
            ParamPoint(pos_ticks=192, value=raw_k3, is_interpolated=True),
        ),
    )
    envs_simp = build_param_curve_envelopes({"pitch": pitch_curve}, ppq=96, simplify_eps=0.02)
    assert len(envs_simp) == 1
    assert envs_simp[0].target_kind == "transpose"
    assert envs_simp[0].unit == "semitones"
    assert len(envs_simp[0].points) == 2

    # unit="hertz" exponential sweep preserves curvature and guards v <= 0.0 safely
    hz_sweep = [
        EnvelopePointPlan(
            time_beats=i / 8.0,
            value=20.0 * (1000.0 ** (i / 32.0)),
            is_interpolated=(i < 32),
        )
        for i in range(33)
    ]
    simp_hz = simplify_envelope_points(hz_sweep, unit="hertz")
    assert len(simp_hz) > 2
    for pt in hz_sweep:
        v_eval = evaluate_outgoing_curve(simp_hz, pt.time_beats)
        oct_err = abs(math.log2(v_eval) - math.log2(pt.value))
        assert oct_err <= 0.08 + 1e-9

    hz_zero_guard = [
        EnvelopePointPlan(time_beats=0.0, value=0.0, is_interpolated=True),
        EnvelopePointPlan(time_beats=1.0, value=-5.0, is_interpolated=True),
        EnvelopePointPlan(time_beats=2.0, value=1000.0, is_interpolated=False),
    ]
    simp_hz_zero = simplify_envelope_points(hz_zero_guard, unit="hertz")
    assert len(simp_hz_zero) >= 2
    assert all(math.isfinite(p.value) for p in simp_hz_zero)
    assert simp_hz_zero[0].time_beats == pytest.approx(0.0)
    assert simp_hz_zero[-1].time_beats == pytest.approx(2.0)
    assert simp_hz_zero[0].value == pytest.approx(0.0)
    assert simp_hz_zero[-1].value == pytest.approx(1000.0)


def test_ws10_policy_automation_simplify_eps_validation() -> None:
    """Verify SemanticPolicy.automation_simplify_eps default, 0.0 opt-out, and invalid rejections."""
    assert SemanticPolicy().automation_simplify_eps == DEFAULT_AUTOMATION_SIMPLIFY_EPS
    assert SemanticPolicy(automation_simplify_eps=0.0).automation_simplify_eps == 0.0
    for bad in (-0.01, float("nan"), float("inf"), float("-inf")):
        with pytest.raises(ValueError, match="automation_simplify_eps"):
            SemanticPolicy(automation_simplify_eps=bad)


# ---------------------------------------------------------------------------
# Defect 1 + 2 Integration on Real Fixture SONG001.XML
# ---------------------------------------------------------------------------


def test_ws10_real_song001_outgoing_interpolation_and_simplification_accuracy() -> None:
    """Verify SONG001.XML shifts outgoing flags accurately and reduces <RealPoint> count within <= 0.008."""
    song = parse_song_file(REAL_DIR / "SONG001.XML")

    plan_exact = build_song_plan(
        song,
        policy=SemanticPolicy(synth_plugin="none", fx_plugin="native", automation_simplify_eps=0.0),
        sd_root=SD_ROOT_DIR,
    )
    plan_simp = build_song_plan(
        song,
        policy=SemanticPolicy(synth_plugin="none", fx_plugin="native"),
        sd_root=SD_ROOT_DIR,
    )

    # Clip 0 volume: node[0]=(0, _), node[1]=(pos, _, interp=True) -> outgoing point 0 is linear;
    # node[9] is hold (47 -> 48) -> outgoing point before jump is hold.
    c0_ir = song.session_clips[0]
    assert isinstance(c0_ir, InstrumentClip)
    c0_vol_curve = c0_ir.sound_params["volume"]
    c0_vol_env_exact = next(
        e for e in plan_exact.tracks[0].session_clips[0].envelopes if e.param_name == "volume"
    )
    assert c0_vol_curve.points[1].is_interpolated is True
    assert c0_vol_env_exact.points[0].is_interpolated is True
    # Find the exact hold jump in SONG001 Clip 0 volume (where node[k+1].is_interpolated is False)
    hold_indices = [
        i for i in range(len(c0_vol_curve.points) - 1) if not c0_vol_curve.points[i + 1].is_interpolated
    ]
    assert hold_indices
    for h_idx in hold_indices:
        assert c0_vol_env_exact.points[h_idx].is_interpolated is False

    # Check total RealPoint reduction across SONG001.XML
    def _count_real_points(p) -> int:
        proj_el, _ = build_project_element(p)
        return len(proj_el.findall(".//RealPoint"))

    pts_exact = _count_real_points(plan_exact)
    pts_simp = _count_real_points(plan_simp)
    assert pts_simp < pts_exact

    # Verify max deviation on Clip 0 volume at every tick 0..clip_len-1 vs AutoParam::getValueAtPos
    oracle_nodes = [
        (pt.pos_ticks, deluge_volume_to_linear(pt.value), pt.is_interpolated)
        for pt in c0_vol_curve.points
    ]
    c0_vol_env_simp = next(
        e for e in plan_simp.tracks[0].session_clips[0].envelopes if e.param_name == "volume"
    )
    clip_len_ticks = c0_ir.length_ticks
    max_err = max(
        abs(
            evaluate_outgoing_curve(c0_vol_env_simp.points, t / float(song.ppq))
            - _deluge_auto_param_get_value_at_pos(oracle_nodes, t)
        )
        for t in range(clip_len_ticks)
    )
    assert max_err <= DEFAULT_AUTOMATION_SIMPLIFY_EPS + 1e-9


# ---------------------------------------------------------------------------
# Defect 3: Tiling, Scoped Fallback, Boundary Anchors & Ownership Matrix
# ---------------------------------------------------------------------------


def test_ws10_tiling_unit_edge_cases_and_boundary_snap() -> None:
    """Verify t[0]>0 wrap, play_start>0 mid-ramp, 3x loop tiling, mid-ramp truncation, and boundary epsilon snap."""
    # 1. t[0] > 0 Deluge wrap-around (like SONG001 pan)
    env_t0_gt_0 = [
        EnvelopePointPlan(time_beats=1.0, value=0.2, raw_value=10, is_interpolated=False),
        EnvelopePointPlan(time_beats=3.0, value=0.8, raw_value=90, is_interpolated=False),
    ]
    tiled_wrap = tile_clip_envelope_for_instance(
        env_t0_gt_0,
        inst_start_beats=0.0,
        inst_end_beats=4.0,
        clip_loop_length_beats=4.0,
        play_start_beats=0.0,
    )
    assert [(p.time_beats, p.value, p.is_interpolated) for p in tiled_wrap] == [
        (0.0, 0.8, False),
        (1.0, 0.2, False),
        (3.0, 0.8, False),
    ]

    # 2. play_start_beats > 0 mid-ramp + mid-linear truncation at inst_end_beats
    ramp = [
        EnvelopePointPlan(time_beats=0.0, value=0.0, raw_value=0, is_interpolated=True),
        EnvelopePointPlan(time_beats=4.0, value=1.0, raw_value=100, is_interpolated=False),
    ]
    tiled_mid = tile_clip_envelope_for_instance(
        ramp,
        inst_start_beats=10.0,
        inst_end_beats=12.0,
        clip_loop_length_beats=4.0,
        play_start_beats=1.0,
    )
    assert [p.time_beats for p in tiled_mid] == pytest.approx([10.0, 12.0])
    assert [p.value for p in tiled_mid] == pytest.approx([0.25, 0.75])
    assert [p.is_interpolated for p in tiled_mid] == [True, False]
    assert [p.raw_value for p in tiled_mid] == [25, 75]

    # 3. 4-beat ramp looped across 12 beats -> 3 tiled cycles
    tiled_3x = tile_clip_envelope_for_instance(
        ramp,
        inst_start_beats=0.0,
        inst_end_beats=12.0,
        clip_loop_length_beats=4.0,
    )
    assert [(p.time_beats, p.value, p.is_interpolated) for p in tiled_3x] == [
        (0.0, 0.0, True),
        (4.0, 1.0, False),
        (4.0, 0.0, True),
        (8.0, 1.0, False),
        (8.0, 0.0, True),
        (12.0, 1.0, False),
    ]

    # 4. play_start_beats within _BOUNDARY_EPS above a point (1.0 + 5e-10 on point at 1.0)
    # must snap to inst_start_beats (0.0) with zero negative or pre-inst_start_beats timestamps
    pts_eps = [
        EnvelopePointPlan(time_beats=0.0, value=0.1, raw_value=10, is_interpolated=True),
        EnvelopePointPlan(time_beats=1.0, value=0.5, raw_value=50, is_interpolated=True),
        EnvelopePointPlan(time_beats=3.0, value=0.9, raw_value=90, is_interpolated=False),
    ]
    tiled_snap = tile_clip_envelope_for_instance(
        pts_eps,
        inst_start_beats=0.0,
        inst_end_beats=3.0,
        clip_loop_length_beats=4.0,
        play_start_beats=1.0 + 5e-10,
    )
    assert all(p.time_beats >= 0.0 for p in tiled_snap)
    assert tiled_snap[0].time_beats == 0.0
    assert [p.value for p in tiled_snap] == pytest.approx([0.5, 0.9])


def test_ws10_last_iterance_arrangement_e2e_simplification() -> None:
    """Verify LAST-iterance notes flow simplify_eps end-to-end via build_song_plan -> arrangement -> unroll."""
    # Build a 7-bit staircase pressure curve over [0..384] ticks (17 points at 24-tick steps)
    nodes_hex = []
    for t in range(0, 385, 24):
        u7 = int(round((t / 384.0) * 127))
        raw = u7 << 24
        pos_word = (t | 0x80000000) if t > 0 else t
        nodes_hex.append(f"{raw & 0xFFFFFFFF:08X}{pos_word & 0xFFFFFFFF:08X}")
    pressure_hex = "0x00000000" + "".join(nodes_hex)
    # noteDataWithSplitProb (28 hex chars): pos=0, len=96, vel=100, lift=64, prob=20, iterance=LAST (0x0002), fill=0
    note_last_hex = "0x0000000000000060644014000200"
    xml = f"""<?xml version="1.0" encoding="UTF-8"?>
<song firmwareVersion="c1.3.0" timePerTimerTick="229" timerTickFraction="-1342177280" inputTickMagnitude="2">
    <instruments>
        <sound presetName="LAST_SYNTH" presetFolder="SYNTHS" clipInstances="0x000000000000030000000000">
            <osc1 type="saw" />
        </sound>
    </instruments>
    <sections><section id="0" numRepeats="1" /></sections>
    <sessionClips>
        <instrumentClip clipName="LastClip" instrumentPresetName="LAST_SYNTH" instrumentPresetFolder="SYNTHS" isPlaying="1" length="384" section="0">
            <noteRows>
                <noteRow y="60" muted="0" noteDataWithSplitProb="{note_last_hex}">
                    <expressionData pressure="{pressure_hex}" />
                </noteRow>
            </noteRows>
        </instrumentClip>
    </sessionClips>
</song>"""
    song = parse_song_xml(xml)
    plan_simp = build_song_plan(song, policy=SemanticPolicy(automation_simplify_eps=0.008))
    plan_raw = build_song_plan(song, policy=SemanticPolicy(automation_simplify_eps=0.0))

    arr_clip_simp = plan_simp.tracks[0].arrangement_instances[0].clip
    arr_clip_raw = plan_raw.tracks[0].arrangement_instances[0].clip
    assert isinstance(arr_clip_simp, NoteClipPlan) and isinstance(arr_clip_raw, NoteClipPlan)
    assert len(arr_clip_simp.notes) == 1 and len(arr_clip_raw.notes) == 1
    assert arr_clip_simp.notes[0].iterance.is_last
    assert arr_clip_simp.notes[0].start_beats == pytest.approx(4.0)
    assert len(arr_clip_simp.notes[0].pressure_points) < len(arr_clip_raw.notes[0].pressure_points)
    assert len(arr_clip_simp.notes[0].pressure_points) == 2


def test_ws10_clip_expressions_fallback_vst3_and_unmapped_notice_counts() -> None:
    """Verify clip-level mono expressions, output-level fallback curves, VST3 clip params, and unmapped raw point counts."""
    # Build a 17-node 7-bit staircase on clip expression & output-level fallback params
    def _stair_hex(is_bipolar: bool = False, is_mono_u7: bool = False, max_pos: int = 384) -> str:
        chunks = []
        for t in range(0, max_pos + 1, 24):
            frac = t / float(max_pos)
            if is_mono_u7:
                raw = int(round(frac * 127)) << 24
            elif is_bipolar:
                raw = int(round(frac * float(1 << 30)))
            else:
                raw = int(round((frac * 2.0 - 1.0) * 2147483647))
            pos_word = (t | 0x80000000) if t > 0 else t
            chunks.append(f"{raw & 0xFFFFFFFF:08X}{pos_word & 0xFFFFFFFF:08X}")
        return "0x00000000" + "".join(chunks)

    pb_hex = _stair_hex(is_bipolar=True)
    y_hex = _stair_hex(is_mono_u7=True)
    pr_hex = _stair_hex(is_mono_u7=True)
    unmapped_stair = _stair_hex(is_bipolar=False, max_pos=384)
    # Use length=408 so all 17 nodes [0..384] are retained by unpack_param_curve (drops pos >= length)
    clip_len_ticks = 408
    vol_stair = _stair_hex(is_bipolar=False, max_pos=384)
    lpf_stair = _stair_hex(is_bipolar=False, max_pos=384)

    # 1. Native path: clip-level mono expressions + output-level volume fallback (no clip owns volume)
    xml_native = f"""<?xml version="1.0" encoding="UTF-8"?>
<song firmwareVersion="c1.3.0" timePerTimerTick="229" timerTickFraction="-1342177280" inputTickMagnitude="2">
    <instruments>
        <sound presetName="MONO_NATIVE" presetFolder="SYNTHS" clipInstances="0x000000000000019800000000">
            <osc1 type="saw" />
            <defaultParams volume="{vol_stair}" lpfFrequency="{lpf_stair}" />
        </sound>
    </instruments>
    <sections><section id="0" numRepeats="1" /></sections>
    <sessionClips>
        <instrumentClip clipName="MonoClip" instrumentPresetName="MONO_NATIVE" instrumentPresetFolder="SYNTHS" isPlaying="1" length="{clip_len_ticks}" section="0" bendRange="12">
            <expressionData pitchBend="{pb_hex}" yExpression="{y_hex}" pressure="{pr_hex}" />
            <noteRows>
                <noteRow y="60" muted="0" noteDataWithSplitProb="0x0000000000000060644014000000" />
            </noteRows>
        </instrumentClip>
    </sessionClips>
</song>"""
    song_native = parse_song_xml(xml_native)
    plan_nat_simp = build_song_plan(song_native, policy=SemanticPolicy(synth_plugin="none", fx_plugin="native", automation_simplify_eps=0.008))
    plan_nat_raw = build_song_plan(song_native, policy=SemanticPolicy(synth_plugin="none", fx_plugin="native", automation_simplify_eps=0.0))

    c_nat_simp = plan_nat_simp.tracks[0].session_clips[0]
    c_nat_raw = plan_nat_raw.tracks[0].session_clips[0]
    for kind in ("pitch_bend", "cc1", "channel_pressure"):
        e_s = next(e for e in c_nat_simp.envelopes if e.target_kind == kind)
        e_r = next(e for e in c_nat_raw.envelopes if e.target_kind == kind)
        assert e_r.points[0].is_interpolated is True
        assert e_r.points[-1].is_interpolated is False
        assert len(e_s.points) < len(e_r.points)

    # Output-level fallback on volume: outgoing flags shifted + simplified (linear ramp collapses to 2 pts)
    trk_vol_simp = next(e for e in plan_nat_simp.tracks[0].envelopes if e.param_name == "volume")
    trk_vol_raw = next(e for e in plan_nat_raw.tracks[0].envelopes if e.param_name == "volume")
    assert trk_vol_raw.points[0].is_interpolated is True
    assert trk_vol_raw.points[-1].is_interpolated is False
    assert len(trk_vol_simp.points) < len(trk_vol_raw.points)

    # 2. VST3 path (deluge-synth): clip params simplified + output fallback + unmapped notice preserves raw 17 count
    xml_vst = f"""<?xml version="1.0" encoding="UTF-8"?>
<song firmwareVersion="c1.3.0" timePerTimerTick="229" timerTickFraction="-1342177280" inputTickMagnitude="2">
    <instruments>
        <sound presetName="VST_AUTO" presetFolder="SYNTHS" clipInstances="0x000000000000019800000000">
            <osc1 type="saw" />
            <defaultParams lpfFrequency="{lpf_stair}" />
        </sound>
    </instruments>
    <sections><section id="0" numRepeats="1" /></sections>
    <sessionClips>
        <instrumentClip clipName="VstClip" instrumentPresetName="VST_AUTO" instrumentPresetFolder="SYNTHS" isPlaying="1" length="{clip_len_ticks}" section="0">
            <soundParams volume="{vol_stair}" bassFrequency="{unmapped_stair}" />
            <noteRows>
                <noteRow y="60" muted="0" noteDataWithSplitProb="0x0000000000000060644014000000" />
            </noteRows>
        </instrumentClip>
    </sessionClips>
</song>"""
    song_vst = parse_song_xml(xml_vst)
    plan_vst_simp = build_song_plan(song_vst, policy=SemanticPolicy(automation_simplify_eps=0.008))
    plan_vst_raw = build_song_plan(song_vst, policy=SemanticPolicy(automation_simplify_eps=0.0))

    vst_clip_vol_s = next(e for e in plan_vst_simp.tracks[0].session_clips[0].envelopes if e.param_name == "vst3:volume")
    vst_clip_vol_r = next(e for e in plan_vst_raw.tracks[0].session_clips[0].envelopes if e.param_name == "vst3:volume")
    assert vst_clip_vol_r.points[0].is_interpolated is True
    assert len(vst_clip_vol_s.points) < len(vst_clip_vol_r.points)

    vst_trk_lpf_s = next(e for e in plan_vst_simp.tracks[0].envelopes if e.param_name == "vst3:lpf_freq")
    vst_trk_lpf_r = next(e for e in plan_vst_raw.tracks[0].envelopes if e.param_name == "vst3:lpf_freq")
    assert vst_trk_lpf_r.points[0].is_interpolated is True
    assert len(vst_trk_lpf_s.points) < len(vst_trk_lpf_r.points)

    unmapped_notices = [n for n in plan_vst_simp.notices if n.code == "DELUGE_VST_AUTOMATION_UNMAPPED"]
    assert len(unmapped_notices) == 1
    assert "(17 points)" in unmapped_notices[0].message


def test_ws10_audio_clip_scene_transpose_dedup_and_arr_invariant(tmp_path: Path) -> None:
    """Verify Scene AudioClip suppresses static transpose when automated pitch exists, and Arrangement AudioClip rejects multi-point/duplicate transpose."""
    pitch_auto = "0x00000000" + "0000000000000000" + "2000000080000120"
    xml = f"""<?xml version="1.0" encoding="UTF-8"?>
<song firmwareVersion="c1.3.0" timePerTimerTick="229" timerTickFraction="-1342177280" inputTickMagnitude="2">
    <instruments>
        <audioTrack name="TRANS_AUDIO" clipInstances="0x000000000000018000000000" />
    </instruments>
    <sections><section id="0" numRepeats="1" /></sections>
    <sessionClips>
        <audioClip clipName="AudioTrans" trackName="TRANS_AUDIO" filePath="SAMPLES/AUDIO/loop1.wav"
                   startSamplePos="0" endSamplePos="44100" transpose="3" isPlaying="1" length="384" section="0">
            <params pitch="{pitch_auto}" />
        </audioClip>
    </sessionClips>
</song>"""
    song = parse_song_xml(xml)
    plan = build_song_plan(song, sd_root=SD_ROOT_DIR, title="Audio Transpose Dedup")
    out_zip = write_dawproject(plan, tmp_path / "audio_trans_dedup.dawproject")
    validate_dawproject_zip(out_zip)
    read_proj = read_dawproject(out_zip)
    assert_song_plan_roundtrip(plan, read_proj)

    # Scene audio clip has exactly ONE transpose <Points> (automated pitch), not duplicated with static transpose=3
    sc_clip = read_proj.scenes[0].slots[0].clip
    assert sc_clip is not None
    sc_trans = [e for e in sc_clip.envelopes if e.expression == "transpose"]
    assert len(sc_trans) == 1
    assert len(sc_trans[0].points) == 2

    # Arrangement audio clip retains static hold transpose=3 while automated transpose lives on track lane
    arr_clip = read_proj.arrangement_clips_by_track["t0"][0]
    arr_trans = [e for e in arr_clip.envelopes if e.expression == "transpose"]
    assert len(arr_trans) == 1
    assert len(arr_trans[0].points) == 1 and arr_trans[0].points[0].interpolation == "hold"

    # Negative check: mutating Arrangement Audio clip transpose to multi-point automated fails reader invariant
    proj_el, _ = build_project_element(plan)
    arr_clip_lanes = proj_el.find("./Arrangement/Lanes/Lanes/Clips/Clip/Lanes")
    assert arr_clip_lanes is not None
    t_pts = next(
        p for p in arr_clip_lanes.findall("Points")
        if (tgt := p.find("Target")) is not None and tgt.attrib.get("expression") == "transpose"
    )
    ET.SubElement(t_pts, "RealPoint", {"time": "2", "value": "5", "interpolation": "hold"})
    bad_zip = tmp_path / "bad_arr_audio_multi_trans.dawproject"
    with zipfile.ZipFile(out_zip, "r") as zin, zipfile.ZipFile(bad_zip, "w") as zout:
        for info in zin.infolist():
            if info.filename == "project.xml":
                zout.writestr(info, ET.tostring(proj_el, encoding="unicode"))
            else:
                zout.writestr(info, zin.read(info.filename))
    with pytest.raises(AssertionError, match="static hold transpose"):
        assert_song_plan_roundtrip(plan, read_dawproject(bad_zip))


def test_ws10_arrangement_tiling_baseline_reset_and_unused_session_clip_isolation() -> None:
    """Verify 3x arrangement loop tiling, baseline reset on follow-up clip, and session-clip isolation."""
    # 4-beat clip with linear ramp 0x00000000 -> 0x7FFFFFFF (0.5 -> 1.0 linear) at [0..384),
    # note: unpack_param_curve drops pos >= max_pos_ticks (clip length=384), so end node is at tick 288 (3.0 beats)
    # or clip length=384 with node at tick 384 requires length > 384 or ramp to tick 360 (3.75 beats).
    # Using length=384 and node at 384 is boundary-wrapped in Deluge; using node at 288 (3.0 beats) or
    # testing clip length=384 with node at 192 (0.5->1.0 over 2 beats, hold to 4 beats) tests multi-pass tiling cleanly.
    ramp_vol = "0x40000000" + "0000000000000000" + "7FFFFFFF80000120"  # 0 -> 288 ticks (3.0 beats)
    unused_lpf = "0x30000000" + "0000000000000000" + "7FFFFFFF80000120"
    # clipInstances (pos, len, clip_index): 0x180 = 384, 0x480 = 1152
    # inst0: pos=0, len=1152 (12 beats), clip=0
    # inst1: pos=1152, len=384 (4 beats), clip=1
    clip_insts = (
        "0x"
        + "00000000" + "00000480" + "00000000"
        + "00000480" + "00000180" + "00000001"
    )
    xml = f"""<?xml version="1.0" encoding="UTF-8"?>
<song firmwareVersion="c1.3.0" timePerTimerTick="229" timerTickFraction="-1342177280" inputTickMagnitude="2">
    <instruments>
        <sound presetName="TILE_SYNTH" presetFolder="SYNTHS" clipInstances="{clip_insts}">
            <osc1 type="saw" />
            <defaultParams volume="0x40000000" lpfFrequency="0x30000000" />
        </sound>
    </instruments>
    <sections>
        <section id="0" numRepeats="1" />
        <section id="1" numRepeats="1" />
        <section id="2" numRepeats="1" />
    </sections>
    <sessionClips>
        <instrumentClip clipName="RampClip" instrumentPresetName="TILE_SYNTH" instrumentPresetFolder="SYNTHS" isPlaying="1" length="384" section="0">
            <soundParams volume="{ramp_vol}" />
            <noteRows><noteRow y="60" muted="0" noteDataWithSplitProb="0x0000000000000060644014000000" /></noteRows>
        </instrumentClip>
        <instrumentClip clipName="CleanClip" instrumentPresetName="TILE_SYNTH" instrumentPresetFolder="SYNTHS" isPlaying="0" length="384" section="1">
            <soundParams volume="0x40000000" />
            <noteRows><noteRow y="64" muted="0" noteDataWithSplitProb="0x0000000000000060644014000000" /></noteRows>
        </instrumentClip>
        <instrumentClip clipName="UnusedSessionOnly" instrumentPresetName="TILE_SYNTH" instrumentPresetFolder="SYNTHS" isPlaying="0" length="384" section="2">
            <soundParams lpfFrequency="{unused_lpf}" />
            <noteRows><noteRow y="67" muted="0" noteDataWithSplitProb="0x0000000000000060644014000000" /></noteRows>
        </instrumentClip>
    </sessionClips>
</song>"""
    song = parse_song_xml(xml)
    plan = build_song_plan(song, policy=SemanticPolicy(synth_plugin="none", fx_plugin="native"))
    t0 = plan.tracks[0]

    # Unused Session-only clip's lpfFrequency must NOT leak onto Arrangement track t0
    envs_by_name = {e.param_name: e for e in t0.envelopes}
    assert "lpfFrequency" not in envs_by_name
    assert "volume" in envs_by_name

    # Volume has 3 tiled ramp cycles [0->3, 4->7, 8->11] + baseline reset anchor at 12.0
    vol_pts = envs_by_name["volume"].points
    assert [p.time_beats for p in vol_pts] == pytest.approx([0.0, 3.0, 4.0, 7.0, 8.0, 11.0, 12.0])
    assert [p.is_interpolated for p in vol_pts] == [True, False, True, False, True, False, False]
    assert vol_pts[-1].value == pytest.approx(deluge_volume_to_linear(0x40000000), abs=1e-6)


@pytest.mark.parametrize("kit_mode", ["both", "group-audio", "group-notes"])
def test_ws10_defect3_ownership_matrix_multi_track_red_then_green(kit_mode: str, tmp_path: Path) -> None:
    """Verify zero param <Points> in Arrangement clips & Kit tN_midi clips, param_diffs non-dup, Scene Option A, XSD & roundtrip."""
    vol_auto = "0x40000000" + "0000000000000000" + "7FFFFFFF80000120"
    lpf_auto = "0x30000000" + "0000000000000000" + "6000000080000120"
    pitch_auto = "0x00000000" + "0000000000000000" + "2000000080000120"
    cc1_auto = "0x00000000" + "0000000000000000" + "7F00000080000120"
    # Note MPE pressure inside note [0..96] -> points at 0 and 96 (0x60)
    mpe_pressure_auto = "0x00000000" + "0000000000000000" + "7F00000080000060"

    # Synth track t0 has clip0 (automated + CC1 + MPE) at [0,4) and clip1 (static param_diffs) at [4,8)
    # Audio track t1 has automated volume/lpf + static transpose=3 at [0,4)
    # Kit track t2 has automated volume/lpf/pitch + CC1 at [0,4)
    inst_two = "0x" + "000000000000018000000000" + "000001800000018000000001"
    inst_one_a = "0x000000000000018000000002"
    inst_one_k = "0x000000000000018000000003"

    xml = f"""<?xml version="1.0" encoding="UTF-8"?>
<song firmwareVersion="c1.3.0" timePerTimerTick="229" timerTickFraction="-1342177280" inputTickMagnitude="2">
    <instruments>
        <sound presetName="OWN_SYNTH" presetFolder="SYNTHS" clipInstances="{inst_two}">
            <osc1 type="saw" />
            <defaultParams volume="0x40000000" lpfFrequency="0x30000000" />
        </sound>
        <audioTrack name="OWN_AUDIO" clipInstances="{inst_one_a}">
            <defaultParams volume="0x40000000" lpfFrequency="0x30000000" />
        </audioTrack>
        <kit presetName="OWN_KIT" presetFolder="KITS" clipInstances="{inst_one_k}">
            <defaultParams volume="0x40000000" lpfFrequency="0x30000000" />
            <soundSources>
                <sound name="KICK" polyphonic="auto">
                    <osc1 type="sample" fileName="SAMPLES/KITS/kick.wav" loopMode="1" />
                </sound>
            </soundSources>
        </kit>
    </instruments>
    <sections>
        <section id="0" numRepeats="1" />
        <section id="1" numRepeats="1" />
    </sections>
    <sessionClips>
        <instrumentClip clipName="SynthAuto" instrumentPresetName="OWN_SYNTH" instrumentPresetFolder="SYNTHS" isPlaying="1" length="384" section="0">
            <soundParams volume="{vol_auto}" lpfFrequency="{lpf_auto}" pitch="{pitch_auto}" />
            <expressionData yExpression="{cc1_auto}" />
            <noteRows>
                <noteRow y="60" muted="0" noteDataWithSplitProb="0x0000000000000060644014000000">
                    <expressionData pressure="{mpe_pressure_auto}" />
                </noteRow>
            </noteRows>
        </instrumentClip>
        <instrumentClip clipName="SynthDiff" instrumentPresetName="OWN_SYNTH" instrumentPresetFolder="SYNTHS" isPlaying="0" length="384" section="1">
            <soundParams volume="0x20000000" lpfFrequency="0x10000000" />
            <noteRows>
                <noteRow y="62" muted="0" noteDataWithSplitProb="0x0000000000000060644014000000" />
            </noteRows>
        </instrumentClip>
        <audioClip clipName="AudioAuto" trackName="OWN_AUDIO" filePath="SAMPLES/AUDIO/loop1.wav"
                   startSamplePos="0" endSamplePos="44100" transpose="3" isPlaying="1" length="384" section="0">
            <params volume="{vol_auto}" lpfFrequency="{lpf_auto}" />
        </audioClip>
        <instrumentClip clipName="KitAuto" instrumentPresetName="OWN_KIT" instrumentPresetFolder="KITS" isPlaying="1" length="384" section="0">
            <kitParams volume="{vol_auto}" lpfFrequency="{lpf_auto}" pitch="{pitch_auto}" />
            <expressionData yExpression="{cc1_auto}" />
            <noteRows>
                <noteRow drumIndex="0" muted="0" noteDataWithSplitProb="0x0000000000000060644014000000" />
            </noteRows>
        </instrumentClip>
    </sessionClips>
</song>"""
    song = parse_song_xml(xml)
    plan = build_song_plan(song, sd_root=SD_ROOT_DIR, kit_mode=kit_mode, title="Ownership Matrix")

    out_zip = write_dawproject(plan, tmp_path / f"ownership_{kit_mode}.dawproject", kit_mode=kit_mode)
    validate_dawproject_zip(out_zip)
    read_proj = read_dawproject(out_zip)
    assert_song_plan_roundtrip(plan, read_proj)

    proj_el, _ = build_project_element(plan, kit_mode=kit_mode)
    proj_xml = serialize_xml_element(proj_el)
    validate_project_xml(proj_xml)

    # 1. Arrangement clips have ZERO <Points><Target parameter=.../>; non-audio have zero transpose
    arr_lanes = proj_el.find("./Arrangement/Lanes")
    assert arr_lanes is not None
    for clip_el in arr_lanes.findall(".//Clips/Clip"):
        for pts_el in clip_el.findall("./Lanes/Points"):
            tgt = pts_el.find("Target")
            assert tgt is not None
            assert "parameter" not in tgt.attrib
            if clip_el.find("./Lanes/Warps") is None and clip_el.find("./Warps") is None:
                assert tgt.attrib.get("expression") != "transpose"

    # 2. Synth Arrangement clip retains CC1 expression and per-note MPE pressure;
    # Arrangement track t0 lane has stepped hold SynthDiff volume & lpfFrequency values at t=4.0
    t0_arr_clips = read_proj.arrangement_clips_by_track["t0"]
    assert any(e.expression == "channelController" and e.controller == 1 for e in t0_arr_clips[0].envelopes)
    assert len(t0_arr_clips[0].notes[0].pressure_points) >= 2

    t0_trk_envs = read_proj.arrangement_envelopes_by_track["t0"]
    # Verify actual parameter IDs on t0 track lane in deluge-vst mode
    t0_vst_params = {vp.name: vp.id for d in read_proj.tracks[0].devices if d.device_tag == "Vst3Plugin" for vp in d.parameters}
    t0_vol_env = next(e for e in t0_trk_envs if e.parameter == t0_vst_params["Sound Volume"])
    t0_vol_at_4 = [p for p in t0_vol_env.points if abs(p.time - 4.0) <= 1e-6]
    assert t0_vol_at_4 and t0_vol_at_4[-1].interpolation == "hold"
    assert t0_vol_at_4[-1].value == pytest.approx(
        next(e.points[0].value for e in plan.tracks[0].session_clips[1].envelopes if e.param_name == "vst3:volume"),
        abs=1e-4,
    )
    assert any(
        e.parameter == t0_vst_params["LPF Frequency"]
        and any(abs(p.time - 4.0) <= 1e-6 and p.interpolation == "hold" for p in e.points)
        for e in t0_trk_envs
    )

    # 3. Audio Arrangement clip retains static <Warps> transpose=3.0 while automated params live on t1 lane
    t1_arr_clips = read_proj.arrangement_clips_by_track["t1"]
    assert [e.expression for e in t1_arr_clips[0].envelopes] == ["transpose"]
    assert t1_arr_clips[0].envelopes[0].points[0].value == pytest.approx(3.0)

    # 4. Kit t2_midi clips (Arrangement & Scenes) have ZERO parameter/transpose <Points>, retain CC1
    if kit_mode in ("both", "group-notes"):
        t2_midi_arr = read_proj.arrangement_clips_by_track["t2_midi"]
        assert len(t2_midi_arr) == 1
        assert [e.expression for e in t2_midi_arr[0].envelopes] == ["channelController"]

        sc0_midi_slot = next(s for s in read_proj.scenes[0].slots if s.track_id == "t2_midi")
        assert sc0_midi_slot.clip is not None
        assert [e.expression for e in sc0_midi_slot.clip.envelopes] == ["channelController"]

    # 5. Scene non-kit clips retain clip-local parameter <Points> (Option A) and skip static_diff <Points>
    sc0_t0_slot = next(s for s in read_proj.scenes[0].slots if s.track_id == "t0")
    assert sc0_t0_slot.clip is not None
    assert any(e.parameter != "" for e in sc0_t0_slot.clip.envelopes)
    sc1_t0_slot = next(s for s in read_proj.scenes[1].slots if s.track_id == "t0")
    assert sc1_t0_slot.clip is not None
    assert all(e.parameter == "" for e in sc1_t0_slot.clip.envelopes)

    # 6. Negative red-then-green checks on reader invariants:
    def _write_mutated_xml(mutated_root: ET.Element, suffix: str) -> Path:
        bad_path = tmp_path / f"{suffix}_{kit_mode}.dawproject"
        with zipfile.ZipFile(out_zip, "r") as zin, zipfile.ZipFile(bad_path, "w") as zout:
            for info in zin.infolist():
                if info.filename == "project.xml":
                    zout.writestr(info, ET.tostring(mutated_root, encoding="unicode"))
                else:
                    zout.writestr(info, zin.read(info.filename))
        return bad_path

    # (a) Injecting a parameter <Points> into Arrangement clip fails
    bad_proj = ET.fromstring(proj_xml)
    first_arr_clip_lanes = bad_proj.find("./Arrangement/Lanes/Lanes/Clips/Clip/Lanes")
    assert first_arr_clip_lanes is not None
    bad_pts = ET.SubElement(first_arr_clip_lanes, "Points", {"timeUnit": "beats", "unit": "normalized"})
    ET.SubElement(bad_pts, "Target", {"parameter": "t0_synth_volume"})
    ET.SubElement(bad_pts, "RealPoint", {"time": "0", "value": "0.5", "interpolation": "hold"})
    with pytest.raises(AssertionError, match="must not contain parameter"):
        assert_song_plan_roundtrip(plan, read_dawproject(_write_mutated_xml(bad_proj, "bad_arr_param")))

    # (b) Injecting duplicate track-level <Points> in Arrangement fails
    bad_dup_trk = ET.fromstring(proj_xml)
    first_arr_trk_lane = bad_dup_trk.find("./Arrangement/Lanes/Lanes")
    assert first_arr_trk_lane is not None
    dup_pts = ET.SubElement(first_arr_trk_lane, "Points", {"timeUnit": "beats", "unit": "normalized"})
    ET.SubElement(dup_pts, "Target", {"parameter": t0_vst_params["Sound Volume"]})
    ET.SubElement(dup_pts, "RealPoint", {"time": "0", "value": "0.5", "interpolation": "hold"})
    with pytest.raises(AssertionError, match="Duplicate arrangement <Points>"):
        assert_song_plan_roundtrip(plan, read_dawproject(_write_mutated_xml(bad_dup_trk, "bad_arr_dup_trk")))

    # (c) Injecting a parameter <Points> into a Kit t2_midi Scene clip fails
    if kit_mode in ("both", "group-notes"):
        bad_kit_sc = ET.fromstring(proj_xml)
        kit_midi_slot = next(
            sl for sl in bad_kit_sc.findall("./Scenes/Scene/Lanes/ClipSlot")
            if sl.attrib.get("track") == "t2_midi" and sl.find("Clip") is not None
        )
        kit_sc_lanes = kit_midi_slot.find("./Clip/Lanes")
        assert kit_sc_lanes is not None
        bad_kit_pts = ET.SubElement(kit_sc_lanes, "Points", {"timeUnit": "beats", "unit": "linear"})
        ET.SubElement(bad_kit_pts, "Target", {"parameter": "t2_volume"})
        ET.SubElement(bad_kit_pts, "RealPoint", {"time": "0", "value": "0.5", "interpolation": "hold"})
        with pytest.raises(AssertionError, match="Kit MIDI scene clip"):
            assert_song_plan_roundtrip(plan, read_dawproject(_write_mutated_xml(bad_kit_sc, "bad_kit_sc")))
