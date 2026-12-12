"""Curve semantics lowering, hold-preserving RDP simplification, MPE slicing, and loop tiling."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace
import math

from deluge2daw.deluge.hex_unpack import int32_to_bipolar_7bit, int32_to_unipolar_7bit
from deluge2daw.deluge.ir import MpePoint
from deluge2daw.semantics.ir_plan import EnvelopePointPlan, MpePointPlan

DEFAULT_AUTOMATION_SIMPLIFY_EPS = 0.008

_TIME_EPS = 1e-12
_BOUNDARY_EPS = 1e-9

_NATIVE_VALUE_SCALES: dict[str, float] = {
    "lpfResonance": 19.9,
    "hpfResonance": 19.9,
    "compressorThreshold": 60.0,
    "bass": 24.0,
    "treble": 24.0,
}


def native_param_value_scale(canon_name: str, unit: str) -> float | None:
    """Return the normalization span used when simplifying native DAWproject parameters.

    Returns ``None`` when no parameter-specific override exists so `_normalized_error`
    unit defaults (`6.25` semitones, `24.0` dB, `1.0` linear/normalized) stay the
    single source of truth.
    """
    return _NATIVE_VALUE_SCALES.get(canon_name)


def shift_incoming_to_outgoing_flags(flags: Sequence[bool]) -> tuple[bool, ...]:
    """Convert Deluge bit-31 incoming interpolation flags to DAWproject outgoing flags.

    In Deluge `AutoParam` (`auto_param.cpp:1491-1505`), `node[i].is_interpolated`
    governs the incoming segment `node[i-1] -> node[i]`. In DAWproject 1.0
    (`<RealPoint interpolation="..."/>`), `point[i].is_interpolated` governs the
    outgoing segment `point[i] -> point[i+1]`, and the final point is always `"hold"`.
    """
    n = len(flags)
    if n == 0:
        return ()
    return tuple(bool(flags[i + 1]) for i in range(n - 1)) + (False,)


def evaluate_outgoing_curve(
    points: Sequence[EnvelopePointPlan | MpePointPlan],
    time_beats: float,
) -> float:
    """Evaluate a DAWproject outgoing-semantics curve at `time_beats`."""
    if not points:
        return 0.0
    n = len(points)
    t = float(time_beats)
    if t < points[0].time_beats:
        return float(points[0].value)
    for i in range(n - 1):
        p0 = points[i]
        p1 = points[i + 1]
        if t < p1.time_beats:
            dt = p1.time_beats - p0.time_beats
            if p0.is_interpolated and dt > _TIME_EPS:
                alpha = (t - p0.time_beats) / dt
                return float(p0.value) + alpha * (float(p1.value) - float(p0.value))
            return float(p0.value)
    return float(points[-1].value)


def _normalized_error(
    v_actual: float,
    v_pred: float,
    unit: str,
    value_scale: float | None,
) -> float:
    """Compute perceptual/normalized vertical deviation between `v_actual` and `v_pred`."""
    if unit == "hertz":
        return abs(math.log2(max(float(v_actual), 1.0)) - math.log2(max(float(v_pred), 1.0))) / 10.0
    if unit == "semitones":
        span = float(value_scale) if (value_scale is not None and value_scale > 0.0) else 6.25
        return abs(float(v_actual) - float(v_pred)) / span
    if unit == "decibel":
        span = float(value_scale) if (value_scale is not None and value_scale > 0.0) else 24.0
        return abs(float(v_actual) - float(v_pred)) / span
    if unit == "linear":
        span = float(value_scale) if (value_scale is not None and value_scale > 0.0) else 1.0
        return abs(float(v_actual) - float(v_pred)) / span
    # "normalized" or any unknown unit
    span = float(value_scale) if (value_scale is not None and value_scale > 0.0) else 1.0
    return abs(float(v_actual) - float(v_pred)) / span


def _rdp_vertical(
    pts: Sequence[EnvelopePointPlan | MpePointPlan],
    start_idx: int,
    end_idx: int,
    *,
    unit: str,
    value_scale: float | None,
    eps: float,
    keep_mask: list[bool],
) -> None:
    """Ramer-Douglas-Peucker using vertical (time-aligned) normalized error."""
    if end_idx - start_idx <= 1:
        return
    p0 = pts[start_idx]
    p1 = pts[end_idx]
    dt = p1.time_beats - p0.time_beats

    max_err = -1.0
    max_idx = -1
    for i in range(start_idx + 1, end_idx):
        pi = pts[i]
        if dt > _TIME_EPS:
            alpha = (pi.time_beats - p0.time_beats) / dt
            v_pred = p0.value + alpha * (p1.value - p0.value)
        else:
            v_pred = p0.value
        err = _normalized_error(pi.value, v_pred, unit, value_scale)
        if err > max_err:
            max_err = err
            max_idx = i

    if max_idx != -1 and max_err > eps:
        keep_mask[max_idx] = True
        _rdp_vertical(
            pts,
            start_idx,
            max_idx,
            unit=unit,
            value_scale=value_scale,
            eps=eps,
            keep_mask=keep_mask,
        )
        _rdp_vertical(
            pts,
            max_idx,
            end_idx,
            unit=unit,
            value_scale=value_scale,
            eps=eps,
            keep_mask=keep_mask,
        )


def _simplify_point_sequence(
    points: Sequence[EnvelopePointPlan | MpePointPlan],
    *,
    unit: str = "normalized",
    value_scale: float | None = None,
    eps: float = DEFAULT_AUTOMATION_SIMPLIFY_EPS,
) -> list:
    """Exact normalization + hold-preserving vertical-error RDP simplification."""
    if not points:
        return []

    # 1. Exact pass: stable-sort by time_beats
    sorted_pts = sorted(points, key=lambda p: p.time_beats)

    # Collapse consecutive identical (time, value) keeping later point's outgoing interpolation
    deduped: list = []
    for pt in sorted_pts:
        if (
            deduped
            and abs(pt.time_beats - deduped[-1].time_beats) <= _TIME_EPS
            and abs(pt.value - deduped[-1].value) <= _TIME_EPS
        ):
            deduped[-1] = pt
        else:
            deduped.append(pt)

    # Force hold on zero-duration segments and on final point
    n = len(deduped)
    for i in range(n):
        if i == n - 1:
            if deduped[i].is_interpolated:
                deduped[i] = replace(deduped[i], is_interpolated=False)
        else:
            if abs(deduped[i + 1].time_beats - deduped[i].time_beats) <= _TIME_EPS:
                if deduped[i].is_interpolated:
                    deduped[i] = replace(deduped[i], is_interpolated=False)

    # Collapse redundant interior flat-hold points while keeping ramp-start corners
    exact_pts: list = []
    for i, pt in enumerate(deduped):
        if (
            0 < i < n - 1
            and exact_pts
            and not exact_pts[-1].is_interpolated
            and not pt.is_interpolated
            and abs(pt.value - exact_pts[-1].value) <= _TIME_EPS
        ):
            continue
        exact_pts.append(pt)

    if eps <= 0.0 or len(exact_pts) <= 2:
        return exact_pts

    # 2. Partition at every real non-zero hold jump; promote flat dv==0 holds only for partitioning
    m = len(exact_pts)
    run_starts: list[int] = [0]
    for i in range(m - 1):
        p_curr = exact_pts[i]
        p_next = exact_pts[i + 1]
        is_flat = abs(p_next.value - p_curr.value) <= _TIME_EPS
        if not p_curr.is_interpolated and not is_flat:
            run_starts.append(i + 1)

    keep_mask = [False] * m
    for r_idx, start_i in enumerate(run_starts):
        end_i = (run_starts[r_idx + 1] - 1) if (r_idx + 1 < len(run_starts)) else (m - 1)
        keep_mask[start_i] = True
        keep_mask[end_i] = True
        if end_i - start_i > 1:
            _rdp_vertical(
                exact_pts,
                start_i,
                end_i,
                unit=unit,
                value_scale=value_scale,
                eps=eps,
                keep_mask=keep_mask,
            )

    # Reconstruct surviving points: within each continuous run, outgoing interp is linear
    # (post-cleanup turns flat segments back to hold); at run boundaries, preserve hard hold.
    boundary_set = set(run_starts[1:])
    survived: list = []
    for idx, pt in enumerate(exact_pts):
        if keep_mask[idx]:
            survived.append(pt)

    k = len(survived)
    # Track which indices in `survived` start a new run after a hard hold jump
    survived_orig_indices = [idx for idx, keep in enumerate(keep_mask) if keep]
    cleaned: list = []
    for j in range(k):
        pt = survived[j]
        if j == k - 1:
            cleaned.append(replace(pt, is_interpolated=False) if pt.is_interpolated else pt)
            continue
        nxt = survived[j + 1]
        nxt_orig_idx = survived_orig_indices[j + 1]
        if nxt_orig_idx in boundary_set:
            # Hard non-zero hold boundary right before nxt
            out_interp = False
        elif abs(nxt.value - pt.value) <= _TIME_EPS or abs(nxt.time_beats - pt.time_beats) <= _TIME_EPS:
            out_interp = False
        else:
            out_interp = True
        cleaned.append(replace(pt, is_interpolated=out_interp) if pt.is_interpolated != out_interp else pt)

    # Collapse any redundant interior flat-hold points that may have been exposed
    # after turning flat linear segments into holds
    final_pts: list = []
    for j, pt in enumerate(cleaned):
        if (
            0 < j < k - 1
            and final_pts
            and not final_pts[-1].is_interpolated
            and not pt.is_interpolated
            and abs(pt.value - final_pts[-1].value) <= _TIME_EPS
        ):
            continue
        final_pts.append(pt)

    return final_pts


def simplify_envelope_points(
    points: Sequence[EnvelopePointPlan],
    *,
    unit: str = "normalized",
    value_scale: float | None = None,
    eps: float = DEFAULT_AUTOMATION_SIMPLIFY_EPS,
) -> tuple[EnvelopePointPlan, ...]:
    """Simplify outgoing-semantics `EnvelopePointPlan`s with hold-preserving vertical-error RDP."""
    return tuple(
        _simplify_point_sequence(
            points,
            unit=unit,
            value_scale=value_scale,
            eps=eps,
        )
    )


def simplify_mpe_points(
    points: Sequence[MpePointPlan],
    *,
    unit: str = "normalized",
    value_scale: float | None = None,
    eps: float = DEFAULT_AUTOMATION_SIMPLIFY_EPS,
) -> tuple[MpePointPlan, ...]:
    """Simplify outgoing-semantics `MpePointPlan`s with hold-preserving vertical-error RDP."""
    return tuple(
        _simplify_point_sequence(
            points,
            unit=unit,
            value_scale=value_scale,
            eps=eps,
        )
    )


def _mpe_point_value(raw_val: int, mode: str, bend_range_mpe: int, monophonic: bool) -> tuple[float, int, int]:
    bipolar_7 = int32_to_bipolar_7bit(raw_val)
    unipolar_7 = int32_to_unipolar_7bit(raw_val, monophonic=monophonic)
    if mode == "pitch_bend":
        val = max(-1.0, min(1.0, int(raw_val) / float(1 << 31))) * float(bend_range_mpe)
    else:
        val = unipolar_7 / 127.0
    return val, bipolar_7, unipolar_7


def slice_outgoing_mpe_window(
    full_points: Sequence[MpePoint],
    *,
    note_pos_ticks: int,
    note_dur_ticks: int,
    ppq: int,
    mode: str,
    bend_range_mpe: int,
    monophonic: bool,
    reversing_now: bool,
    simplify_eps: float = DEFAULT_AUTOMATION_SIMPLIFY_EPS,
) -> tuple[MpePointPlan, ...]:
    """Convert row `MpePoint`s to outgoing semantics, slice to `[note_pos, note_end]`, and simplify.

    Input `full_points` are sorted by `pos_ticks` before shifting incoming -> outgoing flags.
    Synthesized linear entry/exit boundaries derive `val`, `bipolar_7bit`, and `unipolar_7bit`
    from the interpolated `raw_val` via `_mpe_point_value` so all fields stay mutually consistent.
    Only points inside `[note_pos_ticks, note_end]` plus crossing linear ramps are included;
    a hold segment preceding `note_pos_ticks` with no interior points emits `()` (matching
    DAWproject per-note MPE semantics and `NoteRow::getMPEValues` note-on baseline).
    """
    if not full_points:
        return ()

    safe_ppq = max(1, int(ppq))
    note_end = note_pos_ticks + note_dur_ticks
    sorted_pts = sorted(full_points, key=lambda pt: pt.pos_ticks)
    out_flags = shift_incoming_to_outgoing_flags([pt.is_interpolated for pt in sorted_pts])

    # Precompute full row outgoing points
    full_outgoing: list[tuple[int, int, float, int, int, bool]] = []
    for pt, out_interp in zip(sorted_pts, out_flags):
        val, bip7, uni7 = _mpe_point_value(pt.value, mode, bend_range_mpe, monophonic)
        full_outgoing.append((pt.pos_ticks, pt.value, val, bip7, uni7, out_interp))

    # Build forward window W[0..m-1] over [note_pos_ticks, note_end]
    window_fwd: list[tuple[int, int, float, int, int, bool]] = [
        item for item in full_outgoing if note_pos_ticks <= item[0] <= note_end
    ]

    # Entry boundary synthesis if no point exactly at note_pos_ticks
    if not any(item[0] == note_pos_ticks for item in window_fwd):
        prev_idx = -1
        for idx, item in enumerate(full_outgoing):
            if item[0] < note_pos_ticks:
                prev_idx = idx
            else:
                break
        if prev_idx >= 0 and prev_idx + 1 < len(full_outgoing):
            p_prev = full_outgoing[prev_idx]
            p_next = full_outgoing[prev_idx + 1]
            dt_ticks = p_next[0] - p_prev[0]
            if p_prev[5] and dt_ticks > 0:
                alpha = (note_pos_ticks - p_prev[0]) / float(dt_ticks)
                entry_raw = int(round(p_prev[1] + alpha * (p_next[1] - p_prev[1])))
                entry_val, entry_bip7, entry_uni7 = _mpe_point_value(
                    entry_raw, mode, bend_range_mpe, monophonic
                )
                window_fwd.insert(
                    0,
                    (note_pos_ticks, entry_raw, entry_val, entry_bip7, entry_uni7, True),
                )

    if not window_fwd:
        return ()

    # Exit boundary synthesis if last point inside [note_pos_ticks, note_end) has outgoing linear crossing note_end
    if window_fwd[-1][0] < note_end and window_fwd[-1][5]:
        last_pos = window_fwd[-1][0]
        next_after = next((item for item in full_outgoing if item[0] > note_end), None)
        if next_after is not None and next_after[0] > last_pos:
            p_last = window_fwd[-1]
            dt_ticks = next_after[0] - p_last[0]
            alpha = (note_end - p_last[0]) / float(dt_ticks)
            exit_raw = int(round(p_last[1] + alpha * (next_after[1] - p_last[1])))
            exit_val, exit_bip7, exit_uni7 = _mpe_point_value(
                exit_raw, mode, bend_range_mpe, monophonic
            )
            window_fwd.append((note_end, exit_raw, exit_val, exit_bip7, exit_uni7, False))

    # Force final point of forward window to hold
    w_last = window_fwd[-1]
    if w_last[5]:
        window_fwd[-1] = (w_last[0], w_last[1], w_last[2], w_last[3], w_last[4], False)

    m = len(window_fwd)
    if reversing_now:
        ordered_items: list[tuple[int, int, float, int, int, bool]] = []
        for j in range(m):
            src = window_fwd[m - 1 - j]
            rel_ticks = max(0, min(note_dur_ticks, note_end - src[0]))
            out_interp = window_fwd[m - 2 - j][5] if j < m - 1 else False
            ordered_items.append((rel_ticks, src[1], src[2], src[3], src[4], out_interp))
    else:
        ordered_items = [
            (
                max(0, min(note_dur_ticks, item[0] - note_pos_ticks)),
                item[1],
                item[2],
                item[3],
                item[4],
                item[5],
            )
            for item in window_fwd
        ]

    mpe_plans = tuple(
        MpePointPlan(
            time_beats=float(rel_ticks) / float(safe_ppq),
            value=val,
            raw_value=raw_val,
            bipolar_7bit=bip7,
            unipolar_7bit=uni7,
            is_interpolated=out_interp,
        )
        for rel_ticks, raw_val, val, bip7, uni7, out_interp in ordered_items
    )
    unit = "semitones" if mode == "pitch_bend" else "normalized"
    return simplify_mpe_points(mpe_plans, unit=unit, eps=simplify_eps)


def _interpolate_point(
    p0: EnvelopePointPlan,
    p1: EnvelopePointPlan,
    target_local_t: float,
    out_time_beats: float,
    *,
    is_interpolated: bool,
) -> EnvelopePointPlan:
    dt = p1.time_beats - p0.time_beats
    if dt > _TIME_EPS:
        alpha = (target_local_t - p0.time_beats) / dt
        val = p0.value + alpha * (p1.value - p0.value)
        raw_val = int(round(p0.raw_value + alpha * (p1.raw_value - p0.raw_value)))
    else:
        val = p0.value
        raw_val = p0.raw_value
    return EnvelopePointPlan(
        time_beats=out_time_beats,
        value=val,
        raw_value=raw_val,
        is_interpolated=is_interpolated,
    )


def tile_clip_envelope_for_instance(
    points: Sequence[EnvelopePointPlan],
    *,
    inst_start_beats: float,
    inst_end_beats: float,
    clip_loop_length_beats: float,
    play_start_beats: float = 0.0,
) -> list[EnvelopePointPlan]:
    """Tile a clip's outgoing-semantics envelope across `[inst_start_beats, inst_end_beats)`.

    Handles `t[0] > 0` Deluge wrap-around from `P[-1]`, `play_start_beats > 0` phase offsets,
    multi-pass looping at `clip_loop_length_beats`, and exact mid-linear-segment truncation at
    `inst_end_beats`.
    """
    if not points or inst_end_beats <= inst_start_beats + _BOUNDARY_EPS:
        return []

    sorted_points = sorted(points, key=lambda pt: pt.time_beats)

    loop_len = float(clip_loop_length_beats)
    if loop_len <= _BOUNDARY_EPS:
        loop_len = max(1e-6, inst_end_beats - inst_start_beats)

    phase0 = math.fmod(max(0.0, float(play_start_beats)), loop_len)
    if phase0 < 0.0:
        phase0 += loop_len

    pts_out: list[EnvelopePointPlan] = []
    n = len(sorted_points)
    # Track the target endpoint (abs_target_t, target_pt) of the last emitted linear point
    last_linear_target: tuple[float, EnvelopePointPlan] | None = None

    # 1. Pass 0 entry anchor at inst_start_beats if no point lands directly at phase0
    has_exact_phase0 = any(abs(pt.time_beats - phase0) <= _BOUNDARY_EPS for pt in sorted_points)
    if not has_exact_phase0:
        if phase0 < sorted_points[0].time_beats - _BOUNDARY_EPS:
            # Per Deluge AutoParam::getValueAtPos: [0, t[0]) wraps from P[-1] with hold
            p_last = sorted_points[-1]
            pts_out.append(
                EnvelopePointPlan(
                    time_beats=inst_start_beats,
                    value=p_last.value,
                    raw_value=p_last.raw_value,
                    is_interpolated=False,
                )
            )
        else:
            prev_idx = 0
            for idx, pt in enumerate(sorted_points):
                if pt.time_beats < phase0 - _BOUNDARY_EPS:
                    prev_idx = idx
                else:
                    break
            p_prev = sorted_points[prev_idx]
            if p_prev.is_interpolated and prev_idx + 1 < n:
                p_next = sorted_points[prev_idx + 1]
                pts_out.append(
                    _interpolate_point(
                        p_prev,
                        p_next,
                        phase0,
                        inst_start_beats,
                        is_interpolated=True,
                    )
                )
                last_linear_target = (inst_start_beats + (p_next.time_beats - phase0), p_next)
            else:
                pts_out.append(
                    EnvelopePointPlan(
                        time_beats=inst_start_beats,
                        value=p_prev.value,
                        raw_value=p_prev.raw_value,
                        is_interpolated=False,
                    )
                )

    # 2. Tile loop passes k = 0, 1, 2, ...
    k = 0
    while True:
        pass_origin = inst_start_beats + k * loop_len - phase0
        if k > 0 and pass_origin >= inst_end_beats - _BOUNDARY_EPS:
            break
        if k == 0 and inst_start_beats >= inst_end_beats - _BOUNDARY_EPS:
            break

        for idx, pt in enumerate(sorted_points):
            if k == 0 and pt.time_beats < phase0 - _BOUNDARY_EPS:
                continue
            if k == 0 and abs(pt.time_beats - phase0) <= _BOUNDARY_EPS:
                abs_t = inst_start_beats
            else:
                abs_t = max(inst_start_beats, pass_origin + pt.time_beats)
            if abs_t >= inst_end_beats - _BOUNDARY_EPS:
                break
            pts_out.append(
                EnvelopePointPlan(
                    time_beats=abs_t,
                    value=pt.value,
                    raw_value=pt.raw_value,
                    is_interpolated=pt.is_interpolated,
                )
            )
            if pt.is_interpolated and idx + 1 < n:
                nxt = sorted_points[idx + 1]
                last_linear_target = (pass_origin + nxt.time_beats, nxt)
            else:
                last_linear_target = None

        k += 1

    # 3. End-of-instance truncation when last emitted point is linear
    if pts_out and pts_out[-1].is_interpolated:
        last_pt = pts_out[-1]
        if last_linear_target is not None and last_linear_target[0] > inst_end_beats - _BOUNDARY_EPS:
            target_abs_t, target_pt = last_linear_target
            dt = target_abs_t - last_pt.time_beats
            if dt > _TIME_EPS:
                alpha = (inst_end_beats - last_pt.time_beats) / dt
                trunc_val = last_pt.value + alpha * (target_pt.value - last_pt.value)
                trunc_raw = int(round(last_pt.raw_value + alpha * (target_pt.raw_value - last_pt.raw_value)))
                pts_out.append(
                    EnvelopePointPlan(
                        time_beats=inst_end_beats,
                        value=trunc_val,
                        raw_value=trunc_raw,
                        is_interpolated=False,
                    )
                )
            else:
                pts_out[-1] = replace(last_pt, is_interpolated=False)
        else:
            pts_out[-1] = replace(last_pt, is_interpolated=False)

    return pts_out
