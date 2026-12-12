"""WS2.1 & WS2.2: Tick-to-beat conversion, row direction/period math, and iterance unrolling."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import replace
from fractions import Fraction
import math

from deluge2daw.deluge.hex_unpack import NUM_PROBABILITY_VALUES
from deluge2daw.deluge.ir import (
    ExpressionData,
    FillMode,
    InstrumentClip,
    IteranceSpec,
    NoteEvent,
    NoteRow,
    ParamCurve,
)
from deluge2daw.semantics.curves import (
    DEFAULT_AUTOMATION_SIMPLIFY_EPS,
    native_param_value_scale,
    shift_incoming_to_outgoing_flags,
    simplify_envelope_points,
    slice_outgoing_mpe_window,
)
from deluge2daw.semantics.ir_plan import (
    ConversionNotice,
    EnvelopePlan,
    EnvelopePointPlan,
    MpePointPlan,
    NoteClipPlan,
    NotePlan,
)

MAX_UNROLL_BARS_DEFAULT = 64  # 256 beats in 4/4


def ticks_to_fraction_beats(ticks: int, ppq: int = 96) -> Fraction:
    """Convert Deluge ticks to exact rational beats (`ticks / ppq`)."""
    return Fraction(int(ticks), max(1, int(ppq)))


def ticks_to_beats(ticks: int, ppq: int = 96) -> float:
    """Convert Deluge ticks to floating-point quarter-note beats (`ticks / ppq`)."""
    return float(ticks_to_fraction_beats(ticks, ppq))


def deluge_int32_to_knob_pos(value: int, is_pulse_width_or_thresh: bool = False) -> int:
    """Port of Deluge `paramValueToKnobPos` (`param_collection.cpp:55-60`, `param_set.cpp:438,538`)."""
    v = int(value)
    if is_pulse_width_or_thresh:
        knob = (v >> 24) - 64
    else:
        knob = (v + (1 << 24)) >> 25
    return max(-64, min(64, knob))


def deluge_volume_to_linear(value: int) -> float:
    """Convert a Deluge signed 32-bit volume param to `[0.0, 1.0]` linear gain."""
    knob = deluge_int32_to_knob_pos(value)
    return max(0.0, min(1.0, (knob + 64) / 128.0))


def deluge_pan_to_norm(value: int) -> float:
    """Convert a Deluge signed 32-bit pan param (`0` = center) to `[-1.0, 1.0]`."""
    knob = deluge_int32_to_knob_pos(value)
    return max(-1.0, min(1.0, knob / 64.0))


def deluge_freq_to_hz(value: int) -> float:
    """Convert a Deluge signed 32-bit frequency param to `[20.0, 20000.0]` Hz."""
    knob = deluge_int32_to_knob_pos(value)
    norm = (knob + 64) / 128.0
    return max(20.0, min(20000.0, 20.0 * (1000.0 ** norm)))


def deluge_eq_gain_to_db(value: int) -> float:
    """Convert a Deluge signed 32-bit EQ gain (`bass`/`treble`, `0` = 0 dB) to `[-24.0, 24.0]` dB."""
    knob = deluge_int32_to_knob_pos(value)
    return max(-24.0, min(24.0, (knob / 64.0) * 24.0))


def deluge_resonance_to_q(value: int) -> float:
    """Convert a Deluge signed 32-bit filter resonance param to `[0.1, 20.0]` Q."""
    knob = deluge_int32_to_knob_pos(value)
    norm = (knob + 64) / 128.0
    return max(0.1, min(20.0, 0.1 + norm * 19.9))


def deluge_comp_threshold_to_db(value: int) -> float:
    """Convert a Deluge compressor threshold param to `[-60.0, 0.0]` dB."""
    if value == 0:
        return -18.0
    knob = deluge_int32_to_knob_pos(value, is_pulse_width_or_thresh=True)
    norm = (knob + 64) / 128.0
    return max(-60.0, min(0.0, -60.0 + norm * 60.0))


def deluge_audio_clip_attack_to_sec(attack: int) -> float:
    """Convert Deluge `AudioClip::attack` (`int32`) to fade-in duration in seconds.

    Matches `AudioOutput::renderGlobalEffectableForClip` (`audio_output.cpp:149-154`):
      - `attack <= -2147483648` -> `0.0` (skips attack stage, `directlyToDecay = true`)
      - otherwise `rate = 4096 * 2^(-(attack / 4) / 2^26)` and envelope completes at `pos = 8388608`
        samples (`kSampleRate = 44100`), giving `8388608 / (rate * 44100)` seconds (~0.86 ms at the
        default pre-margin anti-click value `-1546188233`, ~46.4 ms at `0`, ~11.89 s at `2147483647`).
    """
    raw = int(attack)
    if raw <= -2147483648:
        return 0.0
    raw = min(raw, 2147483647)
    # C++ signed integer division truncates toward zero: -(raw / 4)
    adj = -(raw // 4) if raw >= 0 else ((-raw) // 4)
    rate = 4096.0 * (2.0 ** (adj / float(1 << 26)))
    return 8388608.0 / (rate * 44100.0)


def deluge_comp_attack_to_sec(value: int) -> float:
    """Convert a Deluge compressor attack param to `[0.0001, 0.5]` seconds."""
    if value == 0:
        return 0.01
    knob = deluge_int32_to_knob_pos(value)
    norm = (knob + 64) / 128.0
    return max(0.0001, min(0.5, 0.0001 + norm * (0.5 - 0.0001)))


def deluge_comp_release_to_sec(value: int) -> float:
    """Convert a Deluge compressor release param to `[0.01, 2.0]` seconds."""
    if value == 0:
        return 0.1
    knob = deluge_int32_to_knob_pos(value)
    norm = (knob + 64) / 128.0
    return max(0.01, min(2.0, 0.01 + norm * (2.0 - 0.01)))


def deluge_comp_ratio(value: int) -> float:
    """Convert a Deluge compressor ratio param to `[1.0, 20.0]`."""
    if value == 0:
        return 4.0
    knob = deluge_int32_to_knob_pos(value)
    norm = (knob + 64) / 128.0
    return max(1.0, min(20.0, 1.0 + norm * 19.0))


def deluge_pitch_to_semitones(value: int) -> float:
    """Convert a Deluge bipolar signed 32-bit pitch param to `[-12.0, 12.0]` semitones."""
    knob = deluge_int32_to_knob_pos(value)
    return max(-12.0, min(12.0, (knob / 64.0) * 12.0))


def scale_deluge_param_value(param_name: str, raw_value: int) -> tuple[str, str, str, float] | None:
    """Map a Deluge `<paramManager>` param name and `int32` value to `(canonical_name, target_kind, unit, scaled_value)`."""
    if param_name in ("volume", "volumePostFX", "volumePostReverbSend"):
        return ("volume", "param", "linear", deluge_volume_to_linear(raw_value))
    if param_name == "pan":
        pan_01 = max(0.0, min(1.0, (deluge_pan_to_norm(raw_value) + 1.0) * 0.5))
        return ("pan", "param", "normalized", pan_01)
    if param_name == "bass":
        return ("bass", "param", "decibel", deluge_eq_gain_to_db(raw_value))
    if param_name in ("bassFrequency", "bassFreq"):
        return ("bassFrequency", "param", "hertz", deluge_freq_to_hz(raw_value))
    if param_name == "treble":
        return ("treble", "param", "decibel", deluge_eq_gain_to_db(raw_value))
    if param_name in ("trebleFrequency", "trebleFreq"):
        return ("trebleFrequency", "param", "hertz", deluge_freq_to_hz(raw_value))
    if param_name == "lpfFrequency":
        return ("lpfFrequency", "param", "hertz", deluge_freq_to_hz(raw_value))
    if param_name == "lpfResonance":
        return ("lpfResonance", "param", "linear", deluge_resonance_to_q(raw_value))
    if param_name == "hpfFrequency":
        return ("hpfFrequency", "param", "hertz", deluge_freq_to_hz(raw_value))
    if param_name == "hpfResonance":
        return ("hpfResonance", "param", "linear", deluge_resonance_to_q(raw_value))
    if param_name == "reverbAmount":
        return ("reverbAmount", "param", "linear", deluge_volume_to_linear(raw_value))
    if param_name in ("delayFeedback", "delayRate"):
        return ("delayFeedback", "param", "linear", deluge_volume_to_linear(raw_value))
    if param_name in ("compressorThreshold", "sidechainCompressorVolume"):
        return ("compressorThreshold", "param", "decibel", deluge_comp_threshold_to_db(raw_value))
    if param_name in ("pitch", "transpose"):
        return ("transpose", "transpose", "semitones", deluge_pitch_to_semitones(raw_value))
    return None


def lcm_ints(values: Iterable[int]) -> int:
    """Compute the Least Common Multiple of positive integers (returns 1 when empty)."""
    result = 1
    for v in values:
        iv = int(v)
        if iv > 0:
            result = math.lcm(result, iv)
    return result


def lcm_fractions(values: Iterable[Fraction | int | float]) -> Fraction:
    """Compute the exact Least Common Multiple of positive rational numbers."""
    fracs = [Fraction(v).limit_denominator(1_000_000) for v in values if v > 0]
    if not fracs:
        return Fraction(1, 1)
    num_lcm = lcm_ints(f.numerator for f in fracs)
    den_gcd = 0
    for f in fracs:
        den_gcd = math.gcd(den_gcd, f.denominator)
    return Fraction(num_lcm, max(1, den_gcd))


def resolve_row_direction(
    row_direction: str | None,
    clip_direction: str | None = "forward",
    independent_play_direction: bool | None = None,
) -> str:
    """Resolve the effective sequence direction of a `<noteRow>`.

    Handles `forward`, `reverse`, `pingpong`, and parent-inheriting modes (`obey_parent`, `none`).
    When `independent_play_direction` is explicitly `False`, the clip's direction is used.
    """
    norm_clip = (clip_direction or "forward").strip().lower()
    if norm_clip not in ("forward", "reverse", "pingpong"):
        norm_clip = "forward"

    if independent_play_direction is False:
        return norm_clip

    norm_row = (row_direction or "obey_parent").strip().lower()
    if norm_row in ("obey_parent", "none", ""):
        return norm_clip
    if norm_row in ("forward", "reverse", "pingpong"):
        return norm_row
    return norm_clip


def is_pass_reversed(effective_direction: str, repeat_pass: int) -> bool:
    """Return True when pass `repeat_pass` (0-based) plays in reverse.

    Per firmware (`clip.cpp:261,286`, `note_row.cpp:2871,4113`):
    `reversingNow = (dir == REVERSE) || (dir == PINGPONG && (repeat_pass & 1))`.
    """
    if effective_direction == "reverse":
        return True
    if effective_direction == "pingpong":
        return (repeat_pass & 1) == 1
    return False


def effective_row_period_ticks(
    row_length_ticks: int,
    effective_direction: str,
    iterance_divisors: Iterable[int] = (),
) -> int:
    """Compute the full periodic cycle length in ticks for a single `<noteRow>`.

    - Forward / Reverse directional period = `L`.
    - Pingpong directional period = `2 * L` (forward pass + reverse pass).
    - Periodic iterance (`1 <= divisor <= 8`) repeats every `divisor` one-way passes of length `L`,
      so the combined row period is `lcm(directional_period, L * lcm(divisors))`.
    """
    base_len = max(1, int(row_length_ticks))
    dir_period = (2 * base_len) if effective_direction == "pingpong" else base_len
    iter_lcm = lcm_ints(d for d in iterance_divisors if 1 <= int(d) <= 8)
    return math.lcm(dir_period, base_len * iter_lcm)


def effective_row_period_beats(
    row_length_beats: float | Fraction,
    effective_direction: str,
    iterance_divisors: Iterable[int] = (),
) -> float:
    """Compute the full periodic cycle length in beats for a single `<noteRow>`."""
    base_frac = Fraction(row_length_beats).limit_denominator(1_000_000)
    if base_frac <= 0:
        base_frac = Fraction(1, 1)
    dir_period = (2 * base_frac) if effective_direction == "pingpong" else base_frac
    iter_lcm = lcm_ints(d for d in iterance_divisors if 1 <= int(d) <= 8)
    return float(lcm_fractions((dir_period, base_frac * iter_lcm)))


def iterance_passes_check(
    iterance: IteranceSpec,
    repeat_pass: int,
    ending: bool = False,
) -> bool:
    """Port of `Iterance::passesCheck(int32_t repeatCount, bool ending)` (`iterance.h:46-57`)."""
    return iterance.passes_check(repeat_pass, ending=ending)


def iterance_effective_probability(iterance: IteranceSpec) -> float:
    """Convert periodic iterance (`1 <= divisor <= 8`) to effective probability `popcount(mask) / divisor`."""
    if 1 <= iterance.divisor <= 8:
        mask = iterance.step_bits & ((1 << iterance.divisor) - 1)
        return mask.bit_count() / float(iterance.divisor)
    return 1.0


def transform_note_position_in_pass(
    pos_ticks: int,
    length_ticks: int,
    row_length_ticks: int,
    reversing_now: bool,
) -> tuple[int, int]:
    """Compute `(local_pos_ticks, local_length_ticks)` inside a single pass of `row_length_ticks`.

    When `reversing_now` is True (`note_row.cpp:2883,4201`), a note at `[pos, pos + dur)`
    is mirrored within `[0, L)` to `local_pos = L - pos - dur`.
    """
    row_len = max(1, int(row_length_ticks))
    clamped_pos = max(0, min(int(pos_ticks), row_len - 1))
    clamped_dur = max(1, min(int(length_ticks), row_len - clamped_pos))
    if not reversing_now:
        return clamped_pos, clamped_dur
    rev_pos = row_len - clamped_pos - clamped_dur
    return max(0, rev_pos), clamped_dur


def int32_to_pitch_bend_semitones(value: int, bend_range: float | int) -> float:
    """Convert a signed 32-bit Deluge pitch-bend value directly to semitones without 7-bit quantization."""
    return max(-1.0, min(1.0, int(value) / float(1 << 31))) * float(bend_range)


def _extract_note_mpe_points(
    expr_data: ExpressionData | None,
    note_pos_ticks: int,
    note_dur_ticks: int,
    ppq: int,
    bend_range_mpe: int,
    reversing_now: bool,
    *,
    simplify_eps: float = DEFAULT_AUTOMATION_SIMPLIFY_EPS,
) -> tuple[tuple[MpePointPlan, ...], tuple[MpePointPlan, ...], tuple[MpePointPlan, ...]]:
    """Extract per-note MPE curves (`pitchBend`, `yExpression` -> timbre, `pressure`) relative to note start."""
    if expr_data is None:
        return (), (), ()

    pb = slice_outgoing_mpe_window(
        expr_data.pitch_bend_points,
        note_pos_ticks=note_pos_ticks,
        note_dur_ticks=note_dur_ticks,
        ppq=ppq,
        mode="pitch_bend",
        bend_range_mpe=bend_range_mpe,
        monophonic=False,
        reversing_now=reversing_now,
        simplify_eps=simplify_eps,
    )
    timbre = slice_outgoing_mpe_window(
        expr_data.y_expression_points,
        note_pos_ticks=note_pos_ticks,
        note_dur_ticks=note_dur_ticks,
        ppq=ppq,
        mode="timbre",
        bend_range_mpe=bend_range_mpe,
        monophonic=False,
        reversing_now=reversing_now,
        simplify_eps=simplify_eps,
    )
    pressure = slice_outgoing_mpe_window(
        expr_data.pressure_points,
        note_pos_ticks=note_pos_ticks,
        note_dur_ticks=note_dur_ticks,
        ppq=ppq,
        mode="pressure",
        bend_range_mpe=bend_range_mpe,
        monophonic=True,
        reversing_now=reversing_now,
        simplify_eps=simplify_eps,
    )
    return pb, timbre, pressure


def build_param_curve_envelopes(
    param_source: Mapping[str, ParamCurve],
    ppq: int,
    *,
    simplify_eps: float = DEFAULT_AUTOMATION_SIMPLIFY_EPS,
) -> tuple[EnvelopePlan, ...]:
    """Convert automated `ParamCurve`s on a clip into `EnvelopePlan`s."""
    envelopes: list[EnvelopePlan] = []
    seen_mapped_targets: set[str] = set()
    for pname, curve in param_source.items():
        if not curve.is_automated:
            continue
        mapped = scale_deluge_param_value(pname, curve.current_value)
        out_flags = shift_incoming_to_outgoing_flags([pt.is_interpolated for pt in curve.points])
        if mapped is not None:
            canon_name, target_kind, unit, _ = mapped
            if canon_name in seen_mapped_targets:
                continue
            seen_mapped_targets.add(canon_name)
            raw_pts = tuple(
                EnvelopePointPlan(
                    time_beats=ticks_to_beats(pt.pos_ticks, ppq),
                    value=pt_mapped[3] if (pt_mapped := scale_deluge_param_value(pname, pt.value)) is not None else 0.0,
                    raw_value=pt.value,
                    is_interpolated=out_interp,
                )
                for pt, out_interp in zip(curve.points, out_flags)
            )
            pts = simplify_envelope_points(
                raw_pts,
                unit=unit,
                value_scale=native_param_value_scale(canon_name, unit),
                eps=simplify_eps,
            )
            envelopes.append(
                EnvelopePlan(
                    param_name=canon_name,
                    target_kind=target_kind,
                    unit=unit,
                    points=pts,
                )
            )
        else:
            pts = tuple(
                EnvelopePointPlan(
                    time_beats=ticks_to_beats(pt.pos_ticks, ppq),
                    value=(pt.value / float(1 << 31) + 1.0) * 0.5,
                    raw_value=pt.value,
                    is_interpolated=out_interp,
                )
                for pt, out_interp in zip(curve.points, out_flags)
            )
            envelopes.append(
                EnvelopePlan(
                    param_name=pname,
                    target_kind="unmapped_param",
                    unit="normalized",
                    points=pts,
                )
            )
    return tuple(envelopes)


def _build_clip_expression_envelopes(
    clip: InstrumentClip,
    ppq: int,
    *,
    simplify_eps: float = DEFAULT_AUTOMATION_SIMPLIFY_EPS,
) -> tuple[EnvelopePlan, ...]:
    """Convert clip-level monophonic `<expressionData>` and automated clip params into `EnvelopePlan`s."""
    envelopes: list[EnvelopePlan] = []
    expr = clip.expression_data
    if expr is not None:
        if expr.pitch_bend_points:
            out_flags = shift_incoming_to_outgoing_flags([pt.is_interpolated for pt in expr.pitch_bend_points])
            raw_pts = tuple(
                EnvelopePointPlan(
                    time_beats=ticks_to_beats(pt.pos_ticks, ppq),
                    value=int32_to_pitch_bend_semitones(pt.value, clip.bend_range),
                    raw_value=pt.value,
                    is_interpolated=out_interp,
                )
                for pt, out_interp in zip(expr.pitch_bend_points, out_flags)
            )
            envelopes.append(
                EnvelopePlan(
                    param_name="pitchBend",
                    target_kind="pitch_bend",
                    unit="semitones",
                    points=simplify_envelope_points(raw_pts, unit="semitones", eps=simplify_eps),
                )
            )
        if expr.y_expression_points:
            # Firmware sends clip-level monophonic yExpression as CC1 Mod Wheel (midi_instrument.cpp:298-308)
            out_flags = shift_incoming_to_outgoing_flags([pt.is_interpolated for pt in expr.y_expression_points])
            raw_pts = tuple(
                EnvelopePointPlan(
                    time_beats=ticks_to_beats(pt.pos_ticks, ppq),
                    value=pt.unipolar_7bit / 127.0,
                    raw_value=pt.value,
                    is_interpolated=out_interp,
                )
                for pt, out_interp in zip(expr.y_expression_points, out_flags)
            )
            envelopes.append(
                EnvelopePlan(
                    param_name="yExpression",
                    target_kind="cc1",
                    unit="normalized",
                    points=simplify_envelope_points(raw_pts, unit="normalized", eps=simplify_eps),
                    controller=1,
                )
            )
        if expr.pressure_points:
            out_flags = shift_incoming_to_outgoing_flags([pt.is_interpolated for pt in expr.pressure_points])
            raw_pts = tuple(
                EnvelopePointPlan(
                    time_beats=ticks_to_beats(pt.pos_ticks, ppq),
                    value=pt.unipolar_7bit / 127.0,
                    raw_value=pt.value,
                    is_interpolated=out_interp,
                )
                for pt, out_interp in zip(expr.pressure_points, out_flags)
            )
            envelopes.append(
                EnvelopePlan(
                    param_name="pressure",
                    target_kind="channel_pressure",
                    unit="normalized",
                    points=simplify_envelope_points(raw_pts, unit="normalized", eps=simplify_eps),
                )
            )

    param_source = clip.sound_params or clip.kit_params or clip.params
    envelopes.extend(build_param_curve_envelopes(param_source, ppq, simplify_eps=simplify_eps))
    return tuple(envelopes)


def _get_row_length_ticks(row: NoteRow, clip_length_ticks: int) -> int:
    """Return a row's independent loop length in ticks, falling back to `clip_length_ticks`."""
    row_len = row.loop_length
    if row_len is None or row_len <= 0:
        return max(1, clip_length_ticks)
    return int(row_len)


def _build_note_plan(
    note: NoteEvent,
    pitch: int,
    start_beats: float,
    duration_beats: float,
    effective_prob: float,
    drum_index: int | None,
    row_index: int,
    row_muted: bool,
    pb_pts: tuple[MpePointPlan, ...],
    timbre_pts: tuple[MpePointPlan, ...],
    pressure_pts: tuple[MpePointPlan, ...],
) -> NotePlan:
    is_fill = note.fill == int(FillMode.FILL)
    is_not_fill = note.fill == int(FillMode.NOT_FILL)
    is_enabled = (not row_muted) and (not is_fill)
    return NotePlan(
        pitch=pitch,
        start_beats=start_beats,
        duration_beats=duration_beats,
        velocity=note.velocity,
        lift=note.lift,
        probability=max(0.0, min(1.0, effective_prob)),
        prob_prev_linked=note.prob_prev_linked,
        fill_mode=note.fill,
        is_fill=is_fill,
        is_not_fill=is_not_fill,
        is_enabled=is_enabled,
        iterance=note.iterance,
        drum_index=drum_index,
        row_index=row_index,
        channel=0,
        pitch_bend_points=pb_pts,
        timbre_points=timbre_pts,
        pressure_points=pressure_pts,
    )


def kit_drum_to_midi_key(drum_index: int) -> int | None:
    """Map a 0-based kit `drum_index` (`0..91`) to a valid MIDI key `36..127`, or `None` if out of range."""
    if 0 <= drum_index <= 91:
        return 36 + drum_index
    return None


def unroll_instrument_clip(
    clip: InstrumentClip,
    ppq: int = 96,
    track_id: str = "t0",
    clip_id: str | None = None,
    colour_hex: str = "#808080",
    is_kit: bool | None = None,
    max_unroll_bars: int = MAX_UNROLL_BARS_DEFAULT,
    arrangement_length_ticks: int | None = None,
    *,
    simplify_eps: float = DEFAULT_AUTOMATION_SIMPLIFY_EPS,
) -> tuple[NoteClipPlan, tuple[ConversionNotice, ...]]:
    """Unroll an `InstrumentClip` into a `NoteClipPlan` (in beats) plus any conversion notices.

    Handles:
      - Per-`<noteRow>` independent loop lengths (`row.length_ticks` or `clip.length_ticks`).
      - `sequenceDirection` (`forward`, `reverse`, `pingpong`, `obey_parent`, `none`).
      - Pingpong effective period `2 * row_length` and repeat-count increment on every one-way pass.
      - Iterance unrolling (`divisor` 1..8, 8-bit `step_bits`) across LCM of row periods and divisors,
        capped at `max_unroll_bars` (default 64 bars = 256 beats in 4/4). Above the cap, keeps
        `clip.length` and converts periodic iterance to effective probability `popcount(mask) / divisor`.
      - `FIRST` iterance pre-loop prelude (`play_start = 0.0`, `loop_start = L`, `loop_end = 2 * L`,
        placing `FIRST` notes + looping notes in `[0, L)` and shifting looping notes into `[L, 2*L)`).
      - `LAST` iterance: omitted in open-ended session clips with a notice; resolved on fixed-length
        arrangement instances (`arrangement_length_ticks`) into the final pass `[(K-1)*L, K*L)`.
    """
    notices: list[ConversionNotice] = []
    for_kit = is_kit if is_kit is not None else (clip.target_output_type == "kit")
    resolved_clip_id = clip_id or (
        f"arr_clip_{clip.clip_index}" if clip.is_arrangement_only else f"clip_{clip.clip_index}"
    )
    clip_len_ticks = max(1, clip.length_ticks)
    base_len_beats = ticks_to_beats(clip_len_ticks, ppq)

    # Filter and classify valid NoteRows
    active_rows: list[tuple[NoteRow, int, int | None, int, str, float]] = []
    for row in clip.note_rows:
        if for_kit:
            raw_di = row.raw_drum_index if row.raw_drum_index is not None else row.drum_index
            pitch_opt = (
                kit_drum_to_midi_key(row.drum_index)
                if (row.drum_index is not None and row.drum_index != 65535)
                else None
            )
            if pitch_opt is None:
                notices.append(
                    ConversionNotice(
                        code="UNASSIGNED_DRUM_INDEX",
                        message=(
                            f"Clip {clip.name!r} noteRow[{row.row_index}] has unassigned/out-of-range "
                            f"drumIndex={raw_di}; skipping row"
                        ),
                        level="warning",
                        context=f"{clip.name}:row[{row.row_index}]",
                    )
                )
                continue
            pitch = pitch_opt
            drum_idx: int | None = row.drum_index
        else:
            if row.y is None:
                continue
            pitch = max(0, min(127, row.y))
            drum_idx = None

        row_len_ticks = _get_row_length_ticks(row, clip_len_ticks)
        eff_dir = resolve_row_direction(row.sequence_direction, clip.sequence_direction)
        divisors = [n.iterance.divisor for n in row.notes if 1 <= n.iterance.divisor <= 8]
        row_period_beats = effective_row_period_beats(
            ticks_to_fraction_beats(row_len_ticks, ppq),
            eff_dir,
            divisors,
        )
        active_rows.append((row, pitch, drum_idx, row_len_ticks, eff_dir, row_period_beats))

    rows_with_notes = [entry for entry in active_rows if len(entry[0].notes) > 0]
    if rows_with_notes:
        unrolled_beats_frac = lcm_fractions(entry[5] for entry in rows_with_notes)
        unrolled_ticks = max(1, int(round(float(unrolled_beats_frac * ppq))))
    else:
        unrolled_ticks = clip_len_ticks

    max_unroll_ticks = max(1, int(max_unroll_bars) * 4 * ppq)
    was_capped = False
    if arrangement_length_ticks is None and unrolled_ticks > max_unroll_ticks:
        was_capped = True
        unrolled_beats_attempted = ticks_to_beats(unrolled_ticks, ppq)
        unrolled_ticks = clip_len_ticks
        notices.append(
            ConversionNotice(
                code="UNROLL_CAP_EXCEEDED",
                message=(
                    f"Clip {clip.name!r} unrolled loop length ({unrolled_beats_attempted:.2f} beats) "
                    f"exceeds max_unroll_bars={max_unroll_bars} ({max_unroll_bars * 4} beats); "
                    f"keeping clip.length ({base_len_beats:.2f} beats) and converting iterance to probability"
                ),
                level="warning",
                context=clip.name,
            )
        )

    has_first = any(
        n.iterance.is_first for row, _, _, _, _, _ in rows_with_notes for n in row.notes
    )
    has_last = any(
        n.iterance.is_last for row, _, _, _, _, _ in rows_with_notes for n in row.notes
    )

    envelopes = _build_clip_expression_envelopes(clip, ppq, simplify_eps=simplify_eps)

    # Fixed-length Arrangement Instance unrolling (resolves LAST iterance into [(K-1)*L, K*L))
    if arrangement_length_ticks is not None:
        arr_ticks = max(1, int(arrangement_length_ticks))
        arr_beats = ticks_to_beats(arr_ticks, ppq)
        arr_notes: list[NotePlan] = []
        arr_fill_notes: list[NotePlan] = []

        for row, pitch, drum_idx, row_len_ticks, eff_dir, _ in rows_with_notes:
            num_passes = max(1, (arr_ticks + row_len_ticks - 1) // row_len_ticks)
            for r in range(num_passes):
                pass_offset_ticks = r * row_len_ticks
                reversing_now = is_pass_reversed(eff_dir, r)
                is_final_pass = r == (num_passes - 1)

                for note in row.notes:
                    if note.pos_ticks < 0 or note.pos_ticks >= row_len_ticks:
                        continue
                    local_pos, local_dur = transform_note_position_in_pass(
                        note.pos_ticks, note.length_ticks, row_len_ticks, reversing_now
                    )
                    if note.iterance.is_last:
                        # Final pass [(K-1)*L, K*L); if fractional instance cuts before local_pos, use K-2
                        last_pass_idx = (
                            (num_passes - 1)
                            if (
                                (num_passes - 1) * row_len_ticks + local_pos < arr_ticks
                                or num_passes == 1
                            )
                            else (num_passes - 2)
                        )
                        if r != last_pass_idx:
                            continue
                    else:
                        if not iterance_passes_check(note.iterance, r, ending=is_final_pass):
                            continue

                    abs_start_ticks = pass_offset_ticks + local_pos
                    if abs_start_ticks >= arr_ticks:
                        continue
                    clamped_dur_ticks = max(1, min(local_dur, arr_ticks - abs_start_ticks))
                    eff_prob = note.probability / float(NUM_PROBABILITY_VALUES)
                    pb_pts, timbre_pts, pr_pts = _extract_note_mpe_points(
                        row.expression_data,
                        note.pos_ticks,
                        note.length_ticks,
                        ppq,
                        clip.bend_range_mpe,
                        reversing_now,
                        simplify_eps=simplify_eps,
                    )
                    nplan = _build_note_plan(
                        note=note,
                        pitch=pitch,
                        start_beats=ticks_to_beats(abs_start_ticks, ppq),
                        duration_beats=ticks_to_beats(clamped_dur_ticks, ppq),
                        effective_prob=eff_prob,
                        drum_index=drum_idx,
                        row_index=row.row_index,
                        row_muted=row.muted,
                        pb_pts=pb_pts,
                        timbre_pts=timbre_pts,
                        pressure_pts=pr_pts,
                    )
                    if nplan.is_fill:
                        arr_fill_notes.append(nplan)
                    else:
                        arr_notes.append(nplan)

        arr_notes.sort(key=lambda n: (n.start_beats, n.pitch, n.row_index))
        arr_fill_notes.sort(key=lambda n: (n.start_beats, n.pitch, n.row_index))

        return (
            NoteClipPlan(
                clip_id=resolved_clip_id,
                name=clip.name or f"Clip {clip.clip_index}",
                track_id=track_id,
                output_index=clip.output_index if clip.output_index is not None else 0,
                source_clip_index=clip.clip_index,
                is_arrangement_only=clip.is_arrangement_only,
                section_index=clip.section,
                colour_hex=colour_hex,
                colour_offset=clip.colour_offset,
                base_length_beats=base_len_beats,
                play_start_beats=0.0,
                loop_start_beats=0.0,
                loop_end_beats=arr_beats,
                loop_length_beats=arr_beats,
                duration_beats=arr_beats,
                has_first_prelude=False,
                had_last_iterance=has_last,
                was_capped=False,
                is_solo=clip.is_soloing,
                is_playing=clip.is_playing,
                enable=True,
                launch_style=clip.launch_style,
                notes=tuple(arr_notes),
                fill_notes=tuple(arr_fill_notes),
                envelopes=envelopes,
                bend_range=clip.bend_range,
                bend_range_mpe=clip.bend_range_mpe,
            ),
            tuple(notices),
        )

    # Open-ended Session Clip unrolling
    if has_last:
        notices.append(
            ConversionNotice(
                code="ITERANCE_LAST_OMITTED_IN_SESSION",
                message=(
                    f"Clip {clip.name!r} contains LAST iterance notes which cannot be "
                    f"represented in an open-ended Session clip and were omitted"
                ),
                level="warning",
                context=clip.name,
            )
        )

    looping_notes: list[NotePlan] = []
    first_only_notes: list[NotePlan] = []
    fill_notes: list[NotePlan] = []
    last_template_notes: list[NotePlan] = []

    for row, pitch, drum_idx, row_len_ticks, eff_dir, _ in rows_with_notes:
        num_passes = max(1, (unrolled_ticks + row_len_ticks - 1) // row_len_ticks)
        for r in range(num_passes):
            pass_offset_ticks = r * row_len_ticks
            reversing_now = is_pass_reversed(eff_dir, r)

            for note in row.notes:
                if note.pos_ticks < 0 or note.pos_ticks >= row_len_ticks:
                    continue

                local_pos, local_dur = transform_note_position_in_pass(
                    note.pos_ticks, note.length_ticks, row_len_ticks, reversing_now
                )
                abs_start_ticks = pass_offset_ticks + local_pos
                if abs_start_ticks >= unrolled_ticks:
                    continue
                clamped_dur_ticks = max(1, min(local_dur, unrolled_ticks - abs_start_ticks))

                pb_pts, timbre_pts, pr_pts = _extract_note_mpe_points(
                    row.expression_data,
                    note.pos_ticks,
                    note.length_ticks,
                    ppq,
                    clip.bend_range_mpe,
                    reversing_now,
                    simplify_eps=simplify_eps,
                )

                if note.iterance.is_last:
                    if r == 0:
                        last_template_notes.append(
                            _build_note_plan(
                                note=note,
                                pitch=pitch,
                                start_beats=ticks_to_beats(local_pos, ppq),
                                duration_beats=ticks_to_beats(clamped_dur_ticks, ppq),
                                effective_prob=note.probability / float(NUM_PROBABILITY_VALUES),
                                drum_index=drum_idx,
                                row_index=row.row_index,
                                row_muted=row.muted,
                                pb_pts=pb_pts,
                                timbre_pts=timbre_pts,
                                pressure_pts=pr_pts,
                            )
                        )
                    continue

                if note.iterance.is_first:
                    if r == 0:
                        nplan = _build_note_plan(
                            note=note,
                            pitch=pitch,
                            start_beats=ticks_to_beats(abs_start_ticks, ppq),
                            duration_beats=ticks_to_beats(clamped_dur_ticks, ppq),
                            effective_prob=note.probability / float(NUM_PROBABILITY_VALUES),
                            drum_index=drum_idx,
                            row_index=row.row_index,
                            row_muted=row.muted,
                            pb_pts=pb_pts,
                            timbre_pts=timbre_pts,
                            pressure_pts=pr_pts,
                        )
                        if nplan.is_fill:
                            fill_notes.append(nplan)
                        else:
                            first_only_notes.append(nplan)
                    continue

                # Normal (OFF) or periodic iterance (1 <= divisor <= 8)
                base_prob = note.probability / float(NUM_PROBABILITY_VALUES)
                if was_capped and 1 <= note.iterance.divisor <= 8:
                    eff_prob = base_prob * iterance_effective_probability(note.iterance)
                    if eff_prob <= 0.0:
                        continue
                else:
                    if not iterance_passes_check(note.iterance, r, ending=False):
                        continue
                    eff_prob = base_prob

                nplan = _build_note_plan(
                    note=note,
                    pitch=pitch,
                    start_beats=ticks_to_beats(abs_start_ticks, ppq),
                    duration_beats=ticks_to_beats(clamped_dur_ticks, ppq),
                    effective_prob=eff_prob,
                    drum_index=drum_idx,
                    row_index=row.row_index,
                    row_muted=row.muted,
                    pb_pts=pb_pts,
                    timbre_pts=timbre_pts,
                    pressure_pts=pr_pts,
                )
                if nplan.is_fill:
                    fill_notes.append(nplan)
                else:
                    looping_notes.append(nplan)

    unrolled_loop_beats = ticks_to_beats(unrolled_ticks, ppq)

    if has_first and first_only_notes:
        # Pre-loop prelude: [0, L) has FIRST notes + looping notes; [L, 2*L) has looping notes shifted by +L
        play_start_beats = 0.0
        loop_start_beats = unrolled_loop_beats
        loop_end_beats = 2.0 * unrolled_loop_beats
        duration_beats = 2.0 * unrolled_loop_beats
        shifted_looping = [
            replace(n, start_beats=n.start_beats + unrolled_loop_beats) for n in looping_notes
        ]
        all_notes = [*first_only_notes, *looping_notes, *shifted_looping]
        shifted_fill = [
            replace(n, start_beats=n.start_beats + unrolled_loop_beats)
            for n in fill_notes
            if not n.iterance.is_first
        ]
        all_fill = [*fill_notes, *shifted_fill]
    else:
        play_start_beats = 0.0
        loop_start_beats = 0.0
        loop_end_beats = unrolled_loop_beats
        duration_beats = unrolled_loop_beats
        all_notes = list(looping_notes)
        all_fill = list(fill_notes)

    all_notes.sort(key=lambda n: (n.start_beats, n.pitch, n.row_index))
    all_fill.sort(key=lambda n: (n.start_beats, n.pitch, n.row_index))

    clip_plan = NoteClipPlan(
        clip_id=resolved_clip_id,
        name=clip.name or f"Clip {clip.clip_index}",
        track_id=track_id,
        output_index=clip.output_index if clip.output_index is not None else 0,
        source_clip_index=clip.clip_index,
        is_arrangement_only=clip.is_arrangement_only,
        section_index=clip.section,
        colour_hex=colour_hex,
        colour_offset=clip.colour_offset,
        base_length_beats=base_len_beats,
        play_start_beats=play_start_beats,
        loop_start_beats=loop_start_beats,
        loop_end_beats=loop_end_beats,
        loop_length_beats=unrolled_loop_beats,
        duration_beats=duration_beats,
        has_first_prelude=bool(has_first and first_only_notes),
        had_last_iterance=has_last,
        was_capped=was_capped,
        is_solo=clip.is_soloing,
        is_playing=clip.is_playing,
        enable=True,
        launch_style=clip.launch_style,
        notes=tuple(all_notes),
        fill_notes=tuple(all_fill),
        last_iterance_notes=tuple(last_template_notes),
        envelopes=envelopes,
        bend_range=clip.bend_range,
        bend_range_mpe=clip.bend_range_mpe,
    )
    return clip_plan, tuple(notices)
