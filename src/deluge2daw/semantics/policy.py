"""WS2.5: Probability policy (`keep` | `seed`), Fill policy (`companion-clip` | `fill-scene` | `omit`), and Choke truncation."""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
import math
import random
from typing import TypeVar, overload

from deluge2daw.deluge.ir import FillMode
from deluge2daw.semantics.curves import DEFAULT_AUTOMATION_SIMPLIFY_EPS
from deluge2daw.semantics.ir_plan import (
    ConversionNotice,
    KitDrumPlan,
    NoteClipPlan,
    NotePlan,
)
from deluge2daw.semantics.unroll import MAX_UNROLL_BARS_DEFAULT

K = TypeVar("K", int, str)

VALID_KIT_MODES = ("both", "group-audio", "group-notes")
VALID_SYNTH_PLUGINS: tuple[str, ...] = ("deluge-vst", "none")
VALID_FX_PLUGINS: tuple[str, ...] = ("deluge-fx", "native")


@dataclass(frozen=True)
class SemanticPolicy:
    """Configuration policy for semantic transformation and non-native DAW features."""

    prob_mode: str = "keep"  # "keep" | "seed"
    seed: int | str = 0
    seed_bars: int = 8  # 32.0 beats in 4/4 when expanding probabilistic loops
    fill_mode: str = "companion-clip"  # "companion-clip" | "fill-scene" ("scene") | "omit"
    kit_mode: str = "both"  # "both" | "group-audio" | "group-notes"
    synth_plugin: str = "deluge-vst"  # "deluge-vst" | "none"
    fx_plugin: str = "deluge-fx"  # "deluge-fx" | "native"
    bundle_audio: bool = True
    max_unroll_bars: int = MAX_UNROLL_BARS_DEFAULT
    choke_truncate_enabled: bool = True
    automation_simplify_eps: float = DEFAULT_AUTOMATION_SIMPLIFY_EPS

    def __post_init__(self) -> None:
        if not math.isfinite(self.automation_simplify_eps) or self.automation_simplify_eps < 0.0:
            raise ValueError(
                f"Invalid automation_simplify_eps {self.automation_simplify_eps!r}; expected finite float >= 0.0"
            )
        pm = (self.prob_mode or "keep").strip().lower()
        if pm not in ("keep", "seed"):
            raise ValueError(f"Unsupported prob_mode {self.prob_mode!r}; expected 'keep' or 'seed'")
        fm = (self.fill_mode or "companion-clip").strip().lower()
        if fm not in ("companion-clip", "fill-scene", "scene", "omit"):
            raise ValueError(
                f"Unsupported fill_mode {self.fill_mode!r}; expected 'companion-clip', 'fill-scene', or 'omit'"
            )
        km = (self.kit_mode or "both").strip().lower()
        if km not in VALID_KIT_MODES:
            raise ValueError(
                f"Unsupported kit_mode {self.kit_mode!r}; expected one of {VALID_KIT_MODES}"
            )
        sp = (self.synth_plugin or "deluge-vst").strip().lower()
        if sp not in VALID_SYNTH_PLUGINS:
            raise ValueError(
                f"Unsupported synth_plugin {self.synth_plugin!r}; expected one of {VALID_SYNTH_PLUGINS}"
            )
        fp = (self.fx_plugin or "deluge-fx").strip().lower()
        if fp not in VALID_FX_PLUGINS:
            raise ValueError(
                f"Unsupported fx_plugin {self.fx_plugin!r}; expected one of {VALID_FX_PLUGINS}"
            )


def apply_probability(
    notes: Sequence[NotePlan],
    mode: str = "keep",
    seed: int | str = 0,
) -> tuple[NotePlan, ...]:
    """Apply probability policy (`keep` or `seed`) to a sequence of `NotePlan`s.

    - `keep`: returns all notes unchanged (preserving `note.probability`).
    - `seed`: evaluates each note with a deterministic `random.Random(seed)`, honouring
      `prob_prev_linked` ("same outcome as previous note of the same probability bucket").
    """
    norm_mode = (mode or "keep").strip().lower()
    if norm_mode == "keep":
        return tuple(notes)
    if norm_mode != "seed":
        raise ValueError(f"Unsupported probability mode: {mode!r}")

    rng = random.Random(seed)
    last_outcome_by_bucket: dict[int, bool] = {}
    kept: list[NotePlan] = []

    for note in notes:
        p = max(0.0, min(1.0, note.probability))
        if p >= 1.0 - 1e-9:
            kept.append(note)
            continue

        bucket = max(1, min(20, int(round(p * 20.0))))
        if note.prob_prev_linked and bucket in last_outcome_by_bucket:
            passed = last_outcome_by_bucket[bucket]
        else:
            passed = rng.random() < p
            last_outcome_by_bucket[bucket] = passed

        if passed:
            kept.append(replace(note, probability=1.0, prob_prev_linked=False))

    return tuple(kept)


def apply_probability_to_clip(
    clip: NoteClipPlan,
    policy: SemanticPolicy,
) -> tuple[NoteClipPlan, tuple[ConversionNotice, ...]]:
    """Apply `policy.prob_mode` (`keep` or `seed` across `policy.seed_bars`) to a `NoteClipPlan`."""
    notices: list[ConversionNotice] = []
    has_prob = any(n.probability < 1.0 - 1e-9 for n in clip.notes)
    has_prev_linked = any(n.prob_prev_linked for n in clip.notes)

    if has_prev_linked:
        notices.append(
            ConversionNotice(
                code="PROBABILITY_PREV_LINKED",
                message=(
                    f"Clip {clip.name!r} uses 'linked to previous' probability bit; "
                    f"recorded in conversion report"
                ),
                level="notice",
                context=clip.name,
            )
        )

    if not has_prob:
        return clip, tuple(notices)

    norm_mode = (policy.prob_mode or "keep").strip().lower()
    # Above the iterance cap, DAWproject plan §3.6 mandates keeping probability
    if norm_mode == "keep" or clip.was_capped:
        distinct_probs = sorted({round(n.probability * 100.0, 1) for n in clip.notes if n.probability < 1.0 - 1e-9})
        notices.append(
            ConversionNotice(
                code="PROBABILITY_KEPT",
                message=(
                    f"Clip {clip.name!r} contains notes with probability < 100% ({distinct_probs}%); "
                    f"kept in clip (prob_mode='keep')"
                ),
                level="notice",
                context=clip.name,
            )
        )
        return clip, tuple(notices)

    # Mode == "seed": tile loop across seed_bars (default 8 bars = 32 beats) and filter deterministically
    target_beats = max(4.0, float(policy.seed_bars) * 4.0)
    loop_len = max(0.25, clip.loop_length_beats)
    clip_seed = f"{policy.seed}:{clip.clip_id}"

    if clip.has_first_prelude:
        prelude_notes = [n for n in clip.notes if n.start_beats < clip.loop_start_beats - 1e-9]
        base_loop_notes = [
            replace(n, start_beats=n.start_beats - clip.loop_start_beats)
            for n in clip.notes
            if n.start_beats >= clip.loop_start_beats - 1e-9
        ]
        num_repeats = max(1, int(round(target_beats / loop_len))) if loop_len < target_beats else 1
        tiled_loop: list[NotePlan] = []
        for r in range(num_repeats):
            offset = clip.loop_start_beats + r * loop_len
            for n in base_loop_notes:
                tiled_loop.append(replace(n, start_beats=n.start_beats + offset))
        combined_candidates = [*prelude_notes, *tiled_loop]
        baked_notes = apply_probability(combined_candidates, mode="seed", seed=clip_seed)
        new_loop_len = num_repeats * loop_len
        new_loop_end = clip.loop_start_beats + new_loop_len
        updated_clip = replace(
            clip,
            loop_end_beats=new_loop_end,
            loop_length_beats=new_loop_len,
            duration_beats=new_loop_end,
            notes=baked_notes,
        )
    else:
        num_repeats = max(1, int(round(target_beats / loop_len))) if loop_len < target_beats else 1
        tiled: list[NotePlan] = []
        for r in range(num_repeats):
            offset = r * loop_len
            for n in clip.notes:
                tiled.append(replace(n, start_beats=n.start_beats + offset))
        baked_notes = apply_probability(tiled, mode="seed", seed=clip_seed)
        new_loop_len = num_repeats * loop_len
        updated_clip = replace(
            clip,
            loop_end_beats=new_loop_len,
            loop_length_beats=new_loop_len,
            duration_beats=new_loop_len,
            notes=baked_notes,
        )

    notices.append(
        ConversionNotice(
            code="PROBABILITY_SEED_BAKED",
            message=(
                f"Clip {clip.name!r} baked probabilistic notes across {updated_clip.loop_length_beats:.1f} "
                f"beats using seed={policy.seed!r} ({len(updated_clip.notes)} notes kept)"
            ),
            level="notice",
            context=clip.name,
        )
    )
    return updated_clip, tuple(notices)


def split_fill(
    notes: Sequence[NotePlan],
) -> tuple[tuple[NotePlan, ...], tuple[NotePlan, ...]]:
    """Split a sequence of `NotePlan`s into `(normal_notes, fill_only_notes)`.

    - `normal_notes`: notes with `fill_mode != FillMode.FILL` (`OFF` and `NOT_FILL`), with `is_enabled=True`.
    - `fill_only_notes`: notes with `fill_mode == FillMode.FILL` (or `is_fill == True`).
    """
    normal: list[NotePlan] = []
    fill_only: list[NotePlan] = []
    for n in notes:
        if n.is_fill or n.fill_mode == int(FillMode.FILL):
            fill_only.append(replace(n, is_fill=True, is_enabled=False))
        else:
            normal.append(replace(n, is_fill=False, is_enabled=True))
    return tuple(normal), tuple(fill_only)


def _truncate_note_against_onsets(
    note: NotePlan,
    choke_onsets: list[float],
    loop_length_beats: float | None,
) -> NotePlan:
    dur = note.duration_beats
    if loop_length_beats is not None and loop_length_beats > note.start_beats:
        dur = min(dur, loop_length_beats - note.start_beats)
    note_end = note.start_beats + dur
    for onset in choke_onsets:
        if onset > note.start_beats + 1e-9:
            if onset < note_end - 1e-9:
                dur = onset - note.start_beats
            break
    if abs(dur - note.duration_beats) > 1e-9:
        return replace(note, duration_beats=max(1e-6, dur))
    return note


@overload
def choke_truncate(
    events_by_drum: Mapping[K, Sequence[NotePlan]],
    choke_set: Iterable[K],
    loop_length_beats: float | None = None,
) -> dict[K, tuple[NotePlan, ...]]: ...


@overload
def choke_truncate(
    events_by_drum: Sequence[NotePlan],
    choke_set: Iterable[int],
    loop_length_beats: float | None = None,
) -> tuple[NotePlan, ...]: ...


def choke_truncate(
    events_by_drum: Mapping[K, Sequence[NotePlan]] | Sequence[NotePlan],
    choke_set: Iterable[int | str],
    loop_length_beats: float | None = None,
) -> dict[K, tuple[NotePlan, ...]] | tuple[NotePlan, ...]:
    """Truncate overlapping hits among drums in `choke_set` (all `polyphonic="choke"` drums form one group).

    Supports both:
      - `events_by_drum` as a `Mapping[drum_key, Sequence[NotePlan]]` -> returns `dict[drum_key, tuple[NotePlan, ...]]`
      - `events_by_drum` as a flat `Sequence[NotePlan]` -> returns `tuple[NotePlan, ...]`
    """
    choke_keys = set(choke_set)

    if isinstance(events_by_drum, Mapping):
        if not choke_keys:
            return {k: tuple(v) for k, v in events_by_drum.items()}

        choke_onsets = sorted(
            {
                n.start_beats
                for k, note_list in events_by_drum.items()
                if k in choke_keys
                for n in note_list
            }
        )
        return {
            k: (
                tuple(
                    _truncate_note_against_onsets(n, choke_onsets, loop_length_beats)
                    for n in note_list
                )
                if k in choke_keys
                else tuple(note_list)
            )
            for k, note_list in events_by_drum.items()
        }

    flat_notes = list(events_by_drum)
    if not choke_keys:
        return tuple(flat_notes)

    def _drum_key(n: NotePlan) -> int:
        return n.drum_index if n.drum_index is not None else (n.pitch - 36)

    choke_onsets_flat = sorted(
        {n.start_beats for n in flat_notes if _drum_key(n) in choke_keys}
    )
    return tuple(
        _truncate_note_against_onsets(n, choke_onsets_flat, loop_length_beats)
        if _drum_key(n) in choke_keys
        else n
        for n in flat_notes
    )


def compute_drum_hit_duration_beats(
    region_sec: float,
    bpm: float,
    transpose: int = 0,
    cents: int = 0,
    loop_mode: str = "once",
    note_duration_beats: float | None = None,
) -> float:
    """Compute a kit sample drum hit's unchoked duration in beats (§3.4 / WS4.3).

    Formula:
      region_beats = region_sec * (bpm / 60.0) * (2.0 ** (-(transpose + cents / 100.0) / 12.0))
      duration = min(region_beats, note_duration_beats) if loop_mode == 'cut' else region_beats
    """
    semi_shift = float(transpose) + float(cents) / 100.0
    region_beats = (
        max(0.0, float(region_sec))
        * (float(bpm) / 60.0)
        * (2.0 ** (-semi_shift / 12.0))
    )
    if region_beats <= 0.0:
        return max(
            1e-6,
            float(note_duration_beats) if note_duration_beats is not None else 0.25,
        )
    if (loop_mode or "once").strip().lower() == "cut" and note_duration_beats is not None:
        return max(1e-6, min(region_beats, float(note_duration_beats)))
    return max(1e-6, region_beats)


def compute_drum_hit_warp_end_sec(
    zone_start_sec: float,
    zone_end_sec: float,
    duration_beats: float,
    bpm: float,
    transpose: int = 0,
    cents: int = 0,
) -> float:
    """Compute the end contentTime (seconds) for a warped kit drum hit matching `compute_drum_hit_duration_beats`."""
    safe_bpm = float(bpm) if float(bpm) > 0.0 else 120.0
    semi_shift = float(transpose) + float(cents) / 100.0
    elapsed_sec = (
        max(0.0, float(duration_beats))
        * (60.0 / safe_bpm)
        * (2.0 ** (semi_shift / 12.0))
    )
    warp_end_sec = float(zone_start_sec) + elapsed_sec
    if float(zone_end_sec) > float(zone_start_sec):
        return min(float(zone_end_sec), warp_end_sec)
    return warp_end_sec


def expand_kit_clip_audio_hits(
    notes: Sequence[NotePlan],
    kit_drums: Sequence[KitDrumPlan],
    bpm: float,
    loop_length_beats: float | None = None,
    *,
    choke_enabled: bool = True,
) -> dict[int, tuple[NotePlan, ...]]:
    """Compute per-drum audio hit `NotePlan`s (with beat durations from sample region & pitch) and apply choke truncation."""
    drums_by_idx = {d.drum_index: d for d in kit_drums}
    events_by_drum: dict[int, list[NotePlan]] = {
        d.drum_index: [] for d in kit_drums if d.drum_type == "sample"
    }

    for n in notes:
        d_idx = n.drum_index if n.drum_index is not None else (n.pitch - 36)
        drum = drums_by_idx.get(d_idx)
        if drum is None:
            continue
        if loop_length_beats is not None and n.start_beats >= loop_length_beats - 1e-9:
            continue

        if drum.drum_type == "sample":
            region_sec = max(0.0, drum.zone_end_sec - drum.zone_start_sec)
            hit_dur = compute_drum_hit_duration_beats(
                region_sec=region_sec,
                bpm=bpm,
                transpose=drum.transpose,
                cents=drum.cents,
                loop_mode=drum.loop_mode,
                note_duration_beats=n.duration_beats,
            )
            if loop_length_beats is not None and loop_length_beats > n.start_beats:
                hit_dur = min(hit_dur, loop_length_beats - n.start_beats)
            events_by_drum.setdefault(d_idx, []).append(
                replace(n, duration_beats=max(1e-6, hit_dur), drum_index=d_idx)
            )
        elif drum.choke:
            events_by_drum.setdefault(d_idx, []).append(
                replace(n, drum_index=d_idx)
            )

    choke_set = {d.drum_index for d in kit_drums if d.choke}
    if choke_enabled and choke_set:
        truncated = choke_truncate(
            events_by_drum,
            choke_set,
            loop_length_beats=loop_length_beats,
        )
    else:
        truncated = {k: tuple(v) for k, v in events_by_drum.items()}

    return {
        d.drum_index: truncated.get(d.drum_index, ())
        for d in kit_drums
        if d.drum_type == "sample"
    }


def expand_kit_notes_and_audio_hits(
    notes: Sequence[NotePlan],
    kit_drums: Sequence[KitDrumPlan],
    bpm: float,
    loop_length_beats: float | None = None,
    *,
    choke_enabled: bool = True,
) -> tuple[tuple[NotePlan, ...], dict[int, tuple[NotePlan, ...]]]:
    """Expand kit sample drum audio hits and apply choke truncation to both notes and audio hits."""
    notes_tuple = tuple(notes)
    if not kit_drums:
        return notes_tuple, {}
    drum_hits = expand_kit_clip_audio_hits(
        notes_tuple,
        kit_drums,
        bpm,
        loop_length_beats=loop_length_beats,
        choke_enabled=choke_enabled,
    )
    if choke_enabled and notes_tuple:
        choke_set = {d.drum_index for d in kit_drums if d.choke}
        if choke_set:
            notes_tuple = choke_truncate(
                notes_tuple,
                choke_set,
                loop_length_beats=loop_length_beats,
            )
    return notes_tuple, drum_hits


