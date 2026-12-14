"""WS2.3 & WS2.4: Arranger View -> Arrangement clip instances, white clips, LAST iterance, and markers."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import replace

from deluge2daw.deluge.ir import (
    DelugeSong,
    InstrumentClip,
    KitOutput,
)
from deluge2daw.semantics.curves import DEFAULT_AUTOMATION_SIMPLIFY_EPS
from deluge2daw.semantics.ir_plan import (
    ArrangerClipPlan,
    AudioClipPlan,
    ConversionNotice,
    MarkerPlan,
    NoteClipPlan,
    TrackPlan,
)
from deluge2daw.semantics.policy import expand_kit_notes_and_audio_hits
from deluge2daw.semantics.session import DEFAULT_SECTION_COLOURS, deluge_colour_to_hex
from deluge2daw.semantics.unroll import (
    MAX_UNROLL_BARS_DEFAULT,
    ticks_to_beats,
    unroll_instrument_clip,
)

WHITE_CLIP_COLOUR_HEX = "#FFFFFF"


def build_arrangement(
    song: DelugeSong,
    tracks: Sequence[TrackPlan],
    session_clips_by_idx: Mapping[int, NoteClipPlan | AudioClipPlan],
    arrangement_only_clips_by_idx: Mapping[int, NoteClipPlan | AudioClipPlan],
    max_unroll_bars: int = MAX_UNROLL_BARS_DEFAULT,
    *,
    choke_enabled: bool = True,
    simplify_eps: float = DEFAULT_AUTOMATION_SIMPLIFY_EPS,
) -> tuple[
    tuple[ArrangerClipPlan, ...],
    tuple[MarkerPlan, ...],
    tuple[ConversionNotice, ...],
]:
    """Expand Deluge `clipInstances` across all outputs into `ArrangerClipPlan`s and `MarkerPlan`s.

    Handles:
      - Session clip references (`is_arrangement_only=False`) vs arrangement-only white clips
        (`is_arrangement_only=True`, `is_white_clip=True`).
      - Loop bounds (`play_start_beats`, `loop_start_beats`, `loop_end_beats`, `is_looped`).
      - `isMutedInArrangement` (`is_muted_in_arrangement` per instance and track).
      - Per-instance `LAST` iterance resolution into the final pass `[(K-1)*L, K*L)`.
      - Arranger loop brace markers (`loop_start`, `loop_end`) and section markers.
    """
    notices: list[ConversionNotice] = []
    track_by_output: dict[int, TrackPlan] = {t.output_index: t for t in tracks}
    all_instances: list[ArrangerClipPlan] = []
    reported_fill_clips: set[str] = set()

    for out in song.outputs:
        trk = track_by_output.get(out.output_index)
        track_id = trk.track_id if trk is not None else f"t{out.output_index}"
        is_kit = isinstance(out, KitOutput)

        for inst_idx, inst in enumerate(out.clip_instances):
            if inst.clip_index is None:
                continue

            start_beats = ticks_to_beats(inst.pos_ticks, song.ppq)
            length_beats = ticks_to_beats(inst.length_ticks, song.ppq)
            end_beats = start_beats + length_beats
            instance_id = f"arr_{out.output_index}_{inst_idx}"

            if inst.is_arrangement_only:
                base_plan = arrangement_only_clips_by_idx.get(inst.clip_index)
                ir_pool = song.arrangement_only_clips
            else:
                base_plan = session_clips_by_idx.get(inst.clip_index)
                ir_pool = song.session_clips

            if base_plan is None or not (0 <= inst.clip_index < len(ir_pool)):
                continue

            ir_clip = ir_pool[inst.clip_index]
            is_white_clip = inst.is_arrangement_only
            if is_white_clip and base_plan.colour_offset == 0:
                inst_colour = WHITE_CLIP_COLOUR_HEX
            else:
                inst_colour = base_plan.colour_hex

            # Resolve LAST iterance (or FIRST + LAST) on fixed-length arrangement instances
            if (
                isinstance(base_plan, NoteClipPlan)
                and isinstance(ir_clip, InstrumentClip)
                and base_plan.had_last_iterance
            ):
                resolved_clip, inst_notices = unroll_instrument_clip(
                    clip=ir_clip,
                    ppq=song.ppq,
                    track_id=track_id,
                    clip_id=f"{instance_id}_clip",
                    colour_hex=inst_colour,
                    is_kit=is_kit,
                    max_unroll_bars=max_unroll_bars,
                    arrangement_length_ticks=inst.length_ticks,
                    simplify_eps=simplify_eps,
                )
                if is_kit and trk is not None and trk.kit_drums:
                    resolved_notes, drum_hits = expand_kit_notes_and_audio_hits(
                        resolved_clip.notes,
                        trk.kit_drums,
                        song.bpm,
                        loop_length_beats=resolved_clip.loop_end_beats,
                        choke_enabled=choke_enabled,
                    )
                else:
                    resolved_notes = resolved_clip.notes
                    drum_hits = dict(base_plan.drum_audio_hits)
                resolved_clip = replace(
                    resolved_clip,
                    notes=resolved_notes,
                    envelopes=base_plan.envelopes,
                    arp_differs_from_track=base_plan.arp_differs_from_track,
                    param_diffs=dict(base_plan.param_diffs),
                    drum_param_diffs=dict(base_plan.drum_param_diffs),
                    drum_audio_hits=drum_hits,
                    drum_loop_length_beats=dict(base_plan.drum_loop_length_beats),
                )
                for n in inst_notices:
                    if n.code != "UNASSIGNED_DRUM_INDEX":
                        notices.append(n)
                is_looped = length_beats > base_plan.base_length_beats + 1e-9
            elif isinstance(base_plan, NoteClipPlan):
                resolved_clip = replace(
                    base_plan,
                    clip_id=f"{instance_id}_clip",
                    colour_hex=inst_colour,
                    duration_beats=length_beats,
                )
                is_looped = length_beats > base_plan.base_length_beats + 1e-9
            else:
                resolved_clip = replace(
                    base_plan,
                    clip_id=f"{instance_id}_clip",
                    colour_hex=inst_colour,
                    duration_beats=length_beats,
                )
                is_looped = length_beats > base_plan.length_beats + 1e-9

            if (
                isinstance(resolved_clip, NoteClipPlan)
                and len(resolved_clip.fill_notes) > 0
                and base_plan.clip_id not in reported_fill_clips
            ):
                reported_fill_clips.add(base_plan.clip_id)
                notices.append(
                    ConversionNotice(
                        code="FILL_OMITTED_IN_ARRANGEMENT",
                        message=(
                            f"Clip {base_plan.name!r} has {len(resolved_clip.fill_notes)} FILL note(s) "
                            f"which are inactive in the Arrangement timeline"
                        ),
                        level="notice",
                        context=f"{track_id}:{base_plan.name}",
                    )
                )

            all_instances.append(
                ArrangerClipPlan(
                    instance_id=instance_id,
                    track_id=track_id,
                    output_index=out.output_index,
                    start_beats=start_beats,
                    length_beats=length_beats,
                    end_beats=end_beats,
                    is_arrangement_only=inst.is_arrangement_only,
                    is_white_clip=is_white_clip,
                    source_clip_index=inst.clip_index,
                    is_looped=is_looped,
                    play_start_beats=resolved_clip.play_start_beats,
                    loop_start_beats=resolved_clip.loop_start_beats,
                    loop_end_beats=resolved_clip.loop_end_beats,
                    is_muted_in_arrangement=out.is_muted_in_arrangement,
                    clip=resolved_clip,
                )
            )

    all_instances.sort(key=lambda a: (a.start_beats, a.output_index, a.instance_id))

    # Build loop brace and section markers
    markers: list[MarkerPlan] = []
    if (
        song.arranger_loop_active
        or song.arranger_loop_end_ticks > song.arranger_loop_start_ticks
    ):
        loop_start_beats = ticks_to_beats(song.arranger_loop_start_ticks, song.ppq)
        loop_end_beats = ticks_to_beats(song.arranger_loop_end_ticks, song.ppq)
        markers.append(
            MarkerPlan(
                marker_id="m_loop_start",
                time_beats=loop_start_beats,
                name="Loop Start",
                colour_hex="#FFFFFF",
                kind="loop_start",
            )
        )
        markers.append(
            MarkerPlan(
                marker_id="m_loop_end",
                time_beats=loop_end_beats,
                name="Loop End",
                colour_hex="#FFFFFF",
                kind="loop_end",
            )
        )
        notices.append(
            ConversionNotice(
                code="ARRANGER_LOOP_RANGE",
                message=(
                    f"Arranger loop brace [{loop_start_beats:.2f}..{loop_end_beats:.2f}] beats "
                    f"(active={song.arranger_loop_active}) recorded as markers"
                ),
                level="notice",
                context="arrangement",
            )
        )

    # Derive section boundary markers from non-arrangement-only clip instances
    last_section: int | None = None
    seen_sec_times: set[tuple[float, int]] = set()
    for inst_plan in all_instances:
        if inst_plan.is_arrangement_only or inst_plan.clip is None:
            continue
        sec_idx = inst_plan.clip.section_index
        if not (0 <= sec_idx < 255):
            continue
        key = (round(inst_plan.start_beats, 6), sec_idx)
        if sec_idx != last_section and key not in seen_sec_times:
            seen_sec_times.add(key)
            last_section = sec_idx
            sec_colour = deluge_colour_to_hex(
                0, section_id=sec_idx % len(DEFAULT_SECTION_COLOURS)
            )
            markers.append(
                MarkerPlan(
                    marker_id=f"m_sec_{len(markers)}",
                    time_beats=inst_plan.start_beats,
                    name=f"S{sec_idx}",
                    colour_hex=sec_colour,
                    kind="section",
                )
            )

    markers.sort(key=lambda m: (m.time_beats, m.marker_id))
    return tuple(all_instances), tuple(markers), tuple(notices)
