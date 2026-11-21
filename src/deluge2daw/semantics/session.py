"""WS2.3 & WS2.4: Session View sections -> Scenes, colour mapping, repeat annotations, and spill."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace
import math

from deluge2daw.deluge.ir import Section, SessionClip
from deluge2daw.semantics.ir_plan import (
    AudioClipPlan,
    ClipSlotPlan,
    ConversionNotice,
    NoteClipPlan,
    ScenePlan,
    TrackPlan,
)
from deluge2daw.semantics.policy import expand_kit_notes_and_audio_hits


def deluge_hue_to_rgb(hue: int) -> tuple[int, int, int]:
    """Port of `RGB::fromHue(int32_t hue)` (`DelugeFirmware/src/deluge/gui/colour/rgb.cpp:4-32`)."""
    h = (int(hue) + 1920) % 192
    channels: list[int] = []
    for c in range(3):
        if c == 0:
            darkness = h if h < 64 else min(64, abs(192 - h))
        else:
            darkness = min(64, abs(c * 64 - h))
        if darkness < 64:
            val = int(round((math.cos(darkness * math.pi / 64.0) + 1.0) * 0.5 * 255.0))
            channels.append(max(0, min(255, val)))
        else:
            channels.append(0)
    return channels[0], channels[1], channels[2]


def deluge_hue_to_hex(hue: int) -> str:
    """Convert a Deluge hue integer (`colour` / `colourOffset`) to `#RRGGBB` hex."""
    r, g, b = deluge_hue_to_rgb(hue)
    return f"#{r:02X}{g:02X}{b:02X}"


# 24 default section colours from `defaultClipSectionColours[]` (`playback/mode/session.cpp:62-85`)
DEFAULT_SECTION_COLOURS: tuple[str, ...] = (
    deluge_hue_to_hex(102),  # 0: bright light blue
    deluge_hue_to_hex(168),  # 1: bright dark pink
    deluge_hue_to_hex(24),   # 2: bright light orange
    deluge_hue_to_hex(84),   # 3: bright turquoise
    "#FF0000",               # 4: red
    "#80FF00",               # 5: lime
    "#0000FF",               # 6: blue
    deluge_hue_to_hex(12),   # 7: bright dark orange
    deluge_hue_to_hex(147),  # 8: bright purple
    "#FFFF00",               # 9: yellow
    "#00FF00",               # 10: green
    deluge_hue_to_hex(157),  # 11: bright magenta
    "#336D91",               # 12: pastel::blue
    "#FF8080",               # 13: pink_full
    "#DD480D",               # 14: pastel::orange
    "#55B648",               # 15: pastel::green
    "#FF2C32",               # 16: pink
    "#80FF00",               # 17: lime
    "#008080",               # 18: cyan
    "#FF8000",               # 19: orange
    "#8000FF",               # 20: purple
    "#AAB600",               # 21: pastel::yellow
    "#00FF00",               # 22: green
    "#800080",               # 23: magenta
)


def deluge_colour_to_hex(colour_offset: int = 0, section_id: int | None = None) -> str:
    """Resolve a Deluge `colourOffset` (or section palette fallback) to `#RRGGBB`."""
    if colour_offset != 0:
        return deluge_hue_to_hex(colour_offset)
    if section_id is not None and section_id >= 0:
        return DEFAULT_SECTION_COLOURS[section_id % len(DEFAULT_SECTION_COLOURS)]
    return deluge_hue_to_hex(0)


def format_section_repeat_annotation(num_repeats: int) -> str:
    """Format a Deluge section `numRepeats` (`numRepetitions`) into a scene suffix tag.

    Per `gui/views/session_view.cpp:1246-1305` and `playback/mode/session.h:31`:
      - `-2` -> `[SOLO]` (launch exclusively)
      - `-1` -> `[SHARE]` (launch non-exclusively)
      - `0`  -> `""` (infinite / normal)
      - `>0` -> `[x{N}]`
    """
    if num_repeats == -2:
        return "[SOLO]"
    if num_repeats == -1:
        return "[SHARE]"
    if num_repeats > 0:
        return f"[x{num_repeats}]"
    return ""


def format_scene_name(
    section_id: int,
    sub_index: int = 0,
    num_repeats: int = 0,
) -> tuple[str, str, str]:
    """Return `(full_name, base_name, repeat_annotation)` for a section scene.

    Primary scene (`sub_index == 0`) has `base_name = f"S{section_id}"`.
    Spill scenes (`sub_index >= 1`) have `base_name = f"S{section_id}.{sub_index}"`.
    """
    base_name = f"S{section_id}" if sub_index == 0 else f"S{section_id}.{sub_index}"
    annotation = format_section_repeat_annotation(num_repeats)
    full_name = f"{base_name} {annotation}" if annotation else base_name
    return full_name, base_name, annotation


def order_section_ids(
    session_clips: Sequence[SessionClip | NoteClipPlan | AudioClipPlan],
    session_layout: int = 0,
) -> list[int]:
    """Determine the playback/display order of active section IDs.

    - `session_layout == 1` (Grid mode, `SessionLayoutTypeGrid`): ascending section ID order.
    - `session_layout == 0` (Rows mode, `SessionLayoutTypeRows`): order of first appearance in `session_clips`.
    """
    seen: list[int] = []
    seen_set: set[int] = set()
    for clip in session_clips:
        sec_id = getattr(clip, "section_index", getattr(clip, "section", 255))
        if 0 <= sec_id < 255 and sec_id not in seen_set:
            seen_set.add(sec_id)
            seen.append(sec_id)
    if session_layout == 1:
        return sorted(seen)
    return seen


def _build_fill_clip_notes_and_hits(
    clip: NoteClipPlan,
    track: TrackPlan | None = None,
    bpm: float = 120.0,
    choke_enabled: bool = True,
) -> tuple[tuple, dict]:
    non_not_fill = [n for n in clip.notes if not n.is_not_fill]
    enabled_fill = [replace(n, is_enabled=True) for n in clip.fill_notes]
    combined = sorted(
        [*non_not_fill, *enabled_fill],
        key=lambda n: (n.start_beats, n.pitch, n.row_index),
    )
    notes_tuple = tuple(combined)
    drum_hits: dict = {}

    if track is not None and track.track_type == "kit" and track.kit_drums:
        notes_tuple, drum_hits = expand_kit_notes_and_audio_hits(
            notes_tuple,
            track.kit_drums,
            bpm,
            loop_length_beats=clip.loop_end_beats,
            choke_enabled=choke_enabled,
        )

    return notes_tuple, drum_hits


def _make_companion_fill_clip(
    clip: NoteClipPlan,
    track: TrackPlan | None = None,
    bpm: float = 120.0,
    choke_enabled: bool = True,
) -> NoteClipPlan:
    """Create a disabled (`enable=False`) companion clip holding the clip's FILL pass notes."""
    notes_tuple, drum_hits = _build_fill_clip_notes_and_hits(
        clip, track=track, bpm=bpm, choke_enabled=choke_enabled
    )
    return replace(
        clip,
        clip_id=f"{clip.clip_id}_fill",
        name=f"{clip.name} [FILL]",
        enable=False,
        is_fill_companion=True,
        notes=notes_tuple,
        fill_notes=(),
        drum_audio_hits=drum_hits,
    )


def _make_active_fill_scene_clip(
    clip: NoteClipPlan,
    scene_index: int,
    track: TrackPlan | None = None,
    bpm: float = 120.0,
    choke_enabled: bool = True,
) -> NoteClipPlan:
    """Create an enabled (`enable=True`) clip for a `[FILL]` scene holding `OFF` + `FILL` notes."""
    notes_tuple, drum_hits = _build_fill_clip_notes_and_hits(
        clip, track=track, bpm=bpm, choke_enabled=choke_enabled
    )
    return replace(
        clip,
        clip_id=f"{clip.clip_id}_fill_sc{scene_index}",
        name=f"{clip.name} [FILL]",
        enable=True,
        is_fill_companion=False,
        notes=notes_tuple,
        fill_notes=(),
        drum_audio_hits=drum_hits,
    )


def build_scenes(
    tracks: Sequence[TrackPlan],
    session_clips: Sequence[NoteClipPlan | AudioClipPlan],
    sections: Sequence[Section] = (),
    session_layout: int = 0,
    fill_mode: str = "companion-clip",
    *,
    bpm: float = 120.0,
    choke_enabled: bool = True,
) -> tuple[tuple[ScenePlan, ...], tuple[ConversionNotice, ...]]:
    """Build Session View `ScenePlan` rows from unrolled session clips and Deluge sections.

    Handles:
      - `S{k}` naming and repeat annotations (`[x{N}]`, `[SOLO]`, `[SHARE]`).
      - Colour mapping from clip `colourOffset` or section palette.
      - Same-track section collision spill into `S{k}.1`, `S{k}.2`, ...
      - `sessionLayout == 1` (grid) vs `sessionLayout == 0` (rows) section ordering.
      - `fill_mode` handling (`companion-clip`, `fill-scene` / `scene`, `omit`).
    """
    notices: list[ConversionNotice] = []
    repeats_by_sec: dict[int, int] = {s.id: s.num_repeats for s in sections}
    ordered_secs = order_section_ids(session_clips, session_layout=session_layout)

    # Group clips by (section_index, track_id) preserving session_clips order
    clips_by_sec_track: dict[tuple[int, str], list[NoteClipPlan | AudioClipPlan]] = {}
    for clip in session_clips:
        sec_idx = clip.section_index
        if not (0 <= sec_idx < 255):
            continue
        key = (sec_idx, clip.track_id)
        clips_by_sec_track.setdefault(key, []).append(clip)

    norm_fill_mode = (fill_mode or "companion-clip").strip().lower()
    scenes: list[ScenePlan] = []

    for sec_id in ordered_secs:
        num_repeats = repeats_by_sec.get(sec_id, 0)
        max_depth = 1
        for trk in tracks:
            trk_clips = clips_by_sec_track.get((sec_id, trk.track_id), [])
            if len(trk_clips) > max_depth:
                max_depth = len(trk_clips)
                notices.append(
                    ConversionNotice(
                        code="SECTION_CLIP_COLLISION_SPILL",
                        message=(
                            f"Section {sec_id} has {len(trk_clips)} clips on track {trk.name!r} "
                            f"({trk.track_id}); spilling extra clips into S{sec_id}.1..S{sec_id}.{len(trk_clips) - 1}"
                        ),
                        level="notice",
                        context=f"S{sec_id}:{trk.track_id}",
                    )
                )

        for sub_idx in range(max_depth):
            scene_idx = len(scenes)
            full_name, base_name, repeat_ann = format_scene_name(
                section_id=sec_id,
                sub_index=sub_idx,
                num_repeats=num_repeats,
            )

            slots: list[ClipSlotPlan] = []
            first_colour_offset = 0
            has_fill_notes_in_scene = False

            for trk in tracks:
                trk_clips = clips_by_sec_track.get((sec_id, trk.track_id), [])
                slot_clip = trk_clips[sub_idx] if sub_idx < len(trk_clips) else None
                companion_clip: NoteClipPlan | None = None

                if slot_clip is not None:
                    if first_colour_offset == 0 and slot_clip.colour_offset != 0:
                        first_colour_offset = slot_clip.colour_offset
                    if isinstance(slot_clip, NoteClipPlan) and len(slot_clip.fill_notes) > 0:
                        has_fill_notes_in_scene = True
                        if norm_fill_mode == "companion-clip":
                            companion_clip = _make_companion_fill_clip(
                                slot_clip,
                                track=trk,
                                bpm=bpm,
                                choke_enabled=choke_enabled,
                            )
                            notices.append(
                                ConversionNotice(
                                    code="FILL_COMPANION_CLIP",
                                    message=(
                                        f"Clip {slot_clip.name!r} in {base_name} has {len(slot_clip.fill_notes)} "
                                        f"FILL note(s); emitted disabled companion clip {companion_clip.name!r}"
                                    ),
                                    level="notice",
                                    context=f"{base_name}:{slot_clip.name}",
                                )
                            )
                        elif norm_fill_mode == "omit":
                            notices.append(
                                ConversionNotice(
                                    code="FILL_NOTES_OMITTED",
                                    message=(
                                        f"Clip {slot_clip.name!r} in {base_name} omitted "
                                        f"{len(slot_clip.fill_notes)} FILL note(s) per fill_mode='omit'"
                                    ),
                                    level="warning",
                                    context=f"{base_name}:{slot_clip.name}",
                                )
                            )

                slots.append(
                    ClipSlotPlan(
                        track_id=trk.track_id,
                        scene_index=scene_idx,
                        clip=slot_clip,
                        companion_clip=companion_clip,
                        has_stop=True,
                    )
                )

            scene_colour = deluge_colour_to_hex(first_colour_offset, section_id=sec_id)
            scenes.append(
                ScenePlan(
                    scene_id=f"sc{scene_idx}",
                    scene_index=scene_idx,
                    section_id=sec_id,
                    name=full_name,
                    base_name=base_name,
                    sub_index=sub_idx,
                    colour_hex=scene_colour,
                    num_repeats=num_repeats,
                    repeat_annotation=repeat_ann,
                    is_fill_scene=False,
                    is_spill_scene=(sub_idx > 0),
                    slots=tuple(slots),
                )
            )

            # When fill_mode is "companion-clip", emit a companion scene holding disabled (enable=False) FILL clips
            if has_fill_notes_in_scene and norm_fill_mode == "companion-clip":
                comp_scene_idx = len(scenes)
                comp_slots: list[ClipSlotPlan] = []
                for slot in slots:
                    comp_clip = (
                        replace(
                            slot.companion_clip,
                            clip_id=f"{slot.companion_clip.clip_id}_sc{comp_scene_idx}",
                            enable=False,
                            is_fill_companion=True,
                        )
                        if slot.companion_clip is not None
                        else None
                    )
                    comp_slots.append(
                        ClipSlotPlan(
                            track_id=slot.track_id,
                            scene_index=comp_scene_idx,
                            clip=comp_clip,
                            companion_clip=None,
                            has_stop=True,
                        )
                    )
                comp_scene_name = f"{full_name} [FILL Companion]"
                scenes.append(
                    ScenePlan(
                        scene_id=f"sc{comp_scene_idx}",
                        scene_index=comp_scene_idx,
                        section_id=sec_id,
                        name=comp_scene_name,
                        base_name=base_name,
                        sub_index=sub_idx,
                        colour_hex=scene_colour,
                        num_repeats=num_repeats,
                        repeat_annotation="[FILL Companion]",
                        is_fill_scene=True,
                        is_spill_scene=(sub_idx > 0),
                        slots=tuple(comp_slots),
                    )
                )

            # When fill_mode is "fill-scene" (or "scene"), emit an extra [FILL] scene row
            if has_fill_notes_in_scene and norm_fill_mode in ("fill-scene", "scene"):
                fill_scene_idx = len(scenes)
                fill_slots: list[ClipSlotPlan] = []
                tracks_by_id = {t.track_id: t for t in tracks}
                for slot in slots:
                    if isinstance(slot.clip, NoteClipPlan) and len(slot.clip.fill_notes) > 0:
                        f_clip: NoteClipPlan | AudioClipPlan | None = _make_active_fill_scene_clip(
                            slot.clip,
                            fill_scene_idx,
                            track=tracks_by_id.get(slot.track_id),
                            bpm=bpm,
                            choke_enabled=choke_enabled,
                        )
                    else:
                        f_clip = slot.clip
                    fill_slots.append(
                        ClipSlotPlan(
                            track_id=slot.track_id,
                            scene_index=fill_scene_idx,
                            clip=f_clip,
                            companion_clip=None,
                            has_stop=True,
                        )
                    )
                fill_scene_name = f"{base_name} [FILL]"
                notices.append(
                    ConversionNotice(
                        code="FILL_SCENE_CREATED",
                        message=f"Created extra scene {fill_scene_name!r} for FILL notes in {base_name}",
                        level="notice",
                        context=fill_scene_name,
                    )
                )
                scenes.append(
                    ScenePlan(
                        scene_id=f"sc{fill_scene_idx}",
                        scene_index=fill_scene_idx,
                        section_id=sec_id,
                        name=fill_scene_name,
                        base_name=base_name,
                        sub_index=sub_idx,
                        colour_hex=scene_colour,
                        num_repeats=num_repeats,
                        repeat_annotation="[FILL]",
                        is_fill_scene=True,
                        is_spill_scene=(sub_idx > 0),
                        slots=tuple(fill_slots),
                    )
                )

    return tuple(scenes), tuple(notices)
