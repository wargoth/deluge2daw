"""Structural and semantic invariant validator for Ableton Live (`.als`) XML trees and files."""

from __future__ import annotations

import gzip
import math
from pathlib import Path
import xml.etree.ElementTree as ET
import zlib

from deluge2daw.ableton.ids import is_pointee_tag

_INT32_MIN = -(1 << 31)
_INT32_MAX = (1 << 31) - 1
_VALID_TRACK_TAGS: frozenset[str] = frozenset({"MidiTrack", "AudioTrack", "GroupTrack", "ReturnTrack"})


class AlsValidationError(ValueError):
    """Raised when an Ableton Live `.als` XML tree or file violates structural invariants."""


def _parse_int(value: str | None, *, context: str) -> int:
    if value is None:
        raise AlsValidationError(f"Missing integer attribute/value at {context}")
    try:
        return int(value)
    except ValueError as exc:
        raise AlsValidationError(f"Invalid integer {value!r} at {context}") from exc


def _parse_float(value: str | None, *, context: str) -> float:
    if value is None:
        raise AlsValidationError(f"Missing float attribute/value at {context}")
    try:
        parsed = float(value)
    except ValueError as exc:
        raise AlsValidationError(f"Invalid float {value!r} at {context}") from exc
    if not math.isfinite(parsed):
        raise AlsValidationError(f"Non-finite float {value!r} at {context}")
    return parsed


def _check_unique_sibling_ids(
    parent: ET.Element | None,
    *,
    context: str,
    child_tags: frozenset[str] | None = None,
) -> None:
    if parent is None:
        return
    seen: set[int] = set()
    for child in parent:
        if child_tags is not None and child.tag not in child_tags:
            continue
        raw_id = child.get("Id")
        if raw_id is None:
            raise AlsValidationError(f"Missing Id attribute on <{child.tag}> under {context}")
        sid = _parse_int(raw_id, context=f"{context}/<{child.tag}>")
        if sid in seen:
            raise AlsValidationError(f"Duplicate sibling Id={sid} under {context}/<{child.tag}>")
        seen.add(sid)


def _validate_root_and_master(root: ET.Element) -> tuple[ET.Element, ET.Element, int]:
    """Invariant 1: <Ableton>/<LiveSet>/[MainTrack|MasterTrack] + integer <NextPointeeId Value="N"/>."""
    if root.tag != "Ableton":
        raise AlsValidationError(f"Expected root <Ableton>, got <{root.tag}>")
    live_set = root.find("LiveSet")
    if live_set is None:
        raise AlsValidationError("Missing <LiveSet> under <Ableton>")

    main_track = live_set.find("MainTrack")
    master_track = live_set.find("MasterTrack")
    if main_track is not None and master_track is not None:
        raise AlsValidationError("Ambiguous master track: both <MainTrack> and <MasterTrack> present")
    bus_track = main_track if main_track is not None else master_track
    if bus_track is None:
        raise AlsValidationError("Missing <MainTrack> (Live 12) or <MasterTrack> (Live 11) in <LiveSet>")

    next_pointee_elem = live_set.find("NextPointeeId")
    if next_pointee_elem is None:
        raise AlsValidationError("Missing <NextPointeeId> in <LiveSet>")
    next_pointee_id = _parse_int(next_pointee_elem.get("Value"), context="LiveSet/NextPointeeId/@Value")
    if next_pointee_id < 1:
        raise AlsValidationError(f"NextPointeeId must be >= 1, got {next_pointee_id}")
    return live_set, bus_track, next_pointee_id


def _validate_pointees(live_set: ET.Element, next_pointee_id: int) -> None:
    """Invariant 2: Global pointee ID uniqueness, max < NextPointeeId, and PointeeId referential integrity."""
    pointee_ids: set[int] = set()
    for elem in live_set.iter():
        if is_pointee_tag(elem.tag):
            pid = _parse_int(elem.get("Id"), context=f"<{elem.tag}>/@Id")
            if pid in pointee_ids:
                raise AlsValidationError(f"Duplicate global pointee Id={pid} on <{elem.tag}>")
            if pid >= next_pointee_id:
                raise AlsValidationError(
                    f"Pointee <{elem.tag} Id={pid}> exceeds NextPointeeId={next_pointee_id}"
                )
            pointee_ids.add(pid)

    for ref in live_set.iter("PointeeId"):
        target_id = _parse_int(ref.get("Value"), context="PointeeId/@Value")
        if target_id not in pointee_ids:
            raise AlsValidationError(
                f"Dangling <PointeeId Value={target_id!r}/>: no matching pointee element in LiveSet"
            )


def _validate_envelope_container(
    envs_elem: ET.Element | None,
    *,
    context: str,
    envelope_tag: str,
) -> None:
    if envs_elem is None:
        return
    _check_unique_sibling_ids(
        envs_elem,
        context=context,
        child_tags=frozenset({envelope_tag}),
    )
    seen_targets: set[str] = set()
    for env in envs_elem.findall(envelope_tag):
        env_id = env.get("Id", "?")
        env_ctx = f"{context}/{envelope_tag}[Id={env_id}]"
        pid_el = env.find("EnvelopeTarget/PointeeId")
        if pid_el is None:
            raise AlsValidationError(f"Missing EnvelopeTarget/PointeeId in {env_ctx}")
        pid_val = _parse_int(pid_el.get("Value"), context=f"{env_ctx}/EnvelopeTarget/PointeeId/@Value")
        pid_str = str(pid_val)
        if pid_str in seen_targets:
            raise AlsValidationError(f"Duplicate {envelope_tag} target PointeeId={pid_val} under {context}")
        seen_targets.add(pid_str)

        events = env.find("Automation/Events")
        if events is None:
            continue
        _check_unique_sibling_ids(
            events,
            context=f"{env_ctx}/Automation/Events",
            child_tags=frozenset({"FloatEvent", "EnumEvent"}),
        )
        for ev in events:
            if ev.tag in ("FloatEvent", "EnumEvent"):
                _parse_float(ev.get("Time"), context=f"{env_ctx}/{ev.tag}/@Time")
                _parse_float(ev.get("Value"), context=f"{env_ctx}/{ev.tag}/@Value")


def _validate_tracks_slots_groups_sends(live_set: ET.Element) -> None:
    """Invariants 3, 4, 5, 6: sibling IDs, ClipSlot/GroupTrackSlot parity, GroupTrack order/routing, Sends."""
    tracks_elem = live_set.find("Tracks")
    if tracks_elem is None:
        raise AlsValidationError("Missing <Tracks> in <LiveSet>")
    scenes_elem = live_set.find("Scenes")
    if scenes_elem is None:
        raise AlsValidationError("Missing <Scenes> in <LiveSet>")

    _check_unique_sibling_ids(tracks_elem, context="LiveSet/Tracks", child_tags=_VALID_TRACK_TAGS)
    _check_unique_sibling_ids(scenes_elem, context="LiveSet/Scenes", child_tags=frozenset({"Scene"}))
    num_scenes = len(scenes_elem.findall("Scene"))

    return_tracks = tracks_elem.findall("ReturnTrack")
    num_returns = len(return_tracks)
    sends_pre = live_set.find("SendsPre")
    pre_bools = sends_pre.findall("SendPreBool") if sends_pre is not None else []
    if len(pre_bools) != num_returns:
        raise AlsValidationError(
            f"SendsPre count mismatch: {len(pre_bools)} SendPreBool(s) for {num_returns} ReturnTrack(s)"
        )
    _check_unique_sibling_ids(sends_pre, context="LiveSet/SendsPre", child_tags=frozenset({"SendPreBool"}))

    seen_group_ids: set[int] = set()
    for idx, track in enumerate(list(tracks_elem)):
        if track.tag not in _VALID_TRACK_TAGS:
            continue
        track_id = _parse_int(track.get("Id"), context=f"Tracks/{track.tag}[{idx}]/@Id")

        # Sibling IDs & envelope integrity on track automation envelopes and devices
        _validate_envelope_container(
            track.find("AutomationEnvelopes/Envelopes"),
            context=f"{track.tag}[Id={track_id}]/AutomationEnvelopes/Envelopes",
            envelope_tag="AutomationEnvelope",
        )
        _check_unique_sibling_ids(
            track.find("DeviceChain/DeviceChain/Devices"),
            context=f"{track.tag}[Id={track_id}]/Devices",
        )

        # Send holder parity (Invariant 6)
        sends_elem = track.find("DeviceChain/Mixer/Sends")
        holders = sends_elem.findall("TrackSendHolder") if sends_elem is not None else []
        if len(holders) != num_returns:
            raise AlsValidationError(
                f"{track.tag}[Id={track_id}] has {len(holders)} TrackSendHolder(s), "
                f"expected {num_returns} to match ReturnTracks"
            )
        _check_unique_sibling_ids(
            sends_elem,
            context=f"{track.tag}[Id={track_id}]/Mixer/Sends",
            child_tags=frozenset({"TrackSendHolder"}),
        )

        # GroupTrack membership & preceding-order check (Invariant 5)
        tg_elem = track.find("TrackGroupId")
        if tg_elem is not None:
            tg_val = _parse_int(tg_elem.get("Value"), context=f"{track.tag}[Id={track_id}]/TrackGroupId")
            if tg_val != -1:
                if tg_val not in seen_group_ids:
                    raise AlsValidationError(
                        f"{track.tag}[Id={track_id}] references TrackGroupId={tg_val} "
                        "which is not an earlier GroupTrack"
                    )
                out_target = track.find("DeviceChain/AudioOutputRouting/Target")
                target_val = out_target.get("Value") if out_target is not None else None
                if target_val != "AudioOut/GroupTrack":
                    raise AlsValidationError(
                        f"Grouped {track.tag}[Id={track_id}] must route AudioOutputRouting/Target "
                        f"to 'AudioOut/GroupTrack', got {target_val!r}"
                    )

        # ClipSlot / GroupTrackSlot parity & arrangement clip sibling IDs (Invariants 3 & 4)
        if track.tag in ("MidiTrack", "AudioTrack"):
            main_seq = track.find("DeviceChain/MainSequencer")
            freeze_seq = track.find("DeviceChain/FreezeSequencer")
            main_slots = main_seq.find("ClipSlotList") if main_seq is not None else None
            freeze_slots = freeze_seq.find("ClipSlotList") if freeze_seq is not None else None
            main_count = len(main_slots.findall("ClipSlot")) if main_slots is not None else 0
            freeze_count = len(freeze_slots.findall("ClipSlot")) if freeze_slots is not None else 0
            if main_count != num_scenes:
                raise AlsValidationError(
                    f"{track.tag}[Id={track_id}] MainSequencer has {main_count} ClipSlot(s), "
                    f"expected {num_scenes}"
                )
            if freeze_count != num_scenes:
                raise AlsValidationError(
                    f"{track.tag}[Id={track_id}] FreezeSequencer has {freeze_count} ClipSlot(s), "
                    f"expected {num_scenes}"
                )
            _check_unique_sibling_ids(
                main_slots,
                context=f"{track.tag}[Id={track_id}]/MainSequencer/ClipSlotList",
                child_tags=frozenset({"ClipSlot"}),
            )
            _check_unique_sibling_ids(
                freeze_slots,
                context=f"{track.tag}[Id={track_id}]/FreezeSequencer/ClipSlotList",
                child_tags=frozenset({"ClipSlot"}),
            )
            arr_events_path = (
                "DeviceChain/MainSequencer/ClipTimeable/ArrangerAutomation/Events"
                if track.tag == "MidiTrack"
                else "DeviceChain/MainSequencer/Sample/ArrangerAutomation/Events"
            )
            _check_unique_sibling_ids(
                track.find(arr_events_path),
                context=f"{track.tag}[Id={track_id}]/{arr_events_path}",
                child_tags=frozenset({"MidiClip", "AudioClip"}),
            )
        elif track.tag == "GroupTrack":
            if track.find("DeviceChain/MainSequencer") is not None:
                raise AlsValidationError(
                    f"GroupTrack[Id={track_id}] must not contain DeviceChain/MainSequencer"
                )
            slots_elem = track.find("Slots")
            group_slots = slots_elem.findall("GroupTrackSlot") if slots_elem is not None else []
            if len(group_slots) != num_scenes:
                raise AlsValidationError(
                    f"GroupTrack[Id={track_id}] Slots has {len(group_slots)} GroupTrackSlot(s), "
                    f"expected {num_scenes}"
                )
            _check_unique_sibling_ids(
                slots_elem,
                context=f"GroupTrack[Id={track_id}]/Slots",
                child_tags=frozenset({"GroupTrackSlot"}),
            )
            seen_group_ids.add(track_id)


def _validate_locators_and_bus(live_set: ET.Element, bus_track: ET.Element) -> None:
    """Invariants 3 & 7: Locator sibling IDs, bus envelopes/devices, and dual Tempo sync."""
    _check_unique_sibling_ids(
        live_set.find("Locators/Locators"),
        context="LiveSet/Locators/Locators",
        child_tags=frozenset({"Locator"}),
    )
    _validate_envelope_container(
        bus_track.find("AutomationEnvelopes/Envelopes"),
        context=f"{bus_track.tag}/AutomationEnvelopes/Envelopes",
        envelope_tag="AutomationEnvelope",
    )
    _check_unique_sibling_ids(
        bus_track.find("DeviceChain/DeviceChain/Devices"),
        context=f"{bus_track.tag}/Devices",
    )

    tempo_elem = bus_track.find("DeviceChain/Mixer/Tempo")
    if tempo_elem is None:
        raise AlsValidationError(f"Missing {bus_track.tag}/DeviceChain/Mixer/Tempo")
    manual_elem = tempo_elem.find("Manual")
    manual_bpm = _parse_float(
        manual_elem.get("Value") if manual_elem is not None else None,
        context=f"{bus_track.tag}/Mixer/Tempo/Manual/@Value",
    )
    if manual_bpm <= 0:
        raise AlsValidationError(f"Tempo Manual value must be > 0, got {manual_bpm}")

    tempo_target = tempo_elem.find("AutomationTarget")
    tempo_target_id = tempo_target.get("Id") if tempo_target is not None else None
    if tempo_target_id is not None:
        for env in bus_track.findall("AutomationEnvelopes/Envelopes/AutomationEnvelope"):
            pid = env.find("EnvelopeTarget/PointeeId")
            if pid is not None and pid.get("Value") == tempo_target_id:
                events = env.find("Automation/Events")
                if events is not None:
                    _check_unique_sibling_ids(
                        events,
                        context=f"{bus_track.tag}/TempoEnvelope/Events",
                        child_tags=frozenset({"FloatEvent"}),
                    )
                    for ev in events.findall("FloatEvent"):
                        ev_bpm = _parse_float(ev.get("Value"), context="Tempo FloatEvent/@Value")
                        if not math.isclose(ev_bpm, manual_bpm, rel_tol=1e-6, abs_tol=1e-6):
                            raise AlsValidationError(
                                f"Dual tempo mismatch: Tempo/Manual={manual_bpm} vs "
                                f"Tempo AutomationEnvelope FloatEvent={ev_bpm}"
                            )


def _validate_midi_clips(live_set: ET.Element) -> None:
    """Invariants 3, 8, 10: KeyTrack/Note/RemoteableTimeSignature IDs, NoteIdGenerator, PerNoteEventList."""
    for clip_idx, clip in enumerate(live_set.iter("MidiClip")):
        ctx = f"MidiClip[{clip_idx}]"
        _check_unique_sibling_ids(
            clip.find("TimeSignature/TimeSignatures"),
            context=f"{ctx}/TimeSignatures",
            child_tags=frozenset({"RemoteableTimeSignature"}),
        )
        _validate_envelope_container(
            clip.find("Envelopes/Envelopes"),
            context=f"{ctx}/Envelopes",
            envelope_tag="ClipEnvelope",
        )

        key_tracks = clip.find("Notes/KeyTracks")
        _check_unique_sibling_ids(key_tracks, context=f"{ctx}/KeyTracks", child_tags=frozenset({"KeyTrack"}))

        note_ids: set[int] = set()
        if key_tracks is not None:
            for kt in key_tracks.findall("KeyTrack"):
                notes_elem = kt.find("Notes")
                if notes_elem is None:
                    continue
                for note in notes_elem.findall("MidiNoteEvent"):
                    nid = _parse_int(note.get("NoteId"), context=f"{ctx}/MidiNoteEvent/@NoteId")
                    if nid in note_ids:
                        raise AlsValidationError(f"Duplicate NoteId={nid} inside {ctx}")
                    note_ids.add(nid)

        if note_ids:
            gen_next = clip.find("Notes/NoteIdGenerator/NextId")
            next_nid = _parse_int(
                gen_next.get("Value") if gen_next is not None else None,
                context=f"{ctx}/Notes/NoteIdGenerator/NextId/@Value",
            )
            max_nid = max(note_ids)
            if next_nid <= max_nid:
                raise AlsValidationError(
                    f"{ctx} NoteIdGenerator/NextId={next_nid} must be > max(NoteId)={max_nid}"
                )

        # PerNoteEventList @NoteId referential integrity & sibling Id uniqueness (Invariant 10)
        event_lists = clip.find("Notes/PerNoteEventStore/EventLists")
        if event_lists is not None:
            _check_unique_sibling_ids(
                event_lists,
                context=f"{ctx}/PerNoteEventStore/EventLists",
                child_tags=frozenset({"PerNoteEventList"}),
            )
            for ev_list in event_lists.findall("PerNoteEventList"):
                ref_nid = _parse_int(ev_list.get("NoteId"), context=f"{ctx}/PerNoteEventList/@NoteId")
                if ref_nid not in note_ids:
                    raise AlsValidationError(
                        f"{ctx} PerNoteEventList references missing NoteId={ref_nid}"
                    )
                _parse_int(ev_list.get("CC"), context=f"{ctx}/PerNoteEventList/@CC")
                events_el = ev_list.find("Events")
                if events_el is not None:
                    for pne in events_el.findall("PerNoteEvent"):
                        _parse_float(pne.get("TimeOffset"), context=f"{ctx}/PerNoteEvent/@TimeOffset")
                        _parse_float(pne.get("Value"), context=f"{ctx}/PerNoteEvent/@Value")


def _validate_audio_clips(live_set: ET.Element) -> None:
    """Invariants 3 & 9: WarpMarker/RemoteableTimeSignature IDs and FileRef path hygiene."""
    for clip_idx, clip in enumerate(live_set.iter("AudioClip")):
        ctx = f"AudioClip[{clip_idx}]"
        _check_unique_sibling_ids(
            clip.find("TimeSignature/TimeSignatures"),
            context=f"{ctx}/TimeSignatures",
            child_tags=frozenset({"RemoteableTimeSignature"}),
        )
        _check_unique_sibling_ids(
            clip.find("WarpMarkers"),
            context=f"{ctx}/WarpMarkers",
            child_tags=frozenset({"WarpMarker"}),
        )
        _validate_envelope_container(
            clip.find("Envelopes/Envelopes"),
            context=f"{ctx}/Envelopes",
            envelope_tag="ClipEnvelope",
        )

        sample_ref = clip.find("SampleRef")
        if sample_ref is None:
            continue
        last_mod = sample_ref.find("LastModDate")
        if last_mod is None or last_mod.get("Value") != "0":
            actual_mod = last_mod.get("Value") if last_mod is not None else None
            raise AlsValidationError(
                f"{ctx} SampleRef/LastModDate must be '0' for determinism, got {actual_mod!r}"
            )
        file_ref = sample_ref.find("FileRef")
        if file_ref is None:
            raise AlsValidationError(f"{ctx} SampleRef missing FileRef")
        rel_type_elem = file_ref.find("RelativePathType")
        rel_type = rel_type_elem.get("Value") if rel_type_elem is not None else None
        if rel_type == "1":
            rel_path_elem = file_ref.find("RelativePath")
            rel_path = rel_path_elem.get("Value", "") if rel_path_elem is not None else ""
            if (
                not rel_path
                or rel_path.startswith("/")
                or "\\" in rel_path
                or ":" in rel_path.split("/")[0]
                or ".." in rel_path.split("/")
            ):
                raise AlsValidationError(
                    f"{ctx} bundled FileRef RelativePath must be clean POSIX relative path, got {rel_path!r}"
                )
            path_elem = file_ref.find("Path")
            abs_path_val = path_elem.get("Value", "") if path_elem is not None else ""
            if abs_path_val != "":
                raise AlsValidationError(
                    f"{ctx} bundled FileRef Path must be empty (''), got {abs_path_val!r}"
                )


def _validate_vst3_plugins(live_set: ET.Element) -> None:
    """Invariant 10: Vst3PluginInfo and Vst3Preset Uid/Fields.0..3 must be signed int32 and DeviceType in {1, 2}."""
    for idx, pd in enumerate(live_set.iter("PluginDevice")):
        info = pd.find("PluginDesc/Vst3PluginInfo")
        if info is None:
            continue
        info_dt_el = info.find("DeviceType")
        info_dt = _parse_int(
            info_dt_el.get("Value") if info_dt_el is not None else None,
            context=f"PluginDevice[{idx}]/Vst3PluginInfo/DeviceType/@Value",
        )
        if info_dt not in (1, 2):
            raise AlsValidationError(
                f"PluginDevice[{idx}]/Vst3PluginInfo/DeviceType must be 1 or 2, got {info_dt}"
            )
        preset = info.find("Preset/Vst3Preset")
        if preset is not None:
            preset_dt_el = preset.find("DeviceType")
            preset_dt = _parse_int(
                preset_dt_el.get("Value") if preset_dt_el is not None else None,
                context=f"PluginDevice[{idx}]/Vst3Preset/DeviceType/@Value",
            )
            if preset_dt != info_dt:
                raise AlsValidationError(
                    f"PluginDevice[{idx}] DeviceType mismatch: Vst3PluginInfo={info_dt} != Vst3Preset={preset_dt}"
                )
            proc_el = preset.find("ProcessorState")
            if proc_el is not None and "Value" in proc_el.attrib:
                raise AlsValidationError(
                    f"PluginDevice[{idx}]/Vst3Preset/ProcessorState must store hex as element text, "
                    "not a Value attribute"
                )

        plist = pd.find("ParameterList")
        if plist is not None:
            _check_unique_sibling_ids(
                plist,
                context=f"PluginDevice[{idx}]/ParameterList",
                child_tags=frozenset({"PluginFloatParameter"}),
            )

    for idx, container in enumerate((*live_set.iter("Vst3PluginInfo"), *live_set.iter("Vst3Preset"))):
        uid = container.find("Uid")
        if uid is None:
            raise AlsValidationError(f"Missing <Uid> in <{container.tag}>[{idx}]")
        for field_idx in range(4):
            field_elem = uid.find(f"Fields.{field_idx}")
            if field_elem is None:
                raise AlsValidationError(f"Missing <Fields.{field_idx}> in <{container.tag}>[{idx}]/Uid")
            val = _parse_int(
                field_elem.get("Value"),
                context=f"{container.tag}[{idx}]/Uid/Fields.{field_idx}/@Value",
            )
            if not (_INT32_MIN <= val <= _INT32_MAX):
                raise AlsValidationError(
                    f"{container.tag}[{idx}]/Uid/Fields.{field_idx}={val} out of signed int32 range "
                    f"[{_INT32_MIN}, {_INT32_MAX}]"
                )


def validate_als_tree(root: ET.Element) -> None:
    """Validate all 10 Ableton Live `.als` structural and semantic invariants on `root`."""
    live_set, bus_track, next_pointee_id = _validate_root_and_master(root)
    _validate_pointees(live_set, next_pointee_id)
    _validate_tracks_slots_groups_sends(live_set)
    _validate_locators_and_bus(live_set, bus_track)
    _validate_midi_clips(live_set)
    _validate_audio_clips(live_set)
    _validate_vst3_plugins(live_set)


def validate_als_bytes(data: bytes) -> ET.Element:
    """Decompress (if gzipped), parse, and validate `.als` bytes; return root `<Ableton>` element."""
    if data[:2] == b"\x1f\x8b":
        try:
            xml_bytes = gzip.decompress(data)
        except (OSError, EOFError, zlib.error) as exc:
            raise AlsValidationError(f"Corrupt gzip data in .als payload: {exc}") from exc
    else:
        xml_bytes = data
    try:
        root = ET.fromstring(xml_bytes)
    except ET.ParseError as exc:
        raise AlsValidationError(f"Malformed XML in .als payload: {exc}") from exc
    validate_als_tree(root)
    return root


def validate_als_file(als_path: str | Path) -> ET.Element:
    """Read, decompress, parse, and validate an `.als` file on disk."""
    path = Path(als_path)
    if not path.is_file():
        raise AlsValidationError(f".als file not found: {path}")
    try:
        raw = path.read_bytes()
    except OSError as exc:
        raise AlsValidationError(f"Unable to read .als file {path}: {exc}") from exc
    return validate_als_bytes(raw)
