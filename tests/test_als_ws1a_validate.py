"""Slice 1a validator tests: positive baselines + 10-way red-then-green mutation coverage."""

from __future__ import annotations

import copy
from pathlib import Path
import xml.etree.ElementTree as ET

import pytest

from deluge2daw.ableton import AlsValidationError, validate_als_file, validate_als_tree
from tests.helpers.faux_live import build_faux_live_tree, write_faux_live_als


def _add_valid_group_with_child(root: ET.Element) -> ET.Element:
    """Attach a valid GroupTrack + child AudioTrack (preceded by GroupTrack) to a faux Live tree."""
    live_set = root.find("LiveSet")
    assert live_set is not None
    tracks = live_set.find("Tracks")
    assert tracks is not None
    scenes = live_set.findall("Scenes/Scene")
    audio_src = tracks.find("AudioTrack")
    assert audio_src is not None

    # Create GroupTrack from AudioTrack structure
    group = copy.deepcopy(audio_src)
    group.tag = "GroupTrack"
    group.set("Id", "50")
    chain = group.find("DeviceChain")
    assert chain is not None
    main_seq = chain.find("MainSequencer")
    if main_seq is not None:
        chain.remove(main_seq)
    slots = ET.Element("Slots")
    for idx in range(len(scenes)):
        s = ET.SubElement(slots, "GroupTrackSlot", {"Id": str(idx)})
        ET.SubElement(s, "LomId", {"Value": "0"})
    chain_idx = list(group).index(chain)
    group.insert(chain_idx, slots)

    # Re-allocate all pointee IDs on group and child so they stay globally unique < NextPointeeId
    next_elem = live_set.find("NextPointeeId")
    assert next_elem is not None
    nxt = int(next_elem.attrib["Value"])
    for el in group.iter():
        if el.tag == "Pointee" or (el.tag.endswith("Target") and "Id" in el.attrib) or el.tag.startswith("ControllerTargets."):
            el.set("Id", str(nxt))
            nxt += 1

    child = copy.deepcopy(audio_src)
    child.set("Id", "51")
    for el in child.iter():
        if el.tag == "Pointee" or (el.tag.endswith("Target") and "Id" in el.attrib) or el.tag.startswith("ControllerTargets."):
            el.set("Id", str(nxt))
            nxt += 1
    tg = child.find("TrackGroupId")
    assert tg is not None
    tg.set("Value", "50")
    out_target = child.find("DeviceChain/AudioOutputRouting/Target")
    assert out_target is not None
    out_target.set("Value", "AudioOut/GroupTrack")

    next_elem.set("Value", str(nxt))

    # Insert GroupTrack + child before ReturnTracks
    first_ret = tracks.find("ReturnTrack")
    insert_at = list(tracks).index(first_ret) if first_ret is not None else len(list(tracks))
    tracks.insert(insert_at, group)
    tracks.insert(insert_at + 1, child)
    return root


def test_valid_live12_live11_group_and_mpe_trees_pass(tmp_path: Path) -> None:
    for ver in (12, 11):
        tree = _add_valid_group_with_child(build_faux_live_tree(live_version=ver, num_returns=2, num_scenes=2))
        # Add a valid PerNoteEventList referencing NoteId="1"
        midi_clip = tree.find(".//MidiClip")
        assert midi_clip is not None
        event_lists = midi_clip.find("Notes/PerNoteEventStore/EventLists")
        assert event_lists is not None
        ev_list = ET.SubElement(event_lists, "PerNoteEventList", {"Id": "0", "CC": "-2", "NoteId": "1"})
        ET.SubElement(ev_list, "Events")
        validate_als_tree(tree)

    als_path = write_faux_live_als(tmp_path / "valid12.als", live_version=12)
    validate_als_file(als_path)


def test_invariant_1_root_liveset_master_next_pointee() -> None:
    bad_root = ET.Element("NotAbleton")
    with pytest.raises(AlsValidationError, match="Expected root <Ableton>"):
        validate_als_tree(bad_root)

    root = build_faux_live_tree(live_version=12)
    ls = root.find("LiveSet")
    assert ls is not None
    main = ls.find("MainTrack")
    assert main is not None
    ls.remove(main)
    with pytest.raises(AlsValidationError, match="Missing <MainTrack>"):
        validate_als_tree(root)

    ls.append(main)
    np = ls.find("NextPointeeId")
    assert np is not None
    np.set("Value", "0")
    with pytest.raises(AlsValidationError, match="NextPointeeId"):
        validate_als_tree(root)

    np.set("Value", "999999")
    validate_als_tree(root)


def test_invariant_2_pointee_uniqueness_bound_and_dangling_ref() -> None:
    # 2a. Duplicate pointee ID
    root = build_faux_live_tree(live_version=12)
    targets = [el for el in root.iter("AutomationTarget")]
    assert len(targets) >= 2
    saved_id = targets[1].attrib["Id"]
    targets[1].set("Id", targets[0].attrib["Id"])
    with pytest.raises(AlsValidationError, match="Duplicate global pointee"):
        validate_als_tree(root)
    targets[1].set("Id", saved_id)
    validate_als_tree(root)

    # 2b. Pointee ID >= NextPointeeId
    np = root.find("LiveSet/NextPointeeId")
    assert np is not None
    orig_np = np.attrib["Value"]
    np.set("Value", saved_id)
    with pytest.raises(AlsValidationError, match="exceeds NextPointeeId"):
        validate_als_tree(root)
    np.set("Value", orig_np)
    validate_als_tree(root)

    # 2c. Dangling <PointeeId> on track AutomationEnvelope and on MidiClip ClipEnvelope
    pid_ref = root.find(".//AutomationEnvelope/EnvelopeTarget/PointeeId")
    assert pid_ref is not None
    orig_ref = pid_ref.attrib["Value"]
    pid_ref.set("Value", "987654")
    with pytest.raises(AlsValidationError, match="Dangling <PointeeId"):
        validate_als_tree(root)
    pid_ref.set("Value", orig_ref)
    validate_als_tree(root)

    clip_envs = root.find(".//MidiClip/Envelopes/Envelopes")
    assert clip_envs is not None
    bad_ce = ET.SubElement(clip_envs, "ClipEnvelope", {"Id": "0"})
    bad_et = ET.SubElement(bad_ce, "EnvelopeTarget")
    ET.SubElement(bad_et, "PointeeId", {"Value": "987655"})
    with pytest.raises(AlsValidationError, match="Dangling <PointeeId"):
        validate_als_tree(root)
    ct0 = root.find(".//MidiTrack/DeviceChain/MainSequencer/MidiControllers/ControllerTargets.0")
    assert ct0 is not None
    bad_pid = bad_et.find("PointeeId")
    assert bad_pid is not None
    bad_pid.set("Value", ct0.attrib["Id"])
    validate_als_tree(root)

    # Duplicate ClipEnvelope target PointeeId inside same clip fails
    dup_ce = ET.SubElement(clip_envs, "ClipEnvelope", {"Id": "1"})
    dup_et = ET.SubElement(dup_ce, "EnvelopeTarget")
    ET.SubElement(dup_et, "PointeeId", {"Value": ct0.attrib["Id"]})
    with pytest.raises(AlsValidationError, match="Duplicate ClipEnvelope target"):
        validate_als_tree(root)
    clip_envs.remove(dup_ce)
    clip_envs.remove(bad_ce)
    validate_als_tree(root)

    # 2d. Pointee missing Id attribute
    orig_t0_id = targets[0].attrib["Id"]
    del targets[0].attrib["Id"]
    with pytest.raises(AlsValidationError, match="Missing integer attribute/value"):
        validate_als_tree(root)
    targets[0].set("Id", orig_t0_id)
    validate_als_tree(root)


def test_invariant_3_duplicate_sibling_ids() -> None:
    root = build_faux_live_tree(live_version=12, num_scenes=2)
    scenes = root.findall("LiveSet/Scenes/Scene")
    orig = scenes[1].attrib["Id"]
    scenes[1].set("Id", scenes[0].attrib["Id"])
    with pytest.raises(AlsValidationError, match="Duplicate sibling Id"):
        validate_als_tree(root)
    scenes[1].set("Id", orig)
    validate_als_tree(root)

    # Duplicate Device Id on AudioTrack (Eq8 + Compressor2)
    devs = root.findall("LiveSet/Tracks/AudioTrack/DeviceChain/DeviceChain/Devices/*")
    assert len(devs) >= 2
    orig_dev_id = devs[1].attrib["Id"]
    devs[1].set("Id", devs[0].attrib["Id"])
    with pytest.raises(AlsValidationError, match="Duplicate sibling Id"):
        validate_als_tree(root)
    devs[1].set("Id", orig_dev_id)
    validate_als_tree(root)


def test_invariant_4_slot_count_parity_and_group_no_main_sequencer() -> None:
    root = build_faux_live_tree(live_version=12, num_scenes=2)
    main_slots = root.find("LiveSet/Tracks/MidiTrack/DeviceChain/MainSequencer/ClipSlotList")
    assert main_slots is not None
    extra_main = copy.deepcopy(main_slots[0])
    extra_main.set("Id", "98")
    main_slots.append(extra_main)
    with pytest.raises(AlsValidationError, match="MainSequencer has 3 ClipSlot"):
        validate_als_tree(root)
    main_slots.remove(extra_main)
    validate_als_tree(root)

    freeze_slots = root.find("LiveSet/Tracks/MidiTrack/DeviceChain/FreezeSequencer/ClipSlotList")
    assert freeze_slots is not None
    extra = copy.deepcopy(freeze_slots[0])
    extra.set("Id", "99")
    freeze_slots.append(extra)
    with pytest.raises(AlsValidationError, match="FreezeSequencer has 3 ClipSlot"):
        validate_als_tree(root)
    freeze_slots.remove(extra)
    validate_als_tree(root)

    # GroupTrack with wrong slot count / forbidden MainSequencer
    g_root = _add_valid_group_with_child(build_faux_live_tree(live_version=12, num_scenes=2))
    group = g_root.find("LiveSet/Tracks/GroupTrack")
    assert group is not None
    g_slots = group.find("Slots")
    assert g_slots is not None
    removed_gslot = g_slots[-1]
    g_slots.remove(removed_gslot)
    with pytest.raises(AlsValidationError, match="GroupTrackSlot"):
        validate_als_tree(g_root)
    g_slots.append(removed_gslot)
    validate_als_tree(g_root)

    chain = group.find("DeviceChain")
    assert chain is not None
    bogus_ms = ET.SubElement(chain, "MainSequencer")
    with pytest.raises(AlsValidationError, match="must not contain DeviceChain/MainSequencer"):
        validate_als_tree(g_root)
    chain.remove(bogus_ms)
    validate_als_tree(g_root)


def test_invariant_5_group_track_preceding_and_routing() -> None:
    root = _add_valid_group_with_child(build_faux_live_tree(live_version=12, num_scenes=2))
    tracks = root.find("LiveSet/Tracks")
    assert tracks is not None
    group = tracks.find("GroupTrack")
    assert group is not None
    child = [t for t in tracks if t.tag == "AudioTrack" and t.attrib["Id"] == "51"][0]

    # Child placed BEFORE GroupTrack fails
    tracks.remove(child)
    tracks.insert(0, child)
    with pytest.raises(AlsValidationError, match="not an earlier GroupTrack"):
        validate_als_tree(root)
    tracks.remove(child)
    tracks.insert(list(tracks).index(group) + 1, child)
    validate_als_tree(root)

    # Child with wrong AudioOutputRouting fails
    target = child.find("DeviceChain/AudioOutputRouting/Target")
    assert target is not None
    target.set("Value", "AudioOut/Main")
    with pytest.raises(AlsValidationError, match="AudioOut/GroupTrack"):
        validate_als_tree(root)
    target.set("Value", "AudioOut/GroupTrack")
    validate_als_tree(root)


def test_invariant_6_return_track_and_send_parity() -> None:
    root = build_faux_live_tree(live_version=12, num_returns=2)
    sends_pre = root.find("LiveSet/SendsPre")
    assert sends_pre is not None
    removed_pre = sends_pre[-1]
    sends_pre.remove(removed_pre)
    with pytest.raises(AlsValidationError, match="SendsPre count mismatch"):
        validate_als_tree(root)
    sends_pre.append(removed_pre)
    validate_als_tree(root)

    # Track missing a TrackSendHolder fails
    midi_sends = root.find("LiveSet/Tracks/MidiTrack/DeviceChain/Mixer/Sends")
    assert midi_sends is not None
    removed_holder = midi_sends[-1]
    midi_sends.remove(removed_holder)
    with pytest.raises(AlsValidationError, match="TrackSendHolder"):
        validate_als_tree(root)
    midi_sends.append(removed_holder)
    validate_als_tree(root)


def test_invariant_7_dual_tempo_sync() -> None:
    root = build_faux_live_tree(live_version=12, bpm=128.0)
    manual = root.find("LiveSet/MainTrack/DeviceChain/Mixer/Tempo/Manual")
    assert manual is not None
    manual.set("Value", "140")
    with pytest.raises(AlsValidationError, match="Dual tempo mismatch"):
        validate_als_tree(root)
    manual.set("Value", "128.0")
    validate_als_tree(root)


def test_invariant_8_midi_clip_note_id_and_next_id() -> None:
    root = build_faux_live_tree(live_version=12)
    next_id = root.find(".//MidiClip/Notes/NoteIdGenerator/NextId")
    assert next_id is not None
    next_id.set("Value", "1")
    with pytest.raises(AlsValidationError, match="NoteIdGenerator/NextId"):
        validate_als_tree(root)
    next_id.set("Value", "2")
    validate_als_tree(root)

    # Duplicate NoteId
    kt_notes = root.find(".//MidiClip/Notes/KeyTracks/KeyTrack/Notes")
    assert kt_notes is not None
    dup = copy.deepcopy(kt_notes[0])
    kt_notes.append(dup)
    with pytest.raises(AlsValidationError, match="Duplicate NoteId=1"):
        validate_als_tree(root)
    kt_notes.remove(dup)
    validate_als_tree(root)


def test_invariant_9_audio_clip_fileref_path_hygiene() -> None:
    root = build_faux_live_tree(live_version=12)
    fref = root.find(".//AudioClip/SampleRef/FileRef")
    assert fref is not None
    rel_path = fref.find("RelativePath")
    abs_path = fref.find("Path")
    last_mod = root.find(".//AudioClip/SampleRef/LastModDate")
    assert rel_path is not None and abs_path is not None and last_mod is not None

    rel_path.set("Value", "/abs/Samples/Imported/stub.wav")
    with pytest.raises(AlsValidationError, match="clean POSIX relative path"):
        validate_als_tree(root)
    rel_path.set("Value", "Samples/Imported/../leak.wav")
    with pytest.raises(AlsValidationError, match="clean POSIX relative path"):
        validate_als_tree(root)
    rel_path.set("Value", "Samples/Imported/stub.wav")

    abs_path.set("Value", "/Users/dev/secret/stub.wav")
    with pytest.raises(AlsValidationError, match="Path must be empty"):
        validate_als_tree(root)
    abs_path.set("Value", "")

    last_mod.set("Value", "1700000000")
    with pytest.raises(AlsValidationError, match="LastModDate must be '0'"):
        validate_als_tree(root)
    last_mod.set("Value", "0")
    validate_als_tree(root)


def test_invariant_10_per_note_event_list_and_vst3_uid_int32() -> None:
    root = build_faux_live_tree(live_version=12, include_devices=True)
    # 10a. Dangling PerNoteEventList/@NoteId, duplicate PerNoteEventList/@Id, and invalid PerNoteEvent float
    event_lists = root.find(".//MidiClip/Notes/PerNoteEventStore/EventLists")
    assert event_lists is not None
    bad_ev = ET.SubElement(event_lists, "PerNoteEventList", {"Id": "0", "CC": "-2", "NoteId": "999"})
    with pytest.raises(AlsValidationError, match="PerNoteEventList references missing NoteId=999"):
        validate_als_tree(root)
    bad_ev.set("NoteId", "1")
    validate_als_tree(root)

    dup_ev = ET.SubElement(event_lists, "PerNoteEventList", {"Id": "0", "CC": "74", "NoteId": "1"})
    with pytest.raises(AlsValidationError, match="Duplicate sibling Id=0"):
        validate_als_tree(root)
    event_lists.remove(dup_ev)
    validate_als_tree(root)

    ev_container = ET.SubElement(bad_ev, "Events")
    bad_pne = ET.SubElement(ev_container, "PerNoteEvent", {"TimeOffset": "0", "Value": "nan"})
    with pytest.raises(AlsValidationError, match="Non-finite float"):
        validate_als_tree(root)
    bad_pne.set("Value", "1.5")
    validate_als_tree(root)

    # 10b. Unsigned uint32 overflow in Vst3PluginInfo/Uid/Fields.0 (0xABCDEF01 = 2882399999 > int32 max)
    field0 = root.find(".//Vst3PluginInfo/Uid/Fields.0")
    assert field0 is not None
    orig_val = field0.attrib["Value"]
    field0.set("Value", "2882400001")
    with pytest.raises(AlsValidationError, match="out of signed int32 range"):
        validate_als_tree(root)
    field0.set("Value", orig_val)
    validate_als_tree(root)
