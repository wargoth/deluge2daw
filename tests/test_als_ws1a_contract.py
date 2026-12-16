"""Slice 1a contract tests: PointeeAllocator, colors, template loader, and discovery."""

from __future__ import annotations

import copy
from pathlib import Path
import xml.etree.ElementTree as ET

import pytest

from deluge2daw.ableton import (
    ABLETON_PALETTE_RGB,
    AlsTemplateLibrary,
    PointeeAllocator,
    TemplateError,
    assign_sequential_sibling_ids,
    discover_live_template,
    is_pointee_tag,
    nearest_ableton_color_index,
    next_sibling_id,
    validate_als_tree,
)
from deluge2daw.semantics.session import DEFAULT_SECTION_COLOURS, deluge_hue_to_hex
from tests.helpers.faux_live import build_faux_live_als_bytes, build_faux_live_tree, write_faux_live_als


def test_pointee_tag_classification() -> None:
    assert is_pointee_tag("Pointee")
    assert is_pointee_tag("AutomationTarget")
    assert is_pointee_tag("ModulationTarget")
    assert is_pointee_tag("VolumeModulationTarget")
    assert is_pointee_tag("ControllerTargets.0")
    assert is_pointee_tag("ControllerTargets.130")
    assert not is_pointee_tag("Target")
    assert not is_pointee_tag("EnvelopeTarget")
    assert not is_pointee_tag("KeyNoteTarget")
    assert not is_pointee_tag("MidiTrack")


def test_pointee_allocator_clone_10x_preserves_internal_links_and_uniqueness() -> None:
    root = build_faux_live_tree(live_version=12, num_returns=2, num_scenes=2)
    live_set = root.find("LiveSet")
    assert live_set is not None

    # Build a synthetic track subtree with internal PointeeId links (e.g. Track AutomationEnvelope -> Volume)
    tracks = live_set.find("Tracks")
    assert tracks is not None
    proto_midi = tracks.find("MidiTrack")
    assert proto_midi is not None
    proto = copy.deepcopy(proto_midi)
    vol_at = proto.find("DeviceChain/Mixer/Volume/AutomationTarget")
    assert vol_at is not None
    orig_vol_id = int(vol_at.attrib["Id"])
    envelopes = proto.find("AutomationEnvelopes/Envelopes")
    assert envelopes is not None
    env = ET.SubElement(envelopes, "AutomationEnvelope", {"Id": "0"})
    et_target = ET.SubElement(env, "EnvelopeTarget")
    ET.SubElement(et_target, "PointeeId", {"Value": str(orig_vol_id)})

    allocator = PointeeAllocator(live_set)
    seen_vol_ids: set[int] = {orig_vol_id}

    for clone_idx in range(10):
        cloned = copy.deepcopy(proto)
        cloned.set("Id", str(next_sibling_id(tracks)))
        id_map = allocator.renumber_subtree(cloned)
        assert orig_vol_id in id_map
        new_vol_id = id_map[orig_vol_id]
        assert new_vol_id not in seen_vol_ids
        seen_vol_ids.add(new_vol_id)

        cloned_vol_at = cloned.find("DeviceChain/Mixer/Volume/AutomationTarget")
        cloned_ref = cloned.find("AutomationEnvelopes/Envelopes/AutomationEnvelope/EnvelopeTarget/PointeeId")
        assert cloned_vol_at is not None and cloned_ref is not None
        assert int(cloned_vol_at.attrib["Id"]) == new_vol_id
        assert int(cloned_ref.attrib["Value"]) == new_vol_id

        tracks.append(cloned)
        # Re-order ReturnTracks after regular tracks just like builder will
        returns = tracks.findall("ReturnTrack")
        for rt in returns:
            tracks.remove(rt)
            tracks.append(rt)
        assert clone_idx >= 0

    next_elem = live_set.find("NextPointeeId")
    assert next_elem is not None
    assert int(next_elem.attrib["Value"]) == allocator.next_id

    # Full global pointee uniqueness + NextPointeeId bound passes validator
    validate_als_tree(root)


def test_sibling_id_helpers() -> None:
    parent = ET.Element("Scenes")
    assert next_sibling_id(parent, "Scene") == 0
    ET.SubElement(parent, "Scene", {"Id": "2"})
    ET.SubElement(parent, "Scene", {"Id": "5"})
    assert next_sibling_id(parent, "Scene") == 6
    nxt = assign_sequential_sibling_ids(parent, "Scene", start=0)
    assert nxt == 2
    assert [child.get("Id") for child in parent] == ["0", "1"]


def test_ableton_70_color_palette_mapping() -> None:
    assert len(ABLETON_PALETTE_RGB) == 70
    # Exact black/white/red/yellow/palette anchors
    assert nearest_ableton_color_index("#FFFFFF") == 13
    assert nearest_ableton_color_index("#000000") == 69
    assert nearest_ableton_color_index("#FF3636") == 14
    assert nearest_ableton_color_index("#3C3C3C") == 69
    assert nearest_ableton_color_index("#fff") == 13

    for hex_color in DEFAULT_SECTION_COLOURS:
        idx = nearest_ableton_color_index(hex_color)
        assert 0 <= idx <= 69

    for hue in range(0, 192, 8):
        idx = nearest_ableton_color_index(deluge_hue_to_hex(hue))
        assert 0 <= idx <= 69

    with pytest.raises(ValueError, match="Invalid hex color"):
        nearest_ableton_color_index("not-a-color")


def test_template_loader_live12_live11_and_zero_return(tmp_path: Path) -> None:
    als12_path = write_faux_live_als(tmp_path / "live12.als", live_version=12, num_returns=2)
    tpl12 = AlsTemplateLibrary.from_als_path(als12_path)
    assert tpl12.is_live_12 is True
    assert tpl12.master_tag == "MainTrack"
    assert tpl12.main_out_target == "AudioOut/Main"
    assert tpl12.send_enabled_tag == "EnabledByUser"
    assert {
        "midi_track",
        "audio_track",
        "return_track",
        "track_send_holder",
        "midi_clip",
        "audio_clip",
        "plugin_device",
        "eq8",
        "compressor2",
        "reverb",
        "delay",
    }.issubset(tpl12.available_snippets)

    # Cloned snippets get stripped and can be renumbered without mutating template
    alloc = PointeeAllocator(tpl12.clone_base_set().find("LiveSet"))
    cloned_midi = tpl12.clone_snippet("midi_track", allocator=alloc)
    slot_list = cloned_midi.find("DeviceChain/MainSequencer/ClipSlotList")
    devices = cloned_midi.find("DeviceChain/DeviceChain/Devices")
    assert slot_list is not None and slot_list.find("ClipSlot") is None
    assert devices is not None and devices.find("*") is None

    als11_path = write_faux_live_als(tmp_path / "live11.als", live_version=11, num_returns=1)
    tpl11 = AlsTemplateLibrary.from_als_path(als11_path)
    assert tpl11.is_live_12 is False
    assert tpl11.master_tag == "MasterTrack"
    assert tpl11.main_out_target == "AudioOut/Master"
    assert tpl11.send_enabled_tag == "Active"

    # 0-return template without extra devices works for basic requirements, fails when return/plugin requested
    als0_bytes = build_faux_live_als_bytes(live_version=12, num_returns=0, include_devices=False)
    tpl0 = AlsTemplateLibrary.from_als_bytes(als0_bytes)
    tpl0.require_snippets({"midi_track", "audio_track", "midi_clip", "audio_clip"})
    with pytest.raises(TemplateError, match="return_track"):
        tpl0.require_snippets({"return_track"})
    with pytest.raises(TemplateError, match="plugin_device"):
        tpl0.require_snippets({"plugin_device"})


def test_template_loader_ignores_non_vst3_plugins_and_resets_tempo_envelopes() -> None:
    root = build_faux_live_tree(live_version=12, num_returns=1, include_devices=False)
    # Attach a VST2-only PluginDevice (must NOT satisfy VST3 `plugin_device` snippet)
    midi_devs = root.find("LiveSet/Tracks/MidiTrack/DeviceChain/DeviceChain/Devices")
    assert midi_devs is not None
    vst2 = ET.SubElement(midi_devs, "PluginDevice", {"Id": "0"})
    desc = ET.SubElement(vst2, "PluginDesc")
    ET.SubElement(desc, "VstPluginInfo", {"Id": "0"})

    # Add a mid-song tempo breakpoint + stale AudioOut/GroupTrack routing on MidiTrack
    tempo_evs = root.findall("LiveSet/MainTrack/AutomationEnvelopes/Envelopes/AutomationEnvelope/Automation/Events")
    assert len(tempo_evs) >= 2
    ET.SubElement(tempo_evs[1], "FloatEvent", {"Id": "99990", "Time": "16", "Value": "145"})
    midi_out_target = root.find("LiveSet/Tracks/MidiTrack/DeviceChain/AudioOutputRouting/Target")
    assert midi_out_target is not None
    midi_out_target.set("Value", "AudioOut/GroupTrack")

    tpl = AlsTemplateLibrary.from_xml_bytes(ET.tostring(root, encoding="utf-8"))
    assert tpl.has_snippet("plugin_device") is False
    with pytest.raises(TemplateError, match="plugin_device"):
        tpl.require_snippets({"plugin_device"})

    base_tempo_evs = tpl.clone_base_set().findall(
        "LiveSet/MainTrack/AutomationEnvelopes/Envelopes/AutomationEnvelope"
    )
    assert len(base_tempo_evs) == 2
    tempo_points = base_tempo_evs[1].findall("Automation/Events/FloatEvent")
    assert len(tempo_points) == 1
    assert tempo_points[0].get("Time") == "-63072000"
    assert float(tempo_points[0].get("Value", "0")) == pytest.approx(120.0)

    cloned_midi = tpl.clone_snippet("midi_track")
    cloned_target = cloned_midi.find("DeviceChain/AudioOutputRouting/Target")
    assert cloned_target is not None
    assert cloned_target.get("Value") == "AudioOut/Main"


def test_template_loader_error_cases(tmp_path: Path) -> None:
    missing = tmp_path / "missing.als"
    with pytest.raises(TemplateError, match="not found"):
        AlsTemplateLibrary.from_als_path(missing)

    corrupt_gz = tmp_path / "corrupt.als"
    corrupt_gz.write_bytes(b"\x1f\x8b\x08\x00not-valid-gzip")
    with pytest.raises(TemplateError, match="Corrupt gzip"):
        AlsTemplateLibrary.from_als_path(corrupt_gz)

    non_xml = tmp_path / "garbage.als"
    non_xml.write_bytes(b"plain binary garbage")
    with pytest.raises(TemplateError, match="Invalid Ableton template"):
        AlsTemplateLibrary.from_als_path(non_xml)

    with pytest.raises(TemplateError, match="missing <LiveSet>"):
        AlsTemplateLibrary.from_xml_bytes(b"<Ableton/>")

    with pytest.raises(TemplateError, match="MainTrack"):
        AlsTemplateLibrary.from_xml_bytes(b"<Ableton><LiveSet><Tracks/></LiveSet></Ableton>")

    no_audio_xml = (
        b"<Ableton><LiveSet><MainTrack/><Tracks><MidiTrack Id='1'/></Tracks></LiveSet></Ableton>"
    )
    with pytest.raises(TemplateError, match="AudioTrack"):
        AlsTemplateLibrary.from_xml_bytes(no_audio_xml)


def test_discover_live_template_env_and_platform(tmp_path: Path) -> None:
    # Unset env + non-mac/non-win platform -> None cleanly (Linux/WSL behavior)
    assert discover_live_template(env={}, platform_name="linux") is None

    tpl_path = write_faux_live_als(tmp_path / "DefaultLiveSet.als")
    found = discover_live_template(env={"DELUGE2DAW_ALS_TEMPLATE": str(tpl_path)}, platform_name="linux")
    assert found is not None
    assert found.template_path == tpl_path

    # Pointing env var to non-existent file returns None cleanly
    assert (
        discover_live_template(
            env={"DELUGE2DAW_ALS_TEMPLATE": str(tmp_path / "nope.als")},
            platform_name="linux",
        )
        is None
    )

    # Extra candidate simulates macOS/Windows discovery path with version/edition extraction
    mac_like = tmp_path / "Ableton Live 12 Suite.app" / "DefaultLiveSet.als"
    write_faux_live_als(mac_like)
    found_mac = discover_live_template(env={}, platform_name="linux", extra_candidates=(mac_like,))
    assert found_mac is not None
    assert found_mac.version == "12"
    assert found_mac.edition == "Suite"


def test_template_default_liveset_shape_synthesizes_clips_and_ignores_groovepool() -> None:
    """DefaultLiveSet.als shape (0 AudioClips in Tracks, MidiClip only inside GroovePool) must not pull GroovePool."""
    root = build_faux_live_tree(live_version=12, num_returns=2, include_devices=True)
    # Remove both MidiClip and AudioClip from Tracks/ClipSlotList
    for slot_val in root.findall("LiveSet/Tracks//ClipSlot/ClipSlot/Value"):
        slot_val.clear()
    # Add a distinctive GroovePool/Grooves/Groove/Clip/Value/MidiClip that MUST NOT be pulled
    ls = root.find("LiveSet")
    assert ls is not None
    gp = ET.SubElement(ls, "GroovePool")
    grooves = ET.SubElement(gp, "Grooves")
    groove = ET.SubElement(grooves, "Groove", {"Id": "0"})
    g_clip = ET.SubElement(groove, "Clip")
    g_val = ET.SubElement(g_clip, "Value")
    groove_midi = ET.SubElement(g_val, "MidiClip", {"Id": "0", "Time": "0"})
    ET.SubElement(groove_midi, "Name", {"Value": "GROOVE_POOL_POISON"})

    tpl = AlsTemplateLibrary.from_xml_bytes(ET.tostring(root, encoding="utf-8"))
    tpl.require_snippets({"midi_track", "audio_track", "midi_clip", "audio_clip"})
    cloned_midi = tpl.clone_snippet("midi_clip")
    name_el = cloned_midi.find("Name")
    assert name_el is not None and name_el.get("Value") != "GROOVE_POOL_POISON"
    cloned_audio = tpl.clone_snippet("audio_clip")
    assert cloned_audio.tag == "AudioClip"
