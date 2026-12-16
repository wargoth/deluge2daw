"""Clean-room synthetic Ableton Live (.als) generator for offline CI and unit tests.

Produces minimal valid gzipped Live 12, Live 11, and 0-return `.als` sets containing
synthetic `MidiTrack`, `AudioTrack`, optional `ReturnTrack`s, `MidiClip`, `AudioClip`,
and optional `PluginDevice`, `Eq8`, `Compressor2`, `Reverb`, and `Delay` snippets.
Contains zero Ableton-authored XML.
"""

from __future__ import annotations

import gzip
import io
from pathlib import Path
import xml.etree.ElementTree as ET


def _val(parent: ET.Element, tag: str, value: str | int | float) -> ET.Element:
    elem = ET.SubElement(parent, tag)
    elem.set("Value", str(value))
    return elem


def _make_param(
    parent: ET.Element,
    tag: str,
    manual: str | int | float,
    alloc: list[int],
    *,
    min_val: str | int | float | None = None,
    max_val: str | int | float | None = None,
    with_mod: bool = False,
) -> ET.Element:
    elem = ET.SubElement(parent, tag)
    _val(elem, "LomId", 0)
    _val(elem, "Manual", manual)
    if min_val is not None and max_val is not None:
        rng = ET.SubElement(elem, "MidiControllerRange")
        _val(rng, "Min", min_val)
        _val(rng, "Max", max_val)
    auto = ET.SubElement(elem, "AutomationTarget", {"Id": str(alloc[0])})
    alloc[0] += 1
    _val(auto, "LockEnvelope", 0)
    if with_mod:
        mod = ET.SubElement(elem, "ModulationTarget", {"Id": str(alloc[0])})
        alloc[0] += 1
        _val(mod, "LockEnvelope", 0)
    return elem


def _make_routing(parent: ET.Element, tag: str, target: str, upper: str) -> ET.Element:
    elem = ET.SubElement(parent, tag)
    _val(elem, "Target", target)
    _val(elem, "UpperDisplayString", upper)
    _val(elem, "LowerDisplayString", "")
    return elem


def _make_send_holders(
    sends_elem: ET.Element,
    num_returns: int,
    send_enabled_tag: str,
    alloc: list[int],
    *,
    enabled: bool = True,
) -> None:
    for idx in range(num_returns):
        holder = ET.SubElement(sends_elem, "TrackSendHolder", {"Id": str(idx)})
        _make_param(
            holder,
            "Send",
            "0.0003162277571",
            alloc,
            min_val="0.0003162277571",
            max_val="1",
            with_mod=True,
        )
        _val(holder, send_enabled_tag, "true" if enabled else "false")


def _make_mixer(
    chain: ET.Element,
    num_returns: int,
    send_enabled_tag: str,
    alloc: list[int],
    *,
    is_master: bool = False,
    is_return: bool = False,
    bpm: float = 120.0,
) -> tuple[ET.Element, str | None, str | None]:
    mixer = ET.SubElement(chain, "Mixer")
    _val(mixer, "LomId", 0)
    _make_param(mixer, "On", "true", alloc)
    pointee = ET.SubElement(mixer, "Pointee", {"Id": str(alloc[0])})
    alloc[0] += 1
    _ = pointee
    sends = ET.SubElement(mixer, "Sends")
    if not is_master:
        _make_send_holders(sends, num_returns, send_enabled_tag, alloc, enabled=not is_return)
    _make_param(mixer, "Speaker", "true", alloc)
    _val(mixer, "SoloSink", "false")
    _make_param(mixer, "Pan", 0, alloc, min_val=-1, max_val=1, with_mod=True)
    _make_param(
        mixer,
        "Volume",
        1,
        alloc,
        min_val="0.0003162277571",
        max_val="1.99526238",
        with_mod=True,
    )
    _make_param(mixer, "CrossFadeState", 1, alloc)

    tempo_tid: str | None = None
    ts_tid: str | None = None
    if is_master:
        tempo = _make_param(mixer, "Tempo", bpm, alloc, min_val=60, max_val=200, with_mod=True)
        tempo_at = tempo.find("AutomationTarget")
        tempo_tid = tempo_at.get("Id") if tempo_at is not None else None
        ts = _make_param(mixer, "TimeSignature", 201, alloc)
        ts_at = ts.find("AutomationTarget")
        ts_tid = ts_at.get("Id") if ts_at is not None else None
    return mixer, tempo_tid, ts_tid


def _make_clip_slots(seq: ET.Element, num_scenes: int, first_clip: ET.Element | None = None) -> None:
    slot_list = ET.SubElement(seq, "ClipSlotList")
    for idx in range(num_scenes):
        slot = ET.SubElement(slot_list, "ClipSlot", {"Id": str(idx)})
        _val(slot, "LomId", 0)
        inner = ET.SubElement(slot, "ClipSlot")
        val = ET.SubElement(inner, "Value")
        if idx == 0 and first_clip is not None:
            val.append(first_clip)
        _val(slot, "HasStop", "true")
        _val(slot, "NeedRefreeze", "true")


def _make_time_signature_block(parent: ET.Element, sig_id: int = 0) -> None:
    ts = ET.SubElement(parent, "TimeSignature")
    ts_list = ET.SubElement(ts, "TimeSignatures")
    rem = ET.SubElement(ts_list, "RemoteableTimeSignature", {"Id": str(sig_id)})
    _val(rem, "Numerator", 4)
    _val(rem, "Denominator", 4)
    _val(rem, "Time", 0)


def _make_faux_midi_clip(is_live_12: bool) -> ET.Element:
    clip = ET.Element("MidiClip", {"Id": "0", "Time": "0"})
    _val(clip, "LomId", 0)
    _val(clip, "CurrentStart", 0)
    _val(clip, "CurrentEnd", 4)
    loop = ET.SubElement(clip, "Loop")
    _val(loop, "LoopStart", 0)
    _val(loop, "LoopEnd", 4)
    _val(loop, "StartRelative", 0)
    _val(loop, "LoopOn", "true")
    _val(loop, "OutMarker", 4)
    _val(loop, "HiddenLoopStart", 0)
    _val(loop, "HiddenLoopEnd", 4)
    _val(clip, "Name", "Midi 1")
    _val(clip, "Color", 0)
    _make_time_signature_block(clip)
    envs = ET.SubElement(clip, "Envelopes")
    ET.SubElement(envs, "Envelopes")
    _val(clip, "Disabled", "false")
    _val(clip, "IsWarped", "true")
    notes = ET.SubElement(clip, "Notes")
    key_tracks = ET.SubElement(notes, "KeyTracks")
    kt = ET.SubElement(key_tracks, "KeyTrack", {"Id": "0"})
    kt_notes = ET.SubElement(kt, "Notes")
    ET.SubElement(
        kt_notes,
        "MidiNoteEvent",
        {
            "Time": "0",
            "Duration": "1",
            "Velocity": "100",
            "VelocityDeviation": "0",
            "OffVelocity": "64",
            "Probability": "1",
            "IsEnabled": "true",
            "NoteId": "1",
        },
    )
    _val(kt, "MidiKey", 60)
    pnes = ET.SubElement(notes, "PerNoteEventStore")
    ET.SubElement(pnes, "EventLists")
    note_gen = ET.SubElement(notes, "NoteIdGenerator")
    _val(note_gen, "NextId", 2)
    scale = ET.SubElement(clip, "ScaleInformation")
    if is_live_12:
        _val(scale, "Root", 0)
        _val(scale, "Name", 0)
    else:
        _val(scale, "RootNote", 0)
        _val(scale, "Name", "Major")
    return clip


def _make_faux_audio_clip(alloc: list[int]) -> ET.Element:
    clip = ET.Element("AudioClip", {"Id": "0", "Time": "0"})
    _val(clip, "LomId", 0)
    _val(clip, "CurrentStart", 0)
    _val(clip, "CurrentEnd", 4)
    loop = ET.SubElement(clip, "Loop")
    _val(loop, "LoopStart", 0)
    _val(loop, "LoopEnd", 4)
    _val(loop, "StartRelative", 0)
    _val(loop, "LoopOn", "true")
    _val(loop, "OutMarker", 4)
    _val(loop, "HiddenLoopStart", 0)
    _val(loop, "HiddenLoopEnd", 4)
    _val(clip, "Name", "Audio 1")
    _val(clip, "Color", 1)
    _make_time_signature_block(clip)
    envs = ET.SubElement(clip, "Envelopes")
    ET.SubElement(envs, "Envelopes")
    _val(clip, "Disabled", "false")
    _val(clip, "FreezeStart", 0)
    _val(clip, "FreezeEnd", 0)
    _val(clip, "IsWarped", "true")
    sref = ET.SubElement(clip, "SampleRef")
    fref = ET.SubElement(sref, "FileRef")
    _val(fref, "RelativePathType", 1)
    _val(fref, "RelativePath", "Samples/Imported/stub.wav")
    _val(fref, "Path", "")
    _val(fref, "Type", 1)
    _val(fref, "LivePackName", "")
    _val(fref, "LivePackId", "")
    _val(fref, "OriginalFileSize", 0)
    _val(fref, "OriginalCrc", 0)
    _val(sref, "LastModDate", 0)
    ET.SubElement(sref, "SourceContext")
    _val(sref, "DefaultDuration", 88200)
    _val(sref, "DefaultSampleRate", 44100)
    onsets = ET.SubElement(clip, "Onsets")
    ET.SubElement(onsets, "UserOnsets")
    _val(onsets, "HasUserOnsets", "false")
    _val(clip, "WarpMode", 0)
    _val(clip, "Fade", "false")
    fades = ET.SubElement(clip, "Fades")
    _val(fades, "FadeInLength", 0)
    _val(fades, "FadeOutLength", 0)
    _val(fades, "ClipFadesAreInitialized", "true")
    _val(fades, "IsDefaultFadeIn", "false")
    _val(fades, "IsDefaultFadeOut", "false")
    _val(clip, "PitchCoarse", 0)
    _val(clip, "PitchFine", 0)
    _val(clip, "SampleVolume", 1)
    wm = ET.SubElement(clip, "WarpMarkers")
    ET.SubElement(wm, "WarpMarker", {"Id": "0", "SecTime": "0", "BeatTime": "0"})
    ET.SubElement(wm, "WarpMarker", {"Id": "1", "SecTime": "2", "BeatTime": "4"})
    ET.SubElement(clip, "SavedWarpMarkersForStretched")
    _ = alloc
    return clip


def _make_faux_plugin_device(alloc: list[int]) -> ET.Element:
    dev = ET.Element("PluginDevice", {"Id": "0"})
    _val(dev, "LomId", 0)
    _make_param(dev, "On", "true", alloc)
    ET.SubElement(dev, "Pointee", {"Id": str(alloc[0])})
    alloc[0] += 1
    _val(dev, "MpeEnabled", "false")
    sc_el = ET.SubElement(dev, "SourceContext")
    sc_val = ET.SubElement(sc_el, "Value")
    bsc = ET.SubElement(sc_val, "BranchSourceContext", {"Id": "0"})
    _val(bsc, "BrowserContentPath", "query:Plugins#VST3:TemplateVendor:TemplatePlugin")
    _val(bsc, "BranchDeviceId", "device:vst3:instr:00000000-0000-0000-0000-000000000000")
    lpr_el = ET.SubElement(dev, "LastPresetRef")
    lpr_val = ET.SubElement(lpr_el, "Value")
    ET.SubElement(lpr_val, "FileRef")
    desc = ET.SubElement(dev, "PluginDesc")
    info = ET.SubElement(desc, "Vst3PluginInfo", {"Id": "0"})
    _val(info, "NumAudioInputs", 0)
    _val(info, "NumAudioOutputs", 2)
    _val(info, "Name", "StubVst3")
    uid = ET.SubElement(info, "Uid")
    _val(uid, "Fields.0", -1412567295)
    _val(uid, "Fields.1", -1853687061)
    _val(uid, "Fields.2", 1147958631)
    _val(uid, "Fields.3", 1147958137)
    _val(info, "DeviceType", 1)
    preset_wrap = ET.SubElement(info, "Preset")
    preset = ET.SubElement(preset_wrap, "Vst3Preset", {"Id": "1"})
    _val(preset, "OverwriteProtectionNumber", 2819)
    _val(preset, "StoredAllParameters", "false")
    p_uid = ET.SubElement(preset, "Uid")
    _val(p_uid, "Fields.0", -1412567295)
    _val(p_uid, "Fields.1", -1853687061)
    _val(p_uid, "Fields.2", 1147958631)
    _val(p_uid, "Fields.3", 1147958137)
    _val(preset, "DeviceType", 1)
    ps_el = ET.SubElement(preset, "ProcessorState")
    ps_el.text = ""
    ET.SubElement(preset, "ControllerState")
    p_ref = ET.SubElement(preset, "PresetRef")
    ET.SubElement(p_ref, "FileRef")
    plist = ET.SubElement(dev, "ParameterList")
    for idx in range(128):
        p = ET.SubElement(plist, "PluginFloatParameter", {"Id": str(idx)})
        _val(p, "ParameterName", "")
        _val(p, "ParameterId", -1)
        _val(p, "ParameterIdFlankBool", "false")
        _val(p, "VisualIndex", 1073741823)
        pv = ET.SubElement(p, "ParameterValue")
        _val(pv, "LomId", 0)
        _val(pv, "Manual", 0)
        rng = ET.SubElement(pv, "MidiControllerRange")
        _val(rng, "Min", 0)
        _val(rng, "Max", 1)
        at = ET.SubElement(pv, "AutomationTarget", {"Id": str(alloc[0])})
        alloc[0] += 1
        _val(at, "LockEnvelope", 0)
        mt = ET.SubElement(pv, "ModulationTarget", {"Id": str(alloc[0])})
        alloc[0] += 1
        _val(mt, "LockEnvelope", 0)
        lur = ET.SubElement(p, "LastUserRange")
        _val(lur, "First", "Invalid")
        _val(lur, "Last", "Invalid")
        lir = ET.SubElement(p, "LastInternalRange")
        _val(lir, "First", 0)
        _val(lir, "Last", 1)
    return dev


def _make_faux_eq8(alloc: list[int]) -> ET.Element:
    eq8 = ET.Element("Eq8", {"Id": "1"})
    _val(eq8, "LomId", 0)
    _make_param(eq8, "On", "true", alloc)
    ET.SubElement(eq8, "Pointee", {"Id": str(alloc[0])})
    alloc[0] += 1
    _make_param(eq8, "GlobalGain", 0, alloc, min_val=-12, max_val=12, with_mod=True)
    for idx in range(8):
        band = ET.SubElement(eq8, f"Bands.{idx}")
        for side in ("ParameterA", "ParameterB"):
            p = ET.SubElement(band, side)
            _make_param(p, "IsOn", "false", alloc)
            _make_param(p, "Mode", 3, alloc)
            _make_param(p, "Freq", 1000, alloc, min_val=30, max_val=22000, with_mod=True)
            _make_param(p, "Gain", 0, alloc, min_val=-15, max_val=15, with_mod=True)
            _make_param(p, "Q", 0.7071067, alloc, min_val=0.1, max_val=18, with_mod=True)
    return eq8


def _make_faux_compressor2(alloc: list[int]) -> ET.Element:
    comp = ET.Element("Compressor2", {"Id": "2"})
    _val(comp, "LomId", 0)
    _make_param(comp, "On", "true", alloc)
    ET.SubElement(comp, "Pointee", {"Id": str(alloc[0])})
    alloc[0] += 1
    _make_param(comp, "Threshold", 1, alloc, min_val="0.0003162277571", max_val="1.99526238", with_mod=True)
    _make_param(comp, "Ratio", 2, alloc, min_val=1, max_val=100, with_mod=True)
    _make_param(comp, "Attack", 1, alloc, min_val=0.01, max_val=1000, with_mod=True)
    _make_param(comp, "Release", 50, alloc, min_val=1, max_val=3000, with_mod=True)
    _make_param(comp, "Gain", 0, alloc, min_val=-36, max_val=36, with_mod=True)
    _make_param(comp, "GainCompensation", "false", alloc)
    _make_param(comp, "DryWet", 1, alloc, min_val=0, max_val=1, with_mod=True)
    return comp


def _make_faux_reverb(alloc: list[int]) -> ET.Element:
    rev = ET.Element("Reverb", {"Id": "0"})
    _val(rev, "LomId", 0)
    _make_param(rev, "On", "true", alloc)
    ET.SubElement(rev, "Pointee", {"Id": str(alloc[0])})
    alloc[0] += 1
    _make_param(rev, "DecayTime", 1200, alloc, min_val=200, max_val=60000, with_mod=True)
    _make_param(rev, "MixDirect", 0, alloc, min_val=0, max_val=100, with_mod=True)
    return rev


def _make_faux_delay(alloc: list[int]) -> ET.Element:
    dly = ET.Element("Delay", {"Id": "0"})
    _val(dly, "LomId", 0)
    _make_param(dly, "On", "true", alloc)
    ET.SubElement(dly, "Pointee", {"Id": str(alloc[0])})
    alloc[0] += 1
    _make_param(dly, "Feedback", 0.5, alloc, min_val=0, max_val=0.95, with_mod=True)
    _make_param(dly, "DryWet", 1, alloc, min_val=0, max_val=1, with_mod=True)
    return dly


def _make_faux_track(
    tag: str,
    track_id: int,
    *,
    is_live_12: bool,
    num_scenes: int,
    num_returns: int,
    alloc: list[int],
    devices: list[ET.Element] | None = None,
    first_clip: ET.Element | None = None,
) -> ET.Element:
    main_out_target = "AudioOut/Main" if is_live_12 else "AudioOut/Master"
    send_enabled_tag = "EnabledByUser" if is_live_12 else "Active"
    track = ET.Element(tag, {"Id": str(track_id)})
    _val(track, "LomId", 0)
    name = ET.SubElement(track, "Name")
    _val(name, "EffectiveName", tag)
    _val(name, "UserName", "")
    _val(name, "Annotation", "")
    _val(name, "MemorizedFirstClipName", "")
    _val(track, "Color", 0)
    envs = ET.SubElement(track, "AutomationEnvelopes")
    ET.SubElement(envs, "Envelopes")
    _val(track, "TrackGroupId", -1)
    _val(track, "TrackUnfolded", "true")
    if tag in ("MidiTrack", "AudioTrack"):
        _val(track, "SavedPlayingSlot", -1)
        _val(track, "SavedPlayingOffset", 0)
        _val(track, "Freeze", "false")
        _val(track, "NeedArrangerRefreeze", "true")
        _val(track, "PostProcessFreezeClips", 0)
        _val(track, "IsTuned", "true")

    chain = ET.SubElement(track, "DeviceChain")
    _make_routing(chain, "AudioInputRouting", "AudioIn/None", "No Input")
    _make_routing(chain, "MidiInputRouting", "MidiIn/External.All/-1", "All Ins")
    _make_routing(chain, "AudioOutputRouting", main_out_target, "Master")
    _make_routing(chain, "MidiOutputRouting", "MidiOut/None", "None")
    _make_mixer(chain, num_returns, send_enabled_tag, alloc, is_return=(tag == "ReturnTrack"))

    if tag in ("MidiTrack", "AudioTrack"):
        main_seq = ET.SubElement(chain, "MainSequencer")
        _val(main_seq, "LomId", 0)
        _make_param(main_seq, "On", "true", alloc)
        ET.SubElement(main_seq, "Pointee", {"Id": str(alloc[0])})
        alloc[0] += 1
        _make_clip_slots(main_seq, num_scenes, first_clip=first_clip)
        if tag == "MidiTrack":
            clip_timeable = ET.SubElement(main_seq, "ClipTimeable")
            arr = ET.SubElement(clip_timeable, "ArrangerAutomation")
            ET.SubElement(arr, "Events")
            ctrl = ET.SubElement(main_seq, "MidiControllers")
            for cc_idx in range(131):
                ct = ET.SubElement(ctrl, f"ControllerTargets.{cc_idx}", {"Id": str(alloc[0])})
                alloc[0] += 1
                _val(ct, "LockEnvelope", 0)
        else:
            sample = ET.SubElement(main_seq, "Sample")
            arr = ET.SubElement(sample, "ArrangerAutomation")
            ET.SubElement(arr, "Events")
            for mod_tag in (
                "VolumeModulationTarget",
                "TranspositionModulationTarget",
                "GrainSizeModulationTarget",
                "FluxModulationTarget",
                "SampleOffsetModulationTarget",
            ):
                mt = ET.SubElement(main_seq, mod_tag, {"Id": str(alloc[0])})
                alloc[0] += 1
                _val(mt, "LockEnvelope", 0)

    if tag in ("MidiTrack", "AudioTrack", "ReturnTrack"):
        freeze_seq = ET.SubElement(chain, "FreezeSequencer")
        _val(freeze_seq, "LomId", 0)
        _make_param(freeze_seq, "On", "true", alloc)
        ET.SubElement(freeze_seq, "Pointee", {"Id": str(alloc[0])})
        alloc[0] += 1
        _make_clip_slots(freeze_seq, 0 if tag == "ReturnTrack" else num_scenes)
        sample = ET.SubElement(freeze_seq, "Sample")
        arr = ET.SubElement(sample, "ArrangerAutomation")
        ET.SubElement(arr, "Events")

    inner_dc = ET.SubElement(chain, "DeviceChain")
    devs_elem = ET.SubElement(inner_dc, "Devices")
    for dev in devices or ():
        devs_elem.append(dev)
    return track


def build_faux_live_tree(
    *,
    live_version: int = 12,
    num_returns: int = 2,
    num_scenes: int = 2,
    include_devices: bool = True,
    bpm: float = 120.0,
) -> ET.Element:
    """Build a clean-room synthetic Ableton Live 11 or 12 `<Ableton>` ElementTree root."""
    if live_version not in (11, 12):
        raise ValueError(f"Unsupported faux live_version={live_version}; expected 11 or 12")
    is_live_12 = live_version == 12
    minor = "12.0_12000" if is_live_12 else "11.0_11300"
    creator = "faux-live-12" if is_live_12 else "faux-live-11"
    master_tag = "MainTrack" if is_live_12 else "MasterTrack"
    send_enabled_tag = "EnabledByUser" if is_live_12 else "Active"

    alloc = [1]
    root = ET.Element(
        "Ableton",
        {
            "MajorVersion": "5",
            "MinorVersion": minor,
            "SchemaChangeCount": "1",
            "Creator": creator,
        },
    )
    live_set = ET.SubElement(root, "LiveSet")
    next_pointee = ET.SubElement(live_set, "NextPointeeId", {"Value": "1"})
    _val(live_set, "LomId", 1)

    tracks = ET.SubElement(live_set, "Tracks")
    midi_devices = [_make_faux_plugin_device(alloc)] if include_devices else []
    audio_devices = [_make_faux_eq8(alloc), _make_faux_compressor2(alloc)] if include_devices else []

    tracks.append(
        _make_faux_track(
            "MidiTrack",
            1,
            is_live_12=is_live_12,
            num_scenes=num_scenes,
            num_returns=num_returns,
            alloc=alloc,
            devices=midi_devices,
            first_clip=_make_faux_midi_clip(is_live_12),
        )
    )
    tracks.append(
        _make_faux_track(
            "AudioTrack",
            2,
            is_live_12=is_live_12,
            num_scenes=num_scenes,
            num_returns=num_returns,
            alloc=alloc,
            devices=audio_devices,
            first_clip=_make_faux_audio_clip(alloc),
        )
    )

    return_builders = (_make_faux_reverb, _make_faux_delay)
    for r_idx in range(num_returns):
        r_devs: list[ET.Element] = []
        if include_devices and r_idx < len(return_builders):
            r_devs.append(return_builders[r_idx](alloc))
        tracks.append(
            _make_faux_track(
                "ReturnTrack",
                10 + r_idx,
                is_live_12=is_live_12,
                num_scenes=num_scenes,
                num_returns=num_returns,
                alloc=alloc,
                devices=r_devs,
            )
        )

    master = ET.SubElement(live_set, master_tag)
    _val(master, "LomId", 0)
    m_name = ET.SubElement(master, "Name")
    _val(m_name, "EffectiveName", "Master")
    _val(m_name, "UserName", "")
    _val(master, "Color", 8)
    m_envs = ET.SubElement(master, "AutomationEnvelopes")
    m_envs_list = ET.SubElement(m_envs, "Envelopes")
    _val(master, "TrackGroupId", -1)
    _val(master, "TrackUnfolded", "false")
    m_chain = ET.SubElement(master, "DeviceChain")
    _make_routing(m_chain, "AudioInputRouting", "AudioIn/External/S0", "Ext. In")
    _make_routing(m_chain, "MidiInputRouting", "MidiIn/External.All/-1", "All Ins")
    _make_routing(m_chain, "AudioOutputRouting", "AudioOut/External/S0", "Ext. Out")
    _make_routing(m_chain, "MidiOutputRouting", "MidiOut/None", "None")
    _, tempo_tid, ts_tid = _make_mixer(
        m_chain, 0, send_enabled_tag, alloc, is_master=True, bpm=bpm
    )
    m_freeze = ET.SubElement(m_chain, "FreezeSequencer")
    m_fseq = ET.SubElement(m_freeze, "AudioSequencer", {"Id": "0"})
    _val(m_fseq, "LomId", 0)
    _make_param(m_fseq, "On", "true", alloc)
    ET.SubElement(m_fseq, "Pointee", {"Id": str(alloc[0])})
    alloc[0] += 1
    ET.SubElement(m_fseq, "ClipSlotList")
    m_dc = ET.SubElement(m_chain, "DeviceChain")
    ET.SubElement(m_dc, "Devices")

    # Tempo & TimeSignature automation envelopes on Master/MainTrack
    env_idx = 0
    for tid, ev_tag, ev_val in ((ts_tid, "EnumEvent", "201"), (tempo_tid, "FloatEvent", str(bpm))):
        if tid is None:
            continue
        env = ET.SubElement(m_envs_list, "AutomationEnvelope", {"Id": str(env_idx)})
        env_idx += 1
        et_target = ET.SubElement(env, "EnvelopeTarget")
        _val(et_target, "PointeeId", tid)
        auto = ET.SubElement(env, "Automation")
        evs = ET.SubElement(auto, "Events")
        ET.SubElement(evs, ev_tag, {"Id": str(alloc[0]), "Time": "-63072000", "Value": ev_val})
        alloc[0] += 1

    sends_pre = ET.SubElement(live_set, "SendsPre")
    for idx in range(num_returns):
        ET.SubElement(sends_pre, "SendPreBool", {"Id": str(idx), "Value": "false"})

    scenes = ET.SubElement(live_set, "Scenes")
    for s_idx in range(num_scenes):
        scene = ET.SubElement(scenes, "Scene", {"Id": str(s_idx)})
        _val(scene, "Name", f"Scene {s_idx + 1}")
        _val(scene, "Color", -1)

    transport = ET.SubElement(live_set, "Transport")
    _val(transport, "LoopOn", "false")
    _val(transport, "LoopStart", 0)
    _val(transport, "LoopLength", 16)

    scale = ET.SubElement(live_set, "ScaleInformation")
    if is_live_12:
        _val(scale, "Root", 0)
        _val(scale, "Name", 0)
    else:
        _val(scale, "RootNote", 0)
        _val(scale, "Name", "Major")
    _val(live_set, "InKey", "false")

    locs = ET.SubElement(live_set, "Locators")
    ET.SubElement(locs, "Locators")

    next_pointee.set("Value", str(alloc[0]))
    return root


def build_faux_live_als_bytes(**kwargs) -> bytes:
    """Serialize `build_faux_live_tree(**kwargs)` into deterministic gzipped `.als` bytes."""
    root = build_faux_live_tree(**kwargs)
    xml_buf = io.BytesIO()
    ET.ElementTree(root).write(xml_buf, encoding="utf-8", xml_declaration=True)
    gz_buf = io.BytesIO()
    with gzip.GzipFile(filename="", mode="wb", fileobj=gz_buf, compresslevel=6, mtime=0) as gz:
        gz.write(xml_buf.getvalue())
    return gz_buf.getvalue()


def write_faux_live_als(path: str | Path, **kwargs) -> Path:
    """Write a synthetic `.als` file to `path` and return the resolved `Path`."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(build_faux_live_als_bytes(**kwargs))
    return out
