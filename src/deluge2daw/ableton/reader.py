"""Lightweight stdlib reader and Option K1 round-trip verifier for Ableton Live (`.als`) files."""

from __future__ import annotations

from dataclasses import dataclass, field
import gzip
from pathlib import Path
import xml.etree.ElementTree as ET
import zlib

from deluge2daw.ableton.builder import (
    _CLIP_ENV_MIDI_CC_SCALE,
    _CLIP_ENV_PITCH_BEND_SCALE,
    _CLIP_ENV_PITCH_BEND_SEMITONE_RANGE,
    _CLIP_ENV_PRESSURE_SCALE,
    _CONTROLLER_TARGET_CHANNEL_PRESSURE,
    _CONTROLLER_TARGET_PITCH_BEND,
    _MPE_CC_PITCH_BEND,
    _MPE_CC_PRESSURE,
    _MPE_CC_TIMBRE,
    _PARAM_KEY_ALIASES,
    _SENTINEL_TIME,
    _STEP_DELTA_DUPLICATE_AT_TRANSITION,
    _audio_clip_warp_markers,
    _collect_track_referenced_params,
    _resolve_ableton_sample_paths,
    _resolve_scale_values,
    _resolve_warp_mode,
    _scale_mixer_envelope_value,
    _scale_mpe_value,
    _tile_kit_drum_arrangement_hits,
    _track_clips_use_mpe,
)
from deluge2daw.ableton.colors import nearest_ableton_color_index
from deluge2daw.ableton.devices import (
    _COMP_PARAM_NAMES,
    _EQ8_MODE_HIGH_SHELF,
    _EQ8_MODE_HPF,
    _EQ8_MODE_LOW_SHELF,
    _EQ8_MODE_LPF,
    _EQ_PARAM_NAMES,
    _effective_track_devices,
    cid_hex_to_signed_int32_fields,
    db_to_live_linear_gain,
    scale_comp_envelope_value,
    scale_eq_envelope_value,
)
from deluge2daw.ableton.kit_audio import decode_wav_to_float_frames
from deluge2daw.semantics.ir_plan import (
    AudioClipPlan,
    DevicePlan,
    EnvelopePlan,
    EnvelopePointPlan,
    MpePointPlan,
    NoteClipPlan,
    PluginStateAssetPlan,
    SongPlan,
    TrackPlan,
)
from deluge2daw.semantics.policy import VALID_KIT_MODES, compute_drum_hit_warp_end_sec
from deluge2daw.vstpreset import (
    EmbeddedAudioAsset,
    parse_deluge_synth_comp_state,
    parse_vstpreset_bytes,
)

_LIVE_MIN_LINEAR_GAIN = 0.0003162277571
_LIVE_MAX_LINEAR_GAIN = 1.99526238
_TRACK_TAGS: tuple[str, ...] = ("MidiTrack", "AudioTrack", "GroupTrack", "ReturnTrack")


@dataclass(frozen=True)
class ReadAlsEnvelopeEvent:
    """Single `FloatEvent` or `PerNoteEvent` point parsed from an `.als` envelope."""

    time: float
    value: float


@dataclass(frozen=True)
class ReadAlsEnvelope:
    """Track `<AutomationEnvelope>` or clip `<ClipEnvelope>` parsed from `.als`."""

    id: int
    pointee_id: int
    target_name: str = ""
    controller_index: int | None = None
    sentinel_value: float | None = None
    events: tuple[ReadAlsEnvelopeEvent, ...] = ()


@dataclass(frozen=True)
class ReadAlsPerNoteEventList:
    """`<PerNoteEventList>` parsed from `<MidiClip><Notes><PerNoteEventStore><EventLists>`."""

    cc: int
    note_id: int
    events: tuple[ReadAlsEnvelopeEvent, ...] = ()


@dataclass(frozen=True)
class ReadAlsNote:
    """MIDI note event read from `<MidiClip><Notes><KeyTracks>`."""

    pitch: int
    time: float
    duration: float
    velocity: int
    off_velocity: int
    probability: float
    is_enabled: bool
    note_id: int
    pitch_bend_events: tuple[ReadAlsEnvelopeEvent, ...] = ()
    timbre_events: tuple[ReadAlsEnvelopeEvent, ...] = ()
    pressure_events: tuple[ReadAlsEnvelopeEvent, ...] = ()


@dataclass(frozen=True)
class ReadAlsWarpMarker:
    """Single `<WarpMarker>` read from `<AudioClip><WarpMarkers>`."""

    id: int
    sec_time: float
    beat_time: float


@dataclass(frozen=True)
class ReadAlsMidiClip:
    """`<MidiClip>` read from a Session `<ClipSlot>` or Arrangement `<Events>`."""

    id: int
    name: str
    color: int
    time: float
    current_start: float
    current_end: float
    loop_start: float
    loop_end: float
    start_relative: float
    loop_on: bool
    disabled: bool
    time_sig_numerator: int
    time_sig_denominator: int
    scale_root: int
    scale_name: str
    notes: tuple[ReadAlsNote, ...] = ()
    envelopes: tuple[ReadAlsEnvelope, ...] = ()
    per_note_event_lists: tuple[ReadAlsPerNoteEventList, ...] = ()


@dataclass(frozen=True)
class ReadAlsAudioClip:
    """`<AudioClip>` read from a Session `<ClipSlot>` or Arrangement `<Events>`."""

    id: int
    name: str
    color: int
    time: float
    current_start: float
    current_end: float
    loop_start: float
    loop_end: float
    start_relative: float
    loop_on: bool
    disabled: bool
    is_warped: bool
    warp_mode: int
    pitch_coarse: int
    pitch_fine: float
    fade_in_length: float
    fade_out_length: float
    relative_path_type: int
    relative_path: str
    path: str
    default_duration: int
    default_sample_rate: int
    last_mod_date: int
    time_sig_numerator: int
    time_sig_denominator: int
    warp_markers: tuple[ReadAlsWarpMarker, ...] = ()
    envelopes: tuple[ReadAlsEnvelope, ...] = ()


@dataclass(frozen=True)
class ReadAlsClipSlot:
    """Single Session `<ClipSlot>` read from `<MainSequencer><ClipSlotList>`."""

    id: int
    has_stop: bool
    clip: ReadAlsMidiClip | ReadAlsAudioClip | None = None


@dataclass(frozen=True)
class ReadAlsSend:
    """Single `<TrackSendHolder>` read from `<Mixer><Sends>`."""

    id: int
    send_linear: float
    enabled: bool
    enabled_tag: str


@dataclass(frozen=True)
class ReadAlsScene:
    """Single `<Scene>` read from `<LiveSet><Scenes>`."""

    id: int
    name: str
    color: int
    annotation: str = ""
    tempo: float = 120.0


@dataclass(frozen=True)
class ReadAlsLocator:
    """Single `<Locator>` read from `<LiveSet><Locators><Locators>`."""

    id: int
    time: float
    name: str
    annotation: str = ""


@dataclass(frozen=True)
class ReadAlsPluginParam:
    """Single configured `<PluginFloatParameter>` read from `<PluginDevice><ParameterList>`."""

    slot_id: int
    parameter_id: int
    name: str
    visual_index: int
    value: float
    automation_target_id: int


@dataclass(frozen=True)
class ReadAlsEq8Band:
    """Single `<Bands.k>` pair (`ParameterA` / `ParameterB`) read from `<Eq8>`."""

    band_index: int
    is_on: bool
    mode: int
    freq: float
    gain: float
    q: float
    param_b_is_on: bool
    param_b_mode: int
    param_b_freq: float
    param_b_gain: float
    param_b_q: float


@dataclass(frozen=True)
class ReadAlsDevice:
    """Device (`PluginDevice`, `Eq8`, `Compressor2`, `Reverb`, `Delay`) read from `<Devices>`."""

    id: int
    tag: str
    enabled: bool
    name: str = ""
    device_type: int = 0
    mpe_enabled: bool = False
    preset_mpe_enabled: int = 0
    stored_all_parameters: bool = False
    uid_fields: tuple[int, ...] = ()
    preset_uid_fields: tuple[int, ...] = ()
    processor_state_hex: str = ""
    processor_state_bytes: bytes = b""
    controller_state_hex: str = ""
    parameters: tuple[ReadAlsPluginParam, ...] = ()
    eq8_bands: tuple[ReadAlsEq8Band, ...] = ()
    comp_threshold_linear: float = 1.0
    comp_ratio: float = 1.0
    comp_attack_ms: float = 0.0
    comp_release_ms: float = 0.0
    comp_gain_db: float = 0.0
    comp_gain_compensation: bool = False
    dry_wet: float = 1.0
    mix_direct: float = 1.0


@dataclass(frozen=True)
class ReadAlsTrack:
    """Regular, Group, or Child track read from `<LiveSet><Tracks>`."""

    id: int
    tag: str
    name: str
    color: int
    track_group_id: int
    audio_out_target: str
    muted: bool
    solo: bool
    volume_linear: float
    pan_norm: float
    sends: tuple[ReadAlsSend, ...] = ()
    session_slots: tuple[ReadAlsClipSlot, ...] = ()
    group_slot_count: int = 0
    arrangement_clips: tuple[ReadAlsMidiClip | ReadAlsAudioClip, ...] = ()
    envelopes: tuple[ReadAlsEnvelope, ...] = ()
    devices: tuple[ReadAlsDevice, ...] = ()
    child_tracks: tuple[ReadAlsTrack, ...] = ()


@dataclass(frozen=True)
class ReadAlsReturnTrack:
    """`<ReturnTrack>` read from `<LiveSet><Tracks>`."""

    id: int
    name: str
    color: int
    muted: bool
    solo: bool
    volume_linear: float
    pan_norm: float
    sends: tuple[ReadAlsSend, ...] = ()
    devices: tuple[ReadAlsDevice, ...] = ()


@dataclass(frozen=True)
class ReadAlsProject:
    """Top-level structure parsed from an Ableton Live `.als` XML root or file."""

    is_live_12: bool
    master_tag: str
    creator: str
    bpm_manual: float
    bpm_envelope: tuple[tuple[float, float], ...]
    time_sig_encoded_manual: int
    time_sig_numerator: int
    time_sig_denominator: int
    time_sig_envelope: tuple[tuple[float, int], ...]
    scale_root: int
    scale_name: str
    transport_loop_on: bool
    transport_loop_start: float
    transport_loop_length: float
    locators: tuple[ReadAlsLocator, ...]
    scenes: tuple[ReadAlsScene, ...]
    tracks: tuple[ReadAlsTrack, ...]
    return_tracks: tuple[ReadAlsReturnTrack, ...]
    master_devices: tuple[ReadAlsDevice, ...] = ()
    sends_pre: tuple[bool, ...] = ()
    tracks_by_id: dict[int, ReadAlsTrack] = field(default_factory=dict)

    @property
    def bpm(self) -> float:
        return self.bpm_manual


def _parse_bool(val: str | None, default: bool = False) -> bool:
    if val is None:
        return default
    return val.strip().lower() in ("true", "1")


def _parse_int(val: str | None, default: int = 0) -> int:
    if val is None or val == "":
        return default
    return int(val)


def _parse_float(val: str | None, default: float = 0.0) -> float:
    if val is None or val == "":
        return default
    return float(val)


def _child_val(parent: ET.Element | None, tag: str) -> str | None:
    if parent is None:
        return None
    el = parent.find(tag)
    return el.get("Value") if el is not None else None


def _decode_time_signature(encoded: int) -> tuple[int, int]:
    """Decode Live's encoded TimeSignature integer `(num - 1) + 99 * log2(den)`."""
    if encoded < 0:
        return 4, 4
    den_exp = encoded // 99
    num = (encoded % 99) + 1
    den = 1 << den_exp if 0 <= den_exp <= 4 else 4
    return num, den


def _parse_scale_info(parent: ET.Element | None, is_live_12: bool) -> tuple[int, str]:
    scale = parent.find("ScaleInformation") if parent is not None else None
    if scale is None:
        return 0, "0" if is_live_12 else "Major"
    root_el = scale.find("Root") if scale.find("Root") is not None else scale.find("RootNote")
    root_val = _parse_int(root_el.get("Value") if root_el is not None else None, 0)
    name_val = _child_val(scale, "Name")
    if name_val is None:
        name_val = "0" if is_live_12 else "Major"
    return root_val, name_val


def _parse_clip_time_sig(clip_el: ET.Element) -> tuple[int, int]:
    rem = clip_el.find("TimeSignature/TimeSignatures/RemoteableTimeSignature")
    if rem is None:
        return 4, 4
    return (
        _parse_int(_child_val(rem, "Numerator"), 4),
        _parse_int(_child_val(rem, "Denominator"), 4),
    )


def _build_track_pointee_index(
    trk_el: ET.Element,
) -> tuple[dict[int, str], dict[int, int]]:
    """Map track `AutomationTarget/@Id` -> param name and `ControllerTargets.*` -> controller index."""
    param_targets: dict[int, str] = {}
    ctrl_targets: dict[int, int] = {}

    mixer = trk_el.find("DeviceChain/Mixer")
    if mixer is not None:
        vol_at = mixer.find("Volume/AutomationTarget")
        if vol_at is not None and vol_at.get("Id"):
            param_targets[_parse_int(vol_at.get("Id"), 0)] = "volume"
        pan_at = mixer.find("Pan/AutomationTarget")
        if pan_at is not None and pan_at.get("Id"):
            param_targets[_parse_int(pan_at.get("Id"), 0)] = "pan"
        for holder in mixer.findall("Sends/TrackSendHolder"):
            hid = _parse_int(holder.get("Id"), 0)
            send_at = holder.find("Send/AutomationTarget")
            if send_at is not None and send_at.get("Id"):
                param_targets[_parse_int(send_at.get("Id"), 0)] = f"send:{hid}"

    midi_ctrls = trk_el.find("DeviceChain/MainSequencer/MidiControllers")
    if midi_ctrls is not None:
        for child in midi_ctrls:
            if child.tag.startswith("ControllerTargets.") and child.get("Id"):
                idx_str = child.tag.removeprefix("ControllerTargets.")
                try:
                    c_idx = int(idx_str)
                except ValueError:
                    continue
                ctrl_targets[_parse_int(child.get("Id"), 0)] = c_idx

    devs_el = trk_el.find("DeviceChain/DeviceChain/Devices")
    if devs_el is not None:
        for dev in devs_el:
            if dev.tag == "PluginDevice":
                info = dev.find("PluginDesc/Vst3PluginInfo")
                dev_name = _child_val(info, "Name") or ""
                apvts_by_display: dict[str, str] = {}
                if dev_name == "DelugeSynth":
                    from deluge2daw.semantics.vst3_params import DELUGE_SYNTH_SPECS_BY_APVTS_ID

                    apvts_by_display = {
                        s.display_name: s.apvts_id for s in DELUGE_SYNTH_SPECS_BY_APVTS_ID.values()
                    }
                elif dev_name == "DelugeFX":
                    from deluge2daw.semantics.vst3_params import DELUGE_FX_SPECS_BY_APVTS_ID

                    apvts_by_display = {
                        s.display_name: s.apvts_id for s in DELUGE_FX_SPECS_BY_APVTS_ID.values()
                    }
                plist = dev.find("ParameterList")
                if plist is not None:
                    for p in plist.findall("PluginFloatParameter"):
                        pname = _child_val(p, "ParameterName") or ""
                        if not pname:
                            continue
                        at = p.find("ParameterValue/AutomationTarget")
                        if at is not None and at.get("Id"):
                            apvts_id = apvts_by_display.get(pname)
                            t_key = f"vst3:{apvts_id}" if apvts_id else f"vst3_name:{pname}"
                            param_targets[_parse_int(at.get("Id"), 0)] = t_key
            elif dev.tag == "Eq8":
                eq_map = (
                    ("Bands.0", "bassFrequency", "bass", None),
                    ("Bands.1", "trebleFrequency", "treble", None),
                    ("Bands.2", "lpfFrequency", None, "lpfResonance"),
                    ("Bands.3", "hpfFrequency", None, "hpfResonance"),
                )
                for b_tag, f_key, g_key, q_key in eq_map:
                    pa = dev.find(f"{b_tag}/ParameterA")
                    if pa is None:
                        continue
                    for sub_tag, p_key in (("Freq", f_key), ("Gain", g_key), ("Q", q_key)):
                        if not p_key:
                            continue
                        at = pa.find(f"{sub_tag}/AutomationTarget")
                        if at is not None and at.get("Id"):
                            param_targets[_parse_int(at.get("Id"), 0)] = p_key
            elif dev.tag == "Compressor2":
                thr_at = dev.find("Threshold/AutomationTarget")
                if thr_at is not None and thr_at.get("Id"):
                    param_targets[_parse_int(thr_at.get("Id"), 0)] = "compressorThreshold"

    return param_targets, ctrl_targets


def _parse_envelopes_container(
    envs_el: ET.Element | None,
    *,
    envelope_tag: str,
    param_targets: dict[int, str],
    ctrl_targets: dict[int, int],
) -> tuple[ReadAlsEnvelope, ...]:
    if envs_el is None:
        return ()
    sentinel_time = float(_SENTINEL_TIME)
    parsed: list[ReadAlsEnvelope] = []
    for env in envs_el.findall(envelope_tag):
        pid_str = _child_val(env.find("EnvelopeTarget"), "PointeeId")
        pid = _parse_int(pid_str, 0)
        events_el = env.find("Automation/Events")
        sentinel_val: float | None = None
        events: list[ReadAlsEnvelopeEvent] = []
        if events_el is not None:
            for ev in events_el.findall("FloatEvent"):
                t_val = _parse_float(ev.get("Time"), 0.0)
                v_val = _parse_float(ev.get("Value"), 0.0)
                if abs(t_val - sentinel_time) <= 1.0:
                    sentinel_val = v_val
                else:
                    events.append(ReadAlsEnvelopeEvent(time=t_val, value=v_val))
        c_idx = ctrl_targets.get(pid)
        t_name = param_targets.get(pid, "")
        if not t_name and c_idx is not None:
            if c_idx == _CONTROLLER_TARGET_PITCH_BEND:
                t_name = "pitch_bend"
            elif c_idx == _CONTROLLER_TARGET_CHANNEL_PRESSURE:
                t_name = "channel_pressure"
            else:
                t_name = f"cc:{c_idx}"
        parsed.append(
            ReadAlsEnvelope(
                id=_parse_int(env.get("Id"), 0),
                pointee_id=pid,
                target_name=t_name,
                controller_index=c_idx,
                sentinel_value=sentinel_val,
                events=tuple(events),
            )
        )
    return tuple(parsed)


def _parse_midi_clip(
    clip_el: ET.Element,
    is_live_12: bool,
    *,
    param_targets: dict[int, str] | None = None,
    ctrl_targets: dict[int, int] | None = None,
) -> ReadAlsMidiClip:
    loop_el = clip_el.find("Loop")
    ts_num, ts_den = _parse_clip_time_sig(clip_el)
    scale_root, scale_name = _parse_scale_info(clip_el, is_live_12)

    pnes_lists: list[ReadAlsPerNoteEventList] = []
    mpe_by_note_and_cc: dict[tuple[int, int], tuple[ReadAlsEnvelopeEvent, ...]] = {}
    event_lists_el = clip_el.find("Notes/PerNoteEventStore/EventLists")
    if event_lists_el is not None:
        for ev_list in event_lists_el.findall("PerNoteEventList"):
            cc_val = _parse_int(ev_list.get("CC"), 0)
            nid_val = _parse_int(ev_list.get("NoteId"), 0)
            pne_events: list[ReadAlsEnvelopeEvent] = []
            events_el = ev_list.find("Events")
            if events_el is not None:
                for pne in events_el.findall("PerNoteEvent"):
                    pne_events.append(
                        ReadAlsEnvelopeEvent(
                            time=_parse_float(pne.get("TimeOffset"), 0.0),
                            value=_parse_float(pne.get("Value"), 0.0),
                        )
                    )
            ev_tuple = tuple(pne_events)
            pnes_lists.append(ReadAlsPerNoteEventList(cc=cc_val, note_id=nid_val, events=ev_tuple))
            mpe_by_note_and_cc[(nid_val, cc_val)] = ev_tuple

    notes: list[ReadAlsNote] = []
    key_tracks = clip_el.find("Notes/KeyTracks")
    if key_tracks is not None:
        for kt in key_tracks.findall("KeyTrack"):
            pitch = _parse_int(_child_val(kt, "MidiKey"), 60)
            notes_el = kt.find("Notes")
            if notes_el is None:
                continue
            for ne in notes_el.findall("MidiNoteEvent"):
                nid = _parse_int(ne.get("NoteId"), 0)
                notes.append(
                    ReadAlsNote(
                        pitch=pitch,
                        time=_parse_float(ne.get("Time"), 0.0),
                        duration=_parse_float(ne.get("Duration"), 0.0),
                        velocity=_parse_int(ne.get("Velocity"), 100),
                        off_velocity=_parse_int(ne.get("OffVelocity"), 64),
                        probability=_parse_float(ne.get("Probability"), 1.0),
                        is_enabled=_parse_bool(ne.get("IsEnabled"), True),
                        note_id=nid,
                        pitch_bend_events=mpe_by_note_and_cc.get((nid, _MPE_CC_PITCH_BEND), ()),
                        timbre_events=mpe_by_note_and_cc.get((nid, _MPE_CC_TIMBRE), ()),
                        pressure_events=mpe_by_note_and_cc.get((nid, _MPE_CC_PRESSURE), ()),
                    )
                )
    notes.sort(key=lambda n: (n.time, n.pitch, n.note_id))

    clip_envs = _parse_envelopes_container(
        clip_el.find("Envelopes/Envelopes"),
        envelope_tag="ClipEnvelope",
        param_targets=param_targets or {},
        ctrl_targets=ctrl_targets or {},
    )

    return ReadAlsMidiClip(
        id=_parse_int(clip_el.get("Id"), 0),
        name=_child_val(clip_el, "Name") or "",
        color=_parse_int(_child_val(clip_el, "Color"), 0),
        time=_parse_float(clip_el.get("Time"), 0.0),
        current_start=_parse_float(_child_val(clip_el, "CurrentStart"), 0.0),
        current_end=_parse_float(_child_val(clip_el, "CurrentEnd"), 0.0),
        loop_start=_parse_float(_child_val(loop_el, "LoopStart"), 0.0),
        loop_end=_parse_float(_child_val(loop_el, "LoopEnd"), 0.0),
        start_relative=_parse_float(_child_val(loop_el, "StartRelative"), 0.0),
        loop_on=_parse_bool(_child_val(loop_el, "LoopOn"), True),
        disabled=_parse_bool(_child_val(clip_el, "Disabled"), False),
        time_sig_numerator=ts_num,
        time_sig_denominator=ts_den,
        scale_root=scale_root,
        scale_name=scale_name,
        notes=tuple(notes),
        envelopes=clip_envs,
        per_note_event_lists=tuple(pnes_lists),
    )


def _parse_audio_clip(
    clip_el: ET.Element,
    *,
    param_targets: dict[int, str] | None = None,
    ctrl_targets: dict[int, int] | None = None,
) -> ReadAlsAudioClip:
    loop_el = clip_el.find("Loop")
    fades_el = clip_el.find("Fades")
    sref_el = clip_el.find("SampleRef")
    fref_el = sref_el.find("FileRef") if sref_el is not None else None
    ts_num, ts_den = _parse_clip_time_sig(clip_el)

    markers: list[ReadAlsWarpMarker] = []
    wm_el = clip_el.find("WarpMarkers")
    if wm_el is not None:
        for wm in wm_el.findall("WarpMarker"):
            markers.append(
                ReadAlsWarpMarker(
                    id=_parse_int(wm.get("Id"), 0),
                    sec_time=_parse_float(wm.get("SecTime"), 0.0),
                    beat_time=_parse_float(wm.get("BeatTime"), 0.0),
                )
            )
    markers.sort(key=lambda m: (m.id, m.beat_time))

    clip_envs = _parse_envelopes_container(
        clip_el.find("Envelopes/Envelopes"),
        envelope_tag="ClipEnvelope",
        param_targets=param_targets or {},
        ctrl_targets=ctrl_targets or {},
    )

    return ReadAlsAudioClip(
        id=_parse_int(clip_el.get("Id"), 0),
        name=_child_val(clip_el, "Name") or "",
        color=_parse_int(_child_val(clip_el, "Color"), 0),
        time=_parse_float(clip_el.get("Time"), 0.0),
        current_start=_parse_float(_child_val(clip_el, "CurrentStart"), 0.0),
        current_end=_parse_float(_child_val(clip_el, "CurrentEnd"), 0.0),
        loop_start=_parse_float(_child_val(loop_el, "LoopStart"), 0.0),
        loop_end=_parse_float(_child_val(loop_el, "LoopEnd"), 0.0),
        start_relative=_parse_float(_child_val(loop_el, "StartRelative"), 0.0),
        loop_on=_parse_bool(_child_val(loop_el, "LoopOn"), True),
        disabled=_parse_bool(_child_val(clip_el, "Disabled"), False),
        is_warped=_parse_bool(_child_val(clip_el, "IsWarped"), True),
        warp_mode=_parse_int(_child_val(clip_el, "WarpMode"), 0),
        pitch_coarse=_parse_int(_child_val(clip_el, "PitchCoarse"), 0),
        pitch_fine=_parse_float(_child_val(clip_el, "PitchFine"), 0.0),
        fade_in_length=_parse_float(_child_val(fades_el, "FadeInLength"), 0.0),
        fade_out_length=_parse_float(_child_val(fades_el, "FadeOutLength"), 0.0),
        relative_path_type=_parse_int(_child_val(fref_el, "RelativePathType"), 0),
        relative_path=_child_val(fref_el, "RelativePath") or "",
        path=_child_val(fref_el, "Path") or "",
        default_duration=_parse_int(_child_val(sref_el, "DefaultDuration"), 0),
        default_sample_rate=_parse_int(_child_val(sref_el, "DefaultSampleRate"), 44100),
        last_mod_date=_parse_int(_child_val(sref_el, "LastModDate"), 0),
        time_sig_numerator=ts_num,
        time_sig_denominator=ts_den,
        warp_markers=tuple(markers),
        envelopes=clip_envs,
    )


def _parse_sends(mixer_el: ET.Element | None) -> tuple[ReadAlsSend, ...]:
    sends_el = mixer_el.find("Sends") if mixer_el is not None else None
    if sends_el is None:
        return ()
    result: list[ReadAlsSend] = []
    for holder in sends_el.findall("TrackSendHolder"):
        send_val = _parse_float(_child_val(holder.find("Send"), "Manual"), 0.0)
        en_node = holder.find("EnabledByUser")
        en_tag = "EnabledByUser"
        if en_node is None:
            en_node = holder.find("Active")
            en_tag = "Active" if en_node is not None else ""
        enabled = _parse_bool(en_node.get("Value") if en_node is not None else None, True)
        result.append(
            ReadAlsSend(
                id=_parse_int(holder.get("Id"), 0),
                send_linear=send_val,
                enabled=enabled,
                enabled_tag=en_tag,
            )
        )
    return tuple(result)


def _parse_uid_fields(uid_el: ET.Element | None) -> tuple[int, ...]:
    if uid_el is None:
        return ()
    fields: list[int] = []
    for idx in range(4):
        f_val = _child_val(uid_el, f"Fields.{idx}")
        if f_val is not None:
            fields.append(_parse_int(f_val, 0))
    return tuple(fields)


def _parse_device_element(dev_el: ET.Element) -> ReadAlsDevice:
    dev_id = _parse_int(dev_el.get("Id"), 0)
    enabled = _parse_bool(_child_val(dev_el.find("On"), "Manual"), True)

    if dev_el.tag == "PluginDevice":
        info = dev_el.find("PluginDesc/Vst3PluginInfo")
        preset = info.find("Preset/Vst3Preset") if info is not None else None
        ps_el = preset.find("ProcessorState") if preset is not None else None
        proc_hex = (
            (ps_el.text or ps_el.get("Value") or "").strip()
            if ps_el is not None
            else ""
        )
        proc_bytes = bytes.fromhex(proc_hex) if proc_hex else b""
        ctrl_el = preset.find("ControllerState") if preset is not None else None
        ctrl_hex = (ctrl_el.get("Value") or ctrl_el.text or "").strip() if ctrl_el is not None else ""
        params: list[ReadAlsPluginParam] = []
        plist = dev_el.find("ParameterList")
        if plist is not None:
            for p_el in plist.findall("PluginFloatParameter"):
                p_name = _child_val(p_el, "ParameterName") or ""
                p_id = _parse_int(_child_val(p_el, "ParameterId"), -1)
                if not p_name and p_id < 0:
                    continue
                pv = p_el.find("ParameterValue")
                at = pv.find("AutomationTarget") if pv is not None else None
                params.append(
                    ReadAlsPluginParam(
                        slot_id=_parse_int(p_el.get("Id"), 0),
                        parameter_id=p_id,
                        name=p_name,
                        visual_index=_parse_int(_child_val(p_el, "VisualIndex"), 0),
                        value=_parse_float(_child_val(pv, "Manual"), 0.0),
                        automation_target_id=_parse_int(at.get("Id") if at is not None else None, 0),
                    )
                )
        return ReadAlsDevice(
            id=dev_id,
            tag=dev_el.tag,
            enabled=enabled,
            name=_child_val(info, "Name") or "",
            device_type=_parse_int(_child_val(info, "DeviceType"), 0),
            mpe_enabled=_parse_bool(_child_val(dev_el, "MpeEnabled"), False),
            preset_mpe_enabled=_parse_int(_child_val(preset, "MpeEnabled"), 0),
            stored_all_parameters=_parse_bool(_child_val(preset, "StoredAllParameters"), False),
            uid_fields=_parse_uid_fields(info.find("Uid") if info is not None else None),
            preset_uid_fields=_parse_uid_fields(preset.find("Uid") if preset is not None else None),
            processor_state_hex=proc_hex,
            processor_state_bytes=proc_bytes,
            controller_state_hex=ctrl_hex,
            parameters=tuple(params),
        )

    if dev_el.tag == "Eq8":
        bands: list[ReadAlsEq8Band] = []
        for idx in range(8):
            b_el = dev_el.find(f"Bands.{idx}")
            if b_el is None:
                continue
            pa = b_el.find("ParameterA")
            pb = b_el.find("ParameterB")
            bands.append(
                ReadAlsEq8Band(
                    band_index=idx,
                    is_on=_parse_bool(_child_val(pa.find("IsOn") if pa is not None else None, "Manual"), False),
                    mode=_parse_int(_child_val(pa.find("Mode") if pa is not None else None, "Manual"), 3),
                    freq=_parse_float(_child_val(pa.find("Freq") if pa is not None else None, "Manual"), 1000.0),
                    gain=_parse_float(_child_val(pa.find("Gain") if pa is not None else None, "Manual"), 0.0),
                    q=_parse_float(_child_val(pa.find("Q") if pa is not None else None, "Manual"), 0.707),
                    param_b_is_on=_parse_bool(
                        _child_val(pb.find("IsOn") if pb is not None else None, "Manual"), False
                    ),
                    param_b_mode=_parse_int(_child_val(pb.find("Mode") if pb is not None else None, "Manual"), 3),
                    param_b_freq=_parse_float(
                        _child_val(pb.find("Freq") if pb is not None else None, "Manual"), 1000.0
                    ),
                    param_b_gain=_parse_float(
                        _child_val(pb.find("Gain") if pb is not None else None, "Manual"), 0.0
                    ),
                    param_b_q=_parse_float(_child_val(pb.find("Q") if pb is not None else None, "Manual"), 0.707),
                )
            )
        return ReadAlsDevice(
            id=dev_id,
            tag=dev_el.tag,
            enabled=enabled,
            name="Eq8",
            eq8_bands=tuple(bands),
        )

    if dev_el.tag == "Compressor2":
        return ReadAlsDevice(
            id=dev_id,
            tag=dev_el.tag,
            enabled=enabled,
            name="Compressor2",
            comp_threshold_linear=_parse_float(_child_val(dev_el.find("Threshold"), "Manual"), 1.0),
            comp_ratio=_parse_float(_child_val(dev_el.find("Ratio"), "Manual"), 2.0),
            comp_attack_ms=_parse_float(_child_val(dev_el.find("Attack"), "Manual"), 1.0),
            comp_release_ms=_parse_float(_child_val(dev_el.find("Release"), "Manual"), 50.0),
            comp_gain_db=_parse_float(_child_val(dev_el.find("Gain"), "Manual"), 0.0),
            comp_gain_compensation=_parse_bool(_child_val(dev_el.find("GainCompensation"), "Manual"), False),
            dry_wet=_parse_float(_child_val(dev_el.find("DryWet"), "Manual"), 1.0),
        )

    return ReadAlsDevice(
        id=dev_id,
        tag=dev_el.tag,
        enabled=enabled,
        name=dev_el.tag,
        dry_wet=_parse_float(_child_val(dev_el.find("DryWet"), "Manual"), 1.0),
        mix_direct=_parse_float(_child_val(dev_el.find("MixDirect"), "Manual"), 1.0),
    )


def _parse_devices(trk_el: ET.Element) -> tuple[ReadAlsDevice, ...]:
    devs_el = trk_el.find("DeviceChain/DeviceChain/Devices")
    if devs_el is None:
        return ()
    return tuple(_parse_device_element(d) for d in list(devs_el))


def _parse_track_common(trk_el: ET.Element, is_live_12: bool) -> ReadAlsTrack:
    name_el = trk_el.find("Name")
    eff_name = _child_val(name_el, "EffectiveName")
    user_name = _child_val(name_el, "UserName")
    name = eff_name if eff_name is not None else (user_name or "")

    mixer_el = trk_el.find("DeviceChain/Mixer")
    speaker_on = _parse_bool(_child_val(mixer_el.find("Speaker") if mixer_el is not None else None, "Manual"), True)
    solo = _parse_bool(_child_val(mixer_el, "SoloSink"), False)
    vol_lin = _parse_float(_child_val(mixer_el.find("Volume") if mixer_el is not None else None, "Manual"), 1.0)
    pan_norm = _parse_float(_child_val(mixer_el.find("Pan") if mixer_el is not None else None, "Manual"), 0.0)
    out_target = _child_val(trk_el.find("DeviceChain/AudioOutputRouting"), "Target") or ""

    param_targets, ctrl_targets = _build_track_pointee_index(trk_el)
    trk_envs = _parse_envelopes_container(
        trk_el.find("AutomationEnvelopes/Envelopes"),
        envelope_tag="AutomationEnvelope",
        param_targets=param_targets,
        ctrl_targets=ctrl_targets,
    )

    session_slots: list[ReadAlsClipSlot] = []
    arr_clips: list[ReadAlsMidiClip | ReadAlsAudioClip] = []
    group_slot_count = 0

    if trk_el.tag == "GroupTrack":
        slots_el = trk_el.find("Slots")
        if slots_el is not None:
            group_slot_count = len(slots_el.findall("GroupTrackSlot"))
    else:
        slot_list = trk_el.find("DeviceChain/MainSequencer/ClipSlotList")
        if slot_list is not None:
            for cs in slot_list.findall("ClipSlot"):
                has_stop = _parse_bool(_child_val(cs, "HasStop"), True)
                val_el = cs.find("ClipSlot/Value")
                clip_obj: ReadAlsMidiClip | ReadAlsAudioClip | None = None
                if val_el is not None:
                    mc = val_el.find("MidiClip")
                    ac = val_el.find("AudioClip")
                    if mc is not None:
                        clip_obj = _parse_midi_clip(
                            mc, is_live_12, param_targets=param_targets, ctrl_targets=ctrl_targets
                        )
                    elif ac is not None:
                        clip_obj = _parse_audio_clip(
                            ac, param_targets=param_targets, ctrl_targets=ctrl_targets
                        )
                session_slots.append(
                    ReadAlsClipSlot(
                        id=_parse_int(cs.get("Id"), 0),
                        has_stop=has_stop,
                        clip=clip_obj,
                    )
                )

        if trk_el.tag == "MidiTrack":
            events_el = trk_el.find("DeviceChain/MainSequencer/ClipTimeable/ArrangerAutomation/Events")
            if events_el is not None:
                for mc in events_el.findall("MidiClip"):
                    arr_clips.append(
                        _parse_midi_clip(
                            mc, is_live_12, param_targets=param_targets, ctrl_targets=ctrl_targets
                        )
                    )
        elif trk_el.tag == "AudioTrack":
            events_el = trk_el.find("DeviceChain/MainSequencer/Sample/ArrangerAutomation/Events")
            if events_el is not None:
                for ac in events_el.findall("AudioClip"):
                    arr_clips.append(
                        _parse_audio_clip(
                            ac, param_targets=param_targets, ctrl_targets=ctrl_targets
                        )
                    )

    return ReadAlsTrack(
        id=_parse_int(trk_el.get("Id"), 0),
        tag=trk_el.tag,
        name=name,
        color=_parse_int(_child_val(trk_el, "Color"), 0),
        track_group_id=_parse_int(_child_val(trk_el, "TrackGroupId"), -1),
        audio_out_target=out_target,
        muted=not speaker_on,
        solo=solo,
        volume_linear=vol_lin,
        pan_norm=pan_norm,
        sends=_parse_sends(mixer_el),
        session_slots=tuple(session_slots),
        group_slot_count=group_slot_count,
        arrangement_clips=tuple(arr_clips),
        envelopes=trk_envs,
        devices=_parse_devices(trk_el),
        child_tracks=(),
    )


def read_als_element(root: ET.Element) -> ReadAlsProject:
    """Parse an `<Ableton>` ElementTree root into `ReadAlsProject`."""
    if root.tag != "Ableton":
        raise ValueError(f"Expected <Ableton> root element, got <{root.tag}>")
    live_set = root.find("LiveSet")
    if live_set is None:
        raise ValueError("Missing <LiveSet> inside <Ableton>")

    main_track = live_set.find("MainTrack")
    master_track = live_set.find("MasterTrack")
    if main_track is not None:
        is_live_12 = True
        master_tag = "MainTrack"
        bus_track = main_track
    elif master_track is not None:
        is_live_12 = False
        master_tag = "MasterTrack"
        bus_track = master_track
    else:
        raise ValueError("Missing <MainTrack> or <MasterTrack> in <LiveSet>")

    bus_mixer = bus_track.find("DeviceChain/Mixer")
    tempo_el = bus_mixer.find("Tempo") if bus_mixer is not None else None
    bpm_manual = _parse_float(_child_val(tempo_el, "Manual"), 120.0)
    tempo_at = tempo_el.find("AutomationTarget") if tempo_el is not None else None
    tempo_tid = tempo_at.get("Id") if tempo_at is not None else None

    ts_el = bus_mixer.find("TimeSignature") if bus_mixer is not None else None
    ts_encoded = _parse_int(_child_val(ts_el, "Manual"), 201)
    ts_num, ts_den = _decode_time_signature(ts_encoded)
    ts_at = ts_el.find("AutomationTarget") if ts_el is not None else None
    ts_tid = ts_at.get("Id") if ts_at is not None else None

    bpm_env_pts: list[tuple[float, float]] = []
    ts_env_pts: list[tuple[float, int]] = []
    bus_envs = bus_track.find("AutomationEnvelopes/Envelopes")
    if bus_envs is not None:
        for env in bus_envs.findall("AutomationEnvelope"):
            pid_val = _child_val(env.find("EnvelopeTarget"), "PointeeId")
            events = env.find("Automation/Events")
            if events is None or pid_val is None:
                continue
            if tempo_tid is not None and pid_val == tempo_tid:
                for ev in events.findall("FloatEvent"):
                    bpm_env_pts.append(
                        (_parse_float(ev.get("Time"), 0.0), _parse_float(ev.get("Value"), bpm_manual))
                    )
            elif ts_tid is not None and pid_val == ts_tid:
                for ev in events.findall("EnumEvent"):
                    ts_env_pts.append(
                        (_parse_float(ev.get("Time"), 0.0), _parse_int(ev.get("Value"), ts_encoded))
                    )

    scale_root, scale_name = _parse_scale_info(live_set, is_live_12)
    transport = live_set.find("Transport")
    loop_on = _parse_bool(_child_val(transport, "LoopOn"), False)
    loop_start = _parse_float(_child_val(transport, "LoopStart"), 0.0)
    loop_length = _parse_float(_child_val(transport, "LoopLength"), 0.0)

    locators: list[ReadAlsLocator] = []
    locs_el = live_set.find("Locators/Locators")
    if locs_el is not None:
        for loc in locs_el.findall("Locator"):
            locators.append(
                ReadAlsLocator(
                    id=_parse_int(loc.get("Id"), 0),
                    time=_parse_float(_child_val(loc, "Time"), 0.0),
                    name=_child_val(loc, "Name") or "",
                    annotation=_child_val(loc, "Annotation") or "",
                )
            )

    scenes: list[ReadAlsScene] = []
    scenes_el = live_set.find("Scenes")
    if scenes_el is not None:
        for sc in scenes_el.findall("Scene"):
            scenes.append(
                ReadAlsScene(
                    id=_parse_int(sc.get("Id"), 0),
                    name=_child_val(sc, "Name") or "",
                    color=_parse_int(_child_val(sc, "Color"), 0),
                    annotation=_child_val(sc, "Annotation") or "",
                    tempo=_parse_float(_child_val(sc, "Tempo"), bpm_manual),
                )
            )

    sends_pre: list[bool] = []
    sp_el = live_set.find("SendsPre")
    if sp_el is not None:
        for b in sp_el.findall("SendPreBool"):
            sends_pre.append(_parse_bool(b.get("Value"), False))

    raw_tracks: list[ReadAlsTrack] = []
    return_tracks: list[ReadAlsReturnTrack] = []
    tracks_el = live_set.find("Tracks")
    if tracks_el is not None:
        for trk_el in tracks_el:
            if trk_el.tag not in _TRACK_TAGS:
                continue
            parsed = _parse_track_common(trk_el, is_live_12)
            if trk_el.tag == "ReturnTrack":
                return_tracks.append(
                    ReadAlsReturnTrack(
                        id=parsed.id,
                        name=parsed.name,
                        color=parsed.color,
                        muted=parsed.muted,
                        solo=parsed.solo,
                        volume_linear=parsed.volume_linear,
                        pan_norm=parsed.pan_norm,
                        sends=parsed.sends,
                        devices=parsed.devices,
                    )
                )
            else:
                raw_tracks.append(parsed)

    # Nest grouped child tracks under their parent GroupTrack while also indexing all by Id
    children_by_group: dict[int, list[ReadAlsTrack]] = {}
    for trk in raw_tracks:
        if trk.track_group_id != -1:
            children_by_group.setdefault(trk.track_group_id, []).append(trk)

    top_tracks: list[ReadAlsTrack] = []
    by_id: dict[int, ReadAlsTrack] = {}
    for trk in raw_tracks:
        if trk.track_group_id != -1:
            by_id[trk.id] = trk
            continue
        if trk.tag == "GroupTrack":
            children = tuple(children_by_group.get(trk.id, ()))
            grp = ReadAlsTrack(
                id=trk.id,
                tag=trk.tag,
                name=trk.name,
                color=trk.color,
                track_group_id=trk.track_group_id,
                audio_out_target=trk.audio_out_target,
                muted=trk.muted,
                solo=trk.solo,
                volume_linear=trk.volume_linear,
                pan_norm=trk.pan_norm,
                sends=trk.sends,
                session_slots=trk.session_slots,
                group_slot_count=trk.group_slot_count,
                arrangement_clips=trk.arrangement_clips,
                envelopes=trk.envelopes,
                devices=trk.devices,
                child_tracks=children,
            )
            top_tracks.append(grp)
            by_id[grp.id] = grp
        else:
            top_tracks.append(trk)
            by_id[trk.id] = trk

    master_devices = _parse_devices(bus_track)

    return ReadAlsProject(
        is_live_12=is_live_12,
        master_tag=master_tag,
        creator=root.get("Creator", ""),
        bpm_manual=bpm_manual,
        bpm_envelope=tuple(bpm_env_pts),
        time_sig_encoded_manual=ts_encoded,
        time_sig_numerator=ts_num,
        time_sig_denominator=ts_den,
        time_sig_envelope=tuple(ts_env_pts),
        scale_root=scale_root,
        scale_name=scale_name,
        transport_loop_on=loop_on,
        transport_loop_start=loop_start,
        transport_loop_length=loop_length,
        locators=tuple(locators),
        scenes=tuple(scenes),
        tracks=tuple(top_tracks),
        return_tracks=tuple(return_tracks),
        master_devices=master_devices,
        sends_pre=tuple(sends_pre),
        tracks_by_id=by_id,
    )


def read_als(als_path: Path | str) -> ReadAlsProject:
    """Read and parse a `.als` file (gzipped or plain XML) into `ReadAlsProject`."""
    path = Path(als_path)
    raw = path.read_bytes()
    if raw[:2] == b"\x1f\x8b":
        try:
            xml_bytes = gzip.decompress(raw)
        except (OSError, EOFError, zlib.error) as exc:
            raise ValueError(f"Corrupt gzip data in {path}: {exc}") from exc
    else:
        xml_bytes = raw
    root = ET.fromstring(xml_bytes)
    return read_als_element(root)


def _clamp_gain(val: float) -> float:
    return max(_LIVE_MIN_LINEAR_GAIN, min(_LIVE_MAX_LINEAR_GAIN, float(val)))


def _clamp_send(val: float) -> float:
    return max(_LIVE_MIN_LINEAR_GAIN, min(1.0, float(val)))


def _clamp_pan(val: float) -> float:
    return max(-1.0, min(1.0, float(val)))


def _expected_float_events_sequence(
    points: tuple[EnvelopePointPlan, ...],
    value_transform,
) -> list[tuple[float, float]]:
    seq: list[tuple[float, float]] = []
    prev_val: float | None = None
    prev_interp = True
    for pt in points:
        t_b = float(pt.time_beats)
        val = float(value_transform(pt.value))
        if (
            _STEP_DELTA_DUPLICATE_AT_TRANSITION
            and prev_val is not None
            and not prev_interp
            and abs(val - prev_val) > 1e-9
        ):
            seq.append((t_b, prev_val))
        seq.append((t_b, val))
        prev_val = val
        prev_interp = bool(pt.is_interpolated)
    return seq


def _expected_mpe_events_sequence(
    points: tuple[MpePointPlan, ...],
    cc: int,
) -> list[tuple[float, float]]:
    seq: list[tuple[float, float]] = []
    prev_val: float | None = None
    prev_interp = True
    for pt in points:
        t_off = float(pt.time_beats)
        val = _scale_mpe_value(cc, pt.value)
        if (
            _STEP_DELTA_DUPLICATE_AT_TRANSITION
            and prev_val is not None
            and not prev_interp
            and abs(val - prev_val) > 1e-9
        ):
            seq.append((t_off, prev_val))
        seq.append((t_off, val))
        prev_val = val
        prev_interp = bool(pt.is_interpolated)
    return seq


def _assert_track_devices_match(
    expected_devices: tuple[DevicePlan, ...],
    read_devices: tuple[ReadAlsDevice, ...],
    *,
    plugin_states_by_id: dict[str, PluginStateAssetPlan],
    expected_mpe_enabled: bool,
) -> None:
    expected_filtered = [
        d for d in expected_devices if d.device_type in ("vst3", "equalizer", "compressor")
    ]
    assert len(read_devices) == len(expected_filtered), (
        f"Device count mismatch: {[d.tag for d in read_devices]} != "
        f"{[d.device_type for d in expected_filtered]}"
    )

    exp_vst3 = [d for d in expected_filtered if d.device_type == "vst3"]
    act_vst3 = [d for d in read_devices if d.tag == "PluginDevice"]
    assert len(act_vst3) == len(exp_vst3)
    for p_dev, r_dev in zip(exp_vst3, act_vst3):
        is_inst = (p_dev.device_role or "").strip().lower() == "instrument"
        exp_dt = 1 if is_inst else 2
        assert r_dev.enabled == p_dev.enabled
        assert r_dev.device_type == exp_dt
        assert r_dev.name == (p_dev.device_name or ("DelugeSynth" if is_inst else "DelugeFX"))
        cid_hex = str(p_dev.params.get("device_id", ""))
        exp_uid = cid_hex_to_signed_int32_fields(cid_hex)
        assert r_dev.uid_fields == exp_uid
        assert r_dev.preset_uid_fields == exp_uid
        assert r_dev.mpe_enabled == (is_inst and expected_mpe_enabled)
        assert r_dev.controller_state_hex == ""

        ps = plugin_states_by_id.get(p_dev.device_id)
        if ps is not None and ps.preset_bytes:
            exp_comp = parse_vstpreset_bytes(ps.preset_bytes).chunks.get("Comp", b"")
            assert r_dev.processor_state_bytes == exp_comp
            if r_dev.name == "DelugeSynth":
                decoded_xml, decoded_assets = parse_deluge_synth_comp_state(r_dev.processor_state_bytes)
                assert decoded_xml == ps.state_xml
                assert tuple(a.key for a in decoded_assets) == ps.embedded_assets
                if ps.embedded_assets:
                    assert all(isinstance(a, EmbeddedAudioAsset) and len(a.data) > 0 for a in decoded_assets)
            elif r_dev.name == "DelugeFX":
                fx_xml = r_dev.processor_state_bytes.decode("utf-8")
                assert fx_xml == ps.state_xml
                assert ET.fromstring(fx_xml).tag == "delugeFxPreset"

        assert len(r_dev.parameters) == len(p_dev.vst3_parameters)
        for idx, (exp_vp, act_vp) in enumerate(zip(p_dev.vst3_parameters, r_dev.parameters)):
            assert act_vp.parameter_id == int(exp_vp.vst3_param_id)
            assert act_vp.name == exp_vp.name
            assert act_vp.visual_index == idx
            assert abs(act_vp.value - float(exp_vp.value)) <= 1e-5
            assert act_vp.automation_target_id > 0

    exp_eq = [d for d in expected_filtered if d.device_type == "equalizer"]
    act_eq = [d for d in read_devices if d.tag == "Eq8"]
    assert len(act_eq) == len(exp_eq)
    for p_dev, r_eq in zip(exp_eq, act_eq):
        assert r_eq.enabled == p_dev.enabled
        assert len(r_eq.eq8_bands) >= 4
        b0, b1, b2, b3 = r_eq.eq8_bands[:4]
        assert b0.mode == _EQ8_MODE_LOW_SHELF and b0.param_b_mode == _EQ8_MODE_LOW_SHELF
        assert b1.mode == _EQ8_MODE_HIGH_SHELF and b1.param_b_mode == _EQ8_MODE_HIGH_SHELF
        assert b2.mode == _EQ8_MODE_LPF and b2.param_b_mode == _EQ8_MODE_LPF
        assert b3.mode == _EQ8_MODE_HPF and b3.param_b_mode == _EQ8_MODE_HPF
        assert b0.is_on == bool(p_dev.params.get("low_shelf_enabled", True))
        assert b1.is_on == bool(p_dev.params.get("high_shelf_enabled", True))
        assert b2.is_on == bool(p_dev.params.get("lpf_enabled", True))
        assert b3.is_on == bool(p_dev.params.get("hpf_enabled", True))
        assert abs(b0.freq - max(30.0, min(22000.0, float(p_dev.params.get("low_shelf_freq_hz", 100.0))))) <= 1e-4
        assert abs(b0.gain - max(-15.0, min(15.0, float(p_dev.params.get("low_shelf_gain_db", 0.0))))) <= 1e-4
        assert abs(b1.freq - max(30.0, min(22000.0, float(p_dev.params.get("high_shelf_freq_hz", 4000.0))))) <= 1e-4
        assert abs(b1.gain - max(-15.0, min(15.0, float(p_dev.params.get("high_shelf_gain_db", 0.0))))) <= 1e-4
        assert abs(b2.freq - max(30.0, min(22000.0, float(p_dev.params.get("lpf_freq_hz", 20000.0))))) <= 1e-4
        assert abs(b2.q - max(0.1, min(18.0, float(p_dev.params.get("lpf_q", 0.707))))) <= 1e-4
        assert abs(b3.freq - max(30.0, min(22000.0, float(p_dev.params.get("hpf_freq_hz", 20.0))))) <= 1e-4
        assert abs(b3.q - max(0.1, min(18.0, float(p_dev.params.get("hpf_q", 0.707))))) <= 1e-4
        for band in (b0, b1, b2, b3):
            assert band.param_b_is_on == band.is_on
            assert abs(band.param_b_freq - band.freq) <= 1e-6
            assert abs(band.param_b_gain - band.gain) <= 1e-6
            assert abs(band.param_b_q - band.q) <= 1e-6

    exp_comp = [d for d in expected_filtered if d.device_type == "compressor"]
    act_comp = [d for d in read_devices if d.tag == "Compressor2"]
    assert len(act_comp) == len(exp_comp)
    for p_dev, r_comp in zip(exp_comp, act_comp):
        assert r_comp.enabled == p_dev.enabled
        exp_thr_lin = db_to_live_linear_gain(float(p_dev.params.get("threshold_db", -18.0)))
        exp_att_ms = max(0.01, min(1000.0, float(p_dev.params.get("attack_sec", 0.01)) * 1000.0))
        exp_rel_ms = max(1.0, min(3000.0, float(p_dev.params.get("release_sec", 0.1)) * 1000.0))
        assert abs(r_comp.comp_threshold_linear - exp_thr_lin) <= 1e-6
        assert abs(r_comp.comp_ratio - max(1.0, float(p_dev.params.get("ratio", 4.0)))) <= 1e-4
        assert abs(r_comp.comp_attack_ms - exp_att_ms) <= 1e-4
        assert abs(r_comp.comp_release_ms - exp_rel_ms) <= 1e-4
        assert r_comp.comp_gain_compensation == bool(p_dev.params.get("auto_makeup", False))


def _assert_track_envelopes_match(
    trk_envelopes: tuple[EnvelopePlan, ...],
    read_envs: tuple[ReadAlsEnvelope, ...],
    *,
    return_index_by_id: dict[str, int],
    has_vst3: bool,
    device_param_keys: set[str] | None = None,
    beat_tol: float,
) -> None:
    expected_by_target: list[tuple[str, EnvelopePlan]] = []
    seen_targets: set[str] = set()
    for env in trk_envelopes:
        if not env.points or env.is_static_override:
            continue
        if env.target_kind == "vst3_param":
            if device_param_keys is None or env.param_name not in device_param_keys:
                continue
            t_name = env.param_name
        elif env.target_kind in ("param", "transpose"):
            canon = _PARAM_KEY_ALIASES.get(env.param_name, env.param_name)
            if canon in ("volume", "pan"):
                t_name = canon
            elif not has_vst3 and canon == "reverbAmount" and "reverb_return" in return_index_by_id:
                t_name = f"send:{return_index_by_id['reverb_return']}"
            elif not has_vst3 and canon == "delayFeedback" and "delay_return" in return_index_by_id:
                t_name = f"send:{return_index_by_id['delay_return']}"
            elif device_param_keys is not None and canon in device_param_keys:
                t_name = canon
            else:
                continue
        else:
            continue
        if t_name in seen_targets:
            continue
        seen_targets.add(t_name)
        expected_by_target.append((t_name, env))

    actual_by_target = {e.target_name: e for e in read_envs if e.target_name}
    assert len(actual_by_target) == len(expected_by_target), (
        f"Track AutomationEnvelope count mismatch: {sorted(actual_by_target)} != "
        f"{[t for t, _ in expected_by_target]}"
    )
    for t_name, exp_env in expected_by_target:
        act_env = actual_by_target[t_name]
        assert act_env.sentinel_value is not None
        if exp_env.target_kind == "vst3_param":
            fn = lambda v: max(0.0, min(1.0, float(v)))
        else:
            canon = _PARAM_KEY_ALIASES.get(exp_env.param_name, exp_env.param_name)
            if canon in _EQ_PARAM_NAMES:
                fn = lambda v, _c=canon: scale_eq_envelope_value(_c, float(v))
            elif canon in _COMP_PARAM_NAMES:
                fn = lambda v, _c=canon: scale_comp_envelope_value(_c, float(v))
            else:
                fn = lambda v, _c=canon, _u=exp_env.unit: _scale_mixer_envelope_value(_c, v, unit=_u)
        exp_seq = _expected_float_events_sequence(exp_env.points, fn)
        assert len(act_env.events) == len(exp_seq)
        for (et, ev), act_ev in zip(exp_seq, act_env.events):
            assert abs(act_ev.time - et) <= beat_tol
            assert abs(act_ev.value - ev) <= 1e-4


def _device_param_keys(devices: tuple[DevicePlan, ...]) -> set[str]:
    keys: set[str] = set()
    for d in devices:
        if d.device_type == "vst3":
            for vp in d.vst3_parameters:
                keys.add(vp.param_key)
        elif d.device_type == "equalizer":
            keys.update(
                {
                    "bass",
                    "treble",
                    "bassFrequency",
                    "trebleFrequency",
                    "lpfFrequency",
                    "lpfResonance",
                    "hpfFrequency",
                    "hpfResonance",
                }
            )
        elif d.device_type == "compressor":
            keys.add("compressorThreshold")
    return keys


def _assert_midi_clip_matches(
    plan_clip: NoteClipPlan,
    read_clip: ReadAlsMidiClip,
    *,
    expected_time: float,
    expected_current_start: float,
    expected_current_end: float,
    expected_play_start: float,
    expected_loop_start: float,
    expected_loop_end: float,
    expected_loop_on: bool,
    expected_enable: bool,
    return_index_by_id: dict[str, int] | None = None,
    has_vst3: bool = False,
    device_param_keys: set[str] | None = None,
    include_param_envelopes: bool = True,
    beat_tol: float,
) -> None:
    assert read_clip.name == plan_clip.name
    assert read_clip.color == nearest_ableton_color_index(plan_clip.colour_hex)
    assert abs(read_clip.time - expected_time) <= beat_tol
    assert abs(read_clip.current_start - expected_current_start) <= beat_tol
    assert abs(read_clip.current_end - expected_current_end) <= beat_tol
    assert abs(read_clip.loop_start - expected_loop_start) <= beat_tol
    assert abs(read_clip.loop_end - expected_loop_end) <= beat_tol
    exp_start_rel = float(expected_play_start) - float(expected_loop_start)
    assert abs(read_clip.start_relative - exp_start_rel) <= beat_tol
    assert read_clip.loop_on == expected_loop_on
    assert read_clip.disabled == (not expected_enable)

    exp_notes = sorted(plan_clip.notes, key=lambda n: (n.start_beats, n.pitch, n.row_index))
    act_notes = sorted(read_clip.notes, key=lambda n: (n.time, n.pitch, n.note_id))
    assert len(act_notes) == len(exp_notes), f"Note count mismatch: {len(act_notes)} != {len(exp_notes)}"
    for exp_n, act_n in zip(exp_notes, act_notes):
        assert act_n.pitch == int(exp_n.pitch)
        assert abs(act_n.time - exp_n.start_beats) <= beat_tol
        assert abs(act_n.duration - max(1e-6, exp_n.duration_beats)) <= beat_tol
        assert act_n.velocity == max(1, min(127, int(exp_n.velocity)))
        assert act_n.off_velocity == max(0, min(127, int(exp_n.lift)))
        assert abs(act_n.probability - max(0.0, min(1.0, float(exp_n.probability)))) <= 1e-6
        assert act_n.is_enabled == bool(exp_n.is_enabled)

        for cc, exp_pts, act_pts in (
            (_MPE_CC_PITCH_BEND, exp_n.pitch_bend_points, act_n.pitch_bend_events),
            (_MPE_CC_TIMBRE, exp_n.timbre_points, act_n.timbre_events),
            (_MPE_CC_PRESSURE, exp_n.pressure_points, act_n.pressure_events),
        ):
            exp_mpe_seq = _expected_mpe_events_sequence(exp_pts, cc)
            assert len(act_pts) == len(exp_mpe_seq), (
                f"MPE CC={cc} count mismatch on note_id={act_n.note_id}: {len(act_pts)} != {len(exp_mpe_seq)}"
            )
            for (et, ev), act_ev in zip(exp_mpe_seq, act_pts):
                assert abs(act_ev.time - et) <= beat_tol
                assert abs(act_ev.value - ev) <= 1e-4

    # Verify MIDI ClipEnvelopes (filtering out static overrides and honoring include_param_envelopes)
    ret_map = return_index_by_id or {}
    exp_clip_envs: list[tuple[str, EnvelopePlan]] = []
    seen_targets: set[str] = set()
    for env in plan_clip.envelopes:
        if not env.points or env.is_static_override:
            continue
        if env.target_kind == "cc1":
            ctrl_idx = int(env.controller if env.controller is not None else 1)
            if not (0 <= ctrl_idx <= 127):
                continue
            t_key = f"ctrl:{ctrl_idx}"
        elif env.target_kind == "pitch_bend":
            t_key = f"ctrl:{_CONTROLLER_TARGET_PITCH_BEND}"
        elif env.target_kind == "channel_pressure":
            t_key = f"ctrl:{_CONTROLLER_TARGET_CHANNEL_PRESSURE}"
        elif env.target_kind == "vst3_param":
            if not include_param_envelopes or device_param_keys is None or env.param_name not in device_param_keys:
                continue
            t_key = f"param:{env.param_name}"
        elif env.target_kind in ("param", "transpose"):
            if not include_param_envelopes:
                continue
            canon = _PARAM_KEY_ALIASES.get(env.param_name, env.param_name)
            if canon in ("volume", "pan"):
                t_key = f"param:{canon}"
            elif not has_vst3 and canon == "reverbAmount" and "reverb_return" in ret_map:
                t_key = f"param:send:{ret_map['reverb_return']}"
            elif not has_vst3 and canon == "delayFeedback" and "delay_return" in ret_map:
                t_key = f"param:send:{ret_map['delay_return']}"
            elif device_param_keys is not None and canon in device_param_keys:
                t_key = f"param:{canon}"
            else:
                continue
        else:
            continue
        if t_key in seen_targets:
            continue
        seen_targets.add(t_key)
        exp_clip_envs.append((t_key, env))

    assert len(read_clip.envelopes) == len(exp_clip_envs), (
        f"MidiClip ClipEnvelope count mismatch: {len(read_clip.envelopes)} != {len(exp_clip_envs)}"
    )
    act_by_key: dict[str, ReadAlsEnvelope] = {}
    for e in read_clip.envelopes:
        if e.controller_index is not None:
            act_by_key[f"ctrl:{e.controller_index}"] = e
        elif e.target_name:
            act_by_key[f"param:{e.target_name}"] = e

    eff_bend_range = (
        float(plan_clip.bend_range)
        if float(plan_clip.bend_range) > 0.0
        else _CLIP_ENV_PITCH_BEND_SEMITONE_RANGE
    )
    for t_key, exp_env in exp_clip_envs:
        assert t_key in act_by_key, f"Missing MidiClip ClipEnvelope {t_key!r}"
        act_env = act_by_key[t_key]
        if exp_env.target_kind == "cc1":
            fn = lambda v: max(0.0, min(1.0, float(v))) * _CLIP_ENV_MIDI_CC_SCALE
        elif exp_env.target_kind == "channel_pressure":
            fn = lambda v: max(0.0, min(1.0, float(v))) * _CLIP_ENV_PRESSURE_SCALE
        elif exp_env.target_kind == "vst3_param":
            fn = lambda v: max(0.0, min(1.0, float(v)))
        elif exp_env.target_kind in ("param", "transpose"):
            canon = _PARAM_KEY_ALIASES.get(exp_env.param_name, exp_env.param_name)
            if canon in _EQ_PARAM_NAMES:
                fn = lambda v, _c=canon: scale_eq_envelope_value(_c, float(v))
            elif canon in _COMP_PARAM_NAMES:
                fn = lambda v, _c=canon: scale_comp_envelope_value(_c, float(v))
            else:
                fn = lambda v, _c=canon, _u=exp_env.unit: _scale_mixer_envelope_value(_c, v, unit=_u)
        else:
            fn = lambda v, _br=eff_bend_range: max(-1.0, min(1.0, float(v) / _br)) * _CLIP_ENV_PITCH_BEND_SCALE
        exp_seq = _expected_float_events_sequence(exp_env.points, fn)
        assert len(act_env.events) == len(exp_seq)
        for (et, ev), act_ev in zip(exp_seq, act_env.events):
            assert abs(act_ev.time - et) <= beat_tol
            assert abs(act_ev.value - ev) <= 1e-4


def _assert_audio_clip_matches(
    plan_clip: AudioClipPlan,
    read_clip: ReadAlsAudioClip,
    *,
    bpm: float,
    bundle_audio: bool,
    expected_time: float,
    expected_current_start: float,
    expected_current_end: float,
    expected_play_start: float,
    expected_loop_start: float,
    expected_loop_end: float,
    expected_loop_on: bool,
    expected_enable: bool,
    beat_tol: float,
) -> None:
    assert read_clip.name == plan_clip.name
    assert read_clip.color == nearest_ableton_color_index(plan_clip.colour_hex)
    assert abs(read_clip.time - expected_time) <= beat_tol
    assert abs(read_clip.current_start - expected_current_start) <= beat_tol
    assert abs(read_clip.current_end - expected_current_end) <= beat_tol
    assert abs(read_clip.loop_start - expected_loop_start) <= beat_tol
    assert abs(read_clip.loop_end - expected_loop_end) <= beat_tol
    exp_start_rel = float(expected_play_start) - float(expected_loop_start)
    assert abs(read_clip.start_relative - exp_start_rel) <= beat_tol
    assert read_clip.loop_on == expected_loop_on
    assert read_clip.disabled == (not expected_enable)

    exp_warp_mode = _resolve_warp_mode(plan_clip.warp_algorithm, plan_clip.transpose, plan_clip.cents)
    assert read_clip.warp_mode == exp_warp_mode
    assert read_clip.pitch_coarse == int(plan_clip.transpose)
    assert abs(read_clip.pitch_fine - float(plan_clip.cents)) <= 1e-6

    exp_fade_beats = plan_clip.fade_in_sec * (bpm / 60.0) if plan_clip.fade_in_sec > 0.0 else 0.0
    assert abs(read_clip.fade_in_length - exp_fade_beats) <= 1e-6

    exp_warps = _audio_clip_warp_markers(plan_clip)
    assert len(read_clip.warp_markers) == len(exp_warps)
    for (exp_sec, exp_beat), act_wm in zip(exp_warps, read_clip.warp_markers):
        assert abs(act_wm.sec_time - exp_sec) <= 1e-6
        assert abs(act_wm.beat_time - exp_beat) <= beat_tol

    is_bundled, rel_path, abs_path = _resolve_ableton_sample_paths(
        plan_clip.sample_asset,
        plan_clip.file_path,
        is_reversed=plan_clip.reversed,
        bundle_audio=bundle_audio,
    )
    assert read_clip.last_mod_date == 0
    assert read_clip.relative_path_type == (1 if is_bundled else 0)
    if is_bundled:
        assert read_clip.relative_path == rel_path
        assert read_clip.path == ""
    else:
        assert read_clip.relative_path == ""
        assert read_clip.path == abs_path


def _assert_audio_clip_envelopes_match(
    plan_clip: AudioClipPlan,
    read_clip: ReadAlsAudioClip,
    *,
    return_index_by_id: dict[str, int],
    has_vst3: bool,
    device_param_keys: set[str] | None = None,
    beat_tol: float,
) -> None:
    expected_by_target: list[tuple[str, EnvelopePlan]] = []
    seen_targets: set[str] = set()
    for env in plan_clip.envelopes:
        if not env.points or env.is_static_override:
            continue
        if env.target_kind == "vst3_param":
            if device_param_keys is None or env.param_name not in device_param_keys:
                continue
            t_name = env.param_name
        elif env.target_kind in ("param", "transpose"):
            canon = _PARAM_KEY_ALIASES.get(env.param_name, env.param_name)
            if canon in ("volume", "pan"):
                t_name = canon
            elif not has_vst3 and canon == "reverbAmount" and "reverb_return" in return_index_by_id:
                t_name = f"send:{return_index_by_id['reverb_return']}"
            elif not has_vst3 and canon == "delayFeedback" and "delay_return" in return_index_by_id:
                t_name = f"send:{return_index_by_id['delay_return']}"
            elif device_param_keys is not None and canon in device_param_keys:
                t_name = canon
            else:
                continue
        else:
            continue
        if t_name in seen_targets:
            continue
        seen_targets.add(t_name)
        expected_by_target.append((t_name, env))

    actual_by_target = {e.target_name: e for e in read_clip.envelopes if e.target_name}
    assert len(actual_by_target) == len(expected_by_target), (
        f"AudioClip ClipEnvelope count mismatch: {sorted(actual_by_target)} != "
        f"{[t for t, _ in expected_by_target]}"
    )
    for t_name, exp_env in expected_by_target:
        act_env = actual_by_target[t_name]
        if exp_env.target_kind == "vst3_param":
            fn = lambda v: max(0.0, min(1.0, float(v)))
        else:
            canon = _PARAM_KEY_ALIASES.get(exp_env.param_name, exp_env.param_name)
            if canon in _EQ_PARAM_NAMES:
                fn = lambda v, _c=canon: scale_eq_envelope_value(_c, float(v))
            elif canon in _COMP_PARAM_NAMES:
                fn = lambda v, _c=canon: scale_comp_envelope_value(_c, float(v))
            else:
                fn = lambda v, _c=canon, _u=exp_env.unit: _scale_mixer_envelope_value(_c, v, unit=_u)
        exp_seq = _expected_float_events_sequence(exp_env.points, fn)
        assert len(act_env.events) == len(exp_seq)
        for (et, ev), act_ev in zip(exp_seq, act_env.events):
            assert abs(act_ev.time - et) <= beat_tol
            assert abs(act_ev.value - ev) <= 1e-4


def _assert_sends_match(
    trk: TrackPlan,
    r_sends: tuple[ReadAlsSend, ...],
    *,
    num_returns: int,
    return_index_by_id: dict[str, int],
    ref_params: set[str],
    is_live_12: bool,
) -> None:
    assert len(r_sends) == num_returns
    expected_tag = "EnabledByUser" if is_live_12 else "Active"
    has_vst3 = any(d.device_type == "vst3" for d in trk.devices)
    exp_levels = [0.0] * num_returns
    if not has_vst3 and "reverb_return" in return_index_by_id:
        if trk.has_reverb_send or trk.reverb_send_linear > 0.0 or "reverbAmount" in ref_params:
            exp_levels[return_index_by_id["reverb_return"]] = trk.reverb_send_linear
    if not has_vst3 and "delay_return" in return_index_by_id:
        if trk.has_delay_send or trk.delay_send_linear > 0.0 or "delayFeedback" in ref_params:
            exp_levels[return_index_by_id["delay_return"]] = trk.delay_send_linear

    for idx, (exp_lvl, act_send) in enumerate(zip(exp_levels, r_sends)):
        assert act_send.id == idx
        assert act_send.enabled is True
        assert act_send.enabled_tag == expected_tag
        exp_clamped = _clamp_send(exp_lvl) if exp_lvl > 0.0 else _LIVE_MIN_LINEAR_GAIN
        assert abs(act_send.send_linear - exp_clamped) <= 1e-6


def _source_sample_has_energy(
    resolved_path: Path,
    zone_start_sec: float,
    zone_end_sec: float,
    is_reversed: bool,
    cache: dict[tuple[Path, float, float, bool], bool],
) -> bool:
    """Return True if the source sample WAV/AIFF has any non-zero audio energy in its zone."""
    key = (resolved_path, round(zone_start_sec, 9), round(zone_end_sec, 9), bool(is_reversed))
    if key in cache:
        return cache[key]

    from deluge2daw.semantics.samples import aiff_to_wav_bytes, reverse_wav_bytes

    wav_bytes = aiff_to_wav_bytes(resolved_path.read_bytes())
    if is_reversed:
        wav_bytes = reverse_wav_bytes(wav_bytes)
    frames, _, sr = decode_wav_to_float_frames(wav_bytes)
    if not frames or sr <= 0:
        cache[key] = False
        return False
    z_start = max(0, min(len(frames), int(round(zone_start_sec * sr))))
    z_end = (
        max(z_start, min(len(frames), int(round(zone_end_sec * sr))))
        if zone_end_sec > zone_start_sec
        else len(frames)
    )
    has_energy = any(abs(s) > 1e-7 for frame in frames[z_start:z_end] for s in frame)
    cache[key] = has_energy
    return has_energy


def _assert_kit_session_audio_clip(
    drum,
    plan_clip: NoteClipPlan,
    r_slot: ReadAlsClipSlot,
    *,
    bpm: float,
    project_dir: Path,
    eff_bundle_audio: bool,
    beat_tol: float,
    wav_energy_cache: dict[Path, tuple[int, int, bool]],
    source_energy_cache: dict[tuple[Path, float, float, bool], bool],
) -> None:
    hits = plan_clip.drum_audio_hits.get(drum.drum_index, ())
    enabled_hits = tuple(h for h in hits if h.is_enabled and h.velocity > 0)
    any_enabled_hit = tuple(h for h in hits if h.is_enabled)
    asset = drum.sample_asset
    resolved_path = Path(asset.resolved_path) if (asset is not None and asset.resolved_path) else None
    can_stitch = (
        eff_bundle_audio
        and asset is not None
        and asset.exists
        and resolved_path is not None
        and resolved_path.is_file()
    )

    if not any_enabled_hit or not can_stitch:
        assert r_slot.clip is None, (
            f"Expected empty Session slot for drum {drum.name!r} "
            f"(hits={len(any_enabled_hit)}, can_stitch={can_stitch})"
        )
        return

    assert isinstance(r_slot.clip, ReadAlsAudioClip), (
        f"Expected AudioClip in Session slot for kit drum {drum.name!r}"
    )
    ac = r_slot.clip
    assert abs(ac.current_start - 0.0) <= beat_tol
    assert abs(ac.current_end - plan_clip.duration_beats) <= beat_tol
    assert abs(ac.loop_start - plan_clip.loop_start_beats) <= beat_tol
    assert abs(ac.loop_end - plan_clip.loop_end_beats) <= beat_tol
    exp_start_rel = float(plan_clip.play_start_beats) - float(plan_clip.loop_start_beats)
    assert abs(ac.start_relative - exp_start_rel) <= beat_tol
    assert ac.loop_on is True
    assert ac.disabled == (not plan_clip.enable)

    assert ac.relative_path_type == 1
    assert ac.relative_path.startswith("Samples/Imported/kit_loops/")
    assert ac.path == ""
    assert ac.last_mod_date == 0

    wav_on_disk = project_dir / ac.relative_path
    assert wav_on_disk.is_file(), f"Missing Option K1 Session kit WAV on disk: {wav_on_disk}"

    if wav_on_disk not in wav_energy_cache:
        frames, _, sr = decode_wav_to_float_frames(wav_on_disk.read_bytes())
        has_pcm_energy = any(abs(s) > 1e-7 for frame in frames for s in frame)
        wav_energy_cache[wav_on_disk] = (len(frames), sr, has_pcm_energy)
    num_frames, sr, has_pcm_energy = wav_energy_cache[wav_on_disk]

    safe_bpm = float(bpm) if float(bpm) > 0.0 else 120.0
    expected_frames = max(1, int(round(max(1e-6, float(plan_clip.duration_beats)) * (60.0 / safe_bpm) * sr)))
    assert abs(num_frames - expected_frames) <= 1, (
        f"Kit loop WAV {wav_on_disk.name} frame count {num_frames} != expected {expected_frames} (±1)"
    )
    assert ac.default_duration == num_frames
    assert ac.default_sample_rate == sr

    assert resolved_path is not None
    src_non_silent = _source_sample_has_energy(
        resolved_path,
        drum.zone_start_sec,
        drum.zone_end_sec,
        bool(drum.reversed),
        source_energy_cache,
    )
    # Check if any enabled hit actually falls within [0, duration_beats) with non-zero frames & velocity
    has_audible_hit = False
    for h in enabled_hits:
        onset_f = int(round(h.start_beats * (60.0 / safe_bpm) * sr))
        dur_f = int(round(h.duration_beats * (60.0 / safe_bpm) * sr))
        if 0 <= onset_f < num_frames and dur_f > 0:
            has_audible_hit = True
            break

    expected_energy = bool(has_audible_hit and src_non_silent)
    assert has_pcm_energy == expected_energy, (
        f"Kit loop WAV {wav_on_disk.name} energy={has_pcm_energy}, expected={expected_energy}"
    )


def assert_song_plan_als_roundtrip(
    plan: SongPlan,
    read_proj: ReadAlsProject,
    project_dir: Path,
    *,
    kit_mode: str | None = None,
    bundle_audio: bool | None = None,
    beat_tol: float = 1e-6,
) -> None:
    """Assert structural and musical round-trip equality between `plan` and `read_proj`."""
    eff_kit_mode = (kit_mode if kit_mode is not None else plan.kit_mode).strip().lower()
    if eff_kit_mode not in VALID_KIT_MODES:
        raise ValueError(f"Unsupported kit_mode {eff_kit_mode!r}")
    eff_bundle_audio = bool(bundle_audio) if bundle_audio is not None else bool(plan.bundle_audio)

    # 1. Tempo (manual + Tempo AutomationEnvelope) & TimeSignature (manual + EnumEvent)
    assert abs(read_proj.bpm_manual - plan.bpm) <= 1e-6
    if read_proj.bpm_envelope:
        for _, ev_bpm in read_proj.bpm_envelope:
            assert abs(ev_bpm - plan.bpm) <= 1e-6

    exp_den = plan.time_sig_denominator if plan.time_sig_denominator in (1, 2, 4, 8, 16) else 4
    exp_num = max(1, min(99, int(plan.time_sig_numerator)))
    assert read_proj.time_sig_numerator == exp_num
    assert read_proj.time_sig_denominator == exp_den
    if read_proj.time_sig_envelope:
        for _, ev_ts in read_proj.time_sig_envelope:
            assert ev_ts == read_proj.time_sig_encoded_manual

    # 2. ScaleInformation & Transport Loop Brace
    exp_root_str, exp_scale_name = _resolve_scale_values(
        plan.root_note, plan.mode_notes, read_proj.is_live_12
    )
    assert read_proj.scale_root == int(exp_root_str)
    assert read_proj.scale_name == exp_scale_name

    assert read_proj.transport_loop_on == bool(plan.arranger_loop_active)
    exp_loop_start = max(0.0, float(plan.arranger_loop_start_beats))
    exp_loop_len = max(0.0, float(plan.arranger_loop_end_beats) - exp_loop_start)
    assert abs(read_proj.transport_loop_start - exp_loop_start) <= beat_tol
    if exp_loop_len > 0.0:
        assert abs(read_proj.transport_loop_length - exp_loop_len) <= beat_tol

    # 3. Locators / Markers
    sorted_markers = sorted(plan.markers, key=lambda m: (m.time_beats, m.marker_id))
    assert len(read_proj.locators) == len(sorted_markers)
    for p_m, r_loc in zip(sorted_markers, read_proj.locators):
        assert abs(r_loc.time - p_m.time_beats) <= beat_tol
        assert r_loc.name == p_m.name
        assert r_loc.annotation == (p_m.kind or "")

    # 4. Scenes
    assert len(read_proj.scenes) == len(plan.scenes)
    for idx, (p_sc, r_sc) in enumerate(zip(plan.scenes, read_proj.scenes)):
        assert r_sc.id == idx
        assert r_sc.name == p_sc.name
        assert r_sc.color == nearest_ableton_color_index(p_sc.colour_hex)
        assert r_sc.annotation == (p_sc.repeat_annotation or "")

    # 5. ReturnTracks, SendsPre, and Master devices
    plugin_states_by_id: dict[str, PluginStateAssetPlan] = {
        ps.device_id: ps for ps in plan.plugin_states
    }
    _assert_track_devices_match(
        plan.devices,
        read_proj.master_devices,
        plugin_states_by_id=plugin_states_by_id,
        expected_mpe_enabled=False,
    )

    num_returns = len(plan.return_tracks)
    assert len(read_proj.return_tracks) == num_returns
    assert len(read_proj.sends_pre) == num_returns
    assert all(sp is False for sp in read_proj.sends_pre)
    for p_ret, r_ret in zip(plan.return_tracks, read_proj.return_tracks):
        assert r_ret.name == p_ret.name
        assert r_ret.color == nearest_ableton_color_index(p_ret.colour_hex)
        assert r_ret.muted == p_ret.is_muted
        assert abs(r_ret.volume_linear - _clamp_gain(p_ret.volume_linear)) <= 1e-6
        assert abs(r_ret.pan_norm - _clamp_pan(p_ret.pan_norm)) <= 1e-6
        assert len(r_ret.sends) == num_returns
        if (plan.fx_plugin or "").strip().lower() == "native":
            if p_ret.track_id == "reverb_return" and r_ret.devices:
                assert [d.tag for d in r_ret.devices] == ["Reverb"]
                assert r_ret.devices[0].enabled is True
                assert abs(r_ret.devices[0].mix_direct - 1.0) <= 1e-6
            elif p_ret.track_id == "delay_return" and r_ret.devices:
                assert [d.tag for d in r_ret.devices] == ["Delay"]
                assert r_ret.devices[0].enabled is True
                assert abs(r_ret.devices[0].dry_wet - 1.0) <= 1e-6

    return_index_by_id = {rt.track_id: i for i, rt in enumerate(plan.return_tracks)}
    tracks_by_id: dict[str, TrackPlan] = {t.track_id: t for t in plan.tracks}
    ref_params_by_track: dict[str, set[str]] = {
        t.track_id: _collect_track_referenced_params(t, plan) for t in plan.tracks
    }
    eff_devices_by_track: dict[str, tuple[DevicePlan, ...]] = {
        t.track_id: _effective_track_devices(t, ref_params_by_track[t.track_id])
        for t in plan.tracks
    }
    dev_param_keys_by_track: dict[str, set[str]] = {
        tid: _device_param_keys(devs) for tid, devs in eff_devices_by_track.items()
    }

    # 6. Top-level Tracks, GroupTrack children, Devices & Mixers/Sends
    assert len(read_proj.tracks) == len(plan.tracks)
    read_tracks_map: dict[str, ReadAlsTrack] = {}

    for p_trk, r_trk in zip(plan.tracks, read_proj.tracks):
        assert r_trk.name == p_trk.name
        assert r_trk.color == nearest_ableton_color_index(p_trk.colour_hex)
        assert r_trk.muted == p_trk.is_muted
        assert r_trk.solo == p_trk.is_solo
        assert abs(r_trk.volume_linear - _clamp_gain(p_trk.volume_linear)) <= 1e-6
        assert abs(r_trk.pan_norm - _clamp_pan(p_trk.pan_norm)) <= 1e-6
        p_eff_devs = eff_devices_by_track[p_trk.track_id]
        p_has_vst3 = any(d.device_type == "vst3" for d in p_eff_devs)
        _assert_track_devices_match(
            p_eff_devs,
            r_trk.devices,
            plugin_states_by_id=plugin_states_by_id,
            expected_mpe_enabled=_track_clips_use_mpe(p_trk, plan),
        )
        _assert_sends_match(
            p_trk,
            r_trk.sends,
            num_returns=num_returns,
            return_index_by_id=return_index_by_id,
            ref_params=ref_params_by_track.get(p_trk.track_id, set()),
            is_live_12=read_proj.is_live_12,
        )
        _assert_track_envelopes_match(
            p_trk.envelopes,
            r_trk.envelopes,
            return_index_by_id=return_index_by_id,
            has_vst3=p_has_vst3,
            device_param_keys=dev_param_keys_by_track[p_trk.track_id],
            beat_tol=beat_tol,
        )
        read_tracks_map[p_trk.track_id] = r_trk

        if p_trk.track_type == "kit":
            assert r_trk.tag == "GroupTrack"
            assert r_trk.group_slot_count == len(plan.scenes)
            sample_drums = (
                [d for d in p_trk.kit_drums if d.drum_type == "sample"]
                if eff_kit_mode in ("both", "group-audio")
                else []
            )
            has_midi_child = eff_kit_mode in ("both", "group-notes")
            expected_children = len(sample_drums) + (1 if has_midi_child else 0)
            assert len(r_trk.child_tracks) == expected_children

            p_child_by_id = {ct.track_id: ct for ct in p_trk.child_tracks}
            child_idx = 0
            for drum in sample_drums:
                c_trk = r_trk.child_tracks[child_idx]
                child_idx += 1
                assert c_trk.tag == "AudioTrack"
                assert c_trk.track_group_id == r_trk.id
                assert c_trk.audio_out_target == "AudioOut/GroupTrack"
                assert c_trk.name == (drum.name or f"Drum {drum.drum_index}")
                assert c_trk.muted == drum.muted
                assert abs(c_trk.volume_linear - _clamp_gain(drum.volume_linear)) <= 1e-6
                assert abs(c_trk.pan_norm - _clamp_pan(drum.pan_norm)) <= 1e-6
                assert len(c_trk.session_slots) == len(plan.scenes)
                d_key = f"{p_trk.track_id}_d{drum.drum_index}"
                p_child = p_child_by_id.get(d_key)
                if p_child is not None:
                    _assert_track_devices_match(
                        p_child.devices,
                        c_trk.devices,
                        plugin_states_by_id=plugin_states_by_id,
                        expected_mpe_enabled=False,
                    )
                    _assert_track_envelopes_match(
                        p_child.envelopes,
                        c_trk.envelopes,
                        return_index_by_id=return_index_by_id,
                        has_vst3=any(d.device_type == "vst3" for d in p_child.devices),
                        device_param_keys=_device_param_keys(p_child.devices),
                        beat_tol=beat_tol,
                    )
                read_tracks_map[d_key] = c_trk

            if has_midi_child:
                m_trk = r_trk.child_tracks[child_idx]
                assert m_trk.tag == "MidiTrack"
                assert m_trk.track_group_id == r_trk.id
                assert m_trk.audio_out_target == "AudioOut/GroupTrack"
                assert m_trk.name == f"{p_trk.name} (MIDI)"
                expected_midi_muted = True if eff_kit_mode == "both" else p_trk.is_muted
                assert m_trk.muted == expected_midi_muted
                assert len(m_trk.session_slots) == len(plan.scenes)
                read_tracks_map[f"{p_trk.track_id}_midi"] = m_trk
        else:
            exp_tag = "AudioTrack" if p_trk.track_type == "audio" else "MidiTrack"
            assert r_trk.tag == exp_tag
            assert r_trk.track_group_id == -1
            assert len(r_trk.session_slots) == len(plan.scenes)

    # 7. Session View ClipSlots (including Option K1 kit WAV verification on disk)
    wav_energy_cache: dict[Path, tuple[int, int, bool]] = {}
    source_energy_cache: dict[tuple[Path, float, float, bool], bool] = {}

    for sc_idx, p_sc in enumerate(plan.scenes):
        for p_slot in p_sc.slots:
            owner_trk = tracks_by_id.get(p_slot.track_id)
            if owner_trk is None:
                continue
            if owner_trk.track_type == "kit":
                if eff_kit_mode in ("both", "group-audio"):
                    for drum in owner_trk.kit_drums:
                        if drum.drum_type != "sample":
                            continue
                        d_trk = read_tracks_map.get(f"{owner_trk.track_id}_d{drum.drum_index}")
                        assert d_trk is not None
                        r_slot = d_trk.session_slots[sc_idx]
                        assert r_slot.has_stop == p_slot.has_stop
                        if isinstance(p_slot.clip, NoteClipPlan):
                            _assert_kit_session_audio_clip(
                                drum,
                                p_slot.clip,
                                r_slot,
                                bpm=plan.bpm,
                                project_dir=project_dir,
                                eff_bundle_audio=eff_bundle_audio,
                                beat_tol=beat_tol,
                                wav_energy_cache=wav_energy_cache,
                                source_energy_cache=source_energy_cache,
                            )
                        else:
                            assert r_slot.clip is None

                if eff_kit_mode in ("both", "group-notes"):
                    m_trk = read_tracks_map.get(f"{owner_trk.track_id}_midi")
                    assert m_trk is not None
                    r_slot = m_trk.session_slots[sc_idx]
                    assert r_slot.has_stop == p_slot.has_stop
                    if isinstance(p_slot.clip, NoteClipPlan):
                        assert isinstance(r_slot.clip, ReadAlsMidiClip)
                        _assert_midi_clip_matches(
                            p_slot.clip,
                            r_slot.clip,
                            expected_time=0.0,
                            expected_current_start=0.0,
                            expected_current_end=p_slot.clip.duration_beats,
                            expected_play_start=p_slot.clip.play_start_beats,
                            expected_loop_start=p_slot.clip.loop_start_beats,
                            expected_loop_end=p_slot.clip.loop_end_beats,
                            expected_loop_on=True,
                            expected_enable=p_slot.clip.enable,
                            return_index_by_id=return_index_by_id,
                            has_vst3=any(
                                d.device_type == "vst3"
                                for d in eff_devices_by_track.get(owner_trk.track_id, ())
                            ),
                            device_param_keys=dev_param_keys_by_track.get(owner_trk.track_id),
                            include_param_envelopes=False,
                            beat_tol=beat_tol,
                        )
                    else:
                        assert r_slot.clip is None
                continue

            r_trk = read_tracks_map[p_slot.track_id]
            r_slot = r_trk.session_slots[sc_idx]
            assert r_slot.has_stop == p_slot.has_stop
            if p_slot.clip is None:
                assert r_slot.clip is None
            elif isinstance(p_slot.clip, NoteClipPlan):
                assert isinstance(r_slot.clip, ReadAlsMidiClip)
                _assert_midi_clip_matches(
                    p_slot.clip,
                    r_slot.clip,
                    expected_time=0.0,
                    expected_current_start=0.0,
                    expected_current_end=p_slot.clip.duration_beats,
                    expected_play_start=p_slot.clip.play_start_beats,
                    expected_loop_start=p_slot.clip.loop_start_beats,
                    expected_loop_end=p_slot.clip.loop_end_beats,
                    expected_loop_on=True,
                    expected_enable=p_slot.clip.enable,
                    return_index_by_id=return_index_by_id,
                    has_vst3=any(
                        d.device_type == "vst3"
                        for d in eff_devices_by_track.get(p_slot.track_id, ())
                    ),
                    device_param_keys=dev_param_keys_by_track.get(p_slot.track_id),
                    include_param_envelopes=True,
                    beat_tol=beat_tol,
                )
            elif isinstance(p_slot.clip, AudioClipPlan):
                assert isinstance(r_slot.clip, ReadAlsAudioClip)
                _assert_audio_clip_matches(
                    p_slot.clip,
                    r_slot.clip,
                    bpm=plan.bpm,
                    bundle_audio=eff_bundle_audio,
                    expected_time=0.0,
                    expected_current_start=0.0,
                    expected_current_end=p_slot.clip.duration_beats,
                    expected_play_start=p_slot.clip.play_start_beats,
                    expected_loop_start=p_slot.clip.loop_start_beats,
                    expected_loop_end=p_slot.clip.loop_end_beats,
                    expected_loop_on=True,
                    expected_enable=p_slot.clip.enable,
                    beat_tol=beat_tol,
                )
                _assert_audio_clip_envelopes_match(
                    p_slot.clip,
                    r_slot.clip,
                    return_index_by_id=return_index_by_id,
                    has_vst3=(
                        any(d.device_type == "vst3" for d in eff_devices_by_track.get(p_slot.track_id, ()))
                        if owner_trk is not None
                        else False
                    ),
                    device_param_keys=dev_param_keys_by_track.get(p_slot.track_id),
                    beat_tol=beat_tol,
                )

    # 8. Arrangement Clips (including Option K1 per-hit tiled AudioClips)
    expected_arr_by_key: dict[str, list[tuple]] = {}
    for inst in plan.arrangement_clips:
        if inst.clip is None:
            continue
        owner_trk = tracks_by_id.get(inst.track_id)
        if owner_trk is None:
            continue
        inst_enabled = (not inst.is_muted_in_arrangement) and inst.clip.enable

        if owner_trk.track_type == "kit":
            if not isinstance(inst.clip, NoteClipPlan):
                continue
            if eff_kit_mode in ("both", "group-audio"):
                for drum in owner_trk.kit_drums:
                    if drum.drum_type != "sample":
                        continue
                    drum_key = f"{owner_trk.track_id}_d{drum.drum_index}"
                    drum_hits = inst.clip.drum_audio_hits.get(drum.drum_index, ())
                    tiled = _tile_kit_drum_arrangement_hits(inst, drum_hits)
                    for onset, eff_end, _ in tiled:
                        expected_arr_by_key.setdefault(drum_key, []).append(
                            ("kit_hit", drum, inst.clip, onset, eff_end, inst_enabled)
                        )
            if eff_kit_mode in ("both", "group-notes"):
                expected_arr_by_key.setdefault(f"{owner_trk.track_id}_midi", []).append(
                    ("midi", inst, inst_enabled)
                )
            continue

        if isinstance(inst.clip, NoteClipPlan):
            expected_arr_by_key.setdefault(inst.track_id, []).append(("midi", inst, inst_enabled))
        elif isinstance(inst.clip, AudioClipPlan):
            expected_arr_by_key.setdefault(inst.track_id, []).append(("audio", inst, inst_enabled))

    for key, r_trk in read_tracks_map.items():
        if r_trk.tag == "GroupTrack":
            continue
        exp_items = expected_arr_by_key.get(key, [])
        act_clips = r_trk.arrangement_clips
        assert len(act_clips) == len(exp_items), (
            f"Arrangement clip count mismatch on {key!r}: {len(act_clips)} != {len(exp_items)}"
        )
        for item, act_clip in zip(exp_items, act_clips):
            kind = item[0]
            if kind == "midi":
                _, inst, inst_enabled = item
                assert isinstance(act_clip, ReadAlsMidiClip)
                _assert_midi_clip_matches(
                    inst.clip,
                    act_clip,
                    expected_time=inst.start_beats,
                    expected_current_start=inst.start_beats,
                    expected_current_end=inst.end_beats,
                    expected_play_start=inst.play_start_beats,
                    expected_loop_start=inst.loop_start_beats,
                    expected_loop_end=inst.loop_end_beats,
                    expected_loop_on=inst.is_looped,
                    expected_enable=inst_enabled,
                    return_index_by_id=return_index_by_id,
                    has_vst3=any(
                        d.device_type == "vst3"
                        for d in eff_devices_by_track.get(inst.track_id, ())
                    ),
                    device_param_keys=dev_param_keys_by_track.get(inst.track_id),
                    include_param_envelopes=False,
                    beat_tol=beat_tol,
                )
            elif kind == "audio":
                _, inst, inst_enabled = item
                assert isinstance(act_clip, ReadAlsAudioClip)
                _assert_audio_clip_matches(
                    inst.clip,
                    act_clip,
                    bpm=plan.bpm,
                    bundle_audio=eff_bundle_audio,
                    expected_time=inst.start_beats,
                    expected_current_start=inst.start_beats,
                    expected_current_end=inst.end_beats,
                    expected_play_start=inst.play_start_beats,
                    expected_loop_start=inst.loop_start_beats,
                    expected_loop_end=inst.loop_end_beats,
                    expected_loop_on=inst.is_looped,
                    expected_enable=inst_enabled,
                    beat_tol=beat_tol,
                )
            elif kind == "kit_hit":
                _, drum, p_clip, onset, eff_end, inst_enabled = item
                assert isinstance(act_clip, ReadAlsAudioClip)
                hit_dur = eff_end - onset
                assert act_clip.name == (drum.name or p_clip.name)
                assert act_clip.color == nearest_ableton_color_index(p_clip.colour_hex)
                assert abs(act_clip.time - onset) <= beat_tol
                assert abs(act_clip.current_start - onset) <= beat_tol
                assert abs(act_clip.current_end - eff_end) <= beat_tol
                assert abs(act_clip.loop_start - 0.0) <= beat_tol
                assert abs(act_clip.loop_end - hit_dur) <= beat_tol
                assert abs(act_clip.start_relative - 0.0) <= beat_tol
                assert act_clip.loop_on is False
                assert act_clip.disabled == (not inst_enabled)
                assert act_clip.warp_mode == _resolve_warp_mode(
                    "stretch" if drum.time_stretch_enable else "repitch",
                    drum.transpose,
                    drum.cents,
                )
                assert act_clip.pitch_coarse == int(drum.transpose)
                assert abs(act_clip.pitch_fine - float(drum.cents)) <= 1e-6
                exp_warp_end = compute_drum_hit_warp_end_sec(
                    drum.zone_start_sec,
                    drum.zone_end_sec,
                    hit_dur,
                    plan.bpm,
                    transpose=drum.transpose,
                    cents=drum.cents,
                )
                assert len(act_clip.warp_markers) == 2
                assert abs(act_clip.warp_markers[0].sec_time - drum.zone_start_sec) <= 1e-6
                assert abs(act_clip.warp_markers[0].beat_time - 0.0) <= beat_tol
                assert abs(act_clip.warp_markers[1].sec_time - exp_warp_end) <= 1e-6
                assert abs(act_clip.warp_markers[1].beat_time - hit_dur) <= beat_tol

                is_bundled, rel_path, abs_path = _resolve_ableton_sample_paths(
                    drum.sample_asset,
                    drum.file_name,
                    is_reversed=drum.reversed,
                    bundle_audio=eff_bundle_audio,
                )
                assert act_clip.last_mod_date == 0
                assert act_clip.relative_path_type == (1 if is_bundled else 0)
                if is_bundled:
                    assert act_clip.relative_path == rel_path
                    assert act_clip.path == ""
                else:
                    assert act_clip.relative_path == ""
                    assert act_clip.path == abs_path


__all__ = [
    "ReadAlsAudioClip",
    "ReadAlsClipSlot",
    "ReadAlsDevice",
    "ReadAlsEnvelope",
    "ReadAlsEnvelopeEvent",
    "ReadAlsEq8Band",
    "ReadAlsLocator",
    "ReadAlsMidiClip",
    "ReadAlsNote",
    "ReadAlsPerNoteEventList",
    "ReadAlsPluginParam",
    "ReadAlsProject",
    "ReadAlsReturnTrack",
    "ReadAlsScene",
    "ReadAlsSend",
    "ReadAlsTrack",
    "ReadAlsWarpMarker",
    "assert_song_plan_als_roundtrip",
    "read_als",
    "read_als_element",
]
