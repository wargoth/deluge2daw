"""Ableton Live (`.als`) XML builder from target-neutral `SongPlan` (Slice 1b core)."""

from __future__ import annotations

import math
from pathlib import Path
import re
import xml.etree.ElementTree as ET

from deluge2daw.ableton.colors import nearest_ableton_color_index
from deluge2daw.ableton.devices import (
    _COMP_PARAM_NAMES,
    _EQ_PARAM_NAMES,
    _effective_track_devices,
    attach_devices_to_als_track,
    attach_return_track_native_device,
    scale_comp_envelope_value,
    scale_eq_envelope_value,
)
from deluge2daw.ableton.ids import PointeeAllocator, next_sibling_id
from deluge2daw.ableton.kit_audio import (
    kit_loop_archive_name,
    kit_loop_cache_key,
    render_kit_drum_loop_from_path,
)
from deluge2daw.ableton.template import LIVE_EDITION_LIMITS, AlsTemplateLibrary
from deluge2daw.semantics.ir_plan import (
    ArrangerClipPlan,
    AudioClipPlan,
    ConversionNotice,
    EnvelopePlan,
    EnvelopePointPlan,
    MpePointPlan,
    NoteClipPlan,
    NotePlan,
    PluginStateAssetPlan,
    SampleAssetPlan,
    SongPlan,
    TrackPlan,
)
from deluge2daw.semantics.policy import VALID_KIT_MODES, compute_drum_hit_warp_end_sec

_CONTROL_CHAR_RE: re.Pattern[str] = re.compile(r"[\x00-\x1f\x7f]")
_LIVE_MIN_LINEAR_GAIN = 0.0003162277571  # -70 dB
_LIVE_MAX_LINEAR_GAIN = 1.99526238       # +6 dB

# WS0-verifiable Live 12 schema constants (`[U-STEP]`, `[U-CLIP-ENV]`, `[U-MPE]`).
# Isolated here so post-WS0 adjustments against a real Live 12 `.als` are single-line edits.
_SENTINEL_TIME = "-63072000"  # [U-STEP] Initial automation carrier time well before beat 0
_STEP_DELTA_DUPLICATE_AT_TRANSITION = True  # [U-STEP] Two FloatEvents at transition time T

# MidiTrack/DeviceChain/MainSequencer/MidiControllers/ControllerTargets.{0..130}
_CONTROLLER_TARGET_COUNT = 131
_CONTROLLER_TARGET_PITCH_BEND = 128      # [U-CLIP-ENV] MidiControllers Pitch Bend index
_CONTROLLER_TARGET_CHANNEL_PRESSURE = 129  # [U-CLIP-ENV] MidiControllers Channel Pressure index
_CLIP_ENV_PITCH_BEND_SEMITONE_RANGE = 48.0  # [U-CLIP-ENV] Normalized/semitone range fallback
_CLIP_ENV_MIDI_CC_SCALE = 127.0             # [U-CLIP-ENV] ClipEnvelope MIDI CC 0..127 range
_CLIP_ENV_PRESSURE_SCALE = 127.0            # [U-CLIP-ENV] ClipEnvelope Channel Pressure 0..127 range
_CLIP_ENV_PITCH_BEND_SCALE = 8192.0         # [U-CLIP-ENV] ClipEnvelope Pitch Bend signed +/-8192 range

# MidiClip/Notes/PerNoteEventStore/EventLists/PerNoteEventList[@CC]
_MPE_CC_PITCH_BEND = -2   # [U-MPE] Live PerNoteEventList CC for MPE Pitch Bend
_MPE_CC_TIMBRE = 74       # [U-MPE] Live PerNoteEventList CC for MPE Slide / CC74
_MPE_CC_PRESSURE = -1     # [U-MPE] Live PerNoteEventList CC for MPE Poly Pressure
_MPE_CURVE_DEFAULT = "0.5"  # [U-MPE] Linear CurveControl{1,2}{X,Y} default
_MPE_TIMBRE_SCALE = 127.0   # [U-MPE] Timbre/Slide 0..1 -> 0..127
_MPE_PRESSURE_SCALE = 127.0  # [U-MPE] Pressure 0..1 -> 0..127
_MPE_PITCH_SCALE = 1.0      # [U-MPE] Pitch Bend stored in semitones (verify vs cents/8192 in WS0)

# [U-SCALE-ENUM] Scale mode intervals -> (Live 12 Name integer enum, Live 11 Name string)
# Live 12 scale indices verified for Major (0) and Minor (1); remaining standard 7-note modes mapped cleanly.
_SCALE_MODE_MAP: dict[tuple[int, ...], tuple[int, str]] = {
    (0, 2, 4, 5, 7, 9, 11): (0, "Major"),
    (0, 2, 3, 5, 7, 8, 10): (1, "Minor"),
    (0, 2, 3, 5, 7, 9, 10): (2, "Dorian"),
    (0, 1, 3, 5, 7, 8, 10): (4, "Phrygian"),
    (0, 2, 4, 6, 7, 9, 11): (5, "Lydian"),
    (0, 2, 4, 5, 7, 9, 10): (3, "Mixolydian"),
    (0, 1, 3, 5, 6, 8, 10): (6, "Locrian"),
    (0, 2, 3, 5, 7, 8, 11): (8, "Harmonic Minor"),
    (0, 2, 3, 5, 7, 9, 11): (7, "Melodic Minor"),
    (0, 2, 4, 7, 9): (14, "Pentatonic Major"),
    (0, 3, 5, 7, 10): (15, "Pentatonic Minor"),
}

_PARAM_KEY_ALIASES: dict[str, str] = {
    "bassFreq": "bassFrequency",
    "trebleFreq": "trebleFrequency",
    "volumePostFX": "volume",
    "volumePostReverbSend": "volume",
    "delayRate": "delayFeedback",
    "sidechainCompressorVolume": "compressorThreshold",
}


def _clean_text(value: object) -> str:
    return _CONTROL_CHAR_RE.sub("", str(value if value is not None else ""))


def _fmt_num(value: float) -> str:
    val = float(value)
    if not math.isfinite(val):
        return "0"
    if abs(val) < 1e-12:
        return "0"
    if float(val).is_integer():
        return str(int(val))
    text = f"{val:.9f}".rstrip("0").rstrip(".")
    return text if (text and text != "-0") else "0"


def _set_or_create_val(parent: ET.Element, tag: str, value: object) -> ET.Element:
    elem = parent.find(tag)
    if elem is None:
        elem = ET.SubElement(parent, tag)
    elem.set("Value", _clean_text(value))
    return elem


def _ensure_path(root: ET.Element, tags: tuple[str, ...]) -> ET.Element:
    curr = root
    for tag in tags:
        nxt = curr.find(tag)
        if nxt is None:
            nxt = ET.SubElement(curr, tag)
        curr = nxt
    return curr


def _clamp_track_gain(linear: float) -> float:
    return max(_LIVE_MIN_LINEAR_GAIN, min(_LIVE_MAX_LINEAR_GAIN, float(linear)))


def _clamp_send_gain(linear: float) -> float:
    return max(_LIVE_MIN_LINEAR_GAIN, min(1.0, float(linear)))


def _clamp_pan(pan: float) -> float:
    return max(-1.0, min(1.0, float(pan)))


def _envelope_pan_01_to_live(pan_01: float) -> float:
    """Convert `EnvelopePlan(param_name='pan', unit='normalized')` (`[0, 1]`, center `0.5`) to Live `[-1, 1]`."""
    return _clamp_pan(2.0 * float(pan_01) - 1.0)


def _scale_mixer_envelope_value(param_name: str, value: float, *, unit: str) -> float:
    canon = _PARAM_KEY_ALIASES.get(param_name, param_name)
    if canon == "volume":
        return _clamp_track_gain(value)
    if canon == "pan":
        return _envelope_pan_01_to_live(value) if unit == "normalized" else _clamp_pan(value)
    if canon in ("reverbAmount", "delayFeedback"):
        return _clamp_send_gain(value) if float(value) > 0.0 else _LIVE_MIN_LINEAR_GAIN
    return float(value)


def _encode_float_events_from_points(
    events_el: ET.Element,
    points: tuple[EnvelopePointPlan, ...],
    *,
    value_transform,
    baseline_value: float | None = None,
) -> None:
    """Emit Live `FloatEvent`s with `-63072000` sentinel and two-event step jumps (`is_interpolated=False`)."""
    events_el.clear()
    if not points:
        return

    transformed: list[tuple[float, float, bool]] = [
        (float(pt.time_beats), float(value_transform(pt.value)), bool(pt.is_interpolated))
        for pt in points
    ]
    next_ev_id = 0
    sentinel_val = float(baseline_value) if baseline_value is not None else transformed[0][1]
    ET.SubElement(
        events_el,
        "FloatEvent",
        {"Id": str(next_ev_id), "Time": _SENTINEL_TIME, "Value": _fmt_num(sentinel_val)},
    )
    next_ev_id += 1

    prev_val: float | None = None
    prev_interp = True
    for t_beats, val, is_interp in transformed:
        if prev_val is not None and not prev_interp and abs(val - prev_val) > 1e-9:
            if _STEP_DELTA_DUPLICATE_AT_TRANSITION:
                ET.SubElement(
                    events_el,
                    "FloatEvent",
                    {"Id": str(next_ev_id), "Time": _fmt_num(t_beats), "Value": _fmt_num(prev_val)},
                )
                next_ev_id += 1
        ET.SubElement(
            events_el,
            "FloatEvent",
            {"Id": str(next_ev_id), "Time": _fmt_num(t_beats), "Value": _fmt_num(val)},
        )
        next_ev_id += 1
        prev_val = val
        prev_interp = is_interp


def _append_automation_envelope(
    envs_el: ET.Element,
    *,
    pointee_id: str,
    points: tuple[EnvelopePointPlan, ...],
    value_transform,
    baseline_value: float | None = None,
    envelope_tag: str = "AutomationEnvelope",
) -> ET.Element | None:
    if not points or not pointee_id:
        return None
    # Replace existing envelope for the same pointee if present
    for existing in list(envs_el.findall(envelope_tag)):
        pid_el = existing.find("EnvelopeTarget/PointeeId")
        if pid_el is not None and pid_el.get("Value") == pointee_id:
            envs_el.remove(existing)

    env_id = next_sibling_id(envs_el, child_tag=envelope_tag)
    env_el = ET.SubElement(envs_el, envelope_tag, {"Id": str(env_id)})
    et_el = ET.SubElement(env_el, "EnvelopeTarget")
    ET.SubElement(et_el, "PointeeId", {"Value": pointee_id})
    auto_el = ET.SubElement(env_el, "Automation")
    events_el = ET.SubElement(auto_el, "Events")
    _encode_float_events_from_points(
        events_el,
        points,
        value_transform=value_transform,
        baseline_value=baseline_value,
    )
    tvs = ET.SubElement(auto_el, "AutomationTransformViewState")
    _set_or_create_val(tvs, "IsTransformPending", "false")
    ET.SubElement(tvs, "TimeAndValueTransforms")
    return env_el


def _ensure_midi_controllers(track: ET.Element, allocator: PointeeAllocator) -> dict[int, str]:
    """Ensure `MidiTrack/DeviceChain/MainSequencer/MidiControllers` has `ControllerTargets.0..130`."""
    if track.tag != "MidiTrack":
        return {}
    main_seq = track.find("DeviceChain/MainSequencer")
    if main_seq is None:
        return {}
    midi_ctrls = _ensure_path(main_seq, ("MidiControllers",))
    target_ids: dict[int, str] = {}
    for idx in range(_CONTROLLER_TARGET_COUNT):
        tag = f"ControllerTargets.{idx}"
        ct = midi_ctrls.find(tag)
        if ct is None:
            ct = ET.SubElement(midi_ctrls, tag, {"Id": str(allocator.allocate())})
            _set_or_create_val(ct, "LockEnvelope", "0")
        elif "Id" not in ct.attrib:
            ct.set("Id", str(allocator.allocate()))
        target_ids[idx] = ct.attrib["Id"]
    return target_ids


def _resolve_track_mixer_targets(
    track: ET.Element,
    *,
    return_index_by_id: dict[str, int],
    has_vst3: bool,
) -> dict[str, str]:
    """Return `{canonical_param_name: automation_target_pointee_id}` for mixer Volume/Pan/Sends."""
    targets: dict[str, str] = {}
    mixer = track.find("DeviceChain/Mixer")
    if mixer is None:
        return targets

    vol_at = mixer.find("Volume/AutomationTarget")
    if vol_at is not None and vol_at.get("Id"):
        targets["volume"] = vol_at.attrib["Id"]
    pan_at = mixer.find("Pan/AutomationTarget")
    if pan_at is not None and pan_at.get("Id"):
        targets["pan"] = pan_at.attrib["Id"]

    if not has_vst3:
        holders = {
            h.get("Id"): h
            for h in mixer.findall("Sends/TrackSendHolder")
            if h.get("Id") is not None
        }
        if "reverb_return" in return_index_by_id:
            h_rev = holders.get(str(return_index_by_id["reverb_return"]))
            rev_at = h_rev.find("Send/AutomationTarget") if h_rev is not None else None
            if rev_at is not None and rev_at.get("Id"):
                targets["reverbAmount"] = rev_at.attrib["Id"]
        if "delay_return" in return_index_by_id:
            h_dly = holders.get(str(return_index_by_id["delay_return"]))
            dly_at = h_dly.find("Send/AutomationTarget") if h_dly is not None else None
            if dly_at is not None and dly_at.get("Id"):
                targets["delayFeedback"] = dly_at.attrib["Id"]
    return targets


def _scale_track_param_envelope_value(
    env: EnvelopePlan,
    value: float,
) -> float:
    if env.target_kind == "vst3_param":
        return max(0.0, min(1.0, float(value)))
    canon = _PARAM_KEY_ALIASES.get(env.param_name, env.param_name)
    if canon in _EQ_PARAM_NAMES:
        return scale_eq_envelope_value(canon, float(value))
    if canon in _COMP_PARAM_NAMES:
        return scale_comp_envelope_value(canon, float(value))
    return _scale_mixer_envelope_value(canon, value, unit=env.unit)


def _emit_track_arrangement_envelopes(
    track_el: ET.Element,
    envelopes: tuple[EnvelopePlan, ...],
    *,
    return_index_by_id: dict[str, int],
    has_vst3: bool,
    mixer_baselines: dict[str, float] | None = None,
    device_targets: dict[str, str] | None = None,
) -> None:
    """Emit track-level `AutomationEnvelope`s for mixer (`volume`, `pan`, sends) and devices (`vst3_param`, Eq8, Compressor2)."""
    if not envelopes:
        return
    targets = _resolve_track_mixer_targets(
        track_el,
        return_index_by_id=return_index_by_id,
        has_vst3=has_vst3,
    )
    if device_targets:
        targets.update(device_targets)
    if not targets:
        return

    envs_el = _ensure_path(track_el, ("AutomationEnvelopes", "Envelopes"))
    emitted_pids: set[str] = set()
    for env in envelopes:
        if not env.points or env.is_static_override:
            continue
        if env.target_kind == "vst3_param":
            pid = targets.get(env.param_name)
            baseline = None
        elif env.target_kind in ("param", "transpose"):
            canon = _PARAM_KEY_ALIASES.get(env.param_name, env.param_name)
            pid = targets.get(canon)
            baseline = mixer_baselines.get(canon) if mixer_baselines is not None else None
        else:
            continue

        if not pid or pid in emitted_pids:
            continue
        emitted_pids.add(pid)
        _append_automation_envelope(
            envs_el,
            pointee_id=pid,
            points=env.points,
            value_transform=lambda v, _e=env: _scale_track_param_envelope_value(_e, v),
            baseline_value=baseline,
            envelope_tag="AutomationEnvelope",
        )


def _scale_clip_envelope_value(
    env: EnvelopePlan,
    raw_val: float,
    *,
    bend_range: float = _CLIP_ENV_PITCH_BEND_SEMITONE_RANGE,
) -> float:
    """Scale an `EnvelopePlan` MIDI controller/expression or parameter value to Live `ClipEnvelope` units."""
    if env.target_kind == "vst3_param":
        return max(0.0, min(1.0, float(raw_val)))
    if env.target_kind == "cc1":
        return max(0.0, min(1.0, float(raw_val))) * _CLIP_ENV_MIDI_CC_SCALE
    if env.target_kind == "channel_pressure":
        return max(0.0, min(1.0, float(raw_val))) * _CLIP_ENV_PRESSURE_SCALE
    if env.target_kind == "pitch_bend":
        eff_range = float(bend_range) if float(bend_range) > 0.0 else _CLIP_ENV_PITCH_BEND_SEMITONE_RANGE
        ratio = max(-1.0, min(1.0, float(raw_val) / eff_range))
        return ratio * _CLIP_ENV_PITCH_BEND_SCALE
    if env.target_kind in ("param", "transpose"):
        return _scale_track_param_envelope_value(env, raw_val)
    return float(raw_val)


def _emit_clip_envelopes_for_midi_clip(
    clip_el: ET.Element,
    envelopes: tuple[EnvelopePlan, ...],
    *,
    controller_targets: dict[int, str],
    mixer_targets: dict[str, str] | None = None,
    device_targets: dict[str, str] | None = None,
    mixer_baselines: dict[str, float] | None = None,
    include_param_envelopes: bool = True,
    bend_range: float = _CLIP_ENV_PITCH_BEND_SEMITONE_RANGE,
) -> None:
    """Emit `MidiClip/Envelopes/Envelopes/ClipEnvelope` for MIDI expression and optional Session param automation."""
    envs_el = _ensure_path(clip_el, ("Envelopes", "Envelopes"))
    envs_el.clear()
    if not envelopes or (not controller_targets and not device_targets and not mixer_targets):
        return

    seen_pids: set[str] = set()
    for env in envelopes:
        if not env.points or env.is_static_override:
            continue
        baseline: float | None = None
        if env.target_kind == "cc1":
            cc_idx = int(env.controller if env.controller is not None else 1)
            if not (0 <= cc_idx <= 127):
                continue
            pid = controller_targets.get(cc_idx)
        elif env.target_kind == "pitch_bend":
            pid = controller_targets.get(_CONTROLLER_TARGET_PITCH_BEND)
        elif env.target_kind == "channel_pressure":
            pid = controller_targets.get(_CONTROLLER_TARGET_CHANNEL_PRESSURE)
        elif env.target_kind == "vst3_param":
            if not include_param_envelopes:
                continue
            pid = device_targets.get(env.param_name) if device_targets else None
        elif env.target_kind in ("param", "transpose"):
            if not include_param_envelopes:
                continue
            canon = _PARAM_KEY_ALIASES.get(env.param_name, env.param_name)
            pid = mixer_targets.get(canon) if mixer_targets else None
            if not pid and device_targets:
                pid = device_targets.get(canon)
            baseline = mixer_baselines.get(canon) if mixer_baselines is not None else None
        else:
            continue

        if not pid or pid in seen_pids:
            continue
        seen_pids.add(pid)
        _append_automation_envelope(
            envs_el,
            pointee_id=pid,
            points=env.points,
            value_transform=lambda v, _env=env, _br=bend_range: _scale_clip_envelope_value(
                _env, v, bend_range=_br
            ),
            baseline_value=baseline,
            envelope_tag="ClipEnvelope",
        )


def _emit_clip_envelopes_for_audio_clip(
    clip_el: ET.Element,
    envelopes: tuple[EnvelopePlan, ...],
    *,
    mixer_targets: dict[str, str],
    device_targets: dict[str, str] | None = None,
    mixer_baselines: dict[str, float] | None,
) -> None:
    """Emit `AudioClip/Envelopes/Envelopes/ClipEnvelope` for non-static mixer and device envelopes."""
    envs_el = _ensure_path(clip_el, ("Envelopes", "Envelopes"))
    envs_el.clear()
    if not envelopes or (not mixer_targets and not device_targets):
        return

    seen_pids: set[str] = set()
    for env in envelopes:
        if not env.points or env.is_static_override:
            continue
        if env.target_kind == "vst3_param":
            pid = device_targets.get(env.param_name) if device_targets else None
            baseline = None
        elif env.target_kind in ("param", "transpose"):
            canon = _PARAM_KEY_ALIASES.get(env.param_name, env.param_name)
            pid = mixer_targets.get(canon)
            if not pid and device_targets:
                pid = device_targets.get(canon)
            baseline = mixer_baselines.get(canon) if mixer_baselines is not None else None
        else:
            continue

        if not pid or pid in seen_pids:
            continue
        seen_pids.add(pid)
        _append_automation_envelope(
            envs_el,
            pointee_id=pid,
            points=env.points,
            value_transform=lambda v, _e=env: _scale_track_param_envelope_value(_e, v),
            baseline_value=baseline,
            envelope_tag="ClipEnvelope",
        )


def _scale_mpe_value(cc: int, value: float) -> float:
    if cc == _MPE_CC_PITCH_BEND:
        return float(value) * _MPE_PITCH_SCALE
    if cc == _MPE_CC_TIMBRE:
        return max(0.0, min(1.0, float(value))) * _MPE_TIMBRE_SCALE
    if cc == _MPE_CC_PRESSURE:
        return max(0.0, min(1.0, float(value))) * _MPE_PRESSURE_SCALE
    return float(value)


def _emit_per_note_mpe_events(
    event_lists_el: ET.Element,
    *,
    note_id: int,
    note: NotePlan,
    next_list_id: int,
) -> int:
    """Emit `PerNoteEventList` entries (`pitchBend`, `timbre`, `pressure`) for `note_id`."""
    dimensions: tuple[tuple[int, tuple[MpePointPlan, ...]], ...] = (
        (_MPE_CC_PITCH_BEND, note.pitch_bend_points),
        (_MPE_CC_TIMBRE, note.timbre_points),
        (_MPE_CC_PRESSURE, note.pressure_points),
    )
    list_id = next_list_id
    for cc, pts in dimensions:
        if not pts:
            continue
        ev_list = ET.SubElement(
            event_lists_el,
            "PerNoteEventList",
            {"Id": str(list_id), "CC": str(cc), "NoteId": str(note_id)},
        )
        list_id += 1
        events_el = ET.SubElement(ev_list, "Events")
        prev_val: float | None = None
        prev_interp = True
        for pt in pts:
            t_off = float(pt.time_beats)
            scaled_val = _scale_mpe_value(cc, pt.value)
            if (
                _STEP_DELTA_DUPLICATE_AT_TRANSITION
                and prev_val is not None
                and not prev_interp
                and abs(scaled_val - prev_val) > 1e-9
            ):
                ET.SubElement(
                    events_el,
                    "PerNoteEvent",
                    {
                        "TimeOffset": _fmt_num(t_off),
                        "Value": _fmt_num(prev_val),
                        "CurveControl1X": _MPE_CURVE_DEFAULT,
                        "CurveControl1Y": _MPE_CURVE_DEFAULT,
                        "CurveControl2X": _MPE_CURVE_DEFAULT,
                        "CurveControl2Y": _MPE_CURVE_DEFAULT,
                    },
                )
            ET.SubElement(
                events_el,
                "PerNoteEvent",
                {
                    "TimeOffset": _fmt_num(t_off),
                    "Value": _fmt_num(scaled_val),
                    "CurveControl1X": _MPE_CURVE_DEFAULT,
                    "CurveControl1Y": _MPE_CURVE_DEFAULT,
                    "CurveControl2X": _MPE_CURVE_DEFAULT,
                    "CurveControl2Y": _MPE_CURVE_DEFAULT,
                },
            )
            prev_val = scaled_val
            prev_interp = bool(pt.is_interpolated)
    return list_id


def _encode_time_signature(numerator: int, denominator: int) -> int:
    num = max(1, min(99, int(numerator)))
    den = int(denominator)
    if den not in (1, 2, 4, 8, 16):
        den = 4
    return (num - 1) + 99 * (den.bit_length() - 1)


def _resolve_scale_values(
    root_note: int,
    mode_notes: tuple[int, ...],
    is_live_12: bool,
) -> tuple[str, str]:
    root_pc = int(root_note) % 12
    norm_mode = tuple(sorted({int(n) % 12 for n in mode_notes})) or (0, 2, 4, 5, 7, 9, 11)
    live12_idx, live11_name = _SCALE_MODE_MAP.get(norm_mode, (0, "Major"))
    return str(root_pc), (str(live12_idx) if is_live_12 else live11_name)


def _set_scale_information(
    parent: ET.Element,
    root_note: int,
    mode_notes: tuple[int, ...],
    is_live_12: bool,
) -> None:
    scale = parent.find("ScaleInformation")
    if scale is None:
        scale = ET.SubElement(parent, "ScaleInformation")
    root_str, name_str = _resolve_scale_values(root_note, mode_notes, is_live_12)
    root_tag = "Root" if is_live_12 else "RootNote"
    other_root_tag = "RootNote" if is_live_12 else "Root"
    stale = scale.find(other_root_tag)
    if stale is not None:
        scale.remove(stale)
    _set_or_create_val(scale, root_tag, root_str)
    _set_or_create_val(scale, "Name", name_str)


def _set_clip_time_signature(
    clip: ET.Element,
    numerator: int,
    denominator: int,
    allocator: PointeeAllocator,
) -> None:
    del allocator  # RemoteableTimeSignature Id is clip-local sibling Id="0", not a pointee
    ts_list = _ensure_path(clip, ("TimeSignature", "TimeSignatures"))
    rem = ts_list.find("RemoteableTimeSignature")
    if rem is None:
        rem = ET.SubElement(ts_list, "RemoteableTimeSignature", {"Id": "0"})
    else:
        rem.set("Id", "0")
        for extra in list(ts_list)[1:]:
            ts_list.remove(extra)
    _set_or_create_val(rem, "Numerator", int(numerator))
    _set_or_create_val(rem, "Denominator", int(denominator))
    _set_or_create_val(rem, "Time", "0")


def _sync_master_tempo_and_timesig(
    live_set: ET.Element,
    bus_track: ET.Element,
    bpm: float,
    numerator: int,
    denominator: int,
    allocator: PointeeAllocator,
) -> None:
    safe_bpm = float(bpm) if (math.isfinite(bpm) and bpm > 0.0) else 120.0
    bpm_str = _fmt_num(safe_bpm)
    ts_encoded = str(_encode_time_signature(numerator, denominator))

    mixer = bus_track.find("DeviceChain/Mixer")
    if mixer is None:
        return

    tempo_elem = mixer.find("Tempo")
    if tempo_elem is not None:
        _set_or_create_val(tempo_elem, "Manual", bpm_str)
        tempo_at = tempo_elem.find("AutomationTarget")
        tempo_tid = tempo_at.get("Id") if tempo_at is not None else None
    else:
        tempo_tid = None

    ts_elem = mixer.find("TimeSignature")
    if ts_elem is not None:
        _set_or_create_val(ts_elem, "Manual", ts_encoded)
        ts_at = ts_elem.find("AutomationTarget")
        ts_tid = ts_at.get("Id") if ts_at is not None else None
    else:
        ts_tid = None

    envs_elem = _ensure_path(bus_track, ("AutomationEnvelopes", "Envelopes"))
    found_tempo_env = False
    found_ts_env = False
    for env in envs_elem.findall("AutomationEnvelope"):
        pid = env.find("EnvelopeTarget/PointeeId")
        pid_val = pid.get("Value") if pid is not None else None
        if tempo_tid is not None and pid_val == tempo_tid:
            found_tempo_env = True
            events = _ensure_path(env, ("Automation", "Events"))
            events.clear()
            ET.SubElement(
                events,
                "FloatEvent",
                {"Id": "0", "Time": "-63072000", "Value": bpm_str},
            )
        elif ts_tid is not None and pid_val == ts_tid:
            found_ts_env = True
            events = _ensure_path(env, ("Automation", "Events"))
            events.clear()
            ET.SubElement(
                events,
                "EnumEvent",
                {"Id": "0", "Time": "-63072000", "Value": ts_encoded},
            )

    next_env_id = len(envs_elem.findall("AutomationEnvelope"))
    if tempo_tid is not None and not found_tempo_env:
        env = ET.SubElement(envs_elem, "AutomationEnvelope", {"Id": str(next_env_id)})
        next_env_id += 1
        et = ET.SubElement(env, "EnvelopeTarget")
        ET.SubElement(et, "PointeeId", {"Value": tempo_tid})
        events = _ensure_path(env, ("Automation", "Events"))
        ET.SubElement(
            events,
            "FloatEvent",
            {"Id": "0", "Time": "-63072000", "Value": bpm_str},
        )
    if ts_tid is not None and not found_ts_env:
        env = ET.SubElement(envs_elem, "AutomationEnvelope", {"Id": str(next_env_id)})
        et = ET.SubElement(env, "EnvelopeTarget")
        ET.SubElement(et, "PointeeId", {"Value": ts_tid})
        events = _ensure_path(env, ("Automation", "Events"))
        ET.SubElement(
            events,
            "EnumEvent",
            {"Id": "0", "Time": "-63072000", "Value": ts_encoded},
        )
    allocator.sync_next_pointee_id(live_set)


def _sync_transport_and_locators(live_set: ET.Element, plan: SongPlan, is_live_12: bool) -> None:
    transport = live_set.find("Transport")
    if transport is None:
        transport = ET.SubElement(live_set, "Transport")
    loop_active = bool(plan.arranger_loop_active)
    loop_start = max(0.0, float(plan.arranger_loop_start_beats))
    loop_len = max(0.0, float(plan.arranger_loop_end_beats) - loop_start)
    _set_or_create_val(transport, "LoopOn", "true" if loop_active else "false")
    _set_or_create_val(transport, "LoopStart", _fmt_num(loop_start))
    if loop_len > 0.0:
        _set_or_create_val(transport, "LoopLength", _fmt_num(loop_len))

    _set_scale_information(live_set, plan.root_note, plan.mode_notes, is_live_12)
    _set_or_create_val(live_set, "InKey", "false")

    locs_list = _ensure_path(live_set, ("Locators", "Locators"))
    locs_list.clear()
    for idx, marker in enumerate(sorted(plan.markers, key=lambda m: (m.time_beats, m.marker_id))):
        loc = ET.SubElement(locs_list, "Locator", {"Id": str(idx)})
        _set_or_create_val(loc, "LomId", "0")
        _set_or_create_val(loc, "Time", _fmt_num(marker.time_beats))
        _set_or_create_val(loc, "Name", marker.name)
        _set_or_create_val(loc, "Annotation", marker.kind or "")
        _set_or_create_val(loc, "IsSongStart", "false")


def _configure_track_identity_and_mixer(
    track: ET.Element,
    *,
    track_id: int,
    name: str,
    colour_hex: str,
    is_muted: bool,
    is_solo: bool,
    volume_linear: float,
    pan_norm: float,
    template: AlsTemplateLibrary,
    allocator: PointeeAllocator,
    send_levels: tuple[float, ...],
    group_id: int | None = None,
) -> None:
    track.set("Id", str(track_id))
    name_elem = track.find("Name")
    if name_elem is None:
        name_elem = ET.SubElement(track, "Name")
    _set_or_create_val(name_elem, "EffectiveName", name)
    _set_or_create_val(name_elem, "UserName", name)
    _set_or_create_val(track, "Color", nearest_ableton_color_index(colour_hex))

    if group_id is not None:
        _set_or_create_val(track, "TrackGroupId", str(group_id))
        routing = _ensure_path(track, ("DeviceChain", "AudioOutputRouting"))
        _set_or_create_val(routing, "Target", "AudioOut/GroupTrack")
        _set_or_create_val(routing, "UpperDisplayString", "Group")
        _set_or_create_val(routing, "LowerDisplayString", "")
    else:
        _set_or_create_val(track, "TrackGroupId", "-1")
        if track.tag != "ReturnTrack":
            routing = _ensure_path(track, ("DeviceChain", "AudioOutputRouting"))
            _set_or_create_val(routing, "Target", template.main_out_target)
            _set_or_create_val(
                routing,
                "UpperDisplayString",
                "Main" if template.is_live_12 else "Master",
            )
            _set_or_create_val(routing, "LowerDisplayString", "")

    mixer = _ensure_path(track, ("DeviceChain", "Mixer"))
    _set_or_create_val(_ensure_path(mixer, ("Speaker",)), "Manual", "false" if is_muted else "true")
    _set_or_create_val(mixer, "SoloSink", "true" if is_solo else "false")
    _set_or_create_val(
        _ensure_path(mixer, ("Volume",)),
        "Manual",
        _fmt_num(_clamp_track_gain(volume_linear)),
    )
    _set_or_create_val(
        _ensure_path(mixer, ("Pan",)),
        "Manual",
        _fmt_num(_clamp_pan(pan_norm)),
    )

    sends_elem = _ensure_path(mixer, ("Sends",))
    sends_elem.clear()
    is_return = track.tag == "ReturnTrack"
    for r_idx, level in enumerate(send_levels):
        holder = template.clone_snippet("track_send_holder", allocator=allocator)
        holder.set("Id", str(r_idx))
        send_param = _ensure_path(holder, ("Send",))
        _set_or_create_val(
            send_param,
            "Manual",
            _fmt_num(_clamp_send_gain(level) if level > 0.0 else _LIVE_MIN_LINEAR_GAIN),
        )
        # Keep holder enabled flag in the template's dialect (Live 12 EnabledByUser / Live 11 Active)
        other_tag = "Active" if template.send_enabled_tag == "EnabledByUser" else "EnabledByUser"
        stale = holder.find(other_tag)
        if stale is not None:
            holder.remove(stale)
        _set_or_create_val(holder, template.send_enabled_tag, "false" if is_return else "true")
        sends_elem.append(holder)


def _init_empty_clip_slots(track: ET.Element, num_scenes: int) -> None:
    if track.tag == "GroupTrack":
        slots_elem = track.find("Slots")
        if slots_elem is None:
            slots_elem = ET.Element("Slots")
            chain = track.find("DeviceChain")
            if chain is not None:
                track.insert(list(track).index(chain), slots_elem)
            else:
                track.append(slots_elem)
        slots_elem.clear()
        for idx in range(num_scenes):
            slot = ET.SubElement(slots_elem, "GroupTrackSlot", {"Id": str(idx)})
            _set_or_create_val(slot, "LomId", "0")
        freeze_slots = track.find("DeviceChain/FreezeSequencer/ClipSlotList")
        if freeze_slots is not None:
            freeze_slots.clear()
        return

    for seq_name in ("MainSequencer", "FreezeSequencer"):
        seq = track.find(f"DeviceChain/{seq_name}")
        if seq is None:
            continue
        slot_list = _ensure_path(seq, ("ClipSlotList",))
        slot_list.clear()
        slot_count = 0 if (track.tag == "ReturnTrack" and seq_name == "FreezeSequencer") else num_scenes
        for idx in range(slot_count):
            cs = ET.SubElement(slot_list, "ClipSlot", {"Id": str(idx)})
            _set_or_create_val(cs, "LomId", "0")
            inner = ET.SubElement(cs, "ClipSlot")
            ET.SubElement(inner, "Value")
            _set_or_create_val(cs, "HasStop", "true")
            _set_or_create_val(cs, "NeedRefreeze", "true")


_CLIP_TRACK_ONLY_TAGS: tuple[str, ...] = (
    "SavedPlayingSlot",
    "SavedPlayingOffset",
    "NeedArrangerRefreeze",
    "PostProcessFreezeClips",
    "IsTuned",
)


def _make_group_track_from_audio_snippet(
    template: AlsTemplateLibrary,
    allocator: PointeeAllocator,
    num_scenes: int,
) -> ET.Element:
    group = template.clone_snippet("audio_track", allocator=allocator)
    group.tag = "GroupTrack"
    for tag in _CLIP_TRACK_ONLY_TAGS:
        node = group.find(tag)
        if node is not None:
            group.remove(node)
    _set_or_create_val(group, "TrackUnfolded", "true")

    chain = group.find("DeviceChain")
    if chain is not None:
        main_seq = chain.find("MainSequencer")
        if main_seq is not None:
            chain.remove(main_seq)
        devices_dc = chain.find("DeviceChain")
        freeze_seq = chain.find("FreezeSequencer")
        if devices_dc is not None and freeze_seq is not None:
            chain.remove(devices_dc)
            chain.insert(list(chain).index(freeze_seq), devices_dc)
    _init_empty_clip_slots(group, num_scenes)
    return group


def _build_midi_clip_element(
    clip: NoteClipPlan,
    template: AlsTemplateLibrary,
    allocator: PointeeAllocator,
    *,
    clip_id: int,
    time_beats: float,
    current_start_beats: float,
    current_end_beats: float,
    play_start_beats: float,
    loop_start_beats: float,
    loop_end_beats: float,
    loop_on: bool,
    enable: bool,
    numerator: int,
    denominator: int,
    root_note: int,
    mode_notes: tuple[int, ...],
    controller_targets: dict[int, str] | None = None,
    mixer_targets: dict[str, str] | None = None,
    device_targets: dict[str, str] | None = None,
    mixer_baselines: dict[str, float] | None = None,
    include_param_envelopes: bool = True,
) -> ET.Element:
    elem = template.clone_snippet("midi_clip", allocator=allocator)
    elem.set("Id", str(clip_id))
    elem.set("Time", _fmt_num(time_beats))

    _set_or_create_val(elem, "LomId", "0")
    _set_or_create_val(elem, "CurrentStart", _fmt_num(current_start_beats))
    _set_or_create_val(elem, "CurrentEnd", _fmt_num(current_end_beats))

    start_rel = float(play_start_beats) - float(loop_start_beats)
    loop_el = _ensure_path(elem, ("Loop",))
    _set_or_create_val(loop_el, "LoopStart", _fmt_num(loop_start_beats))
    _set_or_create_val(loop_el, "LoopEnd", _fmt_num(loop_end_beats))
    _set_or_create_val(loop_el, "StartRelative", _fmt_num(start_rel))
    _set_or_create_val(loop_el, "LoopOn", "true" if loop_on else "false")
    _set_or_create_val(loop_el, "OutMarker", _fmt_num(loop_end_beats))
    _set_or_create_val(loop_el, "HiddenLoopStart", _fmt_num(loop_start_beats))
    _set_or_create_val(loop_el, "HiddenLoopEnd", _fmt_num(loop_end_beats))

    _set_or_create_val(elem, "Name", clip.name)
    _set_or_create_val(elem, "Color", nearest_ableton_color_index(clip.colour_hex))
    _set_or_create_val(elem, "Disabled", "false" if enable else "true")
    _set_or_create_val(elem, "IsWarped", "true")

    _set_clip_time_signature(elem, numerator, denominator, allocator)
    _set_scale_information(elem, root_note, mode_notes, template.is_live_12)

    _emit_clip_envelopes_for_midi_clip(
        elem,
        clip.envelopes,
        controller_targets=controller_targets or {},
        mixer_targets=mixer_targets,
        device_targets=device_targets,
        mixer_baselines=mixer_baselines,
        include_param_envelopes=include_param_envelopes,
        bend_range=float(clip.bend_range),
    )

    notes_container = _ensure_path(elem, ("Notes",))
    key_tracks_el = _ensure_path(notes_container, ("KeyTracks",))
    key_tracks_el.clear()
    pnes_lists = _ensure_path(notes_container, ("PerNoteEventStore", "EventLists"))
    pnes_lists.clear()

    by_pitch: dict[int, list[NotePlan]] = {}
    for note in clip.notes:
        by_pitch.setdefault(int(note.pitch), []).append(note)

    next_note_id = 1
    next_pne_list_id = 0
    for kt_idx, pitch in enumerate(sorted(by_pitch)):
        kt_el = ET.SubElement(key_tracks_el, "KeyTrack", {"Id": str(kt_idx)})
        kt_notes = ET.SubElement(kt_el, "Notes")
        for n in sorted(by_pitch[pitch], key=lambda item: (item.start_beats, item.row_index)):
            note_id = next_note_id
            next_note_id += 1
            ET.SubElement(
                kt_notes,
                "MidiNoteEvent",
                {
                    "Time": _fmt_num(n.start_beats),
                    "Duration": _fmt_num(max(1e-6, n.duration_beats)),
                    "Velocity": str(max(1, min(127, int(n.velocity)))),
                    "VelocityDeviation": "0",
                    "OffVelocity": str(max(0, min(127, int(n.lift)))),
                    "Probability": _fmt_num(max(0.0, min(1.0, float(n.probability)))),
                    "IsEnabled": "true" if n.is_enabled else "false",
                    "NoteId": str(note_id),
                },
            )
            next_pne_list_id = _emit_per_note_mpe_events(
                pnes_lists,
                note_id=note_id,
                note=n,
                next_list_id=next_pne_list_id,
            )
        _set_or_create_val(kt_el, "MidiKey", str(pitch))

    _set_or_create_val(_ensure_path(notes_container, ("NoteIdGenerator",)), "NextId", str(next_note_id))
    return elem


def _resolve_ableton_sample_paths(
    asset: SampleAssetPlan | None,
    fallback_path: str,
    *,
    is_reversed: bool,
    bundle_audio: bool,
    override_rel_path: str | None = None,
) -> tuple[bool, str, str]:
    """Return `(is_bundled, rel_path, abs_or_fallback_path)` for `<SampleRef><FileRef>`."""
    if override_rel_path:
        clean = override_rel_path.lstrip("/")
        if clean.startswith("audio/"):
            clean = f"Samples/Imported/{clean.removeprefix('audio/')}"
        elif not clean.startswith("Samples/"):
            clean = f"Samples/Imported/{clean}"
        return True, clean, ""

    if bundle_audio and asset is not None and asset.exists and asset.bundle_in_audio_dir:
        raw_arc = asset.reversed_archive_path if is_reversed else asset.archive_path
        if raw_arc:
            sub = raw_arc.removeprefix("audio/")
            return True, f"Samples/Imported/{sub}", ""

    if asset is not None and asset.resolved_path and not is_reversed:
        return False, "", str(Path(asset.resolved_path)).replace("\\", "/")
    if asset is not None and asset.deluge_path:
        return False, "", asset.deluge_path.replace("\\", "/")
    if fallback_path:
        return False, "", fallback_path.replace("\\", "/")
    return False, "", "MISSING_SAMPLE.wav"


def _resolve_warp_mode(algorithm: str, transpose: int, cents: int) -> int:
    # [U-WARP] Live WarpMode: 0=Beats, 2=Tones, 3=Texture, 4=Re-Pitch, 6=Complex
    # Use Complex (6) whenever pitch shift is applied alongside stretch, or if algorithm=="stretch"
    if (algorithm or "").strip().lower() == "stretch":
        return 6
    if transpose != 0 or cents != 0:
        return 6
    return 4


def _build_audio_clip_element(
    *,
    name: str,
    colour_hex: str,
    template: AlsTemplateLibrary,
    allocator: PointeeAllocator,
    clip_id: int,
    time_beats: float,
    current_start_beats: float,
    current_end_beats: float,
    play_start_beats: float,
    loop_start_beats: float,
    loop_end_beats: float,
    loop_on: bool,
    enable: bool,
    warp_markers: tuple[tuple[float, float], ...],
    warp_mode: int,
    pitch_coarse: int,
    pitch_fine: float,
    fade_in_beats: float,
    sample_asset: SampleAssetPlan | None,
    fallback_path: str,
    is_reversed: bool,
    bundle_audio: bool,
    numerator: int,
    denominator: int,
    override_rel_path: str | None = None,
    override_num_frames: int | None = None,
    override_sample_rate: int | None = None,
    clip_envelopes: tuple[EnvelopePlan, ...] = (),
    mixer_targets: dict[str, str] | None = None,
    device_targets: dict[str, str] | None = None,
    mixer_baselines: dict[str, float] | None = None,
) -> ET.Element:
    elem = template.clone_snippet("audio_clip", allocator=allocator)
    elem.set("Id", str(clip_id))
    elem.set("Time", _fmt_num(time_beats))

    _set_or_create_val(elem, "LomId", "0")
    _set_or_create_val(elem, "CurrentStart", _fmt_num(current_start_beats))
    _set_or_create_val(elem, "CurrentEnd", _fmt_num(current_end_beats))

    start_rel = float(play_start_beats) - float(loop_start_beats)
    loop_el = _ensure_path(elem, ("Loop",))
    _set_or_create_val(loop_el, "LoopStart", _fmt_num(loop_start_beats))
    _set_or_create_val(loop_el, "LoopEnd", _fmt_num(loop_end_beats))
    _set_or_create_val(loop_el, "StartRelative", _fmt_num(start_rel))
    _set_or_create_val(loop_el, "LoopOn", "true" if loop_on else "false")
    _set_or_create_val(loop_el, "OutMarker", _fmt_num(loop_end_beats))
    _set_or_create_val(loop_el, "HiddenLoopStart", _fmt_num(loop_start_beats))
    _set_or_create_val(loop_el, "HiddenLoopEnd", _fmt_num(loop_end_beats))

    _set_or_create_val(elem, "Name", name)
    _set_or_create_val(elem, "Color", nearest_ableton_color_index(colour_hex))
    _set_or_create_val(elem, "Disabled", "false" if enable else "true")
    _set_or_create_val(elem, "FreezeStart", "0")
    _set_or_create_val(elem, "FreezeEnd", "0")
    _set_or_create_val(elem, "IsWarped", "true")

    _set_clip_time_signature(elem, numerator, denominator, allocator)

    # Clear inherited template markers, onsets, and emit ClipEnvelopes if provided
    _emit_clip_envelopes_for_audio_clip(
        elem,
        clip_envelopes,
        mixer_targets=mixer_targets or {},
        device_targets=device_targets,
        mixer_baselines=mixer_baselines,
    )
    onsets_el = _ensure_path(elem, ("Onsets",))
    _ensure_path(onsets_el, ("UserOnsets",)).clear()
    _set_or_create_val(onsets_el, "HasUserOnsets", "false")

    wm_el = _ensure_path(elem, ("WarpMarkers",))
    wm_el.clear()
    for wm_idx, (sec_t, beat_t) in enumerate(warp_markers):
        ET.SubElement(
            wm_el,
            "WarpMarker",
            {
                "Id": str(wm_idx),
                "SecTime": _fmt_num(sec_t),
                "BeatTime": _fmt_num(beat_t),
            },
        )
    saved_wm = elem.find("SavedWarpMarkersForStretched")
    if saved_wm is not None:
        saved_wm.clear()

    _set_or_create_val(elem, "WarpMode", str(int(warp_mode)))
    _set_or_create_val(elem, "PitchCoarse", str(int(pitch_coarse)))
    _set_or_create_val(elem, "PitchFine", _fmt_num(pitch_fine))
    _set_or_create_val(elem, "SampleVolume", "1")
    _set_or_create_val(elem, "Fade", "false")

    fades_el = _ensure_path(elem, ("Fades",))
    has_fade = fade_in_beats > 1e-9
    # [U-AUD-FADE] Warped AudioClip FadeInLength in clip beats (converted from fade_in_sec * bpm / 60)
    _set_or_create_val(fades_el, "FadeInLength", _fmt_num(max(0.0, fade_in_beats)))
    _set_or_create_val(fades_el, "FadeOutLength", "0")
    _set_or_create_val(fades_el, "ClipFadesAreInitialized", "true")
    _set_or_create_val(fades_el, "IsDefaultFadeIn", "false" if has_fade else "true")
    _set_or_create_val(fades_el, "IsDefaultFadeOut", "true")

    is_bundled, rel_path, abs_path = _resolve_ableton_sample_paths(
        sample_asset,
        fallback_path,
        is_reversed=is_reversed,
        bundle_audio=bundle_audio,
        override_rel_path=override_rel_path,
    )
    sample_ref = _ensure_path(elem, ("SampleRef",))
    file_ref = _ensure_path(sample_ref, ("FileRef",))
    _set_or_create_val(file_ref, "RelativePathType", "1" if is_bundled else "0")
    _set_or_create_val(file_ref, "RelativePath", rel_path if is_bundled else "")
    _set_or_create_val(file_ref, "Path", "" if is_bundled else abs_path)
    _set_or_create_val(file_ref, "Type", "1")
    _set_or_create_val(file_ref, "LivePackName", "")
    _set_or_create_val(file_ref, "LivePackId", "")
    _set_or_create_val(file_ref, "OriginalFileSize", "0")
    _set_or_create_val(file_ref, "OriginalCrc", "0")
    _set_or_create_val(sample_ref, "LastModDate", "0")
    src_ctx = sample_ref.find("SourceContext")
    if src_ctx is not None:
        src_ctx.clear()
        src_ctx.text = None

    if override_num_frames is not None:
        default_dur = max(0, int(override_num_frames))
    elif sample_asset is not None and sample_asset.num_frames > 0:
        default_dur = int(sample_asset.num_frames)
    else:
        default_dur = 0

    if override_sample_rate is not None and override_sample_rate > 0:
        default_sr = int(override_sample_rate)
    elif sample_asset is not None and sample_asset.sample_rate > 0:
        default_sr = int(sample_asset.sample_rate)
    else:
        default_sr = 44100

    _set_or_create_val(sample_ref, "DefaultDuration", str(default_dur))
    _set_or_create_val(sample_ref, "DefaultSampleRate", str(default_sr))
    return elem


def _collect_track_referenced_params(track: TrackPlan, plan: SongPlan) -> set[str]:
    refs: set[str] = set()
    for env in track.envelopes:
        if env.points and env.target_kind in ("param", "static_diff"):
            refs.add(_PARAM_KEY_ALIASES.get(env.param_name, env.param_name))
    for clip in (*track.session_clips, *track.arrangement_only_clips):
        for env in clip.envelopes:
            if env.points and env.target_kind in ("param", "static_diff"):
                refs.add(_PARAM_KEY_ALIASES.get(env.param_name, env.param_name))
    for inst in plan.arrangement_clips:
        if inst.track_id == track.track_id and inst.clip is not None:
            for env in inst.clip.envelopes:
                if env.points and env.target_kind in ("param", "static_diff"):
                    refs.add(_PARAM_KEY_ALIASES.get(env.param_name, env.param_name))
    for sc in plan.scenes:
        for slot in sc.slots:
            if slot.track_id == track.track_id and slot.clip is not None:
                for env in slot.clip.envelopes:
                    if env.points and env.target_kind in ("param", "static_diff"):
                        refs.add(_PARAM_KEY_ALIASES.get(env.param_name, env.param_name))
    return refs


def _tile_kit_drum_arrangement_hits(
    inst: ArrangerClipPlan,
    hits: tuple[NotePlan, ...],
) -> list[tuple[float, float, NotePlan]]:
    """Unroll `hits` across `[inst.start_beats, inst.end_beats)` using the clip's unrolled loop window.

    First pass emits from `[inst.play_start_beats, inst.loop_end_beats)` (preserving `FIRST`
    prelude hits when `has_first_prelude=True`); subsequent passes tile `[inst.loop_start_beats,
    inst.loop_end_beats)` until `inst.end_beats`. Every hit is clamped to
    `min(hit_end, next_hit_onset, inst.end_beats)`.
    """
    if not hits or inst.end_beats <= inst.start_beats + 1e-9:
        return []

    sorted_hits = sorted((h for h in hits if h.is_enabled), key=lambda h: h.start_beats)
    if not sorted_hits:
        return []

    play_start = max(0.0, float(inst.play_start_beats))
    loop_start = max(0.0, float(inst.loop_start_beats))
    loop_end = max(loop_start + 1e-6, float(inst.loop_end_beats))
    loop_span = loop_end - loop_start

    raw_events: list[tuple[float, float, NotePlan]] = []
    timeline_cursor = float(inst.start_beats)
    window_start = play_start if play_start < loop_end - 1e-9 else loop_start
    max_iters = 4096 if inst.is_looped else 1

    for _ in range(max_iters):
        if timeline_cursor >= inst.end_beats - 1e-9:
            break
        window_span = loop_end - window_start
        if window_span <= 1e-9:
            break
        for h in sorted_hits:
            if h.start_beats < window_start - 1e-9 or h.start_beats >= loop_end - 1e-9:
                continue
            onset = timeline_cursor + (h.start_beats - window_start)
            if onset >= inst.end_beats - 1e-9:
                continue
            hit_end = onset + max(1e-6, float(h.duration_beats))
            raw_events.append((onset, hit_end, h))
        timeline_cursor += window_span
        window_start = loop_start
        if loop_span <= 1e-9:
            break

    if not raw_events:
        return []

    raw_events.sort(key=lambda item: item[0])
    clamped: list[tuple[float, float, NotePlan]] = []
    for idx, (onset, hit_end, hit) in enumerate(raw_events):
        next_onset = raw_events[idx + 1][0] if idx + 1 < len(raw_events) else inst.end_beats
        eff_end = min(hit_end, next_onset, float(inst.end_beats))
        if eff_end > onset + 1e-9:
            clamped.append((onset, eff_end, hit))
    return clamped


def _put_session_clip(
    track: ET.Element,
    scene_index: int,
    clip_elem: ET.Element | None,
    *,
    has_stop: bool = True,
) -> None:
    slot_list = track.find("DeviceChain/MainSequencer/ClipSlotList")
    if slot_list is None:
        return
    slots = slot_list.findall("ClipSlot")
    if not (0 <= scene_index < len(slots)):
        return
    slot_el = slots[scene_index]
    _set_or_create_val(slot_el, "HasStop", "true" if has_stop else "false")
    if clip_elem is not None:
        val = slot_el.find("ClipSlot/Value")
        if val is None:
            inner = _ensure_path(slot_el, ("ClipSlot",))
            val = _ensure_path(inner, ("Value",))
        val.clear()
        val.append(clip_elem)


def _append_arrangement_clip(track: ET.Element, clip_elem: ET.Element) -> None:
    if track.tag == "MidiTrack":
        events = _ensure_path(
            track,
            ("DeviceChain", "MainSequencer", "ClipTimeable", "ArrangerAutomation", "Events"),
        )
    else:
        events = _ensure_path(
            track,
            ("DeviceChain", "MainSequencer", "Sample", "ArrangerAutomation", "Events"),
        )
    events.append(clip_elem)


def _audio_clip_warp_markers(clip: AudioClipPlan) -> tuple[tuple[float, float], ...]:
    z_start = float(clip.zone_start_sec)
    z_end = float(clip.zone_end_sec)
    length_beats = max(1e-6, float(clip.length_beats))
    if z_end <= z_start:
        z_end = z_start + length_beats * 0.5
    return ((z_start, 0.0), (z_end, length_beats))


def _track_clips_use_mpe(track: TrackPlan, plan: SongPlan) -> bool:
    for clip in (*track.session_clips, *track.arrangement_only_clips):
        if isinstance(clip, NoteClipPlan) and any(
            n.pitch_bend_points or n.timbre_points or n.pressure_points for n in clip.notes
        ):
            return True
    for inst in plan.arrangement_clips:
        if inst.track_id == track.track_id and isinstance(inst.clip, NoteClipPlan):
            if any(
                n.pitch_bend_points or n.timbre_points or n.pressure_points
                for n in inst.clip.notes
            ):
                return True
    for sc in plan.scenes:
        for slot in sc.slots:
            if slot.track_id == track.track_id and isinstance(slot.clip, NoteClipPlan):
                if any(
                    n.pitch_bend_points or n.timbre_points or n.pressure_points
                    for n in slot.clip.notes
                ):
                    return True
    return False


def _emit_notices_for_song(
    plan: SongPlan,
    *,
    live_edition: str,
    num_primary_tracks: int,
    notices: list[ConversionNotice],
) -> None:
    ed_key = (live_edition or "suite").strip().lower()
    max_tracks, max_scenes = LIVE_EDITION_LIMITS.get(ed_key, (None, None))
    if max_tracks is not None and num_primary_tracks > max_tracks:
        notices.append(
            ConversionNotice(
                code="ALS_EDITION_LIMIT_EXCEEDED",
                message=(
                    f"Project has {num_primary_tracks} tracks, exceeding Ableton Live {ed_key.title()} "
                    f"limit of {max_tracks} tracks"
                ),
                level="warning",
                context="ableton:edition",
            )
        )
    if max_scenes is not None and len(plan.scenes) > max_scenes:
        notices.append(
            ConversionNotice(
                code="ALS_EDITION_LIMIT_EXCEEDED",
                message=(
                    f"Project has {len(plan.scenes)} scenes, exceeding Ableton Live {ed_key.title()} "
                    f"limit of {max_scenes} scenes"
                ),
                level="warning",
                context="ableton:edition",
            )
        )

    # Check arpeggiators
    seen_arp_tracks: set[str] = set()
    for trk in plan.tracks:
        if trk.arpeggiator is not None and trk.arpeggiator.mode != "off":
            if trk.track_id not in seen_arp_tracks:
                seen_arp_tracks.add(trk.track_id)
                notices.append(
                    ConversionNotice(
                        code="ALS_ARPEGGIATOR_SKIPPED",
                        message=(
                            f"Track {trk.name!r} ({trk.track_id}) arpeggiator "
                            f"(mode={trk.arpeggiator.mode}) is not emitted in Ableton Live; raw notes preserved"
                        ),
                        level="notice",
                        context=trk.track_id,
                    )
                )
        for drum in trk.kit_drums:
            if drum.arpeggiator is not None and drum.arpeggiator.mode != "off":
                ctx = f"{trk.track_id}_d{drum.drum_index}"
                if ctx not in seen_arp_tracks:
                    seen_arp_tracks.add(ctx)
                    notices.append(
                        ConversionNotice(
                            code="ALS_ARPEGGIATOR_SKIPPED",
                            message=(
                                f"Kit {trk.name!r} drum[{drum.drum_index}] arpeggiator "
                                f"(mode={drum.arpeggiator.mode}) is not emitted in Ableton Live"
                            ),
                            level="notice",
                            context=ctx,
                        )
                    )


def build_als_element(
    plan: SongPlan,
    template: AlsTemplateLibrary,
    *,
    kit_mode: str | None = None,
    bundle_audio: bool | None = None,
    live_edition: str = "suite",
) -> tuple[ET.Element, dict[str, bytes], list[ConversionNotice]]:
    """Build an Ableton Live `<Ableton>` XML tree, generated WAV payloads, and notices from `plan`."""
    eff_kit_mode = (kit_mode if kit_mode is not None else plan.kit_mode).strip().lower()
    if eff_kit_mode not in VALID_KIT_MODES:
        raise ValueError(f"Unsupported kit_mode {eff_kit_mode!r}; expected one of {VALID_KIT_MODES}")
    eff_bundle_audio = bool(bundle_audio) if bundle_audio is not None else bool(plan.bundle_audio)

    ed_key = (live_edition or "suite").strip().lower()
    if ed_key not in LIVE_EDITION_LIMITS:
        raise ValueError(
            f"Unsupported live_edition {live_edition!r}; expected one of {tuple(LIVE_EDITION_LIMITS)}"
        )

    # Check required template snippets upfront based on active SongPlan
    # Note: midi_clip / audio_clip are synthesized cleanly in AlsTemplateLibrary when absent from template Tracks.
    required: set[str] = {"midi_track", "audio_track", "midi_clip", "audio_clip"}
    if plan.return_tracks:
        required.update({"return_track", "track_send_holder"})
    template.require_snippets(required)

    root = template.clone_base_set()
    live_set = root.find("LiveSet")
    if live_set is None:
        raise ValueError("Template base_set missing <LiveSet>")
    bus_track = live_set.find(template.master_tag)
    if bus_track is None:
        raise ValueError(f"Template base_set missing <{template.master_tag}>")

    allocator = PointeeAllocator(live_set)
    notices: list[ConversionNotice] = []
    generated_wavs: dict[str, bytes] = {}
    decoded_cache: dict[tuple[str, bool], tuple[list[list[float]], int, int]] = {}
    kit_loop_meta: dict[str, tuple[int, int, int]] = {}
    skipped_session_kit_warnings: set[str] = set()

    # Pre-build lookup tables once up front
    tracks_by_id: dict[str, TrackPlan] = {t.track_id: t for t in plan.tracks}
    ref_params_by_track: dict[str, set[str]] = {
        t.track_id: _collect_track_referenced_params(t, plan) for t in plan.tracks
    }
    plugin_states_by_id: dict[str, PluginStateAssetPlan] = {
        ps.device_id: ps for ps in plan.plugin_states
    }
    eff_devices_by_track: dict[str, tuple] = {
        t.track_id: _effective_track_devices(t, ref_params_by_track[t.track_id])
        for t in plan.tracks
    }

    # Verify any needed device snippets upfront before building XML
    needed_device_snippets: set[str] = set()
    all_plan_devices = [
        *plan.devices,
        *(d for t in plan.tracks for d in eff_devices_by_track[t.track_id]),
        *(d for t in plan.tracks for ct in t.child_tracks for d in ct.devices),
    ]
    for dev in all_plan_devices:
        if dev.device_type == "vst3":
            needed_device_snippets.add("plugin_device")
        elif dev.device_type == "equalizer":
            needed_device_snippets.add("eq8")
        elif dev.device_type == "compressor":
            needed_device_snippets.add("compressor2")
    if needed_device_snippets:
        template.require_snippets(needed_device_snippets)

    _sync_master_tempo_and_timesig(
        live_set,
        bus_track,
        plan.bpm,
        plan.time_sig_numerator,
        plan.time_sig_denominator,
        allocator,
    )
    _sync_transport_and_locators(live_set, plan, template.is_live_12)

    if plan.devices:
        attach_devices_to_als_track(
            bus_track,
            plan.devices,
            plugin_states_by_id=plugin_states_by_id,
            mpe_enabled=False,
            template=template,
            allocator=allocator,
        )

    # Scenes
    num_scenes = len(plan.scenes)
    scenes_elem = _ensure_path(live_set, ("Scenes",))
    scenes_elem.clear()
    for sc_idx, sc in enumerate(plan.scenes):
        sc_el = ET.SubElement(scenes_elem, "Scene", {"Id": str(sc_idx)})
        _set_or_create_val(sc_el, "Name", sc.name)
        _set_or_create_val(sc_el, "Color", nearest_ableton_color_index(sc.colour_hex))
        _set_or_create_val(sc_el, "Annotation", sc.repeat_annotation or "")
        _set_or_create_val(sc_el, "Tempo", _fmt_num(plan.bpm))
        _set_or_create_val(sc_el, "IsTempoEnabled", "false")
        _set_or_create_val(
            sc_el,
            "TimeSignatureId",
            str(_encode_time_signature(plan.time_sig_numerator, plan.time_sig_denominator)),
        )
        _set_or_create_val(sc_el, "IsTimeSignatureEnabled", "false")
        _set_or_create_val(sc_el, "LomId", "0")

    # SendsPre & ReturnTrack index map
    return_index_by_id: dict[str, int] = {
        rt.track_id: idx for idx, rt in enumerate(plan.return_tracks)
    }
    num_returns = len(plan.return_tracks)
    sends_pre = _ensure_path(live_set, ("SendsPre",))
    sends_pre.clear()
    for r_idx in range(num_returns):
        ET.SubElement(sends_pre, "SendPreBool", {"Id": str(r_idx), "Value": "false"})

    def _compute_track_send_levels(trk: TrackPlan) -> tuple[float, ...]:
        if num_returns == 0:
            return ()
        t_refs = ref_params_by_track.get(trk.track_id, set())
        has_vst3 = any(d.device_type == "vst3" for d in trk.devices)
        levels = [0.0] * num_returns
        if not has_vst3 and "reverb_return" in return_index_by_id:
            if trk.has_reverb_send or trk.reverb_send_linear > 0.0 or "reverbAmount" in t_refs:
                levels[return_index_by_id["reverb_return"]] = trk.reverb_send_linear
        if not has_vst3 and "delay_return" in return_index_by_id:
            if trk.has_delay_send or trk.delay_send_linear > 0.0 or "delayFeedback" in t_refs:
                levels[return_index_by_id["delay_return"]] = trk.delay_send_linear
        return tuple(levels)

    # Tracks
    tracks_elem = _ensure_path(live_set, ("Tracks",))
    tracks_elem.clear()
    next_track_id = 1

    # Map logical track key -> XML track element (for Session & Arrangement clip placement)
    xml_tracks: dict[str, ET.Element] = {}
    ctrl_targets_by_track: dict[str, dict[int, str]] = {}
    mixer_targets_by_track: dict[str, dict[str, str]] = {}
    device_targets_by_track: dict[str, dict[str, str]] = {}
    mixer_baselines_by_track: dict[str, dict[str, float]] = {}
    arr_clip_id_counter: dict[str, int] = {}

    def _next_arr_clip_id(key: str) -> int:
        val = arr_clip_id_counter.get(key, 0)
        arr_clip_id_counter[key] = val + 1
        return val

    def _track_mixer_baselines(
        vol_linear: float, pan_norm: float, send_levels: tuple[float, ...]
    ) -> dict[str, float]:
        baselines: dict[str, float] = {
            "volume": _clamp_track_gain(vol_linear),
            "pan": _clamp_pan(pan_norm),
        }
        if "reverb_return" in return_index_by_id:
            r_idx = return_index_by_id["reverb_return"]
            if r_idx < len(send_levels):
                lvl = send_levels[r_idx]
                baselines["reverbAmount"] = _clamp_send_gain(lvl) if lvl > 0.0 else _LIVE_MIN_LINEAR_GAIN
        if "delay_return" in return_index_by_id:
            d_idx = return_index_by_id["delay_return"]
            if d_idx < len(send_levels):
                lvl = send_levels[d_idx]
                baselines["delayFeedback"] = _clamp_send_gain(lvl) if lvl > 0.0 else _LIVE_MIN_LINEAR_GAIN
        return baselines

    for trk in plan.tracks:
        send_levels = _compute_track_send_levels(trk)
        eff_devs = eff_devices_by_track[trk.track_id]
        trk_has_vst3 = any(d.device_type == "vst3" for d in eff_devs)
        trk_uses_mpe = _track_clips_use_mpe(trk, plan)
        if trk.track_type == "kit":
            group_id = next_track_id
            next_track_id += 1
            group_el = _make_group_track_from_audio_snippet(template, allocator, num_scenes)
            _configure_track_identity_and_mixer(
                group_el,
                track_id=group_id,
                name=trk.name,
                colour_hex=trk.colour_hex,
                is_muted=trk.is_muted,
                is_solo=trk.is_solo,
                volume_linear=trk.volume_linear,
                pan_norm=trk.pan_norm,
                template=template,
                allocator=allocator,
                send_levels=send_levels,
                group_id=None,
            )
            group_dev_targets = attach_devices_to_als_track(
                group_el,
                eff_devs,
                plugin_states_by_id=plugin_states_by_id,
                mpe_enabled=False,
                template=template,
                allocator=allocator,
            )
            device_targets_by_track[trk.track_id] = group_dev_targets
            group_baselines = _track_mixer_baselines(trk.volume_linear, trk.pan_norm, send_levels)
            _emit_track_arrangement_envelopes(
                group_el,
                trk.envelopes,
                return_index_by_id=return_index_by_id,
                has_vst3=trk_has_vst3,
                mixer_baselines=group_baselines,
                device_targets=group_dev_targets,
            )
            tracks_elem.append(group_el)
            xml_tracks[trk.track_id] = group_el
            mixer_targets_by_track[trk.track_id] = _resolve_track_mixer_targets(
                group_el,
                return_index_by_id=return_index_by_id,
                has_vst3=trk_has_vst3,
            )
            mixer_baselines_by_track[trk.track_id] = group_baselines

            if eff_kit_mode in ("both", "group-audio"):
                child_by_id = {ct.track_id: ct for ct in trk.child_tracks}
                for drum in trk.kit_drums:
                    if drum.drum_type != "sample":
                        continue
                    drum_key = f"{trk.track_id}_d{drum.drum_index}"
                    child_plan = child_by_id.get(drum_key)
                    d_tid = next_track_id
                    next_track_id += 1
                    d_el = template.clone_snippet("audio_track", allocator=allocator)
                    _init_empty_clip_slots(d_el, num_scenes)
                    _configure_track_identity_and_mixer(
                        d_el,
                        track_id=d_tid,
                        name=drum.name or f"Drum {drum.drum_index}",
                        colour_hex=trk.colour_hex,
                        is_muted=drum.muted,
                        is_solo=False,
                        volume_linear=drum.volume_linear,
                        pan_norm=drum.pan_norm,
                        template=template,
                        allocator=allocator,
                        send_levels=(0.0,) * num_returns,
                        group_id=group_id,
                    )
                    child_dev_targets: dict[str, str] = {}
                    if child_plan is not None and child_plan.devices:
                        child_dev_targets = attach_devices_to_als_track(
                            d_el,
                            child_plan.devices,
                            plugin_states_by_id=plugin_states_by_id,
                            mpe_enabled=False,
                            template=template,
                            allocator=allocator,
                        )
                    device_targets_by_track[drum_key] = child_dev_targets
                    if child_plan is not None and child_plan.envelopes:
                        child_has_vst3 = any(d.device_type == "vst3" for d in child_plan.devices)
                        _emit_track_arrangement_envelopes(
                            d_el,
                            child_plan.envelopes,
                            return_index_by_id=return_index_by_id,
                            has_vst3=child_has_vst3,
                            mixer_baselines=_track_mixer_baselines(
                                drum.volume_linear, drum.pan_norm, (0.0,) * num_returns
                            ),
                            device_targets=child_dev_targets,
                        )
                    tracks_elem.append(d_el)
                    xml_tracks[drum_key] = d_el

            if eff_kit_mode in ("both", "group-notes"):
                notes_key = f"{trk.track_id}_midi"
                n_tid = next_track_id
                next_track_id += 1
                n_el = template.clone_snippet("midi_track", allocator=allocator)
                _init_empty_clip_slots(n_el, num_scenes)
                notes_muted = True if eff_kit_mode == "both" else trk.is_muted
                _configure_track_identity_and_mixer(
                    n_el,
                    track_id=n_tid,
                    name=f"{trk.name} (MIDI)",
                    colour_hex=trk.colour_hex,
                    is_muted=notes_muted,
                    is_solo=False,
                    volume_linear=1.0,
                    pan_norm=0.0,
                    template=template,
                    allocator=allocator,
                    send_levels=(0.0,) * num_returns,
                    group_id=group_id,
                )
                ctrl_targets_by_track[notes_key] = _ensure_midi_controllers(n_el, allocator)
                tracks_elem.append(n_el)
                xml_tracks[notes_key] = n_el
            continue

        t_tid = next_track_id
        next_track_id += 1
        snippet_key = "audio_track" if trk.track_type == "audio" else "midi_track"
        t_el = template.clone_snippet(snippet_key, allocator=allocator)
        _init_empty_clip_slots(t_el, num_scenes)
        _configure_track_identity_and_mixer(
            t_el,
            track_id=t_tid,
            name=trk.name,
            colour_hex=trk.colour_hex,
            is_muted=trk.is_muted,
            is_solo=trk.is_solo,
            volume_linear=trk.volume_linear,
            pan_norm=trk.pan_norm,
            template=template,
            allocator=allocator,
            send_levels=send_levels,
            group_id=None,
        )
        t_dev_targets = attach_devices_to_als_track(
            t_el,
            eff_devs,
            plugin_states_by_id=plugin_states_by_id,
            mpe_enabled=trk_uses_mpe,
            template=template,
            allocator=allocator,
        )
        device_targets_by_track[trk.track_id] = t_dev_targets
        t_baselines = _track_mixer_baselines(trk.volume_linear, trk.pan_norm, send_levels)
        _emit_track_arrangement_envelopes(
            t_el,
            trk.envelopes,
            return_index_by_id=return_index_by_id,
            has_vst3=trk_has_vst3,
            mixer_baselines=t_baselines,
            device_targets=t_dev_targets,
        )
        if t_el.tag == "MidiTrack":
            ctrl_targets_by_track[trk.track_id] = _ensure_midi_controllers(t_el, allocator)
        mixer_targets_by_track[trk.track_id] = _resolve_track_mixer_targets(
            t_el,
            return_index_by_id=return_index_by_id,
            has_vst3=trk_has_vst3,
        )
        mixer_baselines_by_track[trk.track_id] = t_baselines
        tracks_elem.append(t_el)
        xml_tracks[trk.track_id] = t_el

    # Append ReturnTracks AFTER regular/group tracks
    for rt in plan.return_tracks:
        rt_tid = next_track_id
        next_track_id += 1
        rt_el = template.clone_snippet("return_track", allocator=allocator)
        _init_empty_clip_slots(rt_el, num_scenes)
        _configure_track_identity_and_mixer(
            rt_el,
            track_id=rt_tid,
            name=rt.name,
            colour_hex=rt.colour_hex,
            is_muted=rt.is_muted,
            is_solo=False,
            volume_linear=rt.volume_linear,
            pan_norm=rt.pan_norm,
            template=template,
            allocator=allocator,
            send_levels=(0.0,) * num_returns,
            group_id=None,
        )
        attach_return_track_native_device(
            rt_el,
            rt,
            fx_plugin=plan.fx_plugin,
            template=template,
            allocator=allocator,
            notices=notices,
        )
        tracks_elem.append(rt_el)

    # Populate Session View ClipSlots
    for sc_idx, scene in enumerate(plan.scenes):
        for slot in scene.slots:
            owner_trk = tracks_by_id.get(slot.track_id)
            if owner_trk is not None and owner_trk.track_type == "kit":
                if eff_kit_mode in ("both", "group-audio"):
                    for drum in owner_trk.kit_drums:
                        if drum.drum_type != "sample":
                            continue
                        drum_key = f"{owner_trk.track_id}_d{drum.drum_index}"
                        drum_el = xml_tracks.get(drum_key)
                        if drum_el is None:
                            continue
                        if not isinstance(slot.clip, NoteClipPlan):
                            _put_session_clip(drum_el, sc_idx, None, has_stop=slot.has_stop)
                            continue
                        hits = slot.clip.drum_audio_hits.get(drum.drum_index, ())
                        enabled_hits = tuple(h for h in hits if h.is_enabled)
                        if not enabled_hits:
                            _put_session_clip(drum_el, sc_idx, None, has_stop=slot.has_stop)
                            continue
                        asset = drum.sample_asset
                        resolved_path = asset.resolved_path if asset is not None else None
                        can_stitch = (
                            eff_bundle_audio
                            and asset is not None
                            and asset.exists
                            and resolved_path is not None
                            and Path(resolved_path).is_file()
                        )
                        if not can_stitch or resolved_path is None:
                            _put_session_clip(drum_el, sc_idx, None, has_stop=slot.has_stop)
                            if drum_key not in skipped_session_kit_warnings:
                                skipped_session_kit_warnings.add(drum_key)
                                reason = (
                                    "--no-bundle-audio"
                                    if not eff_bundle_audio
                                    else "missing sample file"
                                )
                                notices.append(
                                    ConversionNotice(
                                        code="ALS_KIT_SESSION_AUDIO_SKIPPED",
                                        message=(
                                            f"Skipped Session kit loop WAV stitching for {drum.name!r} "
                                            f"({drum_key}) due to {reason}; emitted empty Session audio slot"
                                        ),
                                        level="notice",
                                        context=drum_key,
                                    )
                                )
                            continue

                        cache_k = kit_loop_cache_key(
                            drum=drum,
                            hits=enabled_hits,
                            duration_beats=slot.clip.duration_beats,
                            loop_start_beats=slot.clip.loop_start_beats,
                            loop_end_beats=slot.clip.loop_end_beats,
                            has_first_prelude=slot.clip.has_first_prelude,
                            bpm=plan.bpm,
                        )
                        rel_wav_path = kit_loop_archive_name(
                            f"{owner_trk.track_id}_d{drum.drum_index}_{drum.name}",
                            cache_k,
                        )
                        if rel_wav_path not in generated_wavs:
                            wav_bytes, ch, sr, num_frames = render_kit_drum_loop_from_path(
                                resolved_path,
                                drum=drum,
                                hits=enabled_hits,
                                duration_beats=slot.clip.duration_beats,
                                bpm=plan.bpm,
                                decoded_cache=decoded_cache,
                            )
                            generated_wavs[rel_wav_path] = wav_bytes
                            kit_loop_meta[rel_wav_path] = (ch, sr, num_frames)
                        else:
                            ch, sr, num_frames = kit_loop_meta[rel_wav_path]

                        dur_sec = num_frames / float(sr) if sr > 0 else 0.0
                        aclip_el = _build_audio_clip_element(
                            name=f"{slot.clip.name} - {drum.name}",
                            colour_hex=slot.clip.colour_hex,
                            template=template,
                            allocator=allocator,
                            clip_id=0,
                            time_beats=0.0,
                            current_start_beats=0.0,
                            current_end_beats=slot.clip.duration_beats,
                            play_start_beats=slot.clip.play_start_beats,
                            loop_start_beats=slot.clip.loop_start_beats,
                            loop_end_beats=slot.clip.loop_end_beats,
                            loop_on=True,
                            enable=slot.clip.enable,
                            warp_markers=((0.0, 0.0), (dur_sec, slot.clip.duration_beats)),
                            warp_mode=0,
                            pitch_coarse=0,
                            pitch_fine=0.0,
                            fade_in_beats=0.0,
                            sample_asset=None,
                            fallback_path=rel_wav_path,
                            is_reversed=False,
                            bundle_audio=True,
                            numerator=plan.time_sig_numerator,
                            denominator=plan.time_sig_denominator,
                            override_rel_path=rel_wav_path,
                            override_num_frames=num_frames,
                            override_sample_rate=sr,
                        )
                        _put_session_clip(drum_el, sc_idx, aclip_el, has_stop=slot.has_stop)

                if eff_kit_mode in ("both", "group-notes"):
                    notes_key = f"{owner_trk.track_id}_midi"
                    notes_el = xml_tracks.get(notes_key)
                    if notes_el is not None:
                        if isinstance(slot.clip, NoteClipPlan):
                            mclip_el = _build_midi_clip_element(
                                slot.clip,
                                template,
                                allocator,
                                clip_id=0,
                                time_beats=0.0,
                                current_start_beats=0.0,
                                current_end_beats=slot.clip.duration_beats,
                                play_start_beats=slot.clip.play_start_beats,
                                loop_start_beats=slot.clip.loop_start_beats,
                                loop_end_beats=slot.clip.loop_end_beats,
                                loop_on=True,
                                enable=slot.clip.enable,
                                numerator=plan.time_sig_numerator,
                                denominator=plan.time_sig_denominator,
                                root_note=plan.root_note,
                                mode_notes=plan.mode_notes,
                                controller_targets=ctrl_targets_by_track.get(notes_key),
                                include_param_envelopes=False,
                            )
                            _put_session_clip(notes_el, sc_idx, mclip_el, has_stop=slot.has_stop)
                        else:
                            _put_session_clip(notes_el, sc_idx, None, has_stop=slot.has_stop)
                continue

            trk_el = xml_tracks.get(slot.track_id)
            if trk_el is None:
                continue
            if slot.clip is None:
                _put_session_clip(trk_el, sc_idx, None, has_stop=slot.has_stop)
            elif isinstance(slot.clip, NoteClipPlan):
                mclip_el = _build_midi_clip_element(
                    slot.clip,
                    template,
                    allocator,
                    clip_id=0,
                    time_beats=0.0,
                    current_start_beats=0.0,
                    current_end_beats=slot.clip.duration_beats,
                    play_start_beats=slot.clip.play_start_beats,
                    loop_start_beats=slot.clip.loop_start_beats,
                    loop_end_beats=slot.clip.loop_end_beats,
                    loop_on=True,
                    enable=slot.clip.enable,
                    numerator=plan.time_sig_numerator,
                    denominator=plan.time_sig_denominator,
                    root_note=plan.root_note,
                    mode_notes=plan.mode_notes,
                    controller_targets=ctrl_targets_by_track.get(slot.track_id),
                    mixer_targets=mixer_targets_by_track.get(slot.track_id),
                    device_targets=device_targets_by_track.get(slot.track_id),
                    mixer_baselines=mixer_baselines_by_track.get(slot.track_id),
                    include_param_envelopes=True,
                )
                _put_session_clip(trk_el, sc_idx, mclip_el, has_stop=slot.has_stop)
            elif isinstance(slot.clip, AudioClipPlan):
                # [U-AUD-FADE] Convert Deluge fade_in_sec to warped Live clip beats (fade_in_sec * bpm / 60)
                fade_beats = slot.clip.fade_in_sec * (plan.bpm / 60.0) if slot.clip.fade_in_sec > 0.0 else 0.0
                aclip_el = _build_audio_clip_element(
                    name=slot.clip.name,
                    colour_hex=slot.clip.colour_hex,
                    template=template,
                    allocator=allocator,
                    clip_id=0,
                    time_beats=0.0,
                    current_start_beats=0.0,
                    current_end_beats=slot.clip.duration_beats,
                    play_start_beats=slot.clip.play_start_beats,
                    loop_start_beats=slot.clip.loop_start_beats,
                    loop_end_beats=slot.clip.loop_end_beats,
                    loop_on=True,
                    enable=slot.clip.enable,
                    warp_markers=_audio_clip_warp_markers(slot.clip),
                    warp_mode=_resolve_warp_mode(
                        slot.clip.warp_algorithm, slot.clip.transpose, slot.clip.cents
                    ),
                    pitch_coarse=slot.clip.transpose,
                    pitch_fine=float(slot.clip.cents),
                    fade_in_beats=fade_beats,
                    sample_asset=slot.clip.sample_asset,
                    fallback_path=slot.clip.file_path,
                    is_reversed=slot.clip.reversed,
                    bundle_audio=eff_bundle_audio,
                    numerator=plan.time_sig_numerator,
                    denominator=plan.time_sig_denominator,
                    clip_envelopes=slot.clip.envelopes,
                    mixer_targets=mixer_targets_by_track.get(slot.track_id),
                    device_targets=device_targets_by_track.get(slot.track_id),
                    mixer_baselines=mixer_baselines_by_track.get(slot.track_id),
                )
                _put_session_clip(trk_el, sc_idx, aclip_el, has_stop=slot.has_stop)

    # Populate Arrangement View clips
    for inst in plan.arrangement_clips:
        if inst.clip is None:
            continue
        owner_trk = tracks_by_id.get(inst.track_id)
        inst_enabled = (not inst.is_muted_in_arrangement) and inst.clip.enable

        if owner_trk is not None and owner_trk.track_type == "kit":
            if not isinstance(inst.clip, NoteClipPlan):
                continue
            if eff_kit_mode in ("both", "group-audio"):
                for drum in owner_trk.kit_drums:
                    if drum.drum_type != "sample":
                        continue
                    drum_key = f"{owner_trk.track_id}_d{drum.drum_index}"
                    drum_el = xml_tracks.get(drum_key)
                    if drum_el is None:
                        continue
                    drum_hits = inst.clip.drum_audio_hits.get(drum.drum_index, ())
                    tiled = _tile_kit_drum_arrangement_hits(inst, drum_hits)
                    if not tiled:
                        continue
                    warp_mode = _resolve_warp_mode(
                        "stretch" if drum.time_stretch_enable else "repitch",
                        drum.transpose,
                        drum.cents,
                    )
                    for onset, eff_end, _hit in tiled:
                        hit_dur = eff_end - onset
                        warp_end_sec = compute_drum_hit_warp_end_sec(
                            drum.zone_start_sec,
                            drum.zone_end_sec,
                            hit_dur,
                            plan.bpm,
                            transpose=drum.transpose,
                            cents=drum.cents,
                        )
                        aclip_el = _build_audio_clip_element(
                            name=drum.name or inst.clip.name,
                            colour_hex=inst.clip.colour_hex,
                            template=template,
                            allocator=allocator,
                            clip_id=_next_arr_clip_id(drum_key),
                            time_beats=onset,
                            current_start_beats=onset,
                            current_end_beats=eff_end,
                            play_start_beats=0.0,
                            loop_start_beats=0.0,
                            loop_end_beats=hit_dur,
                            loop_on=False,
                            enable=inst_enabled,
                            warp_markers=((drum.zone_start_sec, 0.0), (warp_end_sec, hit_dur)),
                            warp_mode=warp_mode,
                            pitch_coarse=drum.transpose,
                            pitch_fine=float(drum.cents),
                            fade_in_beats=0.0,
                            sample_asset=drum.sample_asset,
                            fallback_path=drum.file_name,
                            is_reversed=drum.reversed,
                            bundle_audio=eff_bundle_audio,
                            numerator=plan.time_sig_numerator,
                            denominator=plan.time_sig_denominator,
                        )
                        _append_arrangement_clip(drum_el, aclip_el)

            if eff_kit_mode in ("both", "group-notes"):
                notes_key = f"{owner_trk.track_id}_midi"
                notes_el = xml_tracks.get(notes_key)
                if notes_el is not None:
                    # Arrangement parameter envelopes live on track AutomationEnvelopes (parity with dawproject)
                    mclip_el = _build_midi_clip_element(
                        inst.clip,
                        template,
                        allocator,
                        clip_id=_next_arr_clip_id(notes_key),
                        time_beats=inst.start_beats,
                        current_start_beats=inst.start_beats,
                        current_end_beats=inst.end_beats,
                        play_start_beats=inst.play_start_beats,
                        loop_start_beats=inst.loop_start_beats,
                        loop_end_beats=inst.loop_end_beats,
                        loop_on=inst.is_looped,
                        enable=inst_enabled,
                        numerator=plan.time_sig_numerator,
                        denominator=plan.time_sig_denominator,
                        root_note=plan.root_note,
                        mode_notes=plan.mode_notes,
                        controller_targets=ctrl_targets_by_track.get(notes_key),
                        include_param_envelopes=False,
                    )
                    _append_arrangement_clip(notes_el, mclip_el)
            continue

        trk_el = xml_tracks.get(inst.track_id)
        if trk_el is None:
            continue
        if isinstance(inst.clip, NoteClipPlan):
            # Arrangement parameter envelopes live on track AutomationEnvelopes (parity with dawproject)
            mclip_el = _build_midi_clip_element(
                inst.clip,
                template,
                allocator,
                clip_id=_next_arr_clip_id(inst.track_id),
                time_beats=inst.start_beats,
                current_start_beats=inst.start_beats,
                current_end_beats=inst.end_beats,
                play_start_beats=inst.play_start_beats,
                loop_start_beats=inst.loop_start_beats,
                loop_end_beats=inst.loop_end_beats,
                loop_on=inst.is_looped,
                enable=inst_enabled,
                numerator=plan.time_sig_numerator,
                denominator=plan.time_sig_denominator,
                root_note=plan.root_note,
                mode_notes=plan.mode_notes,
                controller_targets=ctrl_targets_by_track.get(inst.track_id),
                include_param_envelopes=False,
            )
            _append_arrangement_clip(trk_el, mclip_el)
        elif isinstance(inst.clip, AudioClipPlan):
            # [U-AUD-FADE] Convert Deluge fade_in_sec to warped Live clip beats (fade_in_sec * bpm / 60)
            fade_beats = inst.clip.fade_in_sec * (plan.bpm / 60.0) if inst.clip.fade_in_sec > 0.0 else 0.0
            # Arrangement AudioClip envelopes live on the track lane (Slice 2 parity with dawproject)
            aclip_el = _build_audio_clip_element(
                name=inst.clip.name,
                colour_hex=inst.clip.colour_hex,
                template=template,
                allocator=allocator,
                clip_id=_next_arr_clip_id(inst.track_id),
                time_beats=inst.start_beats,
                current_start_beats=inst.start_beats,
                current_end_beats=inst.end_beats,
                play_start_beats=inst.play_start_beats,
                loop_start_beats=inst.loop_start_beats,
                loop_end_beats=inst.loop_end_beats,
                loop_on=inst.is_looped,
                enable=inst_enabled,
                warp_markers=_audio_clip_warp_markers(inst.clip),
                warp_mode=_resolve_warp_mode(
                    inst.clip.warp_algorithm, inst.clip.transpose, inst.clip.cents
                ),
                pitch_coarse=inst.clip.transpose,
                pitch_fine=float(inst.clip.cents),
                fade_in_beats=fade_beats,
                sample_asset=inst.clip.sample_asset,
                fallback_path=inst.clip.file_path,
                is_reversed=inst.clip.reversed,
                bundle_audio=eff_bundle_audio,
                numerator=plan.time_sig_numerator,
                denominator=plan.time_sig_denominator,
            )
            _append_arrangement_clip(trk_el, aclip_el)

    _emit_notices_for_song(
        plan,
        live_edition=ed_key,
        num_primary_tracks=len(xml_tracks) + num_returns,
        notices=notices,
    )
    allocator.sync_next_pointee_id(live_set)
    return root, generated_wavs, notices


__all__ = [
    "build_als_element",
]
