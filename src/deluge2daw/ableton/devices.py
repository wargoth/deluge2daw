"""Ableton Live (`.als`) device builders: VST3 (`DelugeSynth` / `DelugeFX`) and native (`Eq8`, `Compressor2`, `Reverb`, `Delay`)."""

from __future__ import annotations

import struct
import xml.etree.ElementTree as ET

from deluge2daw.ableton.ids import PointeeAllocator
from deluge2daw.ableton.template import AlsTemplateLibrary
from deluge2daw.semantics.ir_plan import (
    ConversionNotice,
    DevicePlan,
    PluginStateAssetPlan,
    TrackPlan,
)
from deluge2daw.vstpreset import parse_vstpreset_bytes

# WS0-verifiable VST3 / Eq8 / Compressor2 constants
_VST3_STORED_ALL_PARAMETERS = "false"  # [U-VST3-LIVE12] Sparse parameter list without overwriting unautomated ProcessorState knobs
_VST3_UNCONFIGURED_VISUAL_INDEX = "1073741823"

_EQ8_MODE_HPF = 1       # [U-EQ8-MODE] Live Eq8 LowCut / HPF
_EQ8_MODE_LOW_SHELF = 2
_EQ8_MODE_HIGH_SHELF = 5
_EQ8_MODE_LPF = 6       # [U-EQ8-MODE] Live Eq8 HighCut / LPF

_EQ8_FREQ_MIN = 30.0
_EQ8_FREQ_MAX = 22000.0
_EQ8_GAIN_MIN = -15.0
_EQ8_GAIN_MAX = 15.0
_EQ8_Q_MIN = 0.1
_EQ8_Q_MAX = 18.0

_LIVE_MIN_LINEAR_GAIN = 0.0003162277571  # -70 dB
_LIVE_MAX_LINEAR_GAIN = 1.99526238       # +6 dB
_COMP_ATTACK_MIN_MS = 0.01
_COMP_ATTACK_MAX_MS = 1000.0
_COMP_RELEASE_MIN_MS = 1.0
_COMP_RELEASE_MAX_MS = 3000.0

_EQ_PARAM_NAMES: frozenset[str] = frozenset(
    {
        "bass",
        "treble",
        "bassFrequency",
        "bassFreq",
        "trebleFrequency",
        "trebleFreq",
        "lpfFrequency",
        "lpfResonance",
        "hpfFrequency",
        "hpfResonance",
    }
)
_COMP_PARAM_NAMES: frozenset[str] = frozenset(
    {"compressorThreshold", "sidechainCompressorVolume"}
)


def _fmt_num(value: float) -> str:
    val = float(value)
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
    elem.set("Value", str(value))
    return elem


def _ensure_path(root: ET.Element, tags: tuple[str, ...]) -> ET.Element:
    curr = root
    for tag in tags:
        nxt = curr.find(tag)
        if nxt is None:
            nxt = ET.SubElement(curr, tag)
        curr = nxt
    return curr


def _clamp(value: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, float(value)))


def db_to_live_linear_gain(db: float) -> float:
    """Convert decibels to Live linear gain clamped to `[0.0003162277571, 1.99526238]`."""
    return _clamp(10.0 ** (float(db) / 20.0), _LIVE_MIN_LINEAR_GAIN, _LIVE_MAX_LINEAR_GAIN)


def cid_hex_to_signed_int32_fields(cid_hex: str) -> tuple[int, int, int, int]:
    """Convert a 32-hex Steinberg VST3 FUID into 4 signed 32-bit integers (`Fields.0..3`)."""
    raw = bytes.fromhex((cid_hex or "").strip())
    if len(raw) != 16:
        raise ValueError(f"Expected 16-byte (32-hex) VST3 CID, got {len(raw)} bytes from {cid_hex!r}")
    f0, f1, f2, f3 = struct.unpack(">4i", raw)
    return (f0, f1, f2, f3)


def _set_uid_fields(parent: ET.Element, fields: tuple[int, int, int, int]) -> None:
    uid_el = _ensure_path(parent, ("Uid",))
    for idx, val in enumerate(fields):
        _set_or_create_val(uid_el, f"Fields.{idx}", str(int(val)))


def _effective_track_devices(track: TrackPlan, referenced_params: set[str]) -> tuple[DevicePlan, ...]:
    """Return `track.devices` plus any auto-required Equalizer/Compressor for referenced automation targets."""
    devs = list(track.devices)
    if any(d.device_type == "vst3" for d in devs):
        return tuple(devs)
    if (referenced_params & _EQ_PARAM_NAMES) and not any(d.device_type == "equalizer" for d in devs):
        devs.append(
            DevicePlan(
                device_id=f"{track.track_id}_eq",
                device_type="equalizer",
                device_name="Equalizer",
                device_role="audioFX",
                enabled=True,
            )
        )
    if (referenced_params & _COMP_PARAM_NAMES) and not any(d.device_type == "compressor" for d in devs):
        devs.append(
            DevicePlan(
                device_id=f"{track.track_id}_comp",
                device_type="compressor",
                device_name="Compressor",
                device_role="audioFX",
                enabled=True,
            )
        )
    return tuple(devs)


def _make_plugin_float_parameter(
    slot_id: int,
    *,
    name: str,
    param_id: int,
    visual_index: int | str,
    manual_value: float,
    allocator: PointeeAllocator,
) -> ET.Element:
    p_el = ET.Element("PluginFloatParameter", {"Id": str(slot_id)})
    _set_or_create_val(p_el, "ParameterName", name)
    _set_or_create_val(p_el, "ParameterId", str(param_id))
    _set_or_create_val(p_el, "ParameterIdFlankBool", "false")
    _set_or_create_val(p_el, "VisualIndex", str(visual_index))

    pv = ET.SubElement(p_el, "ParameterValue")
    _set_or_create_val(pv, "LomId", "0")
    _set_or_create_val(pv, "Manual", _fmt_num(manual_value))
    rng = ET.SubElement(pv, "MidiControllerRange")
    _set_or_create_val(rng, "Min", "0")
    _set_or_create_val(rng, "Max", "1")
    at = ET.SubElement(pv, "AutomationTarget", {"Id": str(allocator.allocate())})
    _set_or_create_val(at, "LockEnvelope", "0")
    mt = ET.SubElement(pv, "ModulationTarget", {"Id": str(allocator.allocate())})
    _set_or_create_val(mt, "LockEnvelope", "0")

    lur = ET.SubElement(p_el, "LastUserRange")
    _set_or_create_val(lur, "First", "Invalid")
    _set_or_create_val(lur, "Last", "Invalid")
    lir = ET.SubElement(p_el, "LastInternalRange")
    _set_or_create_val(lir, "First", "0")
    _set_or_create_val(lir, "Last", "1")
    return p_el


def _set_or_clear_empty_value_container(parent: ET.Element, tag: str) -> None:
    container = parent.find(tag)
    if container is None:
        container = ET.SubElement(parent, tag)
    else:
        container.clear()
    container.text = None
    ET.SubElement(container, "Value")


def _build_vst3_plugin_device(
    dev: DevicePlan,
    *,
    device_sibling_id: int,
    plugin_state: PluginStateAssetPlan | None,
    mpe_enabled: bool,
    template: AlsTemplateLibrary,
    allocator: PointeeAllocator,
) -> tuple[ET.Element, dict[str, str]]:
    """Build `<PluginDevice>` for `DelugeSynth` or `DelugeFX` and return `(elem, param_targets)`."""
    elem = template.clone_snippet("plugin_device", allocator=allocator)
    elem.set("Id", str(device_sibling_id))
    _set_or_create_val(_ensure_path(elem, ("On",)), "Manual", "true" if dev.enabled else "false")
    _set_or_clear_empty_value_container(elem, "LastPresetRef")
    _set_or_clear_empty_value_container(elem, "SourceContext")

    is_instrument = (dev.device_role or "").strip().lower() == "instrument"
    device_type_num = 1 if is_instrument else 2
    cid_hex = str(
        dev.params.get("device_id")
        or (plugin_state.class_id if plugin_state is not None else "")
    )
    uid_fields = cid_hex_to_signed_int32_fields(cid_hex)
    plugin_name = dev.device_name or ("DelugeSynth" if is_instrument else "DelugeFX")

    _set_or_create_val(elem, "MpeEnabled", "true" if (is_instrument and mpe_enabled) else "false")

    info = _ensure_path(elem, ("PluginDesc", "Vst3PluginInfo"))
    _set_or_create_val(info, "NumAudioInputs", "0" if is_instrument else "2")
    _set_or_create_val(info, "NumAudioOutputs", "2")
    _set_or_create_val(info, "Name", plugin_name)
    _set_uid_fields(info, uid_fields)
    _set_or_create_val(info, "DeviceType", str(device_type_num))

    comp_hex = ""
    if plugin_state is not None and plugin_state.preset_bytes:
        parsed_preset = parse_vstpreset_bytes(plugin_state.preset_bytes)
        comp_bytes = parsed_preset.chunks.get("Comp", b"")
        comp_hex = comp_bytes.hex().upper()
    elif plugin_state is not None and plugin_state.state_xml:
        comp_hex = plugin_state.state_xml.encode("utf-8").hex().upper()

    preset = _ensure_path(info, ("Preset", "Vst3Preset"))
    _set_or_create_val(preset, "OverwriteProtectionNumber", "0")
    _set_or_create_val(preset, "IsOn", "true" if dev.enabled else "false")
    _set_or_create_val(preset, "StoredAllParameters", _VST3_STORED_ALL_PARAMETERS)
    _set_or_create_val(preset, "MpeEnabled", "1" if (is_instrument and mpe_enabled) else "0")
    _set_uid_fields(preset, uid_fields)
    _set_or_create_val(preset, "DeviceType", str(device_type_num))
    ps_el = _ensure_path(preset, ("ProcessorState",))
    ps_el.clear()
    ps_el.text = comp_hex
    ctrl_state = preset.find("ControllerState")
    if ctrl_state is None:
        ctrl_state = ET.SubElement(preset, "ControllerState")
    else:
        ctrl_state.clear()
    ctrl_state.text = None
    ctrl_state.attrib.pop("Value", None)
    preset_ref = preset.find("PresetRef")
    if preset_ref is not None:
        preset_ref.clear()
        preset_ref.text = None

    plist = _ensure_path(elem, ("ParameterList",))
    template_slot_count = len(plist.findall("PluginFloatParameter"))
    target_slot_count = max(128, template_slot_count, len(dev.vst3_parameters))
    plist.clear()

    param_targets: dict[str, str] = {}
    for idx, vp in enumerate(dev.vst3_parameters):
        p_el = _make_plugin_float_parameter(
            idx,
            name=vp.name,
            param_id=int(vp.vst3_param_id),
            visual_index=idx,
            manual_value=float(vp.value),
            allocator=allocator,
        )
        plist.append(p_el)
        at = p_el.find("ParameterValue/AutomationTarget")
        if at is not None and at.get("Id"):
            param_targets[vp.param_key] = at.attrib["Id"]

    # Pad unused template slots cleanly (matching Live's 128-slot ParameterList structure)
    for pad_idx in range(len(dev.vst3_parameters), target_slot_count):
        plist.append(
            _make_plugin_float_parameter(
                pad_idx,
                name="",
                param_id=-1,
                visual_index=_VST3_UNCONFIGURED_VISUAL_INDEX,
                manual_value=0.0,
                allocator=allocator,
            )
        )

    return elem, param_targets


def _set_eq8_band_param_block(
    block: ET.Element,
    *,
    is_on: bool,
    mode: int,
    freq: float,
    gain: float,
    q: float,
) -> tuple[str | None, str | None, str | None]:
    _set_or_create_val(_ensure_path(block, ("IsOn",)), "Manual", "true" if is_on else "false")
    _set_or_create_val(_ensure_path(block, ("Mode",)), "Manual", str(int(mode)))

    freq_el = _ensure_path(block, ("Freq",))
    _set_or_create_val(freq_el, "Manual", _fmt_num(_clamp(freq, _EQ8_FREQ_MIN, _EQ8_FREQ_MAX)))
    freq_at = freq_el.find("AutomationTarget")

    gain_el = _ensure_path(block, ("Gain",))
    _set_or_create_val(gain_el, "Manual", _fmt_num(_clamp(gain, _EQ8_GAIN_MIN, _EQ8_GAIN_MAX)))
    gain_at = gain_el.find("AutomationTarget")

    q_el = _ensure_path(block, ("Q",))
    _set_or_create_val(q_el, "Manual", _fmt_num(_clamp(q, _EQ8_Q_MIN, _EQ8_Q_MAX)))
    q_at = q_el.find("AutomationTarget")

    return (
        freq_at.get("Id") if freq_at is not None else None,
        gain_at.get("Id") if gain_at is not None else None,
        q_at.get("Id") if q_at is not None else None,
    )


def _build_eq8_device(
    dev: DevicePlan,
    *,
    device_sibling_id: int,
    template: AlsTemplateLibrary,
    allocator: PointeeAllocator,
) -> tuple[ET.Element, dict[str, str]]:
    """Build `<Eq8>` from `DevicePlan(device_type='equalizer')` and return `(elem, param_targets)`."""
    elem = template.clone_snippet("eq8", allocator=allocator)
    elem.set("Id", str(device_sibling_id))
    _set_or_create_val(_ensure_path(elem, ("On",)), "Manual", "true" if dev.enabled else "false")

    band_specs = (
        (
            0,
            bool(dev.params.get("low_shelf_enabled", True)),
            _EQ8_MODE_LOW_SHELF,
            float(dev.params.get("low_shelf_freq_hz", 100.0)),
            float(dev.params.get("low_shelf_gain_db", 0.0)),
            float(dev.params.get("low_shelf_q", 0.707)),
            "bassFrequency",
            "bass",
            None,
        ),
        (
            1,
            bool(dev.params.get("high_shelf_enabled", True)),
            _EQ8_MODE_HIGH_SHELF,
            float(dev.params.get("high_shelf_freq_hz", 4000.0)),
            float(dev.params.get("high_shelf_gain_db", 0.0)),
            float(dev.params.get("high_shelf_q", 0.707)),
            "trebleFrequency",
            "treble",
            None,
        ),
        (
            2,
            bool(dev.params.get("lpf_enabled", True)),
            _EQ8_MODE_LPF,
            float(dev.params.get("lpf_freq_hz", 20000.0)),
            float(dev.params.get("lpf_gain_db", 0.0)),
            float(dev.params.get("lpf_q", 0.707)),
            "lpfFrequency",
            None,
            "lpfResonance",
        ),
        (
            3,
            bool(dev.params.get("hpf_enabled", True)),
            _EQ8_MODE_HPF,
            float(dev.params.get("hpf_freq_hz", 20.0)),
            float(dev.params.get("hpf_gain_db", 0.0)),
            float(dev.params.get("hpf_q", 0.707)),
            "hpfFrequency",
            None,
            "hpfResonance",
        ),
    )

    param_targets: dict[str, str] = {}
    for band_idx, is_on, mode, freq, gain, q, freq_key, gain_key, q_key in band_specs:
        band_el = _ensure_path(elem, (f"Bands.{band_idx}",))
        for side in ("ParameterA", "ParameterB"):
            block = _ensure_path(band_el, (side,))
            f_id, g_id, q_id = _set_eq8_band_param_block(
                block,
                is_on=is_on,
                mode=mode,
                freq=freq,
                gain=gain,
                q=q,
            )
            if side == "ParameterA":
                if freq_key and f_id:
                    param_targets[freq_key] = f_id
                if gain_key and g_id:
                    param_targets[gain_key] = g_id
                if q_key and q_id:
                    param_targets[q_key] = q_id

    for off_idx in range(4, 8):
        band_el = elem.find(f"Bands.{off_idx}")
        if band_el is None:
            continue
        for side in ("ParameterA", "ParameterB"):
            block = band_el.find(side)
            if block is not None:
                _set_or_create_val(_ensure_path(block, ("IsOn",)), "Manual", "false")

    return elem, param_targets


def _build_compressor2_device(
    dev: DevicePlan,
    *,
    device_sibling_id: int,
    template: AlsTemplateLibrary,
    allocator: PointeeAllocator,
) -> tuple[ET.Element, dict[str, str]]:
    """Build `<Compressor2>` from `DevicePlan(device_type='compressor')` and return `(elem, param_targets)`."""
    elem = template.clone_snippet("compressor2", allocator=allocator)
    elem.set("Id", str(device_sibling_id))
    _set_or_create_val(_ensure_path(elem, ("On",)), "Manual", "true" if dev.enabled else "false")

    thresh_lin = db_to_live_linear_gain(float(dev.params.get("threshold_db", -18.0)))
    ratio_val = max(1.0, float(dev.params.get("ratio", 4.0)))
    attack_ms = _clamp(float(dev.params.get("attack_sec", 0.01)) * 1000.0, _COMP_ATTACK_MIN_MS, _COMP_ATTACK_MAX_MS)
    release_ms = _clamp(
        float(dev.params.get("release_sec", 0.1)) * 1000.0, _COMP_RELEASE_MIN_MS, _COMP_RELEASE_MAX_MS
    )
    out_gain_db = _clamp(float(dev.params.get("output_gain_db", 0.0)), -36.0, 36.0)
    auto_makeup = bool(dev.params.get("auto_makeup", False))

    thr_el = _ensure_path(elem, ("Threshold",))
    _set_or_create_val(thr_el, "Manual", _fmt_num(thresh_lin))
    _set_or_create_val(_ensure_path(elem, ("Ratio",)), "Manual", _fmt_num(ratio_val))
    _set_or_create_val(_ensure_path(elem, ("Attack",)), "Manual", _fmt_num(attack_ms))
    _set_or_create_val(_ensure_path(elem, ("Release",)), "Manual", _fmt_num(release_ms))
    _set_or_create_val(_ensure_path(elem, ("Gain",)), "Manual", _fmt_num(out_gain_db))
    _set_or_create_val(_ensure_path(elem, ("GainCompensation",)), "Manual", "true" if auto_makeup else "false")
    _set_or_create_val(_ensure_path(elem, ("DryWet",)), "Manual", "1")

    param_targets: dict[str, str] = {}
    thr_at = thr_el.find("AutomationTarget")
    if thr_at is not None and thr_at.get("Id"):
        param_targets["compressorThreshold"] = thr_at.attrib["Id"]
    return elem, param_targets


def attach_devices_to_als_track(
    track_el: ET.Element,
    devices: tuple[DevicePlan, ...],
    *,
    plugin_states_by_id: dict[str, PluginStateAssetPlan],
    mpe_enabled: bool,
    template: AlsTemplateLibrary,
    allocator: PointeeAllocator,
) -> dict[str, str]:
    """Attach VST3 (`PluginDevice`) and native (`Eq8`, `Compressor2`) devices onto a track/master XML element.

    Returns `{param_key: AutomationTarget/@Id}` for all automatable device parameters.
    """
    ordered = (
        *(d for d in devices if d.device_type == "vst3" and d.device_role == "instrument"),
        *(d for d in devices if d.device_type == "vst3" and d.device_role != "instrument"),
        *(d for d in devices if d.device_type == "equalizer"),
        *(d for d in devices if d.device_type == "compressor"),
    )
    if not ordered:
        return {}

    devices_el = _ensure_path(track_el, ("DeviceChain", "DeviceChain", "Devices"))
    devices_el.clear()
    device_targets: dict[str, str] = {}

    for sib_idx, dev in enumerate(ordered):
        if dev.device_type == "vst3":
            template.require_snippets({"plugin_device"})
            ps = plugin_states_by_id.get(dev.device_id)
            dev_el, targets = _build_vst3_plugin_device(
                dev,
                device_sibling_id=sib_idx,
                plugin_state=ps,
                mpe_enabled=mpe_enabled,
                template=template,
                allocator=allocator,
            )
        elif dev.device_type == "equalizer":
            template.require_snippets({"eq8"})
            dev_el, targets = _build_eq8_device(
                dev,
                device_sibling_id=sib_idx,
                template=template,
                allocator=allocator,
            )
        elif dev.device_type == "compressor":
            template.require_snippets({"compressor2"})
            dev_el, targets = _build_compressor2_device(
                dev,
                device_sibling_id=sib_idx,
                template=template,
                allocator=allocator,
            )
        else:
            continue
        devices_el.append(dev_el)
        device_targets.update(targets)

    return device_targets


def attach_return_track_native_device(
    ret_el: ET.Element,
    ret_plan: TrackPlan,
    *,
    fx_plugin: str,
    template: AlsTemplateLibrary,
    allocator: PointeeAllocator,
    notices: list[ConversionNotice],
) -> None:
    """Attach native `<Reverb>` / `<Delay>` onto a `ReturnTrack` when `fx_plugin == 'native'`."""
    if (fx_plugin or "").strip().lower() != "native":
        return

    if ret_plan.track_id == "reverb_return":
        snippet_key = "reverb"
    elif ret_plan.track_id == "delay_return":
        snippet_key = "delay"
    else:
        return

    if not template.has_snippet(snippet_key):
        notices.append(
            ConversionNotice(
                code="ALS_RETURN_DEVICE_SKIPPED",
                message=(
                    f"Template is missing native <{snippet_key.title()}> snippet for return track "
                    f"{ret_plan.name!r} ({ret_plan.track_id}); emitted empty ReturnTrack"
                ),
                level="notice",
                context=ret_plan.track_id,
            )
        )
        return

    dev_el = template.clone_snippet(snippet_key, allocator=allocator)
    dev_el.set("Id", "0")
    _set_or_create_val(_ensure_path(dev_el, ("On",)), "Manual", "true")
    if snippet_key == "reverb":
        if dev_el.find("DryWet") is not None:
            _set_or_create_val(_ensure_path(dev_el, ("DryWet",)), "Manual", "1")
        if dev_el.find("MixDirect") is not None:
            _set_or_create_val(_ensure_path(dev_el, ("MixDirect",)), "Manual", "1")
    elif snippet_key == "delay":
        if dev_el.find("DryWet") is not None:
            _set_or_create_val(_ensure_path(dev_el, ("DryWet",)), "Manual", "1")

    devices_el = _ensure_path(ret_el, ("DeviceChain", "DeviceChain", "Devices"))
    devices_el.clear()
    devices_el.append(dev_el)


def scale_eq_envelope_value(param_name: str, raw_val: float) -> float:
    """Clamp an `EnvelopePlan` EQ value to Ableton Live `Eq8` parameter bounds."""
    if param_name in ("bass", "treble"):
        return _clamp(raw_val, _EQ8_GAIN_MIN, _EQ8_GAIN_MAX)
    if param_name in ("bassFrequency", "trebleFrequency", "lpfFrequency", "hpfFrequency"):
        return _clamp(raw_val, _EQ8_FREQ_MIN, _EQ8_FREQ_MAX)
    if param_name in ("lpfResonance", "hpfResonance"):
        return _clamp(raw_val, _EQ8_Q_MIN, _EQ8_Q_MAX)
    return float(raw_val)


def scale_comp_envelope_value(param_name: str, raw_val: float) -> float:
    """Convert an `EnvelopePlan` compressor threshold (dB) to linear Live `Compressor2` gain."""
    if param_name == "compressorThreshold":
        return db_to_live_linear_gain(float(raw_val))
    return float(raw_val)


__all__ = [
    "_COMP_PARAM_NAMES",
    "_EQ8_MODE_HIGH_SHELF",
    "_EQ8_MODE_HPF",
    "_EQ8_MODE_LOW_SHELF",
    "_EQ8_MODE_LPF",
    "_EQ_PARAM_NAMES",
    "_VST3_STORED_ALL_PARAMETERS",
    "_effective_track_devices",
    "attach_devices_to_als_track",
    "attach_return_track_native_device",
    "cid_hex_to_signed_int32_fields",
    "db_to_live_linear_gain",
    "scale_comp_envelope_value",
    "scale_eq_envelope_value",
]
