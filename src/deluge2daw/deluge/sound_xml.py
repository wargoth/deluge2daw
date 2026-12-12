"""Deluge `<sound>` XML normalization and `<delugeVstState>` wrapping for `DelugeSynth`."""

from __future__ import annotations

import copy
import re
import xml.etree.ElementTree as ET

from deluge2daw.deluge.ir import DelugeSong, InstrumentClip, ReverbSpec, SampleZone, SoundOutput

_DEFAULT_FIRMWARE_VERSION = "c1.3.0"
_DEFAULT_COMPAT_FIRMWARE = "4.1.0"
_DELUGE_VST_MAX_COMMUNITY_VER = (1, 3, 0)
_DELUGE_VST_MAX_OFFICIAL_VER = (4, 1, 0)

_SONG_ONLY_SOUND_ATTRS: frozenset[str] = frozenset(
    {
        "clipInstances",
        "trackInstances",
        "colour",
        "isMutedInArrangement",
        "isSoloingInArrangement",
        "isArmedForRecording",
        "activeModFunction",
        "defaultVelocity",
        "presetName",
        "presetFolder",
        "presetSlot",
        "presetSubSlot",
    }
)

_EQ_PARAM_MAP: dict[str, str] = {
    "bass": "bass",
    "treble": "treble",
    "bassFreq": "bassFrequency",
    "bassFrequency": "bassFrequency",
    "trebleFreq": "trebleFrequency",
    "trebleFrequency": "trebleFrequency",
}

_NESTED_FLAT_PARAM_TAGS: dict[str, dict[str, str]] = {
    "lpf": {
        "frequency": "lpfFrequency",
        "resonance": "lpfResonance",
        "morph": "lpfMorph",
    },
    "hpf": {
        "frequency": "hpfFrequency",
        "resonance": "hpfResonance",
        "morph": "hpfMorph",
    },
    "delay": {
        "rate": "delayRate",
        "feedback": "delayFeedback",
    },
}

_ENVELOPE_TAGS: frozenset[str] = frozenset({"envelope1", "envelope2", "envelope3", "envelope4"})
_ENVELOPE_KEYS: tuple[str, ...] = ("attack", "decay", "sustain", "release")

# Sound::setupAsDefaultSynth (sound.cpp:233-236) & open LPF / nominal volume defaults
_DEFAULT_ENVELOPE1: dict[str, str] = {
    "attack": "0x80000000",
    "decay": "0xE6666654",
    "sustain": "0x7FFFFFFF",
    "release": "0x851EB851",
}
_DEFAULT_LPF_FREQUENCY = "0x7FFFFFFF"
_DEFAULT_LPF_RESONANCE = "0x80000000"
_DEFAULT_VOLUME = "0x4CCCCCA8"
_DEFAULT_PAN = "0x00000000"

# SynthProcessor default reverb settings (SynthProcessor.cpp:133-138)
_DEFAULT_REVERB_MODEL = 1
_DEFAULT_REVERB_ROOM = 0.6
_DEFAULT_REVERB_DAMP = 0.72
_DEFAULT_REVERB_WIDTH = 1.0
_DEFAULT_REVERB_HPF = 0.0
_DEFAULT_REVERB_LPF = 1.0

_HEX_AUTO_RE = re.compile(r"^0[xX]([0-9A-Fa-f]{8})[0-9A-Fa-f]*$")
_FIRMWARE_RE = re.compile(r"^(c?)(\d+)\.(\d+)\.(\d+)(?:-(.+))?$")


def _fmt_vst_float(value: float) -> str:
    val = float(value)
    if abs(val) < 1e-12:
        return "0"
    text = f"{val:.6f}".rstrip("0").rstrip(".")
    return text if (text and text != "-0") else "0"


def _strip_hex_automation(value: str) -> str:
    """Truncate Deluge AutoParam hex strings (> 10 chars) to pure 10-char `0xXXXXXXXX`."""
    stripped = value.strip()
    m = _HEX_AUTO_RE.match(stripped)
    if m is not None:
        return f"0x{m.group(1).upper()}"
    return stripped


def _is_compatible_earliest_firmware(version_str: str) -> bool:
    """Mirror `MemoryXMLDeserializer::tryReadingFirmwareTagFromFile` compatibility check."""
    cleaned = version_str.strip()
    if not cleaned:
        return False
    m = _FIRMWARE_RE.match(cleaned)
    if m is None:
        return False
    is_community = m.group(1) == "c"
    ver = (int(m.group(2)), int(m.group(3)), int(m.group(4)))
    if any(part > 255 for part in ver):
        return False
    if is_community:
        return ver <= _DELUGE_VST_MAX_COMMUNITY_VER
    return ver <= _DELUGE_VST_MAX_OFFICIAL_VER


def _resolve_firmware_version(sound_elem: ET.Element, song: DelugeSong | None) -> str:
    fw = (sound_elem.get("firmwareVersion") or "").strip()
    if fw:
        return fw
    child = sound_elem.find("firmwareVersion")
    if child is not None and child.text and child.text.strip():
        return child.text.strip()
    if song is not None and song.firmware_version.strip():
        return song.firmware_version.strip()
    return _DEFAULT_FIRMWARE_VERSION


def _resolve_earliest_compatible_firmware(sound_elem: ET.Element, song: DelugeSong | None) -> str:
    candidates = [
        (sound_elem.get("earliestCompatibleFirmware") or "").strip(),
    ]
    child = sound_elem.find("earliestCompatibleFirmware")
    if child is not None and child.text:
        candidates.append(child.text.strip())
    if song is not None and song.earliest_compatible_firmware.strip():
        candidates.append(song.earliest_compatible_firmware.strip())
    for cand in candidates:
        if cand and _is_compatible_earliest_firmware(cand):
            return cand
    return _DEFAULT_COMPAT_FIRMWARE


_LOOP_MODE_TO_INT: dict[str, int] = {
    "cut": 0,
    "once": 1,
    "loop": 2,
    "stretch": 3,
    "0": 0,
    "1": 1,
    "2": 2,
    "3": 3,
}


def _build_zone_attrs(zone: SampleZone) -> dict[str, str]:
    zone_attrs = {
        "startSamplePos": str(zone.start_sample_pos),
        "endSamplePos": str(zone.end_sample_pos),
    }
    if zone.start_loop_pos:
        zone_attrs["startLoopPos"] = str(zone.start_loop_pos)
    if zone.end_loop_pos:
        zone_attrs["endLoopPos"] = str(zone.end_loop_pos)
    return zone_attrs


def _synthesize_sound_element(sound_output: SoundOutput) -> ET.Element:
    """Build a minimal `<sound>` XML tree when `SoundOutput.raw_sound_xml` is empty."""
    sound_el = ET.Element(
        "sound",
        {
            "polyphonic": sound_output.polyphonic,
            "voicePriority": str(sound_output.voice_priority),
            "mode": sound_output.mode,
            "transpose": str(sound_output.transpose),
            "cents": str(sound_output.cents),
            "lpfMode": sound_output.lpf_mode,
            "hpfMode": sound_output.hpf_mode,
            "filterRoute": sound_output.filter_route,
            "modFXType": sound_output.mod_fx_type,
        },
    )
    for osc_tag, osc in (("osc1", sound_output.osc1), ("osc2", sound_output.osc2)):
        osc_type_lower = (osc.osc_type or "").lower()
        is_sample_osc = osc_type_lower == "sample" and sound_output.mode.lower() != "fm"
        is_wavetable_osc = osc_type_lower == "wavetable" and sound_output.mode.lower() != "fm"

        if is_sample_osc:
            loop_int = _LOOP_MODE_TO_INT.get((osc.loop_mode or "cut").lower(), 0)
            osc_attrs: dict[str, str] = {
                "type": osc.osc_type,
                "loopMode": str(loop_int),
                "reversed": "1" if osc.reversed else "0",
                "timeStretchEnable": "1" if osc.time_stretch_enable else "0",
                "timeStretchAmount": str(osc.time_stretch_amount),
            }
            if not osc.sample_ranges:
                if osc.transpose != 0:
                    osc_attrs["transpose"] = str(osc.transpose)
                if osc.cents != 0:
                    osc_attrs["cents"] = str(osc.cents)
            if osc.linear_interpolation:
                osc_attrs["linearInterpolation"] = "1"
        else:
            osc_attrs = {
                "type": osc.osc_type,
                "transpose": str(osc.transpose),
                "cents": str(osc.cents),
                "retrigPhase": str(osc.retrig_phase),
            }
            if osc.index == 2 and osc.oscillator_sync:
                osc_attrs["oscillatorSync"] = "1"

        if not osc.sample_ranges and osc.file_name:
            osc_attrs["fileName"] = osc.file_name

        osc_el = ET.SubElement(sound_el, osc_tag, osc_attrs)

        if osc.sample_ranges and (is_sample_osc or is_wavetable_osc):
            container_tag = "wavetableRanges" if is_wavetable_osc else "sampleRanges"
            item_tag = "wavetableRange" if is_wavetable_osc else "sampleRange"
            ranges_el = ET.SubElement(osc_el, container_tag)
            for idx, sr in enumerate(osc.sample_ranges):
                item_attrs: dict[str, str] = {}
                if sr.range_top_note is not None and idx != len(osc.sample_ranges) - 1:
                    item_attrs["rangeTopNote"] = str(sr.range_top_note)
                if sr.file_name:
                    item_attrs["fileName"] = sr.file_name
                if is_sample_osc:
                    if sr.transpose:
                        item_attrs["transpose"] = str(sr.transpose)
                    if sr.cents:
                        item_attrs["cents"] = str(sr.cents)
                item_el = ET.SubElement(ranges_el, item_tag, item_attrs)
                if is_sample_osc and (
                    sr.zone.start_sample_pos
                    or sr.zone.end_sample_pos
                    or sr.zone.start_loop_pos
                    or sr.zone.end_loop_pos
                ):
                    ET.SubElement(item_el, "zone", _build_zone_attrs(sr.zone))
        elif is_sample_osc and (
            osc.zone.start_sample_pos
            or osc.zone.end_sample_pos
            or osc.zone.start_loop_pos
            or osc.zone.end_loop_pos
        ):
            ET.SubElement(osc_el, "zone", _build_zone_attrs(osc.zone))

    for lfo_tag, lfo in (
        ("lfo1", sound_output.lfo1),
        ("lfo2", sound_output.lfo2),
        ("lfo3", sound_output.lfo3),
        ("lfo4", sound_output.lfo4),
    ):
        if lfo is not None:
            ET.SubElement(
                sound_el,
                lfo_tag,
                {
                    "type": lfo.lfo_type,
                    "syncLevel": str(lfo.sync_level),
                    "syncType": str(lfo.sync_type),
                },
            )

    if sound_output.unison is not None:
        ET.SubElement(
            sound_el,
            "unison",
            {
                "num": str(sound_output.unison.num),
                "detune": str(sound_output.unison.detune),
                "spread": str(sound_output.unison.spread),
            },
        )

    if sound_output.delay is not None:
        ET.SubElement(
            sound_el,
            "delay",
            {
                "pingPong": "1" if sound_output.delay.ping_pong else "0",
                "analog": "1" if sound_output.delay.analog else "0",
                "syncLevel": str(sound_output.delay.sync_level),
                "syncType": str(sound_output.delay.sync_type),
            },
        )

    if sound_output.default_params:
        dp_el = ET.SubElement(sound_el, "defaultParams")
        for key, curve in sound_output.default_params.items():
            dp_el.set(key, f"0x{curve.current_value & 0xFFFFFFFF:08X}")

    return sound_el


def _remove_child_tags(parent: ET.Element, tag_names: set[str] | frozenset[str]) -> None:
    for child in list(parent):
        if child.tag in tag_names:
            parent.remove(child)


def _extract_child_or_attr_values(elem: ET.Element) -> dict[str, str]:
    values: dict[str, str] = {}
    for k, v in elem.attrib.items():
        values[k] = _strip_hex_automation(v)
    for child in elem:
        if child.text is not None and child.text.strip():
            values[child.tag] = _strip_hex_automation(child.text)
    return values


def _set_flat_param(dp_elem: ET.Element, key: str, value: str) -> None:
    """Set a scalar param attribute on `<defaultParams>` and remove any conflicting child tag."""
    _remove_child_tags(dp_elem, {key})
    dp_elem.set(key, _strip_hex_automation(value))


def _has_flat_param(dp_elem: ET.Element, key: str) -> bool:
    if key in dp_elem.attrib:
        return True
    child = dp_elem.find(key)
    return child is not None and child.text is not None and bool(child.text.strip())


def _merge_equalizer(dp_elem: ET.Element, eq_values: dict[str, str]) -> None:
    if not eq_values:
        return
    eq_el = dp_elem.find("equalizer")
    if eq_el is None:
        eq_el = ET.SubElement(dp_elem, "equalizer")
    for k, v in eq_values.items():
        _remove_child_tags(eq_el, {k})
        eq_el.set(k, _strip_hex_automation(v))


def _merge_envelope(dp_elem: ET.Element, env_tag: str, src_env: ET.Element) -> None:
    dst_env = dp_elem.find(env_tag)
    if dst_env is None:
        dst_env = ET.SubElement(dp_elem, env_tag)
    for k, v in _extract_child_or_attr_values(src_env).items():
        if k in _ENVELOPE_KEYS:
            _remove_child_tags(dst_env, {k})
            dst_env.set(k, v)


def _strip_patch_cables_automation(cables_elem: ET.Element) -> None:
    for cable in cables_elem.findall("patchCable"):
        raw_amount = cable.get("amount")
        if raw_amount is not None:
            cable.set("amount", _strip_hex_automation(raw_amount))
        amount_child = cable.find("amount")
        if amount_child is not None and amount_child.text is not None:
            amount_child.text = _strip_hex_automation(amount_child.text)
        depth_by = cable.find("depthControlledBy")
        if depth_by is not None:
            _strip_patch_cables_automation(depth_by)


def _strip_element_tree_hex_automation(elem: ET.Element) -> None:
    """Recursively strip Deluge AutoParam hex tails on attributes and leaf text."""
    for k, v in list(elem.attrib.items()):
        elem.set(k, _strip_hex_automation(v))
    if len(elem) == 0 and elem.text is not None and elem.text.strip():
        elem.text = _strip_hex_automation(elem.text)
    for child in elem:
        _strip_element_tree_hex_automation(child)


def _apply_params_block(dp_elem: ET.Element, src_elem: ET.Element, *, is_overlay: bool) -> None:
    """Fold/normalize `src_elem` (`<defaultParams>` or `<soundParams>`) into `dp_elem`."""
    eq_updates: dict[str, str] = {}
    attrs = dict(src_elem.attrib)
    children = list(src_elem)

    if not is_overlay:
        dp_elem.attrib.clear()

    # 1. Attributes on src_elem
    for raw_k, raw_v in attrs.items():
        if raw_k in _EQ_PARAM_MAP:
            eq_updates[_EQ_PARAM_MAP[raw_k]] = _strip_hex_automation(raw_v)
            continue
        _set_flat_param(dp_elem, raw_k, raw_v)

    # 2. Child elements on src_elem
    for child in children:
        tag = child.tag
        if tag in ("equalizer", "eq"):
            for k, v in _extract_child_or_attr_values(child).items():
                canon = _EQ_PARAM_MAP.get(k)
                if canon is not None:
                    eq_updates[canon] = v
            if not is_overlay:
                dp_elem.remove(child)
        elif tag in _NESTED_FLAT_PARAM_TAGS:
            sub_map = _NESTED_FLAT_PARAM_TAGS[tag]
            for k, v in _extract_child_or_attr_values(child).items():
                flat_name = sub_map.get(k)
                if flat_name is not None:
                    _set_flat_param(dp_elem, flat_name, v)
            if not is_overlay:
                dp_elem.remove(child)
        elif tag in _ENVELOPE_TAGS:
            _merge_envelope(dp_elem, tag, child)
            if not is_overlay and child is not dp_elem.find(tag):
                dp_elem.remove(child)
        elif tag == "patchCables":
            if is_overlay:
                _remove_child_tags(dp_elem, {"patchCables"})
                new_cables = copy.deepcopy(child)
                _strip_patch_cables_automation(new_cables)
                dp_elem.append(new_cables)
            else:
                _strip_patch_cables_automation(child)
        elif tag in _EQ_PARAM_MAP:
            if child.text is not None and child.text.strip():
                eq_updates[_EQ_PARAM_MAP[tag]] = _strip_hex_automation(child.text)
            if not is_overlay:
                dp_elem.remove(child)
        elif len(child) > 0:
            # Structured child element (e.g. <stutterRate>, <modFXDepth>, custom nested elements):
            # preserve rather than dropping, stripping any hex automation tails inside.
            if is_overlay:
                _remove_child_tags(dp_elem, {tag})
                preserved = copy.deepcopy(child)
                _strip_element_tree_hex_automation(preserved)
                dp_elem.append(preserved)
            else:
                _strip_element_tree_hex_automation(child)
        else:
            # Scalar child element form (<volume>0x...</volume>)
            if child.text is not None and child.text.strip():
                _set_flat_param(dp_elem, tag, child.text)
            elif not is_overlay:
                dp_elem.remove(child)

    _merge_equalizer(dp_elem, eq_updates)


def normalize_sound_xml_for_vst(
    sound_output: SoundOutput,
    song: DelugeSong | None = None,
    active_clip: InstrumentClip | None = None,
) -> ET.Element:
    """Normalize a Deluge `<sound>`/`<synth>` patch for `DelugeSynth` loading (Q1-Q9)."""
    if sound_output.raw_sound_xml.strip():
        sound_el = ET.fromstring(sound_output.raw_sound_xml)
    else:
        sound_el = _synthesize_sound_element(sound_output)

    # Q8: Canonicalize `<synth>` -> `<sound>`
    sound_el.tag = "sound"

    # Q5: Strip song/arrangement-only attributes (and any child-element variants)
    for attr in _SONG_ONLY_SOUND_ATTRS:
        sound_el.attrib.pop(attr, None)
    _remove_child_tags(sound_el, _SONG_ONLY_SOUND_ATTRS)

    # Empty <midiKnobs/> (no child <midiKnob>) trips MemoryXMLDeserializer depth tracking when
    # it appears at the tail of <sound> in real Deluge songs (e.g. MODULATION_SONG, ULTIMATE_SONG).
    for mk in list(sound_el):
        if mk.tag == "midiKnobs" and len(mk) == 0:
            sound_el.remove(mk)

    # Q3: Copy firmwareVersion and compatible earliestCompatibleFirmware onto `<sound>`
    fw_ver = _resolve_firmware_version(sound_el, song)
    compat_ver = _resolve_earliest_compatible_firmware(sound_el, song)
    _remove_child_tags(sound_el, {"firmwareVersion", "earliestCompatibleFirmware"})
    sound_el.set("firmwareVersion", fw_ver)
    sound_el.set("earliestCompatibleFirmware", compat_ver)

    # Q1, Q4, Q9: Normalize existing `<defaultParams>` (or legacy `<soundParams>` directly on `<sound>`)
    # and overlay active clip `<soundParams>`.
    dp_el = sound_el.find("defaultParams")
    legacy_sp_el = sound_el.find("soundParams") if dp_el is None else None
    if dp_el is None:
        dp_el = ET.SubElement(sound_el, "defaultParams")
        if legacy_sp_el is not None:
            _apply_params_block(dp_el, legacy_sp_el, is_overlay=True)
            sound_el.remove(legacy_sp_el)
    else:
        _apply_params_block(dp_el, dp_el, is_overlay=False)

    for top_cables in sound_el.findall("patchCables"):
        _strip_patch_cables_automation(top_cables)

    if active_clip is not None and active_clip.raw_sound_params_xml.strip():
        sp_el = ET.fromstring(active_clip.raw_sound_params_xml)
        _apply_params_block(dp_el, sp_el, is_overlay=True)
    elif active_clip is not None and active_clip.sound_params:
        for k, curve in active_clip.sound_params.items():
            hex_val = f"0x{curve.current_value & 0xFFFFFFFF:08X}"
            if k in _EQ_PARAM_MAP:
                _merge_equalizer(dp_el, {_EQ_PARAM_MAP[k]: hex_val})
            else:
                _set_flat_param(dp_el, k, hex_val)

    # Q2: Inject Deluge default envelope1 / LPF / volume ONLY when absent from both sources
    if dp_el.find("envelope1") is None:
        ET.SubElement(dp_el, "envelope1", dict(_DEFAULT_ENVELOPE1))
    if not _has_flat_param(dp_el, "lpfFrequency"):
        _set_flat_param(dp_el, "lpfFrequency", _DEFAULT_LPF_FREQUENCY)
    if not _has_flat_param(dp_el, "lpfResonance"):
        _set_flat_param(dp_el, "lpfResonance", _DEFAULT_LPF_RESONANCE)
    if not _has_flat_param(dp_el, "volume"):
        _set_flat_param(dp_el, "volume", _DEFAULT_VOLUME)
    if not _has_flat_param(dp_el, "pan"):
        _set_flat_param(dp_el, "pan", _DEFAULT_PAN)

    # Q6: Replace/attach active clip `<arpeggiator>`
    if active_clip is not None and active_clip.raw_arpeggiator_xml.strip():
        _remove_child_tags(sound_el, {"arpeggiator"})
        sound_el.append(ET.fromstring(active_clip.raw_arpeggiator_xml))

    return sound_el


def _reverb_settings_attrs(reverb: ReverbSpec | None) -> dict[str, str]:
    if reverb is None:
        return {
            "reverbModel": str(_DEFAULT_REVERB_MODEL),
            "reverbRoom": _fmt_vst_float(_DEFAULT_REVERB_ROOM),
            "reverbDamp": _fmt_vst_float(_DEFAULT_REVERB_DAMP),
            "reverbWidth": _fmt_vst_float(_DEFAULT_REVERB_WIDTH),
            "reverbHpf": _fmt_vst_float(_DEFAULT_REVERB_HPF),
            "reverbLpf": _fmt_vst_float(_DEFAULT_REVERB_LPF),
        }

    def _norm(raw: int) -> str:
        val = max(0.0, min(1.0, float(raw) / 2147483647.0))
        return _fmt_vst_float(val)

    model = max(0, min(2, int(reverb.model)))
    return {
        "reverbModel": str(model),
        "reverbRoom": _norm(reverb.room_size),
        "reverbDamp": _norm(reverb.dampening),
        "reverbWidth": _norm(reverb.width),
        "reverbHpf": _norm(reverb.hpf),
        "reverbLpf": _norm(reverb.lpf),
    }


def build_deluge_vst_state_xml(
    sound_output: SoundOutput,
    song: DelugeSong | None = None,
    active_clip: InstrumentClip | None = None,
    *,
    patch_name: str | None = None,
    mpe_enabled: bool = False,
) -> str:
    """Build UTF-8 `<delugeVstState>` XML for `DelugeSynth` `Comp` chunk state."""
    sound_el = normalize_sound_xml_for_vst(sound_output, song=song, active_clip=active_clip)
    effective_name = (
        patch_name
        if patch_name is not None
        else (sound_output.preset_name or sound_output.name or "Deluge Patch")
    )

    state_el = ET.Element(
        "delugeVstState",
        {
            "version": "1",
            "patchName": effective_name,
        },
    )
    vst_attrs: dict[str, str] = {
        "mpe": "1" if mpe_enabled else "0",
        "outputTrimDb": "0",
        "arpBypass": "0",
        **_reverb_settings_attrs(song.reverb if song is not None else None),
    }
    ET.SubElement(state_el, "vstSettings", vst_attrs)
    state_el.append(sound_el)

    ET.indent(state_el, space="  ")
    xml_body = ET.tostring(state_el, encoding="unicode")
    return f'<?xml version="1.0" encoding="UTF-8"?>\n{xml_body}\n'
