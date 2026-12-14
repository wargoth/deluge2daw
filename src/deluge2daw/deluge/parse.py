"""Deluge XML parser, duplicate-attribute sanitizer, unified tag/attribute accessor, and tempo math."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
import re
import xml.etree.ElementTree as ET

from deluge2daw.deluge.hex_unpack import (
    MAX_SEQUENCE_LENGTH,
    unpack_clip_instances,
    unpack_expression_curve,
    unpack_expression_data_element,
    unpack_note_row_element,
    unpack_param_curve,
)
from deluge2daw.deluge.ir import (
    ArpSpec,
    AudioClip,
    AudioOutput,
    ClipInstance,
    CompressorSpec,
    CvOutput,
    DelaySpec,
    DelugeSong,
    DrumSource,
    ExpressionData,
    GateDrum,
    InstrumentClip,
    KitOutput,
    LfoSpec,
    MidiDrum,
    MidiOutput,
    ModKnob,
    MpePoint,
    NoteRow,
    NoticeCollector,
    OscSpec,
    OutputTrack,
    ParamCurve,
    PatchCable,
    ReverbSpec,
    SampleDrum,
    SampleRange,
    SampleZone,
    ScaleSpec,
    Section,
    SessionClip,
    SidechainSpec,
    SoundOutput,
    StutterSpec,
    SynthDrum,
    UnisonSpec,
)

# Regex matching an XML opening tag with >= 2 attributes (handles multiline tags and single/double quotes).
_OPENING_TAG_RE = re.compile(
    r"<([A-Za-z_][A-Za-z0-9_.:-]*)((?:\s+[A-Za-z_][A-Za-z0-9_.:-]*\s*=\s*(?:\"[^\"]*\"|'[^']*')){2,}\s*)(/?)>",
    re.DOTALL,
)
_ATTR_TOKEN_RE = re.compile(
    r"(\s+)([A-Za-z_][A-Za-z0-9_.:-]*)(\s*=\s*)(\"[^\"]*\"|'[^']*')",
    re.DOTALL,
)

_LOOP_MODE_MAP: dict[str, str] = {
    "0": "cut",
    "1": "once",
    "2": "loop",
    "3": "stretch",
    "cut": "cut",
    "once": "once",
    "loop": "loop",
    "stretch": "stretch",
}

_POLYPHONY_MAP: dict[str, str] = {
    "0": "auto",
    "1": "poly",
    "2": "choke",
    "poly": "poly",
    "mono": "mono",
    "auto": "auto",
    "legato": "legato",
    "choke": "choke",
}


def sanitize_duplicate_attributes(
    xml_text: str,
    notices: NoticeCollector | None = None,
) -> str:
    """Remove duplicate attributes inside XML opening tags (first occurrence wins).

    Real community-firmware `c1.3.0` songs repeat attributes (`isPlaying`, `isSoloing`,
    `isArmedForRecording`, `length`, `colourOffset`, `section`) on `<audioClip>` opening tags,
    which causes Expat (`xml.etree.ElementTree`) to raise `ParseError: duplicate attribute`.
    """

    def _replace_opening_tag(match: re.Match[str]) -> str:
        tag_name = match.group(1)
        attr_block = match.group(2)
        self_close = match.group(3)

        seen: dict[str, str] = {}
        kept_parts: list[str] = []
        had_duplicate = False
        last_end = 0

        for attr_match in _ATTR_TOKEN_RE.finditer(attr_block):
            leading_ws, attr_name, eq_sep, quoted_val = attr_match.groups()
            unquoted_val = quoted_val[1:-1]
            last_end = attr_match.end()

            if attr_name not in seen:
                seen[attr_name] = unquoted_val
                kept_parts.append(attr_match.group(0))
            else:
                had_duplicate = True
                first_val = seen[attr_name]
                if notices is not None:
                    if first_val != unquoted_val:
                        notices.warn(
                            "DUPLICATE_ATTRIBUTE_MISMATCH",
                            (
                                f"Duplicate attribute {attr_name!r} on <{tag_name}> has conflicting "
                                f"values {first_val!r} vs {unquoted_val!r}; keeping first"
                            ),
                            context=tag_name,
                        )
                    else:
                        notices.info(
                            "DUPLICATE_ATTRIBUTE",
                            f"Removed duplicate attribute {attr_name!r}={unquoted_val!r} on <{tag_name}>",
                            context=tag_name,
                        )

        if not had_duplicate:
            return match.group(0)

        trailing_ws = attr_block[last_end:]
        return f"<{tag_name}{''.join(kept_parts)}{trailing_ws}{self_close}>"

    return _OPENING_TAG_RE.sub(_replace_opening_tag, xml_text)


def get_tag_or_attr(
    elem: ET.Element,
    key: str,
    default: str | None = None,
    aliases: tuple[str, ...] = (),
) -> str | None:
    """Unified Deluge XML accessor (`readTagOrAttributeValue*`).

    Checks both XML attributes (`<tag key="val">`) and child elements (`<tag><key>val</key></tag>`)
    for `key` and any legacy `aliases` in order.
    """
    for candidate in (key, *aliases):
        attr_val = elem.get(candidate)
        if attr_val is not None:
            return attr_val.strip()
        child = elem.find(candidate)
        if child is not None and child.text is not None:
            return child.text.strip()
    return default


def get_int(
    elem: ET.Element,
    key: str,
    default: int = 0,
    aliases: tuple[str, ...] = (),
) -> int:
    raw = get_tag_or_attr(elem, key, default=None, aliases=aliases)
    if raw is None or raw == "":
        return default
    try:
        return int(raw, 0)
    except ValueError:
        try:
            return int(float(raw))
        except ValueError:
            return default


def get_optional_int(
    elem: ET.Element,
    key: str,
    aliases: tuple[str, ...] = (),
) -> int | None:
    raw = get_tag_or_attr(elem, key, default=None, aliases=aliases)
    if raw is None or raw == "":
        return None
    try:
        return int(raw, 0)
    except ValueError:
        try:
            return int(float(raw))
        except ValueError:
            return None


def get_float(
    elem: ET.Element,
    key: str,
    default: float = 0.0,
    aliases: tuple[str, ...] = (),
) -> float:
    raw = get_tag_or_attr(elem, key, default=None, aliases=aliases)
    if raw is None or raw == "":
        return default
    try:
        return float(raw)
    except ValueError:
        return default


def get_bool(
    elem: ET.Element,
    key: str,
    default: bool = False,
    aliases: tuple[str, ...] = (),
) -> bool:
    raw = get_tag_or_attr(elem, key, default=None, aliases=aliases)
    if raw is None or raw == "":
        return default
    lowered = raw.lower()
    if lowered in ("1", "true", "yes"):
        return True
    if lowered in ("0", "false", "no"):
        return False
    try:
        return int(raw, 0) != 0
    except ValueError:
        return default


def calculate_bpm_and_ppq(
    time_per_timer_tick: int,
    timer_tick_fraction: int,
    input_tick_magnitude: int = 2,
) -> tuple[float, int]:
    """Port of `Song::calculateBPM` (model/song/song.h:451-465, song.cpp:1707-1722).

    `timerTickFraction` is written as signed `int32_t` in `Song::writeToFile` (`song.cpp:1220`),
    so values `>= 0x80000000` appear negative in XML and MUST be masked with `& 0xFFFFFFFF`.
    """
    time_per_timer_tick_big = ((time_per_timer_tick & 0xFFFFFFFF) << 32) | (
        timer_tick_fraction & 0xFFFFFFFF
    )
    ticks_float = time_per_timer_tick_big / float(1 << 32)
    if ticks_float <= 0.0:
        bpm = 120.0
    else:
        if input_tick_magnitude > 0:
            ticks_float *= float(1 << input_tick_magnitude)
        bpm = 110250.0 / ticks_float
        if input_tick_magnitude < 0:
            bpm *= float(1 << (-input_tick_magnitude))

    ppq = (
        (24 << input_tick_magnitude)
        if input_tick_magnitude >= 0
        else max(1, 24 >> (-input_tick_magnitude))
    )
    return bpm, ppq


def calculate_bpm(
    time_per_timer_tick: int,
    timer_tick_fraction: int,
    input_tick_magnitude: int = 2,
) -> float:
    """Return calculated BPM from Deluge timer tick attributes."""
    bpm, _ = calculate_bpm_and_ppq(time_per_timer_tick, timer_tick_fraction, input_tick_magnitude)
    return bpm


def format_preset_slot_name(slot: int, sub_slot: int = -1) -> str:
    """Format a pre-V4.0 numeric `presetSlot` + `presetSubSlot` into Deluge's internal string name.

    Ports `Instrument::readTagFromFile` (`model/instrument/instrument.cpp:94-110`) and
    `InstrumentClip::readFromFile` (`model/clip/instrument_clip.cpp:2507-2523`).
    """
    name = f"{slot:03d}"
    if 0 <= sub_slot < 26:
        name += chr(ord("A") + sub_slot)
    return name


def _parse_zone(elem: ET.Element | None) -> SampleZone:
    if elem is None:
        return SampleZone()
    return SampleZone(
        start_sample_pos=get_int(elem, "startSamplePos", 0),
        end_sample_pos=get_int(elem, "endSamplePos", 0),
        start_loop_pos=get_int(elem, "startLoopPos", 0),
        end_loop_pos=get_int(elem, "endLoopPos", 0),
    )


def _parse_sample_range(elem: ET.Element) -> SampleRange:
    return SampleRange(
        range_top_note=get_optional_int(elem, "rangeTopNote"),
        file_name=get_tag_or_attr(elem, "fileName", "") or "",
        transpose=get_int(elem, "transpose", 0),
        cents=get_int(elem, "cents", 0),
        zone=_parse_zone(elem.find("zone")),
    )


def _parse_osc(elem: ET.Element | None, index: int, default_type: str = "saw") -> OscSpec:
    if elem is None:
        return OscSpec(index=index, osc_type=default_type)
    osc_type = get_tag_or_attr(elem, "type", default_type) or default_type
    raw_loop_mode = (get_tag_or_attr(elem, "loopMode", "cut") or "cut").lower()
    loop_mode = _LOOP_MODE_MAP.get(raw_loop_mode, raw_loop_mode)

    sample_ranges: list[SampleRange] = []
    for container_tag in ("sampleRanges", "wavetableRanges"):
        sr_container = elem.find(container_tag)
        if sr_container is not None:
            for child in sr_container:
                if child.tag in ("sampleRange", "wavetableRange"):
                    sample_ranges.append(_parse_sample_range(child))

    zone = _parse_zone(elem.find("zone"))
    file_name = get_tag_or_attr(elem, "fileName", "") or ""
    if not file_name and sample_ranges:
        file_name = sample_ranges[0].file_name
        if zone == SampleZone():
            zone = sample_ranges[0].zone

    return OscSpec(
        index=index,
        osc_type=osc_type,
        transpose=get_int(elem, "transpose", 0),
        cents=get_int(elem, "cents", 0),
        retrig_phase=get_int(elem, "retrigPhase", -1),
        oscillator_sync=get_bool(elem, "oscillatorSync", False),
        loop_mode=loop_mode,
        reversed=get_bool(elem, "reversed", False),
        time_stretch_enable=get_bool(elem, "timeStretchEnable", False),
        time_stretch_amount=get_int(elem, "timeStretchAmount", 0),
        linear_interpolation=get_bool(elem, "linearInterpolation", False),
        file_name=file_name,
        zone=zone,
        sample_ranges=tuple(sample_ranges),
    )


def _parse_lfo(elem: ET.Element | None, index: int) -> LfoSpec | None:
    if elem is None:
        return None
    return LfoSpec(
        index=index,
        lfo_type=get_tag_or_attr(elem, "type", "triangle") or "triangle",
        sync_level=get_int(elem, "syncLevel", 0),
        sync_type=get_int(elem, "syncType", 0),
    )


def _parse_unison(elem: ET.Element | None) -> UnisonSpec | None:
    if elem is None:
        return None
    return UnisonSpec(
        num=get_int(elem, "num", 1),
        detune=get_int(elem, "detune", 8),
        spread=get_int(elem, "spread", 0),
    )


def _parse_delay(elem: ET.Element | None) -> DelaySpec | None:
    if elem is None:
        return None
    # Distinguish static `<delay pingPong="..." syncLevel="...">` from param `<delay rate="..." feedback="...">`
    if (
        get_tag_or_attr(elem, "pingPong") is None
        and get_tag_or_attr(elem, "analog") is None
        and get_tag_or_attr(elem, "syncLevel") is None
    ):
        return None
    return DelaySpec(
        ping_pong=get_bool(elem, "pingPong", True),
        analog=get_bool(elem, "analog", False),
        sync_level=get_int(elem, "syncLevel", 7),
        sync_type=get_int(elem, "syncType", 0),
    )


def _parse_sidechain(elem: ET.Element | None) -> SidechainSpec | None:
    if elem is None:
        return None
    return SidechainSpec(
        attack=get_int(elem, "attack", 327244),
        release=get_int(elem, "release", 936),
        sync_level=get_int(elem, "syncLevel", 6),
        sync_type=get_int(elem, "syncType", 0),
        volume=get_int(elem, "volume", 0),
        shape=get_int(elem, "shape", 0),
    )


def _parse_compressor(elem: ET.Element | None) -> CompressorSpec | None:
    if elem is None:
        return None
    return CompressorSpec(
        attack=get_int(elem, "attack", 0),
        release=get_int(elem, "release", 0),
        thresh=get_int(elem, "thresh", 0, aliases=("threshold",)),
        ratio=get_int(elem, "ratio", 0),
        comp_hpf=get_int(elem, "compHPF", 0),
        comp_blend=get_int(elem, "compBlend", 2147483647),
    )


def _parse_stutter(elem: ET.Element | None) -> StutterSpec | None:
    if elem is None:
        return None
    return StutterSpec(
        quantized=get_bool(elem, "quantized", True),
        reversed=get_bool(elem, "reverse", False, aliases=("reversed",)),
        ping_pong=get_bool(elem, "pingPong", False),
    )


def _find_first(elem: ET.Element, *tags: str) -> ET.Element | None:
    for tag in tags:
        found = elem.find(tag)
        if found is not None:
            return found
    return None


def _parse_reverb(elem: ET.Element | None) -> ReverbSpec | None:
    if elem is None:
        return None
    sc_elem = _find_first(elem, "compressor", "sidechain")
    return ReverbSpec(
        room_size=get_int(elem, "roomSize", 1288489856),
        dampening=get_int(elem, "dampening", 1546188288),
        width=get_int(elem, "width", 2147483647),
        hpf=get_int(elem, "hpf", 0),
        lpf=get_int(elem, "lpf", 2147483647),
        pan=get_int(elem, "pan", 0),
        model=get_int(elem, "model", 1),
        sidechain=_parse_sidechain(sc_elem),
    )


def _parse_arpeggiator(elem: ET.Element | None) -> ArpSpec | None:
    if elem is None:
        return None
    raw_attrs: dict[str, str] = {}
    for k, v in elem.attrib.items():
        raw_attrs[k] = v.strip()
    for child in elem:
        if child.tag not in raw_attrs and child.text is not None:
            raw_attrs[child.tag] = child.text.strip()

    return ArpSpec(
        mode=get_tag_or_attr(elem, "mode", "off") or "off",
        sync_level=get_int(elem, "syncLevel", 7),
        sync_type=get_int(elem, "syncType", 0),
        num_octaves=get_int(elem, "numOctaves", 2, aliases=("octaves",)),
        arp_mode=get_tag_or_attr(elem, "arpMode", "off") or "off",
        note_mode=get_tag_or_attr(elem, "noteMode", "up") or "up",
        octave_mode=get_tag_or_attr(elem, "octaveMode", "up") or "up",
        chord_type=get_int(elem, "chordType", 0),
        step_repeat=get_int(elem, "stepRepeat", 1),
        kit_arp=get_bool(elem, "kitArp", False),
        mpe_velocity=get_tag_or_attr(elem, "mpeVelocity", "off") or "off",
        raw_attrs=raw_attrs,
    )


def _parse_mod_knobs(container: ET.Element | None) -> tuple[ModKnob, ...]:
    if container is None:
        return ()
    knobs: list[ModKnob] = []
    for child in container:
        if child.tag != "modKnob":
            continue
        knobs.append(
            ModKnob(
                controls_param=get_tag_or_attr(child, "controlsParam", "") or "",
                patch_amount_from_source=get_tag_or_attr(child, "patchAmountFromSource", None),
                patch_amount_from_second_source=get_tag_or_attr(child, "patchAmountFromSecondSource", None),
                cc=get_optional_int(child, "cc"),
                channel=get_optional_int(child, "channel"),
            )
        )
    return tuple(knobs)


def _parse_patch_cables(container: ET.Element | None) -> tuple[PatchCable, ...]:
    if container is None:
        return ()
    cables: list[PatchCable] = []
    for child in container:
        if child.tag != "patchCable":
            continue
        source = get_tag_or_attr(child, "source", "") or ""
        destination = get_tag_or_attr(child, "destination", "") or ""
        raw_amount = get_tag_or_attr(child, "amount", "0x00000000") or "0x00000000"
        amount_curve = unpack_param_curve(f"patchCable:{source}->{destination}", raw_amount)
        cables.append(
            PatchCable(
                source=source,
                destination=destination,
                amount=amount_curve.current_value,
                amount_curve=amount_curve,
                polarity=get_tag_or_attr(child, "polarity", "") or "",
                range_adjustable=get_tag_or_attr(child, "rangeAdjustable", "") or "",
            )
        )
    return tuple(cables)


_NESTED_PARAM_PREFIXES: dict[str, dict[str, str]] = {
    "delay": {"rate": "delayRate", "feedback": "delayFeedback"},
    "lpf": {"frequency": "lpfFrequency", "resonance": "lpfResonance", "morph": "lpfMorph"},
    "hpf": {"frequency": "hpfFrequency", "resonance": "hpfResonance", "morph": "hpfMorph"},
    "equalizer": {
        "bass": "bass",
        "treble": "treble",
        "bassFrequency": "bassFrequency",
        "trebleFrequency": "trebleFrequency",
        "bassFreq": "bassFrequency",
        "trebleFreq": "trebleFrequency",
    },
    "eq": {
        "bass": "bass",
        "treble": "treble",
        "bassFrequency": "bassFrequency",
        "trebleFrequency": "trebleFrequency",
        "bassFreq": "bassFrequency",
        "trebleFreq": "trebleFrequency",
    },
    "envelope1": {
        "attack": "env1Attack",
        "decay": "env1Decay",
        "sustain": "env1Sustain",
        "release": "env1Release",
    },
    "envelope2": {
        "attack": "env2Attack",
        "decay": "env2Decay",
        "sustain": "env2Sustain",
        "release": "env2Release",
    },
    "envelope3": {
        "attack": "env3Attack",
        "decay": "env3Decay",
        "sustain": "env3Sustain",
        "release": "env3Release",
    },
    "envelope4": {
        "attack": "env4Attack",
        "decay": "env4Decay",
        "sustain": "env4Sustain",
        "release": "env4Release",
    },
}


def _parse_params_block(
    elem: ET.Element | None,
    max_pos_ticks: int = MAX_SEQUENCE_LENGTH,
) -> tuple[dict[str, ParamCurve], tuple[PatchCable, ...]]:
    """Parse a `<soundParams>`, `<kitParams>`, `<defaultParams>`, `<params>`, or `<songParams>` element."""
    if elem is None:
        return {}, ()

    params: dict[str, ParamCurve] = {}
    patch_cables: tuple[PatchCable, ...] = ()

    _direct_aliases = {"bassFreq": "bassFrequency", "trebleFreq": "trebleFrequency"}
    for k, v in elem.attrib.items():
        canon_k = _direct_aliases.get(k, k)
        params[canon_k] = unpack_param_curve(canon_k, v, max_pos_ticks=max_pos_ticks)

    for child in elem:
        tag = child.tag
        if tag == "patchCables":
            patch_cables = _parse_patch_cables(child)
            continue
        if tag in _NESTED_PARAM_PREFIXES:
            sub_map = _NESTED_PARAM_PREFIXES[tag]
            for sub_key, canonical_name in sub_map.items():
                raw_sub = get_tag_or_attr(child, sub_key)
                if raw_sub is not None and canonical_name not in params:
                    params[canonical_name] = unpack_param_curve(
                        canonical_name, raw_sub, max_pos_ticks=max_pos_ticks
                    )
            continue
        if child.text is not None and child.text.strip():
            canon_tag = _direct_aliases.get(tag, tag)
            params[canon_tag] = unpack_param_curve(
                canon_tag, child.text.strip(), max_pos_ticks=max_pos_ticks
            )

    return params, patch_cables


def _normalize_polyphonic(raw: str | None, default: str = "poly") -> str:
    if raw is None or raw == "":
        return default
    return _POLYPHONY_MAP.get(raw.lower(), "poly")


def _parse_drum_source(elem: ET.Element, drum_index: int) -> DrumSource:
    tag = elem.tag
    if tag == "midiOutput":
        channel = get_int(elem, "channel", 0)
        note = get_int(elem, "note", 60, aliases=("noteForDrum",))
        name = get_tag_or_attr(elem, "name", f"MIDI {channel + 1}:{note}") or f"MIDI {channel + 1}:{note}"
        return MidiDrum(
            drum_index=drum_index,
            name=name,
            channel=channel,
            note=note,
            arpeggiator=_parse_arpeggiator(elem.find("arpeggiator")),
        )
    if tag == "gateOutput":
        channel = get_int(elem, "channel", 0)
        name = get_tag_or_attr(elem, "name", f"GATE {channel + 1}") or f"GATE {channel + 1}"
        return GateDrum(
            drum_index=drum_index,
            name=name,
            channel=channel,
            arpeggiator=_parse_arpeggiator(elem.find("arpeggiator")),
        )

    # `<sound>` (SoundDrum)
    name = get_tag_or_attr(elem, "name", f"Drum {drum_index}") or f"Drum {drum_index}"
    polyphonic = _normalize_polyphonic(get_tag_or_attr(elem, "polyphonic"), default="poly")
    choke = polyphonic == "choke"
    mode = get_tag_or_attr(elem, "mode", "subtractive") or "subtractive"
    lpf_mode = get_tag_or_attr(elem, "lpfMode", "24dB") or "24dB"
    hpf_mode = get_tag_or_attr(elem, "hpfMode", "HPLadder") or "HPLadder"
    mod_fx_type = get_tag_or_attr(elem, "modFXType", "none") or "none"
    filter_route = get_tag_or_attr(elem, "filterRoute", "H2L") or "H2L"
    clipping_amount = get_int(elem, "clippingAmount", 0)
    delay = _parse_delay(elem.find("delay"))
    sidechain = _parse_sidechain(_find_first(elem, "sidechain", "compressor"))
    audio_comp = _parse_compressor(elem.find("audioCompressor"))
    if audio_comp is None:
        comp_elem = elem.find("compressor")
        if comp_elem is not None and (
            get_tag_or_attr(comp_elem, "thresh", aliases=("threshold",)) is not None
            or get_tag_or_attr(comp_elem, "ratio") is not None
        ):
            audio_comp = _parse_compressor(comp_elem)
    stutter = _parse_stutter(elem.find("stutter"))
    sidechain_send = get_int(elem, "sideChainSend", 0, aliases=("sidechainSend",))
    transpose = get_int(elem, "transpose", 0)
    cents = get_int(elem, "cents", 0)

    osc1 = _parse_osc(elem.find("osc1"), index=1, default_type="sample")
    osc2 = _parse_osc(elem.find("osc2"), index=2, default_type="none")
    default_params, cables = _parse_params_block(elem.find("defaultParams"))
    if not cables and elem.find("patchCables") is not None:
        cables = _parse_patch_cables(elem.find("patchCables"))
    arp = _parse_arpeggiator(elem.find("arpeggiator"))
    mod_knobs = _parse_mod_knobs(elem.find("modKnobs"))

    is_sample = osc1.osc_type == "sample" and bool(osc1.file_name or osc1.sample_ranges)
    if not is_sample and osc2.osc_type == "sample" and bool(osc2.file_name or osc2.sample_ranges):
        is_sample = True
        sample_osc = osc2
    else:
        sample_osc = osc1

    if is_sample:
        return SampleDrum(
            drum_index=drum_index,
            name=name,
            polyphonic=polyphonic,
            choke=choke,
            default_params=default_params,
            active_params=dict(default_params),
            arpeggiator=arp,
            mod_knobs=mod_knobs,
            patch_cables=cables,
            file_name=sample_osc.file_name,
            loop_mode=sample_osc.loop_mode,
            reversed=sample_osc.reversed,
            time_stretch_enable=sample_osc.time_stretch_enable,
            time_stretch_amount=sample_osc.time_stretch_amount,
            linear_interpolation=sample_osc.linear_interpolation,
            transpose=sample_osc.transpose if sample_osc.transpose != 0 else transpose,
            cents=sample_osc.cents if sample_osc.cents != 0 else cents,
            zone=sample_osc.zone,
            sample_ranges=sample_osc.sample_ranges,
            osc1=osc1,
            osc2=osc2,
            sidechain_send=sidechain_send,
            mode=mode,
            lpf_mode=lpf_mode,
            hpf_mode=hpf_mode,
            mod_fx_type=mod_fx_type,
            filter_route=filter_route,
            clipping_amount=clipping_amount,
            delay=delay,
            sidechain=sidechain,
            audio_compressor=audio_comp,
            stutter=stutter,
        )

    return SynthDrum(
        drum_index=drum_index,
        name=name,
        polyphonic=polyphonic,
        choke=choke,
        default_params=default_params,
        active_params=dict(default_params),
        arpeggiator=arp,
        mod_knobs=mod_knobs,
        patch_cables=cables,
        mode=mode,
        transpose=transpose,
        cents=cents,
        sidechain_send=sidechain_send,
        osc1=osc1,
        osc2=osc2,
        lfo1=_parse_lfo(elem.find("lfo1"), 1),
        lfo2=_parse_lfo(elem.find("lfo2"), 2),
        unison=_parse_unison(elem.find("unison")),
        lpf_mode=lpf_mode,
        hpf_mode=hpf_mode,
        mod_fx_type=mod_fx_type,
        filter_route=filter_route,
        clipping_amount=clipping_amount,
        delay=delay,
        sidechain=sidechain,
        audio_compressor=audio_comp,
        stutter=stutter,
    )


def _parse_output_element(elem: ET.Element, output_index: int) -> OutputTrack | None:
    tag = elem.tag
    colour = get_int(elem, "colour", 0)
    is_muted = get_bool(elem, "isMutedInArrangement", False)
    is_soloing = get_bool(elem, "isSoloingInArrangement", False)
    is_armed = get_bool(elem, "isArmedForRecording", False)
    raw_instances = get_tag_or_attr(elem, "clipInstances", "", aliases=("trackInstances",)) or ""
    clip_instances = unpack_clip_instances(raw_instances, output_index=output_index)

    lpf_mode = get_tag_or_attr(elem, "lpfMode", "24dB") or "24dB"
    hpf_mode = get_tag_or_attr(elem, "hpfMode", "HPLadder") or "HPLadder"
    mod_fx_type = get_tag_or_attr(elem, "modFXType", "none") or "none"
    filter_route = get_tag_or_attr(elem, "filterRoute", "H2L") or "H2L"
    clipping_amount = get_int(elem, "clippingAmount", 0)
    delay = _parse_delay(elem.find("delay"))
    sidechain = _parse_sidechain(_find_first(elem, "sidechain", "compressor"))
    audio_comp = _parse_compressor(elem.find("audioCompressor"))
    if audio_comp is None:
        comp_elem = elem.find("compressor")
        if comp_elem is not None and (
            get_tag_or_attr(comp_elem, "thresh", aliases=("threshold",)) is not None
            or get_tag_or_attr(comp_elem, "ratio") is not None
        ):
            audio_comp = _parse_compressor(comp_elem)
    stutter = _parse_stutter(elem.find("stutter"))
    sidechain_send = get_int(elem, "sideChainSend", 0, aliases=("sidechainSend",))
    default_params, patch_cables = _parse_params_block(elem.find("defaultParams"))
    if not patch_cables and elem.find("patchCables") is not None:
        patch_cables = _parse_patch_cables(elem.find("patchCables"))
    default_arp = _parse_arpeggiator(elem.find("arpeggiator"))
    mod_knobs = _parse_mod_knobs(elem.find("modKnobs"))

    if tag in ("sound", "synth"):
        preset_name = get_tag_or_attr(elem, "presetName", "") or ""
        preset_slot = get_optional_int(elem, "presetSlot")
        preset_sub_slot = get_int(elem, "presetSubSlot", -1)
        if not preset_name and preset_slot is not None:
            preset_name = format_preset_slot_name(preset_slot, preset_sub_slot)
        preset_folder = get_tag_or_attr(elem, "presetFolder", "SYNTHS") or "SYNTHS"
        display_name = preset_name or f"Synth {output_index}"

        return SoundOutput(
            output_index=output_index,
            name=display_name,
            colour=colour,
            is_muted_in_arrangement=is_muted,
            is_soloing_in_arrangement=is_soloing,
            is_armed_for_recording=is_armed,
            clip_instances=clip_instances,
            default_params=default_params,
            active_params=dict(default_params),
            arpeggiator=default_arp,
            default_arpeggiator=default_arp,
            mod_knobs=mod_knobs,
            patch_cables=patch_cables,
            lpf_mode=lpf_mode,
            hpf_mode=hpf_mode,
            mod_fx_type=mod_fx_type,
            filter_route=filter_route,
            clipping_amount=clipping_amount,
            delay=delay,
            sidechain=sidechain,
            audio_compressor=audio_comp,
            stutter=stutter,
            preset_name=preset_name,
            preset_folder=preset_folder,
            preset_slot=preset_slot,
            preset_sub_slot=preset_sub_slot,
            polyphonic=_normalize_polyphonic(get_tag_or_attr(elem, "polyphonic"), default="poly"),
            voice_priority=get_int(elem, "voicePriority", 1),
            mode=get_tag_or_attr(elem, "mode", "subtractive") or "subtractive",
            transpose=get_int(elem, "transpose", 0),
            cents=get_int(elem, "cents", 0),
            sidechain_send=sidechain_send,
            max_voices=get_int(elem, "maxVoices", 8),
            osc1=_parse_osc(elem.find("osc1"), index=1, default_type="saw"),
            osc2=_parse_osc(elem.find("osc2"), index=2, default_type="none"),
            lfo1=_parse_lfo(elem.find("lfo1"), 1),
            lfo2=_parse_lfo(elem.find("lfo2"), 2),
            lfo3=_parse_lfo(elem.find("lfo3"), 3),
            lfo4=_parse_lfo(elem.find("lfo4"), 4),
            unison=_parse_unison(elem.find("unison")),
            raw_sound_xml=ET.tostring(elem, encoding="unicode"),
        )

    if tag == "kit":
        preset_name = get_tag_or_attr(elem, "presetName", "") or ""
        preset_slot = get_optional_int(elem, "presetSlot")
        preset_sub_slot = get_int(elem, "presetSubSlot", -1)
        if not preset_name and preset_slot is not None:
            preset_name = format_preset_slot_name(preset_slot, preset_sub_slot)
        preset_folder = get_tag_or_attr(elem, "presetFolder", "KITS") or "KITS"
        display_name = preset_name or f"Kit {output_index}"

        drums: list[DrumSource] = []
        sources_elem = elem.find("soundSources")
        if sources_elem is not None:
            for child in sources_elem:
                if child.tag in ("sound", "midiOutput", "gateOutput"):
                    drums.append(_parse_drum_source(child, drum_index=len(drums)))

        return KitOutput(
            output_index=output_index,
            name=display_name,
            colour=colour,
            is_muted_in_arrangement=is_muted,
            is_soloing_in_arrangement=is_soloing,
            is_armed_for_recording=is_armed,
            clip_instances=clip_instances,
            default_params=default_params,
            active_params=dict(default_params),
            arpeggiator=default_arp,
            default_arpeggiator=default_arp,
            mod_knobs=mod_knobs,
            patch_cables=patch_cables,
            lpf_mode=lpf_mode,
            hpf_mode=hpf_mode,
            mod_fx_type=mod_fx_type,
            filter_route=filter_route,
            clipping_amount=clipping_amount,
            sidechain_send=sidechain_send,
            delay=delay,
            sidechain=sidechain,
            audio_compressor=audio_comp,
            stutter=stutter,
            preset_name=preset_name,
            preset_folder=preset_folder,
            preset_slot=preset_slot,
            preset_sub_slot=preset_sub_slot,
            drums=tuple(drums),
            selected_drum_index=get_optional_int(elem, "selectedDrumIndex"),
        )

    if tag == "audioTrack":
        name = get_tag_or_attr(elem, "name", f"Audio {output_index}") or f"Audio {output_index}"
        return AudioOutput(
            output_index=output_index,
            name=name,
            colour=colour,
            is_muted_in_arrangement=is_muted,
            is_soloing_in_arrangement=is_soloing,
            is_armed_for_recording=is_armed,
            clip_instances=clip_instances,
            default_params=default_params,
            active_params=dict(default_params),
            lpf_mode=lpf_mode,
            hpf_mode=hpf_mode,
            mod_fx_type=mod_fx_type,
            filter_route=filter_route,
            clipping_amount=clipping_amount,
            sidechain_send=sidechain_send,
            delay=delay,
            sidechain=sidechain,
            audio_compressor=audio_comp,
            stutter=stutter,
            mode=get_tag_or_attr(elem, "mode", "Sampler") or "Sampler",
            input_channel=get_tag_or_attr(elem, "inputChannel", "left") or "left",
            output_recording_index=get_int(elem, "outputRecordingIndex", 0),
        )

    if tag in ("midi", "midiChannel", "mpeZone"):
        raw_ch = get_tag_or_attr(elem, "channel", None, aliases=("zone", "internalDest"))
        mpe_zone: str | None = None
        if raw_ch is not None and raw_ch.lower() in ("lower", "upper"):
            mpe_zone = raw_ch.lower()
            channel = 16 if mpe_zone == "lower" else 17
        else:
            channel = get_int(elem, "channel", 0, aliases=("zone", "internalDest"))
        suffix = get_int(elem, "suffix", -1, aliases=("presetSubSlot",))
        suffix_label = chr(ord("A") + suffix) if 0 <= suffix < 26 else ""
        if mpe_zone:
            name = f"MPE {mpe_zone.capitalize()}"
        else:
            name = f"MIDI Ch {channel + 1}{suffix_label}"
        return MidiOutput(
            output_index=output_index,
            name=name,
            colour=colour,
            is_muted_in_arrangement=is_muted,
            is_soloing_in_arrangement=is_soloing,
            is_armed_for_recording=is_armed,
            clip_instances=clip_instances,
            channel=channel,
            suffix=suffix,
            mpe_zone=mpe_zone,
        )

    if tag == "cvChannel":
        channel = get_int(elem, "channel", 0, aliases=("presetSlot",))
        return CvOutput(
            output_index=output_index,
            name=f"CV {channel + 1}",
            colour=colour,
            is_muted_in_arrangement=is_muted,
            is_soloing_in_arrangement=is_soloing,
            is_armed_for_recording=is_armed,
            clip_instances=clip_instances,
            channel=channel,
        )

    return None


def _parse_clip_expression_data(
    elem: ET.Element,
    monophonic: bool,
    max_pos_ticks: int,
) -> ExpressionData | None:
    expr_elem = elem.find("expressionData")
    if expr_elem is not None:
        return unpack_expression_data_element(expr_elem, monophonic=monophonic, max_pos_ticks=max_pos_ticks)

    # Pre-V3.2 direct expression tags on clip (`pitchBend`, `yExpression`, `channelPressure`)
    pb_raw = get_tag_or_attr(elem, "pitchBend")
    y_raw = get_tag_or_attr(elem, "yExpression")
    pr_raw = get_tag_or_attr(elem, "channelPressure", aliases=("pressure",))
    if pb_raw is None and y_raw is None and pr_raw is None:
        return None

    pb_curve: ParamCurve | None = None
    pb_pts: tuple[MpePoint, ...] = ()
    if pb_raw is not None:
        pb_curve, pb_pts = unpack_expression_curve(
            "pitchBend", pb_raw, monophonic=False, max_pos_ticks=max_pos_ticks
        )
    y_curve: ParamCurve | None = None
    y_pts: tuple[MpePoint, ...] = ()
    if y_raw is not None:
        y_curve, y_pts = unpack_expression_curve(
            "yExpression", y_raw, monophonic=monophonic, max_pos_ticks=max_pos_ticks
        )
    pr_curve: ParamCurve | None = None
    pr_pts: tuple[MpePoint, ...] = ()
    if pr_raw is not None:
        pr_curve, pr_pts = unpack_expression_curve(
            "pressure", pr_raw, monophonic=True, max_pos_ticks=max_pos_ticks
        )

    return ExpressionData(
        pitch_bend=pb_curve,
        y_expression=y_curve,
        pressure=pr_curve,
        pitch_bend_points=pb_pts,
        y_expression_points=y_pts,
        pressure_points=pr_pts,
    )


def _parse_note_row(
    row_elem: ET.Element,
    row_index: int,
    for_kit: bool,
    clip_length_ticks: int,
) -> NoteRow:
    y = None if for_kit else get_optional_int(row_elem, "y")
    raw_drum_index = get_optional_int(row_elem, "drumIndex") if for_kit else None
    muted = get_bool(row_elem, "muted", False)
    colour_offset = get_int(row_elem, "colourOffset", 0)
    indep_len = get_optional_int(row_elem, "length")
    if indep_len is not None and indep_len <= 0:
        indep_len = None
    seq_dir = (get_tag_or_attr(row_elem, "sequenceDirection", "obey_parent") or "obey_parent").lower()
    if seq_dir == "none":
        seq_dir = "obey_parent"

    encoding_used, notes = unpack_note_row_element(row_elem)
    effective_len = indep_len if indep_len is not None else clip_length_ticks
    sound_params, patch_cables = _parse_params_block(
        row_elem.find("soundParams"), max_pos_ticks=effective_len
    )
    expr_data = _parse_clip_expression_data(
        row_elem, monophonic=False, max_pos_ticks=effective_len
    )
    bend_range = get_optional_int(row_elem, "bendRange")

    return NoteRow(
        row_index=row_index,
        y=y,
        drum_index=raw_drum_index,
        raw_drum_index=raw_drum_index,
        muted=muted,
        colour_offset=colour_offset,
        length_ticks=indep_len,
        sequence_direction=seq_dir,
        encoding_used=encoding_used,
        notes=notes,
        sound_params=sound_params,
        patch_cables=patch_cables,
        expression_data=expr_data,
        bend_range=bend_range,
    )


def _parse_clip_element(
    elem: ET.Element,
    clip_index: int,
    is_arrangement_only: bool,
    outputs: list[OutputTrack],
) -> SessionClip | None:
    length_ticks = max(1, get_int(elem, "length", 384))
    section = 255 if is_arrangement_only else get_int(elem, "section", 0)
    is_playing = get_bool(elem, "isPlaying", False)
    is_soloing = get_bool(elem, "isSoloing", False)
    is_armed = get_bool(elem, "isArmedForRecording", False)
    colour_offset = get_int(elem, "colourOffset", 0)
    seq_dir = (get_tag_or_attr(elem, "sequenceDirection", "forward") or "forward").lower()
    launch_style = (get_tag_or_attr(elem, "launchStyle", "default") or "default").lower()
    clip_name = get_tag_or_attr(elem, "clipName", "") or ""

    if elem.tag == "audioClip":
        track_name = get_tag_or_attr(elem, "trackName", "") or ""
        params, _ = _parse_params_block(elem.find("params"), max_pos_ticks=length_ticks)
        return AudioClip(
            clip_index=clip_index,
            is_arrangement_only=is_arrangement_only,
            name=clip_name or track_name,
            output_name=track_name,
            length_ticks=length_ticks,
            section=section,
            is_playing=is_playing,
            is_soloing=is_soloing,
            is_armed_for_recording=is_armed,
            colour_offset=colour_offset,
            sequence_direction=seq_dir,
            launch_style=launch_style,
            params=params,
            track_name=track_name,
            file_path=get_tag_or_attr(elem, "filePath", "") or "",
            start_sample_pos=get_int(elem, "startSamplePos", 0),
            end_sample_pos=get_int(elem, "endSamplePos", 0),
            pitch_speed_independent=get_bool(elem, "pitchSpeedIndependent", False),
            linear_interpolation=get_bool(elem, "linearInterpolation", False),
            reversed=get_bool(elem, "reversed", False),
            attack=get_int(elem, "attack", -2147483648),
            priority=get_int(elem, "priority", 1),
            transpose=get_int(elem, "transpose", 0),
            cents=get_int(elem, "cents", 0),
            overdubs_should_clone_audio_track=get_bool(elem, "overdubsShouldCloneAudioTrack", False),
            overdubs=get_bool(elem, "overdubs", False)
            or get_bool(elem, "overdubsShouldCloneAudioTrack", False),
            play_start_ticks=max(0, get_int(elem, "playStart", get_int(elem, "startOffset", 0))),
        )

    if elem.tag not in ("instrumentClip", "track"):
        return None

    # Pre-V2.0 embedded `<sound>`/`<synth>`/`<kit>` inside the clip
    embedded_output_idx: int | None = None
    for emb_tag in ("sound", "synth", "kit"):
        emb_elem = elem.find(emb_tag)
        if emb_elem is not None:
            parsed_out = _parse_output_element(emb_elem, output_index=len(outputs))
            if parsed_out is not None:
                embedded_output_idx = len(outputs)
                outputs.append(parsed_out)
            break

    preset_name = get_tag_or_attr(elem, "instrumentPresetName", "") or ""
    preset_slot = get_optional_int(elem, "instrumentPresetSlot")
    preset_sub_slot = get_int(elem, "instrumentPresetSubSlot", -1)
    if not preset_name and preset_slot is not None:
        preset_name = format_preset_slot_name(preset_slot, preset_sub_slot)

    raw_midi_ch = get_tag_or_attr(elem, "midiChannel", None)
    midi_channel: int | None = None
    if raw_midi_ch is not None and raw_midi_ch != "":
        if raw_midi_ch.lower() == "lower":
            midi_channel = 16
        elif raw_midi_ch.lower() == "upper":
            midi_channel = 17
        else:
            midi_channel = get_optional_int(elem, "midiChannel")
    midi_suffix = get_int(elem, "midiChannelSuffix", -1)
    cv_channel = get_optional_int(elem, "cvChannel")

    sound_params_elem = elem.find("soundParams")
    kit_params_elem = elem.find("kitParams")
    sound_params, sound_cables = _parse_params_block(sound_params_elem, max_pos_ticks=length_ticks)
    kit_params, kit_cables = _parse_params_block(kit_params_elem, max_pos_ticks=length_ticks)
    patch_cables = sound_cables or kit_cables

    note_rows_container = elem.find("noteRows")
    has_drum_index_row = False
    if note_rows_container is not None:
        for nr in note_rows_container:
            if nr.tag == "noteRow" and get_optional_int(nr, "drumIndex") is not None:
                has_drum_index_row = True
                break

    raw_folder = get_tag_or_attr(elem, "instrumentPresetFolder", None)
    if midi_channel is not None or elem.find("midiParams") is not None:
        target_type = "midi"
    elif cv_channel is not None:
        target_type = "cv"
    elif kit_params_elem is not None or has_drum_index_row or (raw_folder and raw_folder.upper() == "KITS"):
        target_type = "kit"
    else:
        target_type = "sound"

    default_folder = "KITS" if target_type == "kit" else ("SYNTHS" if target_type == "sound" else "")
    preset_folder = (raw_folder if raw_folder is not None else default_folder) or default_folder

    for_kit = target_type == "kit"
    note_rows: list[NoteRow] = []
    if note_rows_container is not None:
        for nr in note_rows_container:
            if nr.tag == "noteRow":
                note_rows.append(
                    _parse_note_row(
                        nr,
                        row_index=len(note_rows),
                        for_kit=for_kit,
                        clip_length_ticks=length_ticks,
                    )
                )

    expr_data = _parse_clip_expression_data(elem, monophonic=True, max_pos_ticks=length_ticks)
    arp_elem = elem.find("arpeggiator")
    arp = _parse_arpeggiator(arp_elem)
    raw_sound_params_xml = (
        ET.tostring(sound_params_elem, encoding="unicode") if sound_params_elem is not None else ""
    )
    raw_arpeggiator_xml = ET.tostring(arp_elem, encoding="unicode") if arp_elem is not None else ""
    merged_params = dict(sound_params) if sound_params else dict(kit_params)

    return InstrumentClip(
        clip_index=clip_index,
        is_arrangement_only=is_arrangement_only,
        name=clip_name or preset_name,
        output_index=embedded_output_idx,
        output_name=preset_name,
        length_ticks=length_ticks,
        section=section,
        is_playing=is_playing,
        is_soloing=is_soloing,
        is_armed_for_recording=is_armed,
        colour_offset=colour_offset,
        sequence_direction=seq_dir,
        launch_style=launch_style,
        params=merged_params,
        instrument_preset_name=preset_name,
        instrument_preset_folder=preset_folder,
        instrument_preset_slot=preset_slot,
        instrument_preset_sub_slot=preset_sub_slot,
        target_output_type=target_type,
        midi_channel=midi_channel,
        midi_channel_suffix=midi_suffix,
        midi_bank=get_optional_int(elem, "midiBank"),
        midi_sub=get_optional_int(elem, "midiSub"),
        midi_pgm=get_optional_int(elem, "midiPGM"),
        cv_channel=cv_channel,
        in_key_mode=get_bool(elem, "inKeyMode", True),
        arpeggiator=arp,
        sound_params=sound_params,
        kit_params=kit_params,
        patch_cables=patch_cables,
        expression_data=expr_data,
        bend_range=get_int(elem, "bendRange", 2),
        bend_range_mpe=get_int(elem, "bendRangeMPE", 48),
        note_rows=tuple(note_rows),
        raw_sound_params_xml=raw_sound_params_xml,
        raw_arpeggiator_xml=raw_arpeggiator_xml,
    )


def _match_clip_to_output(clip: SessionClip, outputs: list[OutputTrack]) -> int | None:
    """Port of `Clip::claimOutput` / `Song::getInstrumentFromPresetSlot`."""
    if clip.output_index is not None and 0 <= clip.output_index < len(outputs):
        return clip.output_index

    if isinstance(clip, AudioClip):
        target_name = clip.track_name.lower()
        for out in outputs:
            if isinstance(out, AudioOutput) and out.name.lower() == target_name:
                return out.output_index
        return None

    if not isinstance(clip, InstrumentClip):
        return None

    if clip.target_output_type == "midi":
        for out in outputs:
            if (
                isinstance(out, MidiOutput)
                and out.channel == clip.midi_channel
                and out.suffix == clip.midi_channel_suffix
            ):
                return out.output_index
        for out in outputs:
            if isinstance(out, MidiOutput) and out.channel == clip.midi_channel:
                return out.output_index
        return None

    if clip.target_output_type == "cv":
        for out in outputs:
            if isinstance(out, CvOutput) and out.channel == clip.cv_channel:
                return out.output_index
        return None

    target_name = clip.instrument_preset_name.lower()
    target_folder = clip.instrument_preset_folder.lower()

    # Exact match on (output_type, preset_name, preset_folder)
    for out in outputs:
        if isinstance(out, (SoundOutput, KitOutput)) and out.output_type == clip.target_output_type:
            if out.preset_name.lower() == target_name and out.preset_folder.lower() == target_folder:
                return out.output_index

    # Fallback: match on (output_type, preset_name)
    for out in outputs:
        if isinstance(out, (SoundOutput, KitOutput)) and out.output_type == clip.target_output_type:
            if out.preset_name.lower() == target_name:
                return out.output_index

    return None


def _resolve_outputs_and_clips(
    outputs: list[OutputTrack],
    session_clips: list[SessionClip],
    arrangement_only_clips: list[SessionClip],
    notices: NoticeCollector,
) -> tuple[tuple[OutputTrack, ...], tuple[SessionClip, ...], tuple[SessionClip, ...]]:
    """Link clips to outputs, validate kit drumIndex values, resolve active-clip params, and validate clipInstances."""

    def _bind_clip_list(clips: list[SessionClip], list_label: str) -> list[SessionClip]:
        bound: list[SessionClip] = []
        for clip in clips:
            out_idx = _match_clip_to_output(clip, outputs)
            if out_idx is None:
                notices.warn(
                    "UNRESOLVED_CLIP_OUTPUT",
                    f"{list_label}[{clip.clip_index}] ({clip.name!r}) could not be matched to any output track",
                    context=f"{list_label}[{clip.clip_index}]",
                )
                bound.append(clip)
                continue

            out = outputs[out_idx]
            updated_clip: SessionClip = replace(clip, output_index=out_idx, output_name=out.name)

            # Validate kit drumIndex per `InstrumentClip::claimOutput` (instrument_clip.cpp:3923-3975)
            if isinstance(updated_clip, InstrumentClip) and isinstance(out, KitOutput):
                num_drums = len(out.drums)
                validated_rows: list[NoteRow] = []
                for row in updated_clip.note_rows:
                    raw_idx = row.raw_drum_index
                    if (
                        raw_idx is None
                        or raw_idx in (65535, 0xFFFFFFFF, -1)
                        or raw_idx < 0
                        or raw_idx >= num_drums
                    ):
                        notices.warn(
                            "UNASSIGNED_DRUM_INDEX",
                            (
                                f"Kit {out.name!r} {list_label}[{clip.clip_index}] noteRow[{row.row_index}] "
                                f"has unassigned/out-of-range drumIndex={raw_idx}; skipping row"
                            ),
                            context=f"{out.name}:{list_label}[{clip.clip_index}]:row[{row.row_index}]",
                        )
                        validated_rows.append(replace(row, drum_index=None))
                    else:
                        validated_rows.append(replace(row, drum_index=raw_idx))
                updated_clip = replace(updated_clip, note_rows=tuple(validated_rows))

            bound.append(updated_clip)
        return bound

    bound_session = _bind_clip_list(session_clips, "sessionClips")
    bound_arr = _bind_clip_list(arrangement_only_clips, "arrangementOnlyClips")
    all_clips = [*bound_session, *bound_arr]

    # Resolve active clip parameters & arpeggiator per output (§1.2 rule), plus validate clipInstances
    claimed_arr_clips: set[int] = set()
    resolved_outputs: list[OutputTrack] = []

    for out in outputs:
        out_clips = [c for c in all_clips if c.output_index == out.output_index]
        active_clip = out_clips[0] if out_clips else None

        # Validate arrangement clipInstances (song.cpp:2251-2300)
        valid_instances: list[ClipInstance] = []
        for inst in out.clip_instances:
            if inst.clip_index is None:
                valid_instances.append(inst)
                continue
            target_pool = bound_arr if inst.is_arrangement_only else bound_session
            pool_name = "arrangementOnlyClips" if inst.is_arrangement_only else "sessionClips"
            if inst.clip_index < 0 or inst.clip_index >= len(target_pool):
                notices.warn(
                    "BAD_CLIP_INSTANCE_INDEX",
                    (
                        f"Output {out.name!r} clipInstance at pos={inst.pos_ticks} references "
                        f"{pool_name}[{inst.clip_index}] (out of range 0..{len(target_pool) - 1}); dropping"
                    ),
                    context=out.name,
                )
                continue
            target_clip = target_pool[inst.clip_index]
            if target_clip.output_index != out.output_index:
                notices.warn(
                    "CLIP_INSTANCE_OUTPUT_MISMATCH",
                    (
                        f"Output {out.name!r} clipInstance at pos={inst.pos_ticks} references "
                        f"{pool_name}[{inst.clip_index}] owned by output {target_clip.output_index}; dropping"
                    ),
                    context=out.name,
                )
                continue
            if inst.is_arrangement_only:
                if inst.clip_index in claimed_arr_clips:
                    notices.warn(
                        "DUPLICATE_ARRANGEMENT_CLIP_INSTANCE",
                        (
                            f"Output {out.name!r} arrangement-only clip [{inst.clip_index}] "
                            f"is referenced by multiple clipInstances; dropping duplicate"
                        ),
                        context=out.name,
                    )
                    continue
                claimed_arr_clips.add(inst.clip_index)
            valid_instances.append(inst)

        updated_out = replace(
            out,
            clip_instances=tuple(valid_instances),
            active_clip_index=active_clip.clip_index if active_clip is not None else None,
            active_clip_is_arrangement_only=(
                active_clip.is_arrangement_only if active_clip is not None else False
            ),
        )

        if active_clip is not None:
            if isinstance(updated_out, SoundOutput) and isinstance(active_clip, InstrumentClip):
                active_params = (
                    dict(active_clip.sound_params)
                    if active_clip.sound_params
                    else dict(updated_out.default_params)
                )
                arp = (
                    active_clip.arpeggiator
                    if active_clip.arpeggiator is not None
                    else updated_out.default_arpeggiator
                )
                cables = (
                    active_clip.patch_cables
                    if active_clip.patch_cables
                    else updated_out.patch_cables
                )
                updated_out = replace(
                    updated_out,
                    active_params=active_params,
                    arpeggiator=arp,
                    patch_cables=cables,
                )
            elif isinstance(updated_out, KitOutput) and isinstance(active_clip, InstrumentClip):
                active_params = (
                    dict(active_clip.kit_params)
                    if active_clip.kit_params
                    else dict(updated_out.default_params)
                )
                arp = (
                    active_clip.arpeggiator
                    if active_clip.arpeggiator is not None
                    else updated_out.default_arpeggiator
                )
                # Resolve per-drum active_params from active clip's noteRow (fallback to any clip's noteRow, then default_params)
                kit_inst_clips = [c for c in out_clips if isinstance(c, InstrumentClip)]
                resolved_drums: list[DrumSource] = []
                for drum in updated_out.drums:
                    matched_row: NoteRow | None = None
                    for kc in kit_inst_clips:
                        for r in kc.note_rows:
                            if r.drum_index == drum.drum_index and r.sound_params:
                                matched_row = r
                                break
                        if matched_row is not None:
                            break
                    if matched_row is not None:
                        drum_params = dict(matched_row.sound_params)
                        drum_cables = (
                            matched_row.patch_cables
                            if matched_row.patch_cables
                            else drum.patch_cables
                        )
                        resolved_drums.append(
                            replace(drum, active_params=drum_params, patch_cables=drum_cables)
                        )
                    else:
                        resolved_drums.append(replace(drum, active_params=dict(drum.default_params)))
                updated_out = replace(
                    updated_out,
                    active_params=active_params,
                    arpeggiator=arp,
                    drums=tuple(resolved_drums),
                )
            elif isinstance(updated_out, AudioOutput) and isinstance(active_clip, AudioClip):
                active_params = (
                    dict(active_clip.params)
                    if active_clip.params
                    else dict(updated_out.default_params)
                )
                updated_out = replace(updated_out, active_params=active_params)

        resolved_outputs.append(updated_out)

    return tuple(resolved_outputs), tuple(bound_session), tuple(bound_arr)


def parse_song_xml(
    xml_text: str,
    source_name: str = "<string>",
) -> DelugeSong:
    """Parse a Deluge song XML string into a frozen `DelugeSong` IR."""
    notices = NoticeCollector()
    sanitized_xml = sanitize_duplicate_attributes(xml_text, notices=notices)
    root = ET.fromstring(sanitized_xml)
    if root.tag != "song":
        raise ValueError(f"Expected <song> root element in {source_name}, got <{root.tag}>")

    firmware_version = get_tag_or_attr(root, "firmwareVersion", "") or ""
    earliest_compat = get_tag_or_attr(root, "earliestCompatibleFirmware", "") or ""

    time_per_timer_tick = get_int(root, "timePerTimerTick", 229)
    timer_tick_fraction = get_int(root, "timerTickFraction", -1342177280)
    input_tick_magnitude = get_int(root, "inputTickMagnitude", 2)
    bpm, ppq = calculate_bpm_and_ppq(
        time_per_timer_tick=time_per_timer_tick,
        timer_tick_fraction=timer_tick_fraction,
        input_tick_magnitude=input_tick_magnitude,
    )

    swing_amount = max(-49, min(49, get_int(root, "swingAmount", 0)))
    swing_interval = get_int(root, "swingInterval", 7)
    session_layout = get_int(root, "sessionLayout", 0)
    arranger_loop_start = get_int(root, "arrangerLoopStart", 0)
    arranger_loop_end = get_int(root, "arrangerLoopEnd", 0)
    arranger_loop_active = get_bool(root, "arrangerLoopActive", False)

    # Scale (`rootNote` + `<modeNotes>`)
    root_note = get_int(root, "rootNote", 0)
    scale_name = get_tag_or_attr(root, "scale", "") or ""
    mode_notes_elem = root.find("modeNotes")
    mode_notes: list[int] = []
    if mode_notes_elem is not None:
        for child in mode_notes_elem:
            if child.tag == "modeNote" and child.text is not None:
                try:
                    mode_notes.append(int(child.text.strip(), 0))
                except ValueError:
                    pass
    scale_spec = ScaleSpec(
        root_note=root_note,
        mode_notes=tuple(mode_notes) if mode_notes else (0, 2, 4, 5, 7, 9, 11),
        scale_name=scale_name,
    )

    reverb_spec = _parse_reverb(root.find("reverb"))
    delay_spec = _parse_delay(root.find("delay"))
    sidechain_spec = _parse_sidechain(_find_first(root, "sidechain", "compressor"))
    comp_spec = _parse_compressor(_find_first(root, "audioCompressor", "songCompressor"))
    if comp_spec is None:
        song_comp_el = root.find("compressor")
        if song_comp_el is not None and (
            get_tag_or_attr(song_comp_el, "thresh", aliases=("threshold",)) is not None
            or get_tag_or_attr(song_comp_el, "ratio") is not None
        ):
            comp_spec = _parse_compressor(song_comp_el)
    stutter_spec = _parse_stutter(root.find("stutter"))
    song_lpf_mode = get_tag_or_attr(root, "lpfMode", "24dB") or "24dB"
    song_hpf_mode = get_tag_or_attr(root, "hpfMode", "HPLadder") or "HPLadder"
    song_filter_route = get_tag_or_attr(root, "filterRoute", "H2L") or "H2L"
    song_mod_fx_type = get_tag_or_attr(root, "modFXType", "none") or "none"
    song_clipping_amount = get_int(root, "clippingAmount", 0)

    song_params, _ = _parse_params_block(root.find("songParams"))
    song_params_tempo_bpm: float | None = None
    if "tempo" in song_params and song_params["tempo"].current_value > 0:
        song_params_tempo_bpm = song_params["tempo"].current_value / 100.0
        if abs(bpm - song_params_tempo_bpm) > 0.05:
            notices.warn(
                "TEMPO_MISMATCH",
                (
                    f"Calculated BPM ({bpm:.2f}) differs from songParams tempo "
                    f"({song_params_tempo_bpm:.2f})"
                ),
                context=source_name,
            )

    # Sections (`<sections><section id="..." numRepeats="..." /></sections>`)
    sections: list[Section] = []
    sections_elem = root.find("sections")
    if sections_elem is not None:
        for child in sections_elem:
            if child.tag == "section":
                sec_id = get_int(child, "id", len(sections))
                num_repeats = get_int(child, "numRepeats", 0, aliases=("numRepetitions",))
                sections.append(Section(id=sec_id, num_repeats=num_repeats))

    # Outputs (`<instruments>`)
    outputs: list[OutputTrack] = []
    instruments_elem = root.find("instruments")
    if instruments_elem is not None:
        for child in instruments_elem:
            parsed_out = _parse_output_element(child, output_index=len(outputs))
            if parsed_out is not None:
                outputs.append(parsed_out)

    # Session clips (`<sessionClips>` or legacy `<tracks>`)
    session_clips: list[SessionClip] = []
    session_elem = root.find("sessionClips")
    if session_elem is None:
        session_elem = root.find("tracks")
    if session_elem is not None:
        for child in session_elem:
            clip = _parse_clip_element(
                child,
                clip_index=len(session_clips),
                is_arrangement_only=False,
                outputs=outputs,
            )
            if clip is not None:
                session_clips.append(clip)

    # Arrangement-only clips (`<arrangementOnlyTracks>` or legacy `<arrangementOnlyClips>`)
    arrangement_only_clips: list[SessionClip] = []
    arr_elem = root.find("arrangementOnlyTracks")
    if arr_elem is None:
        arr_elem = root.find("arrangementOnlyClips")
    if arr_elem is not None:
        for child in arr_elem:
            clip = _parse_clip_element(
                child,
                clip_index=len(arrangement_only_clips),
                is_arrangement_only=True,
                outputs=outputs,
            )
            if clip is not None:
                arrangement_only_clips.append(clip)

    resolved_outputs, bound_session, bound_arr = _resolve_outputs_and_clips(
        outputs=outputs,
        session_clips=session_clips,
        arrangement_only_clips=arrangement_only_clips,
        notices=notices,
    )

    return DelugeSong(
        firmware_version=firmware_version,
        earliest_compatible_firmware=earliest_compat,
        bpm=bpm,
        ppq=ppq,
        time_per_timer_tick=time_per_timer_tick,
        timer_tick_fraction=timer_tick_fraction,
        input_tick_magnitude=input_tick_magnitude,
        song_params_tempo_bpm=song_params_tempo_bpm,
        swing_amount=swing_amount,
        swing_interval=swing_interval,
        session_layout=session_layout,
        arranger_loop_start_ticks=arranger_loop_start,
        arranger_loop_end_ticks=arranger_loop_end,
        arranger_loop_active=arranger_loop_active,
        scale=scale_spec,
        reverb=reverb_spec,
        delay=delay_spec,
        sidechain=sidechain_spec,
        audio_compressor=comp_spec,
        song_params=song_params,
        sections=tuple(sections),
        outputs=resolved_outputs,
        session_clips=bound_session,
        arrangement_only_clips=bound_arr,
        warnings=notices.warnings,
        notices=notices.notices,
        lpf_mode=song_lpf_mode,
        hpf_mode=song_hpf_mode,
        filter_route=song_filter_route,
        mod_fx_type=song_mod_fx_type,
        clipping_amount=song_clipping_amount,
        stutter=stutter_spec,
    )


def parse_song_file(path: str | Path) -> DelugeSong:
    """Read a Deluge song XML file from disk and parse it into a `DelugeSong` IR."""
    file_path = Path(path)
    xml_text = file_path.read_text(encoding="utf-8", errors="replace")
    return parse_song_xml(xml_text, source_name=file_path.name)
