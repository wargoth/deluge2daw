"""Deluge `GlobalEffectable` XML normalization and `<delugeFxPreset>` wrapping for `DelugeFX`."""

from __future__ import annotations

from collections.abc import Mapping
import xml.etree.ElementTree as ET

from deluge2daw.deluge.ir import (
    CompressorSpec,
    DelaySpec,
    DelugeSong,
    DrumSource,
    OutputTrack,
    ParamCurve,
    ReverbSpec,
    SampleDrum,
    SidechainSpec,
    StutterSpec,
)
from deluge2daw.deluge.sound_xml import (
    _DEFAULT_COMPAT_FIRMWARE,
    _DEFAULT_FIRMWARE_VERSION,
    _DEFAULT_REVERB_DAMP,
    _DEFAULT_REVERB_HPF,
    _DEFAULT_REVERB_LPF,
    _DEFAULT_REVERB_MODEL,
    _DEFAULT_REVERB_ROOM,
    _DEFAULT_REVERB_WIDTH,
    _fmt_vst_float,
    _is_compatible_earliest_firmware,
)

_INT32_MIN = -2147483648
_INT32_MAX = 2147483647
_LPF_WIDE_OPEN_THRESHOLD = 2147483602
_BITCRUSH_ACTIVE_THRESHOLD = -2113929216
_WAVEFOLD_ACTIVE_THRESHOLD = 0.0005

_FEEDBACK_GATED_MODFX: frozenset[str] = frozenset({"flanger", "phaser", "tapewarble", "warble"})
_DEPTH_GATED_MODFX: frozenset[str] = frozenset(
    {"chorus", "stereochorus", "chorusstereo", "dimension", "grainfx", "grain"}
)

_CANONICAL_MODFX_NAMES: dict[str, str] = {
    "none": "none",
    "flanger": "flanger",
    "chorus": "chorus",
    "phaser": "phaser",
    "stereochorus": "StereoChorus",
    "chorusstereo": "StereoChorus",
    "tapewarble": "TapeWarble",
    "warble": "TapeWarble",
    "dimension": "dimension",
    "grainfx": "grainFX",
    "grain": "grainFX",
}

DELUGE_FX_AUTOMATABLE_RAW_NAMES: frozenset[str] = frozenset(
    {
        "lpfFrequency",
        "lpfResonance",
        "lpfMorph",
        "hpfFrequency",
        "hpfResonance",
        "hpfMorph",
        "bass",
        "treble",
        "bassFrequency",
        "bassFreq",
        "trebleFrequency",
        "trebleFreq",
        "delayRate",
        "delayFeedback",
        "reverbAmount",
        "modFXRate",
        "modFXDepth",
        "modFXFeedback",
        "modFXOffset",
        "sampleRateReduction",
        "bitCrush",
        "waveFold",
        "stutterRate",
        "compressorThreshold",
        "sidechainCompressorVolume",
        "sidechainCompressorShape",
        "compressorShape",
    }
)

# `GlobalEffectable::initParams` + `ModControllableAudio::initParams` defaults (10-char hex)
_FX_SCALAR_DEFAULT_ATTRS: tuple[tuple[str, int], ...] = (
    ("reverbAmount", _INT32_MIN),
    ("volume", 0),
    ("pan", 0),
    ("sidechainCompressorShape", -601295438),  # 0xDC28F5B2
    ("modFXDepth", 0),
    ("modFXRate", -536870912),  # 0xE0000000
    ("stutterRate", 0),
    ("sampleRateReduction", _INT32_MIN),
    ("bitCrush", _INT32_MIN),
    ("modFXOffset", 0),
    ("modFXFeedback", _INT32_MIN),
    ("compressorThreshold", 0),
    ("lpfMorph", _INT32_MIN),
    ("hpfMorph", _INT32_MIN),
)


def _fmt_hex32(val: int) -> str:
    return f"0x{int(val) & 0xFFFFFFFF:08X}"


def _q31_to_norm01(raw: int) -> float:
    return max(0.0, min(1.0, (float(int(raw)) + 2147483648.0) / 4294967295.0))


def _param_int(params: Mapping[str, ParamCurve], *names: str, default: int) -> int:
    for name in names:
        curve = params.get(name)
        if curve is not None:
            return int(curve.current_value)
    return default


def deluge_file_sync_level_to_internal(file_val: int, input_tick_magnitude: int) -> int:
    """Convert Deluge XML file `syncLevel` using `song.input_tick_magnitude` into internal 0..9."""
    fv = int(file_val)
    if fv <= 0:
        return 0
    internal = fv + 1 - int(input_tick_magnitude)
    return max(1, min(9, internal))


def internal_sync_level_to_vst_file(internal_val: int) -> int:
    """Convert internal `SyncLevel` (0..9) into `<globalEffectable>` file value for `DelugeFX` (`tickMag=2`)."""
    iv = int(internal_val)
    if iv <= 0:
        return 0
    file_val = iv - 1 + 2
    return max(1, min(9, file_val))


def deluge_sync_type_to_index(raw_sync_type: int) -> int:
    """Convert Deluge `SyncType` enum (`0=Even, 10=Triplet, 19=Dotted`) to `DelugeFX` choice index (`0/1/2`)."""
    raw = int(raw_sync_type)
    if raw == 10:
        return 1
    if raw == 19:
        return 2
    return 0


def merged_output_params(output: OutputTrack) -> dict[str, ParamCurve]:
    """Merge `output.default_params` and `output.active_params` (active overrides default; Q-FX5)."""
    return {**output.default_params, **output.active_params}


def merged_drum_params(drum: DrumSource) -> dict[str, ParamCurve]:
    """Merge `drum.default_params` and `drum.active_params` (active overrides default; Q-FX5)."""
    return {**drum.default_params, **drum.active_params}


def drum_sidechain_duck_amount(drum: DrumSource) -> float:
    """Resolve SoundDrum sidechain ducking magnitude in `[0.0, 1.0]` (including compressor patch cables)."""
    merged = merged_drum_params(drum)
    sc_vol_curve = merged.get("sidechainCompressorVolume")
    if sc_vol_curve is not None and sc_vol_curve.current_value > _INT32_MIN:
        return _q31_to_norm01(sc_vol_curve.current_value)
    sidechain = getattr(drum, "sidechain", None)
    if sidechain is not None and sidechain.volume > 0:
        return max(0.0, min(1.0, float(sidechain.volume) / 2147483647.0))
    cable_amounts = [
        c.amount
        for c in drum.patch_cables
        if c.source.strip().lower() == "compressor"
        and c.destination.strip() in ("volumePostReverbSend", "volume", "volumePostFX")
        and c.amount > 0
    ]
    if cable_amounts:
        return max(0.0, min(1.0, float(max(cable_amounts)) / 2147483647.0))
    return 0.0


def normalize_mod_fx_type(
    mod_fx_type: str,
    params: Mapping[str, ParamCurve],
    automated_params: set[str] | frozenset[str] = frozenset(),
) -> str:
    """Normalize legacy 3.x default `modFXType='flanger'` and inactive ModFX to `'none'` (Q-FX2)."""
    raw = (mod_fx_type or "none").strip()
    key = raw.lower()
    if key == "none" or key == "":
        return "none"
    canon = _CANONICAL_MODFX_NAMES.get(key)
    if canon is None:
        return "none"

    if key in _FEEDBACK_GATED_MODFX:
        fb = _param_int(params, "modFXFeedback", default=_INT32_MIN)
        if fb <= _INT32_MIN and not ({"modFXFeedback", "modFXDepth", "modFXRate", "modFXOffset"} & automated_params):
            return "none"
    elif key in _DEPTH_GATED_MODFX:
        depth = _param_int(params, "modFXDepth", default=0)
        if depth <= _INT32_MIN and not ({"modFXDepth", "modFXRate", "modFXOffset", "modFXFeedback"} & automated_params):
            return "none"
    return canon


_CANONICAL_FILTER_MODES: dict[str, str] = {
    "12db": "12dB",
    "24db": "24dB",
    "24dbdrive": "24dBDrive",
    "svf_band": "SVF_Band",
    "svfband": "SVF_Band",
    "svf_notch": "SVF_Notch",
    "svfnotch": "SVF_Notch",
    "hpladder": "HPLadder",
    "off": "Off",
}

_CANONICAL_FILTER_ROUTES: dict[str, str] = {
    "l2h": "L2H",
    "para": "PARA",
    "h2l": "H2L",
}


def _normalize_filter_mode(raw: str, default: str) -> str:
    cleaned = (raw or "").strip()
    if not cleaned:
        return default
    return _CANONICAL_FILTER_MODES.get(cleaned.lower(), cleaned)


def _normalize_filter_route(raw: str) -> str:
    cleaned = (raw or "").strip()
    if not cleaned:
        return "H2L"
    return _CANONICAL_FILTER_ROUTES.get(cleaned.lower(), cleaned)


def _has_active_fx_common(
    *,
    lpf_mode: str,
    mod_fx_type: str,
    clipping_amount: int,
    audio_compressor: CompressorSpec | None,
    params: Mapping[str, ParamCurve],
    sidechain: SidechainSpec | None,
    automated_or_diff_params: set[str] | frozenset[str],
    is_master: bool,
) -> bool:
    lpf_freq = _param_int(params, "lpfFrequency", default=_INT32_MAX)
    lpf_morph = _param_int(params, "lpfMorph", default=_INT32_MIN)
    hpf_freq = _param_int(params, "hpfFrequency", default=_INT32_MIN)
    hpf_morph = _param_int(params, "hpfMorph", default=_INT32_MIN)

    # 1. Filters engaged (FxProcessor.cpp:333-335)
    if (
        _normalize_filter_mode(lpf_mode, "24dB") == "24dBDrive"
        or lpf_freq < _LPF_WIDE_OPEN_THRESHOLD
        or lpf_morph > _INT32_MIN
        or hpf_freq > _INT32_MIN
        or hpf_morph > _INT32_MIN
    ):
        return True

    # 2. EQ active
    bass = _param_int(params, "bass", default=0)
    treble = _param_int(params, "treble", default=0)
    if bass != 0 or treble != 0:
        return True

    # 3. Dirt active (clipping, SRR, bitcrush, waveFold)
    if int(clipping_amount) > 0:
        return True
    srr = _param_int(params, "sampleRateReduction", default=_INT32_MIN)
    if srr != _INT32_MIN:
        return True
    bitcrush = _param_int(params, "bitCrush", default=_INT32_MIN)
    if bitcrush >= _BITCRUSH_ACTIVE_THRESHOLD:
        return True
    if "waveFold" in params and _q31_to_norm01(params["waveFold"].current_value) > _WAVEFOLD_ACTIVE_THRESHOLD:
        return True

    # 4. ModFX active (post-Q-FX2)
    if normalize_mod_fx_type(mod_fx_type, params, automated_or_diff_params) != "none":
        return True

    # 5. Delay active
    delay_fb = _param_int(params, "delayFeedback", default=_INT32_MIN)
    if delay_fb > _INT32_MIN:
        return True

    # 6. Reverb send active (non-master only; Q-FX8)
    if not is_master:
        rev_amt = _param_int(params, "reverbAmount", default=_INT32_MIN)
        if rev_amt > _INT32_MIN:
            return True

    # 7. Compressor active (post-Q-FX3)
    comp_param_thresh = max(0, _param_int(params, "compressorThreshold", default=0))
    comp_spec_thresh = audio_compressor.thresh if audio_compressor is not None else 0
    if comp_spec_thresh > 0 or comp_param_thresh > 0:
        return True

    # 8. Sidechain ducking active (non-master only; Q-FX8)
    if not is_master:
        sc_vol = _param_int(params, "sidechainCompressorVolume", default=_INT32_MIN)
        if sc_vol > _INT32_MIN or (sidechain is not None and sidechain.volume > 0):
            return True

    # 9. Automated or multi-clip diffed FX parameter
    if automated_or_diff_params & DELUGE_FX_AUTOMATABLE_RAW_NAMES:
        return True

    return False


def has_active_deluge_fx(
    output: OutputTrack,
    automated_or_diff_params: set[str] | frozenset[str] = frozenset(),
) -> bool:
    """Return True if `output` has any non-neutral GlobalEffectable FX stage or automated FX param."""
    merged = merged_output_params(output)
    return _has_active_fx_common(
        lpf_mode=output.lpf_mode,
        mod_fx_type=output.mod_fx_type,
        clipping_amount=output.clipping_amount,
        audio_compressor=output.audio_compressor,
        params=merged,
        sidechain=output.sidechain,
        automated_or_diff_params=set(automated_or_diff_params),
        is_master=False,
    )


def has_active_drum_deluge_fx(
    drum: SampleDrum,
    automated_or_diff_params: set[str] | frozenset[str] = frozenset(),
) -> bool:
    """Return True if `drum` has any non-neutral row FX stage, compressor cable, or automated FX param."""
    if drum_sidechain_duck_amount(drum) > 0.0:
        return True
    merged = merged_drum_params(drum)
    return _has_active_fx_common(
        lpf_mode=drum.lpf_mode,
        mod_fx_type=drum.mod_fx_type,
        clipping_amount=drum.clipping_amount,
        audio_compressor=drum.audio_compressor,
        params=merged,
        sidechain=drum.sidechain,
        automated_or_diff_params=set(automated_or_diff_params),
        is_master=False,
    )


def has_active_song_deluge_fx(song: DelugeSong) -> bool:
    """Return True if `song` master/global FX stages are non-neutral (excluding songParams reverb/sidechain)."""
    return _has_active_fx_common(
        lpf_mode=song.lpf_mode,
        mod_fx_type=song.mod_fx_type,
        clipping_amount=song.clipping_amount,
        audio_compressor=song.audio_compressor,
        params=song.song_params,
        sidechain=None,
        automated_or_diff_params=frozenset(),
        is_master=True,
    )


def _reverb_element(reverb: ReverbSpec | None) -> ET.Element:
    if reverb is None:
        return ET.Element(
            "reverb",
            {
                "model": str(_DEFAULT_REVERB_MODEL),
                "room": _fmt_vst_float(_DEFAULT_REVERB_ROOM),
                "damp": _fmt_vst_float(_DEFAULT_REVERB_DAMP),
                "width": _fmt_vst_float(_DEFAULT_REVERB_WIDTH),
                "hpf": _fmt_vst_float(_DEFAULT_REVERB_HPF),
                "lpf": _fmt_vst_float(_DEFAULT_REVERB_LPF),
            },
        )

    def _norm(raw: int) -> str:
        val = max(0.0, min(1.0, float(raw) / 2147483647.0))
        return _fmt_vst_float(val)

    return ET.Element(
        "reverb",
        {
            "model": str(max(0, min(2, int(reverb.model)))),
            "room": _norm(reverb.room_size),
            "damp": _norm(reverb.dampening),
            "width": _norm(reverb.width),
            "hpf": _norm(reverb.hpf),
            "lpf": _norm(reverb.lpf),
        },
    )


def _resolve_song_firmware(song: DelugeSong) -> tuple[str, str]:
    fw = song.firmware_version.strip() or _DEFAULT_FIRMWARE_VERSION
    compat = song.earliest_compatible_firmware.strip()
    if not (compat and _is_compatible_earliest_firmware(compat)):
        compat = _DEFAULT_COMPAT_FIRMWARE
    return fw, compat


def _build_deluge_fx_preset_xml_from_fields(
    *,
    params: Mapping[str, ParamCurve],
    lpf_mode: str,
    hpf_mode: str,
    filter_route: str,
    mod_fx_raw: str,
    clipping_amount: int,
    delay_spec: DelaySpec | None,
    sc_spec: SidechainSpec | None,
    comp_spec: CompressorSpec | None,
    stutter_spec: StutterSpec | None,
    song: DelugeSong,
    is_master: bool,
    automated_params: set[str] | frozenset[str] = frozenset(),
    cable_duck_norm: float = 0.0,
) -> str:
    """Build UTF-8 `<delugeFxPreset version="1">` XML from explicit ModControllableAudio fields."""
    norm_lpf_mode = _normalize_filter_mode(lpf_mode, "24dB")
    norm_hpf_mode = _normalize_filter_mode(hpf_mode, "HPLadder")
    norm_filter_route = _normalize_filter_route(filter_route)
    mod_fx_type = normalize_mod_fx_type(mod_fx_raw, params, automated_params)

    # Wavefold (Q-FX5): absent defaults to 0 (NOT 0.5)
    wavefold_str = (
        _fmt_vst_float(_q31_to_norm01(params["waveFold"].current_value))
        if "waveFold" in params
        else "0"
    )

    # Sidechain ducking & tempo sync (Q-FX7, Q-FX8)
    if is_master:
        sc_duck_str = "0"
        sc_midi_trig = "0"
        sc_sync_internal = 0
        sc_sync_type_raw = 0
        sc_sync_type_idx = 0
        sc_attack = 327244
        sc_release = 936
        sc_ge_sync_internal = 0
    else:
        sc_vol_curve = params.get("sidechainCompressorVolume")
        if sc_vol_curve is not None and sc_vol_curve.current_value > _INT32_MIN:
            sc_duck_str = _fmt_vst_float(_q31_to_norm01(sc_vol_curve.current_value))
        elif sc_spec is not None and sc_spec.volume > 0:
            sc_duck_str = _fmt_vst_float(max(0.0, min(1.0, float(sc_spec.volume) / 2147483647.0)))
        elif cable_duck_norm > 0.0:
            sc_duck_str = _fmt_vst_float(max(0.0, min(1.0, float(cable_duck_norm))))
        else:
            sc_duck_str = "0"
        sc_midi_trig = "0"
        sc_sync_type_raw = sc_spec.sync_type if sc_spec is not None else 0
        sc_attack = sc_spec.attack if sc_spec is not None else 327244
        sc_release = sc_spec.release if sc_spec is not None else 936
        raw_sc_ge_sync_level = sc_spec.sync_level if sc_spec is not None else 0
        sc_ge_sync_internal = deluge_file_sync_level_to_internal(
            raw_sc_ge_sync_level, song.input_tick_magnitude
        )
        if sc_duck_str == "0":
            sc_sync_internal = 0
            sc_sync_type_idx = 0
        else:
            raw_sc_sync_level = sc_spec.sync_level if sc_spec is not None else 6
            sc_sync_internal = deluge_file_sync_level_to_internal(
                raw_sc_sync_level, song.input_tick_magnitude
            )
            sc_sync_type_idx = deluge_sync_type_to_index(sc_sync_type_raw)

    preset_el = ET.Element(
        "delugeFxPreset",
        {
            "version": "1",
            "inputTrimDb": "0",
            "outputTrimDb": "0",
            "dryWet": "1",
            "masterBypass": "0",
            "wavefold": wavefold_str,
            "compBypass": "0",
            "sidechainDuck": sc_duck_str,
            "sidechainMidiTrig": sc_midi_trig,
            "sidechainSyncLevel": str(sc_sync_internal),
            "sidechainSyncType": str(sc_sync_type_idx),
        },
    )
    preset_el.append(_reverb_element(song.reverb))

    fw_ver, compat_ver = _resolve_song_firmware(song)
    ge_attrs: dict[str, str] = {
        "firmwareVersion": fw_ver,
        "earliestCompatibleFirmware": compat_ver,
        "modFXType": mod_fx_type,
        "lpfMode": norm_lpf_mode,
        "hpfMode": norm_hpf_mode,
        "filterRoute": norm_filter_route,
    }
    if clipping_amount > 0:
        ge_attrs["clippingAmount"] = str(max(0, min(15, int(clipping_amount))))

    ge_el = ET.SubElement(preset_el, "globalEffectable", ge_attrs)

    # Compressor threshold sync (Q-FX3)
    comp_spec_thresh = max(0, comp_spec.thresh) if comp_spec is not None else 0
    comp_param_thresh = max(0, _param_int(params, "compressorThreshold", default=0))
    eff_comp_thresh = max(comp_spec_thresh, comp_param_thresh)

    dp_attrs: dict[str, str] = {}
    for attr_name, default_val in _FX_SCALAR_DEFAULT_ATTRS:
        if attr_name in ("volume", "pan"):
            # Q-FX4: channel owns volume/pan; keep DelugeFX strictly unity & center
            dp_attrs[attr_name] = _fmt_hex32(0)
        elif attr_name == "reverbAmount" and is_master:
            # Q-FX8: songParams reverbAmount is return gain, not master send
            dp_attrs[attr_name] = _fmt_hex32(_INT32_MIN)
        elif attr_name == "compressorThreshold":
            dp_attrs[attr_name] = _fmt_hex32(eff_comp_thresh)
        elif attr_name == "sidechainCompressorShape":
            raw_val = _param_int(params, "sidechainCompressorShape", "compressorShape", default=default_val)
            dp_attrs[attr_name] = _fmt_hex32(raw_val)
        else:
            raw_val = _param_int(params, attr_name, default=default_val)
            dp_attrs[attr_name] = _fmt_hex32(raw_val)

    dp_el = ET.SubElement(ge_el, "defaultParams", dp_attrs)

    # Q-FX1: nested <delay>, <lpf>, <hpf>, <equalizer> inside <defaultParams>
    ET.SubElement(
        dp_el,
        "delay",
        {
            "rate": _fmt_hex32(_param_int(params, "delayRate", default=0)),
            "feedback": _fmt_hex32(_param_int(params, "delayFeedback", default=_INT32_MIN)),
        },
    )
    ET.SubElement(
        dp_el,
        "lpf",
        {
            "frequency": _fmt_hex32(_param_int(params, "lpfFrequency", default=_INT32_MAX)),
            "resonance": _fmt_hex32(_param_int(params, "lpfResonance", default=_INT32_MIN)),
        },
    )
    ET.SubElement(
        dp_el,
        "hpf",
        {
            "frequency": _fmt_hex32(_param_int(params, "hpfFrequency", default=_INT32_MIN)),
            "resonance": _fmt_hex32(_param_int(params, "hpfResonance", default=_INT32_MIN)),
        },
    )
    ET.SubElement(
        dp_el,
        "equalizer",
        {
            "bass": _fmt_hex32(_param_int(params, "bass", default=0)),
            "treble": _fmt_hex32(_param_int(params, "treble", default=0)),
            "bassFrequency": _fmt_hex32(_param_int(params, "bassFrequency", "bassFreq", default=0)),
            "trebleFrequency": _fmt_hex32(_param_int(params, "trebleFrequency", "trebleFreq", default=0)),
        },
    )

    # Static <delay>, <sidechain>, <audioCompressor>, <stutter> children of <globalEffectable>
    raw_delay_sync = delay_spec.sync_level if delay_spec is not None else 7
    delay_internal_sync = deluge_file_sync_level_to_internal(raw_delay_sync, song.input_tick_magnitude)
    delay_vst_sync = internal_sync_level_to_vst_file(delay_internal_sync)
    ET.SubElement(
        ge_el,
        "delay",
        {
            "pingPong": "1" if (delay_spec.ping_pong if delay_spec is not None else True) else "0",
            "analog": "1" if (delay_spec.analog if delay_spec is not None else False) else "0",
            "syncLevel": str(delay_vst_sync),
            "syncType": str(delay_spec.sync_type if delay_spec is not None else 0),
        },
    )

    sc_vst_sync = internal_sync_level_to_vst_file(sc_ge_sync_internal)
    ET.SubElement(
        ge_el,
        "sidechain",
        {
            "attack": str(int(sc_attack)),
            "release": str(int(sc_release)),
            "syncLevel": str(sc_vst_sync),
            "syncType": str(int(sc_sync_type_raw)),
        },
    )

    # Q-FX3: decimal integer attributes on <audioCompressor>
    ET.SubElement(
        ge_el,
        "audioCompressor",
        {
            "attack": str(int(comp_spec.attack if comp_spec is not None else 83886080)),
            "release": str(int(comp_spec.release if comp_spec is not None else 83886080)),
            "thresh": str(int(eff_comp_thresh)),
            "ratio": str(int(comp_spec.ratio if comp_spec is not None else 1073741824)),
            "compHPF": str(int(comp_spec.comp_hpf if comp_spec is not None else 0)),
            "compBlend": str(int(comp_spec.comp_blend if comp_spec is not None else _INT32_MAX)),
        },
    )

    ET.SubElement(
        ge_el,
        "stutter",
        {
            "quantized": "1" if (stutter_spec.quantized if stutter_spec is not None else True) else "0",
            "reverse": "1" if (stutter_spec.reversed if stutter_spec is not None else False) else "0",
            "pingPong": "1" if (stutter_spec.ping_pong if stutter_spec is not None else False) else "0",
        },
    )

    ET.indent(preset_el, space="  ")
    xml_body = ET.tostring(preset_el, encoding="unicode")
    return f'<?xml version="1.0" encoding="UTF-8"?>\n{xml_body}\n'


def build_deluge_fx_preset_xml(
    output: OutputTrack | None,
    song: DelugeSong,
    *,
    is_master: bool = False,
    automated_params: set[str] | frozenset[str] = frozenset(),
) -> str:
    """Build UTF-8 `<delugeFxPreset version="1">` XML for `DelugeFX` `Comp` chunk state."""
    effective_master = bool(is_master or output is None)
    if effective_master:
        return _build_deluge_fx_preset_xml_from_fields(
            params=song.song_params,
            lpf_mode=song.lpf_mode,
            hpf_mode=song.hpf_mode,
            filter_route=song.filter_route,
            mod_fx_raw=song.mod_fx_type,
            clipping_amount=int(song.clipping_amount),
            delay_spec=song.delay,
            sc_spec=None,
            comp_spec=song.audio_compressor,
            stutter_spec=song.stutter,
            song=song,
            is_master=True,
            automated_params=automated_params,
        )
    assert output is not None
    return _build_deluge_fx_preset_xml_from_fields(
        params=merged_output_params(output),
        lpf_mode=output.lpf_mode,
        hpf_mode=output.hpf_mode,
        filter_route=output.filter_route,
        mod_fx_raw=output.mod_fx_type,
        clipping_amount=int(output.clipping_amount),
        delay_spec=output.delay,
        sc_spec=output.sidechain,
        comp_spec=output.audio_compressor,
        stutter_spec=output.stutter,
        song=song,
        is_master=False,
        automated_params=automated_params,
    )


def build_drum_deluge_fx_preset_xml(
    drum: SampleDrum,
    song: DelugeSong,
    *,
    automated_params: set[str] | frozenset[str] = frozenset(),
) -> str:
    """Build UTF-8 `<delugeFxPreset version="1">` XML for a `SampleDrum` row's `DelugeFX`."""
    return _build_deluge_fx_preset_xml_from_fields(
        params=merged_drum_params(drum),
        lpf_mode=drum.lpf_mode,
        hpf_mode=drum.hpf_mode,
        filter_route=drum.filter_route,
        mod_fx_raw=drum.mod_fx_type,
        clipping_amount=int(drum.clipping_amount),
        delay_spec=drum.delay,
        sc_spec=drum.sidechain,
        comp_spec=drum.audio_compressor,
        stutter_spec=drum.stutter,
        song=song,
        is_master=False,
        automated_params=automated_params,
        cable_duck_norm=drum_sidechain_duck_amount(drum),
    )
