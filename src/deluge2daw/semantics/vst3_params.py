"""JUCE 8 VST3 parameter registry, ID hashing, and Deluge `q31` -> `[0.0, 1.0]` scaling."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

from deluge2daw.deluge.fx_xml import (
    drum_sidechain_duck_amount,
    merged_drum_params,
    merged_output_params,
)
from deluge2daw.deluge.hex_unpack import hex_to_int32
from deluge2daw.deluge.ir import (
    CompressorSpec,
    OutputTrack,
    ParamCurve,
    SampleDrum,
    SidechainSpec,
)
from deluge2daw.deluge.sound_xml import (
    _DEFAULT_ENVELOPE1,
    _DEFAULT_LPF_FREQUENCY,
    _DEFAULT_LPF_RESONANCE,
    _DEFAULT_PAN,
    _DEFAULT_VOLUME,
)
from deluge2daw.vstpreset import juce_vst3_param_id

_INT32_MIN = -2147483648
_INT32_MAX = 2147483647


@dataclass(frozen=True)
class Vst3ParamSpec:
    """Mapping between Deluge param aliases and a JUCE 8 VST3 APVTS parameter."""

    apvts_id: str
    display_name: str
    vst3_param_id: int
    scaling: str  # "q31_unipolar" | "q31_bipolar" | "q31_positive"
    default_norm: float
    deluge_aliases: tuple[str, ...]


def scale_deluge_q31_to_vst3_norm(raw_q31: int, scaling: str) -> float:
    """Convert a Deluge signed 32-bit `q31` value to JUCE VST3 normalized `[0.0, 1.0]`."""
    q = int(raw_q31)
    if scaling == "q31_unipolar":
        return max(0.0, min(1.0, (q + 2147483648.0) / 4294967295.0))
    if scaling == "q31_bipolar":
        return max(0.0, min(1.0, (q / 2147483648.0 + 1.0) * 0.5))
    if scaling == "q31_positive":
        return max(0.0, min(1.0, q / 2147483647.0))
    raise ValueError(f"Unsupported VST3 parameter scaling {scaling!r}")


def _spec(
    apvts_id: str,
    display_name: str,
    scaling: str,
    default_norm: float,
    *deluge_aliases: str,
) -> Vst3ParamSpec:
    return Vst3ParamSpec(
        apvts_id=apvts_id,
        display_name=display_name,
        vst3_param_id=juce_vst3_param_id(apvts_id),
        scaling=scaling,
        default_norm=default_norm,
        deluge_aliases=deluge_aliases,
    )


def _h(hex_str: str) -> float:
    return scale_deluge_q31_to_vst3_norm(hex_to_int32(hex_str), "q31_unipolar")


_SYNTH_SPECS: tuple[Vst3ParamSpec, ...] = (
    _spec("volume", "Sound Volume", "q31_unipolar", _h(_DEFAULT_VOLUME), "volume", "volumePostFX", "volumePostReverbSend"),
    _spec("pan", "Pan", "q31_bipolar", 0.5, "pan"),
    _spec("pitch", "Master Pitch", "q31_unipolar", 0.5, "pitchAdjust"),
    _spec("portamento", "Portamento", "q31_unipolar", 0.0, "portamento"),
    _spec("wavefold", "Wavefold", "q31_unipolar", 0.0, "waveFold"),
    _spec("osc1_vol", "Osc 1 Volume", "q31_unipolar", 1.0, "oscAVolume"),
    _spec("osc1_pw", "Osc 1 PW", "q31_unipolar", 0.5, "oscAPulseWidth"),
    _spec("osc1_wave", "Osc 1 Wave Index", "q31_unipolar", 0.5, "oscAWavetablePosition"),
    _spec("osc2_vol", "Osc 2 Volume", "q31_unipolar", 0.78, "oscBVolume"),
    _spec("osc2_pw", "Osc 2 PW", "q31_unipolar", 0.5, "oscBPulseWidth"),
    _spec("osc2_wave", "Osc 2 Wave Index", "q31_unipolar", 0.5, "oscBWavetablePosition"),
    _spec("noise_vol", "Noise Volume", "q31_unipolar", 0.0, "noiseVolume"),
    _spec("mod1_vol", "FM Mod 1 Amount", "q31_unipolar", 0.0, "modulator1Amount"),
    _spec("mod1_fb", "FM Mod 1 Feedback", "q31_unipolar", 0.0, "modulator1Feedback"),
    _spec("mod2_vol", "FM Mod 2 Amount", "q31_unipolar", 0.0, "modulator2Amount"),
    _spec("mod2_fb", "FM Mod 2 Feedback", "q31_unipolar", 0.0, "modulator2Feedback"),
    _spec("car1_fb", "Carrier 1 Feedback", "q31_unipolar", 0.0, "carrier1Feedback"),
    _spec("car2_fb", "Carrier 2 Feedback", "q31_unipolar", 0.0, "carrier2Feedback"),
    _spec("lpf_freq", "LPF Frequency", "q31_unipolar", _h(_DEFAULT_LPF_FREQUENCY), "lpfFrequency"),
    _spec("lpf_res", "LPF Resonance", "q31_unipolar", _h(_DEFAULT_LPF_RESONANCE), "lpfResonance"),
    _spec("lpf_morph", "LPF Morph / Drive", "q31_unipolar", 0.0, "lpfMorph"),
    _spec("hpf_freq", "HPF Frequency", "q31_unipolar", 0.0, "hpfFrequency"),
    _spec("hpf_res", "HPF Resonance", "q31_unipolar", 0.0, "hpfResonance"),
    _spec("hpf_morph", "HPF Morph / FM", "q31_unipolar", 0.0, "hpfMorph"),
    _spec("env1_attack", "Env 1 Attack", "q31_unipolar", _h(_DEFAULT_ENVELOPE1["attack"]), "env1Attack"),
    _spec("env1_decay", "Env 1 Decay", "q31_unipolar", _h(_DEFAULT_ENVELOPE1["decay"]), "env1Decay"),
    _spec("env1_sustain", "Env 1 Sustain", "q31_unipolar", _h(_DEFAULT_ENVELOPE1["sustain"]), "env1Sustain"),
    _spec("env1_release", "Env 1 Release", "q31_unipolar", _h(_DEFAULT_ENVELOPE1["release"]), "env1Release"),
    _spec("env2_attack", "Env 2 Attack", "q31_unipolar", 0.14, "env2Attack"),
    _spec("env2_decay", "Env 2 Decay", "q31_unipolar", 0.14, "env2Decay"),
    _spec("env2_sustain", "Env 2 Sustain", "q31_unipolar", 0.5, "env2Sustain"),
    _spec("env2_release", "Env 2 Release", "q31_unipolar", 0.9, "env2Release"),
    _spec("env3_attack", "Env 3 Attack", "q31_unipolar", 0.0, "env3Attack"),
    _spec("env3_decay", "Env 3 Decay", "q31_unipolar", 0.0, "env3Decay"),
    _spec("env3_sustain", "Env 3 Sustain", "q31_unipolar", 1.0, "env3Sustain"),
    _spec("env3_release", "Env 3 Release", "q31_unipolar", 0.0, "env3Release"),
    _spec("env4_attack", "Env 4 Attack", "q31_unipolar", 0.0, "env4Attack"),
    _spec("env4_decay", "Env 4 Decay", "q31_unipolar", 0.0, "env4Decay"),
    _spec("env4_sustain", "Env 4 Sustain", "q31_unipolar", 1.0, "env4Sustain"),
    _spec("env4_release", "Env 4 Release", "q31_unipolar", 0.0, "env4Release"),
    _spec("lfo1_rate", "LFO 1 Rate", "q31_unipolar", 0.6, "lfo1Rate"),
    _spec("lfo2_rate", "LFO 2 Rate", "q31_unipolar", 0.5, "lfo2Rate"),
    _spec("lfo3_rate", "LFO 3 Rate", "q31_unipolar", 0.6, "lfo3Rate"),
    _spec("lfo4_rate", "LFO 4 Rate", "q31_unipolar", 0.5, "lfo4Rate"),
    _spec("arp_rate", "Arp Rate", "q31_unipolar", 0.5, "arpeggiatorRate", "arpRate"),
    _spec("arp_gate", "Arp Gate", "q31_unipolar", 0.5, "arpeggiatorGate", "arpGate"),
    _spec("modfx_rate", "ModFX Rate", "q31_unipolar", 0.5, "modFXRate"),
    _spec("modfx_depth", "ModFX Depth", "q31_unipolar", 0.5, "modFXDepth"),
    _spec("modfx_feedback", "ModFX Feedback", "q31_unipolar", 0.0, "modFXFeedback"),
    _spec("modfx_offset", "ModFX Offset", "q31_unipolar", 0.5, "modFXOffset"),
    _spec("delay_rate", "Delay Rate", "q31_unipolar", 0.5, "delayRate"),
    _spec("delay_feedback", "Delay Feedback", "q31_unipolar", 0.0, "delayFeedback"),
    _spec("reverb_amount", "Reverb Amount", "q31_unipolar", 0.0, "reverbAmount"),
    _spec("srr", "Sample Rate Reduction", "q31_unipolar", 0.0, "sampleRateReduction"),
    _spec("bitcrush", "Bitcrushing", "q31_unipolar", 0.0, "bitCrush"),
    _spec("bass", "EQ Bass", "q31_bipolar", 0.5, "bass"),
    _spec("treble", "EQ Treble", "q31_bipolar", 0.5, "treble"),
    _spec("stutter_rate", "Stutter Rate", "q31_unipolar", 0.5, "stutterRate"),
    _spec("comp_thresh", "Compressor Threshold", "q31_positive", 0.0, "compressorThreshold"),
    _spec("sidechain_shape", "Sidechain Shape", "q31_unipolar", _h("0xDC28F5B2"), "sidechainCompressorShape", "compressorShape"),
)

_FX_SPECS: tuple[Vst3ParamSpec, ...] = (
    _spec("lpf_freq", "LPF Frequency", "q31_unipolar", 1.0, "lpfFrequency"),
    _spec("lpf_res", "LPF Resonance", "q31_unipolar", 0.0, "lpfResonance"),
    _spec("lpf_morph", "LPF Morph", "q31_unipolar", 0.0, "lpfMorph"),
    _spec("hpf_freq", "HPF Frequency", "q31_unipolar", 0.0, "hpfFrequency"),
    _spec("hpf_res", "HPF Resonance", "q31_unipolar", 0.0, "hpfResonance"),
    _spec("hpf_morph", "HPF Morph", "q31_unipolar", 0.0, "hpfMorph"),
    _spec("wavefold", "Wavefold", "q31_unipolar", 0.0, "waveFold"),
    _spec("srr", "Sample Rate Reduction", "q31_unipolar", 0.0, "sampleRateReduction"),
    _spec("bitcrush", "Bitcrushing", "q31_unipolar", 0.0, "bitCrush"),
    _spec("modfx_rate", "ModFX Rate", "q31_unipolar", 0.375, "modFXRate"),
    _spec("modfx_depth", "ModFX Depth", "q31_unipolar", 0.5, "modFXDepth"),
    _spec("modfx_feedback", "ModFX Feedback", "q31_unipolar", 0.0, "modFXFeedback"),
    _spec("modfx_offset", "ModFX Offset", "q31_unipolar", 0.5, "modFXOffset"),
    _spec("bass", "EQ Bass", "q31_bipolar", 0.5, "bass"),
    _spec("treble", "EQ Treble", "q31_bipolar", 0.5, "treble"),
    _spec("bass_freq", "EQ Bass Freq", "q31_unipolar", 0.5, "bassFrequency", "bassFreq"),
    _spec("treble_freq", "EQ Treble Freq", "q31_unipolar", 0.5, "trebleFrequency", "trebleFreq"),
    _spec("delay_rate", "Delay Rate", "q31_unipolar", 0.5, "delayRate"),
    _spec("delay_amount", "Delay Feedback", "q31_unipolar", 0.0, "delayFeedback"),
    _spec("stutter_rate", "Stutter Rate", "q31_unipolar", 0.5, "stutterRate"),
    _spec("reverb_amount", "Reverb Send", "q31_unipolar", 0.0, "reverbAmount"),
    _spec("comp_thresh", "Compressor Threshold", "q31_positive", 0.0, "compressorThreshold"),
    _spec("sidechain_duck", "Sidechain Duck Amount", "q31_unipolar", 0.0, "sidechainCompressorVolume"),
    _spec("sidechain_shape", "Sidechain Shape", "q31_unipolar", _h("0xDC28F5B2"), "sidechainCompressorShape", "compressorShape"),
)

DELUGE_SYNTH_PARAM_MAP: dict[str, Vst3ParamSpec] = {
    alias: spec for spec in _SYNTH_SPECS for alias in spec.deluge_aliases
}
DELUGE_FX_PARAM_MAP: dict[str, Vst3ParamSpec] = {
    alias: spec for spec in _FX_SPECS for alias in spec.deluge_aliases
}
DELUGE_SYNTH_SPECS_BY_APVTS_ID: dict[str, Vst3ParamSpec] = {s.apvts_id: s for s in _SYNTH_SPECS}
DELUGE_FX_SPECS_BY_APVTS_ID: dict[str, Vst3ParamSpec] = {s.apvts_id: s for s in _FX_SPECS}

_SYNTH_INJECTED_DEFAULTS: dict[str, float] = {
    "volume": _h(_DEFAULT_VOLUME),
    "pan": scale_deluge_q31_to_vst3_norm(hex_to_int32(_DEFAULT_PAN), "q31_bipolar"),
    "lpf_freq": _h(_DEFAULT_LPF_FREQUENCY),
    "lpf_res": _h(_DEFAULT_LPF_RESONANCE),
    "env1_attack": _h(_DEFAULT_ENVELOPE1["attack"]),
    "env1_decay": _h(_DEFAULT_ENVELOPE1["decay"]),
    "env1_sustain": _h(_DEFAULT_ENVELOPE1["sustain"]),
    "env1_release": _h(_DEFAULT_ENVELOPE1["release"]),
}

_FX_PRESET_DEFAULTS: dict[str, float] = {
    "lpf_freq": scale_deluge_q31_to_vst3_norm(_INT32_MAX, "q31_unipolar"),
    "lpf_res": scale_deluge_q31_to_vst3_norm(_INT32_MIN, "q31_unipolar"),
    "lpf_morph": scale_deluge_q31_to_vst3_norm(_INT32_MIN, "q31_unipolar"),
    "hpf_freq": scale_deluge_q31_to_vst3_norm(_INT32_MIN, "q31_unipolar"),
    "hpf_res": scale_deluge_q31_to_vst3_norm(_INT32_MIN, "q31_unipolar"),
    "hpf_morph": scale_deluge_q31_to_vst3_norm(_INT32_MIN, "q31_unipolar"),
    "wavefold": 0.0,
    "srr": scale_deluge_q31_to_vst3_norm(_INT32_MIN, "q31_unipolar"),
    "bitcrush": scale_deluge_q31_to_vst3_norm(_INT32_MIN, "q31_unipolar"),
    "modfx_rate": scale_deluge_q31_to_vst3_norm(-536870912, "q31_unipolar"),
    "modfx_depth": scale_deluge_q31_to_vst3_norm(0, "q31_unipolar"),
    "modfx_feedback": scale_deluge_q31_to_vst3_norm(_INT32_MIN, "q31_unipolar"),
    "modfx_offset": scale_deluge_q31_to_vst3_norm(0, "q31_unipolar"),
    "bass": scale_deluge_q31_to_vst3_norm(0, "q31_bipolar"),
    "treble": scale_deluge_q31_to_vst3_norm(0, "q31_bipolar"),
    "bass_freq": scale_deluge_q31_to_vst3_norm(0, "q31_unipolar"),
    "treble_freq": scale_deluge_q31_to_vst3_norm(0, "q31_unipolar"),
    "delay_rate": scale_deluge_q31_to_vst3_norm(0, "q31_unipolar"),
    "delay_amount": scale_deluge_q31_to_vst3_norm(_INT32_MIN, "q31_unipolar"),
    "stutter_rate": scale_deluge_q31_to_vst3_norm(0, "q31_unipolar"),
    "reverb_amount": scale_deluge_q31_to_vst3_norm(_INT32_MIN, "q31_unipolar"),
    "comp_thresh": 0.0,
    "sidechain_duck": 0.0,
    "sidechain_shape": scale_deluge_q31_to_vst3_norm(-601295438, "q31_unipolar"),
}


def resolve_vst3_param_spec(plugin_kind: str, deluge_param_name: str) -> Vst3ParamSpec | None:
    """Resolve a Deluge XML param name to its `Vst3ParamSpec` for `deluge-synth` or `deluge-fx`."""
    if plugin_kind == "deluge-synth":
        return DELUGE_SYNTH_PARAM_MAP.get(deluge_param_name)
    if plugin_kind == "deluge-fx":
        return DELUGE_FX_PARAM_MAP.get(deluge_param_name)
    return None


def resolve_vst3_spec_by_apvts_id(plugin_kind: str, apvts_id: str) -> Vst3ParamSpec | None:
    """Resolve an APVTS ID (e.g. `'lpf_freq'`) to its `Vst3ParamSpec`."""
    if plugin_kind == "deluge-synth":
        return DELUGE_SYNTH_SPECS_BY_APVTS_ID.get(apvts_id)
    if plugin_kind == "deluge-fx":
        return DELUGE_FX_SPECS_BY_APVTS_ID.get(apvts_id)
    return None


def _resolve_fx_baseline_norm(
    spec: Vst3ParamSpec,
    merged: Mapping[str, ParamCurve],
    audio_compressor: CompressorSpec | None,
    sidechain: SidechainSpec | None,
    *,
    cable_duck_norm: float = 0.0,
) -> float:
    raw_val: int | None = None
    for alias in spec.deluge_aliases:
        curve = merged.get(alias)
        if curve is not None:
            raw_val = int(curve.current_value)
            break

    if spec.apvts_id == "comp_thresh":
        spec_thresh = max(0, int(audio_compressor.thresh)) if audio_compressor is not None else 0
        param_thresh = max(0, raw_val) if raw_val is not None else 0
        return scale_deluge_q31_to_vst3_norm(max(spec_thresh, param_thresh), "q31_positive")
    if spec.apvts_id == "sidechain_duck":
        if raw_val is not None and raw_val > _INT32_MIN:
            return scale_deluge_q31_to_vst3_norm(raw_val, "q31_unipolar")
        if sidechain is not None and sidechain.volume > 0:
            return max(0.0, min(1.0, float(sidechain.volume) / 2147483647.0))
        if cable_duck_norm > 0.0:
            return max(0.0, min(1.0, float(cable_duck_norm)))
        return 0.0
    if raw_val is not None:
        return scale_deluge_q31_to_vst3_norm(raw_val, spec.scaling)
    return _FX_PRESET_DEFAULTS.get(spec.apvts_id, spec.default_norm)


def resolve_vst3_param_baseline_norm(
    plugin_kind: str,
    spec: Vst3ParamSpec,
    output: OutputTrack,
) -> float:
    """Compute exact `.vstpreset` baseline normalized `[0.0, 1.0]` value for `spec` on `output`."""
    merged = merged_output_params(output)
    if plugin_kind == "deluge-fx":
        return _resolve_fx_baseline_norm(
            spec,
            merged,
            output.audio_compressor,
            output.sidechain,
        )

    raw_val: int | None = None
    for alias in spec.deluge_aliases:
        curve = merged.get(alias)
        if curve is not None:
            raw_val = int(curve.current_value)
            break
    if raw_val is not None:
        return scale_deluge_q31_to_vst3_norm(raw_val, spec.scaling)
    return _SYNTH_INJECTED_DEFAULTS.get(spec.apvts_id, spec.default_norm)


def resolve_drum_vst3_param_baseline_norm(
    spec: Vst3ParamSpec,
    drum: SampleDrum,
) -> float:
    """Compute exact `.vstpreset` baseline normalized `[0.0, 1.0]` value for `spec` on `drum`."""
    return _resolve_fx_baseline_norm(
        spec,
        merged_drum_params(drum),
        drum.audio_compressor,
        drum.sidechain,
        cable_duck_norm=drum_sidechain_duck_amount(drum),
    )
