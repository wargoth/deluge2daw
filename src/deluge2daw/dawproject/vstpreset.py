"""Backward-compatible re-exports of VST3 `.vstpreset` codec and DelugeSynth/DelugeFX constants."""

from deluge2daw.vstpreset import (
    DELUGE_FX_COMPONENT_CID,
    DELUGE_FX_NAME,
    DELUGE_FX_VENDOR,
    DELUGE_FX_VERSION,
    DELUGE_SYNTH_COMPONENT_CID,
    DELUGE_SYNTH_NAME,
    DELUGE_SYNTH_VENDOR,
    DELUGE_SYNTH_VERSION,
    VSTPRESET_HEADER_SIZE,
    VSTPRESET_LIST_ID,
    VSTPRESET_MAGIC,
    VSTPRESET_VERSION,
    VstPreset,
    build_vstpreset_bytes,
    juce_vst3_param_id,
    parse_vstpreset_bytes,
)

__all__ = [
    "DELUGE_FX_COMPONENT_CID",
    "DELUGE_FX_NAME",
    "DELUGE_FX_VENDOR",
    "DELUGE_FX_VERSION",
    "DELUGE_SYNTH_COMPONENT_CID",
    "DELUGE_SYNTH_NAME",
    "DELUGE_SYNTH_VENDOR",
    "DELUGE_SYNTH_VERSION",
    "VSTPRESET_HEADER_SIZE",
    "VSTPRESET_LIST_ID",
    "VSTPRESET_MAGIC",
    "VSTPRESET_VERSION",
    "VstPreset",
    "build_vstpreset_bytes",
    "juce_vst3_param_id",
    "parse_vstpreset_bytes",
]
