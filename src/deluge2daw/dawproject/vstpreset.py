"""Backward-compatible re-exports of VST3 `.vstpreset` codec and DelugeSynth constants."""

from deluge2daw.vstpreset import (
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
    parse_vstpreset_bytes,
)

__all__ = [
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
    "parse_vstpreset_bytes",
]
