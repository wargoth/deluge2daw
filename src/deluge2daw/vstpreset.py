"""VST3 `.vstpreset` binary codec and DelugeSynth plugin identity constants."""

from __future__ import annotations

from dataclasses import dataclass
import re
import struct

DELUGE_SYNTH_NAME = "DelugeSynth"
DELUGE_SYNTH_VENDOR = "DelugeVST"
DELUGE_SYNTH_VERSION = "0.1.0"
DELUGE_SYNTH_COMPONENT_CID = "ABCDEF019182FAEB446C7567446C7379"

DELUGE_FX_NAME = "DelugeFX"
DELUGE_FX_VENDOR = "DelugeVST"
DELUGE_FX_VERSION = "0.1.0"
DELUGE_FX_COMPONENT_CID = "ABCDEF019182FAEB446C7567446C6678"

VSTPRESET_MAGIC = b"VST3"
VSTPRESET_LIST_ID = b"List"
VSTPRESET_VERSION = 1
VSTPRESET_HEADER_SIZE = 48

_HEADER_STRUCT = struct.Struct("<4si32sq")
_LIST_HEADER_STRUCT = struct.Struct("<4si")
_LIST_ENTRY_STRUCT = struct.Struct("<4sqq")
_CID_RE = re.compile(r"^[0-9A-Fa-f]{32}$")
_CHUNK_ID_RE = re.compile(r"^[A-Za-z0-9]{4}$")


def juce_vst3_param_id(apvts_id: str) -> int:
    """Exact port of JUCE 8 `VST3ClientExtensions::convertJuceParameterId(id, true)`."""
    h = 0
    for ch in apvts_id:
        h = (31 * h + ord(ch)) & 0xFFFFFFFF
    return h & 0x7FFFFFFF


@dataclass(frozen=True)
class VstPreset:
    """Parsed Steinberg `.vstpreset` binary container."""

    version: int
    class_id: str
    chunks: dict[str, bytes]


def _normalize_class_id(class_id: str) -> str:
    if not isinstance(class_id, str) or not _CID_RE.fullmatch(class_id):
        raise ValueError(
            f"Invalid VST3 class_id {class_id!r}: expected 32 hexadecimal ASCII characters"
        )
    return class_id.upper()


def build_vstpreset_bytes(
    class_id: str,
    component_state: bytes,
    controller_state: bytes | None = None,
    meta_info: bytes | None = None,
) -> bytes:
    """Serialize component (and optional controller / metadata) chunks into `.vstpreset` bytes."""
    cid = _normalize_class_id(class_id)
    if not isinstance(component_state, (bytes, bytearray, memoryview)):
        raise TypeError("component_state must be bytes-like")

    chunk_specs: list[tuple[bytes, bytes]] = [(b"Comp", bytes(component_state))]
    if controller_state is not None:
        if not isinstance(controller_state, (bytes, bytearray, memoryview)):
            raise TypeError("controller_state must be bytes-like")
        chunk_specs.append((b"Cont", bytes(controller_state)))
    if meta_info is not None:
        if not isinstance(meta_info, (bytes, bytearray, memoryview)):
            raise TypeError("meta_info must be bytes-like")
        chunk_specs.append((b"Info", bytes(meta_info)))

    offset = VSTPRESET_HEADER_SIZE
    entries: list[tuple[bytes, int, int]] = []
    data_parts: list[bytes] = []
    for chunk_id, payload in chunk_specs:
        size = len(payload)
        entries.append((chunk_id, offset, size))
        data_parts.append(payload)
        offset += size

    list_offset = offset
    header = _HEADER_STRUCT.pack(
        VSTPRESET_MAGIC,
        VSTPRESET_VERSION,
        cid.encode("ascii"),
        list_offset,
    )
    list_header = _LIST_HEADER_STRUCT.pack(VSTPRESET_LIST_ID, len(entries))
    list_entries = b"".join(_LIST_ENTRY_STRUCT.pack(cid_b, off, sz) for cid_b, off, sz in entries)
    return b"".join([header, *data_parts, list_header, list_entries])


def parse_vstpreset_bytes(data: bytes) -> VstPreset:
    """Parse and structurally validate `.vstpreset` bytes."""
    if not isinstance(data, (bytes, bytearray, memoryview)):
        raise TypeError("data must be bytes-like")
    buf = bytes(data)
    total_len = len(buf)
    if total_len < VSTPRESET_HEADER_SIZE:
        raise ValueError(
            f"Truncated .vstpreset: {total_len} bytes < {VSTPRESET_HEADER_SIZE}-byte header"
        )

    magic, version, raw_cid, list_offset = _HEADER_STRUCT.unpack_from(buf, 0)
    if magic != VSTPRESET_MAGIC:
        raise ValueError(f"Invalid .vstpreset magic {magic!r}; expected {VSTPRESET_MAGIC!r}")
    if version != VSTPRESET_VERSION:
        raise ValueError(f"Unsupported .vstpreset version {version}; expected {VSTPRESET_VERSION}")

    try:
        cid_str = raw_cid.decode("ascii")
    except UnicodeDecodeError as exc:
        raise ValueError("Invalid non-ASCII class_id in .vstpreset header") from exc
    cid = _normalize_class_id(cid_str)

    if list_offset < VSTPRESET_HEADER_SIZE or list_offset + _LIST_HEADER_STRUCT.size > total_len:
        raise ValueError(
            f"Out-of-bounds .vstpreset list_offset={list_offset} for {total_len}-byte buffer"
        )

    list_magic, entry_count = _LIST_HEADER_STRUCT.unpack_from(buf, list_offset)
    if list_magic != VSTPRESET_LIST_ID:
        raise ValueError(
            f"Invalid .vstpreset chunk list header {list_magic!r}; expected {VSTPRESET_LIST_ID!r}"
        )
    if entry_count <= 0:
        raise ValueError(f"Invalid .vstpreset entry_count={entry_count}; expected >= 1")

    entries_start = list_offset + _LIST_HEADER_STRUCT.size
    entries_end = entries_start + entry_count * _LIST_ENTRY_STRUCT.size
    if entries_end > total_len:
        raise ValueError(
            f"Truncated .vstpreset chunk list: need {entries_end} bytes, have {total_len}"
        )

    chunks: dict[str, bytes] = {}
    for i in range(entry_count):
        pos = entries_start + i * _LIST_ENTRY_STRUCT.size
        raw_chunk_id, chunk_offset, chunk_size = _LIST_ENTRY_STRUCT.unpack_from(buf, pos)
        try:
            chunk_id = raw_chunk_id.decode("ascii")
        except UnicodeDecodeError as exc:
            raise ValueError(f"Non-ASCII chunk ID {raw_chunk_id!r} at entry {i}") from exc
        if not _CHUNK_ID_RE.fullmatch(chunk_id):
            raise ValueError(f"Invalid chunk ID {chunk_id!r} at entry {i}")
        if chunk_offset < VSTPRESET_HEADER_SIZE or chunk_size < 0:
            raise ValueError(
                f"Invalid chunk bounds for {chunk_id!r}: offset={chunk_offset}, size={chunk_size}"
            )
        if chunk_offset + chunk_size > list_offset or chunk_offset + chunk_size > total_len:
            raise ValueError(
                f"Out-of-bounds chunk {chunk_id!r}: offset={chunk_offset}, size={chunk_size}, "
                f"list_offset={list_offset}, total_len={total_len}"
            )
        if chunk_id in chunks:
            raise ValueError(f"Duplicate chunk ID {chunk_id!r} in .vstpreset")
        chunks[chunk_id] = buf[chunk_offset : chunk_offset + chunk_size]

    return VstPreset(version=version, class_id=cid, chunks=chunks)
