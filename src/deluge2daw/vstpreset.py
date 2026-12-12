"""VST3 `.vstpreset` binary codec, `DVST` v2 Comp envelope, and DelugeSynth plugin identity constants."""

from __future__ import annotations

from collections.abc import Sequence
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


# ---------------------------------------------------------------------------
# DVST v2 `Comp` Payload Envelope (embedded wavetables & samples)
# ---------------------------------------------------------------------------

DVST_MAGIC = b"DVST"
DVST_VERSION = 2
DVST_HEADER_SIZE = 24
ASSET_KIND_AUTO = 0
ASSET_KIND_SAMPLE = 1
ASSET_KIND_WAVETABLE = 2
ASSET_ENCODING_RAW = 0

MAX_EMBEDDED_XML_BYTES = 16 * 1024 * 1024
MAX_EMBEDDED_ASSETS = 64
MAX_EMBEDDED_ASSET_BYTES = 32 * 1024 * 1024
MAX_EMBEDDED_TOTAL_BYTES = 64 * 1024 * 1024
MAX_EMBEDDED_KEY_BYTES = 1024

_DVST_HEADER_STRUCT = struct.Struct("<4sIIIII")
_DVST_ASSET_HEADER_STRUCT = struct.Struct("<HBBI")
_SLASH_RUN_RE = re.compile(r"/+")
_ASCII_LOWER_TRANS = str.maketrans(
    "ABCDEFGHIJKLMNOPQRSTUVWXYZ",
    "abcdefghijklmnopqrstuvwxyz",
)


def ascii_lower_key(text: str) -> str:
    """Lowercase ASCII A-Z only, matching C++ `asciiLower`."""
    return text.translate(_ASCII_LOWER_TRANS)


_ascii_lower = ascii_lower_key


@dataclass(frozen=True)
class EmbeddedAudioAsset:
    """Single audio file embedded inside a `DVST` v2 `Comp` state payload."""

    key: str
    kind: int = ASSET_KIND_AUTO
    data: bytes = b""
    encoding: int = ASSET_ENCODING_RAW


def canonicalize_embedded_asset_key(raw_path: str) -> str:
    """Normalize a Deluge asset key identically to C++ `canonicalizeAssetKey`."""
    if not isinstance(raw_path, str):
        raise TypeError("raw_path must be a str")
    if "\x00" in raw_path:
        raise ValueError("Asset key must not contain NUL bytes")
    cleaned = raw_path.strip(" \t\r\n\f\v").replace("\\", "/")
    cleaned = _SLASH_RUN_RE.sub("/", cleaned)
    return cleaned.lstrip("/")


def _validate_asset_key_bytes(raw_key: str) -> tuple[str, bytes]:
    key = canonicalize_embedded_asset_key(raw_key)
    key_bytes = key.encode("utf-8")
    if not (1 <= len(key_bytes) <= MAX_EMBEDDED_KEY_BYTES):
        raise ValueError(
            f"Embedded asset key length {len(key_bytes)} out of bounds [1, {MAX_EMBEDDED_KEY_BYTES}]: {raw_key!r}"
        )
    return key, key_bytes


def build_deluge_synth_comp_state(
    state_xml: str,
    assets: Sequence[EmbeddedAudioAsset] = (),
) -> bytes:
    """Serialize `<delugeVstState>` XML (v1 when no assets, `DVST` v2 envelope when assets > 0)."""
    if not isinstance(state_xml, str):
        raise TypeError("state_xml must be a str")
    xml_bytes = state_xml.encode("utf-8")
    if not assets:
        return xml_bytes

    if len(xml_bytes) > MAX_EMBEDDED_XML_BYTES:
        raise ValueError(
            f"Embedded XML length {len(xml_bytes)} exceeds MAX_EMBEDDED_XML_BYTES={MAX_EMBEDDED_XML_BYTES}"
        )
    if len(assets) > MAX_EMBEDDED_ASSETS:
        raise ValueError(
            f"Embedded asset count {len(assets)} exceeds MAX_EMBEDDED_ASSETS={MAX_EMBEDDED_ASSETS}"
        )

    prepared: list[tuple[str, bytes, int, int, bytes]] = []
    seen_lower: set[str] = set()
    total_asset_bytes = 0
    for asset in assets:
        if not isinstance(asset, EmbeddedAudioAsset):
            raise TypeError("assets elements must be EmbeddedAudioAsset")
        key, key_bytes = _validate_asset_key_bytes(asset.key)
        lowered = _ascii_lower(key)
        if lowered in seen_lower:
            raise ValueError(f"Duplicate embedded asset key (case-insensitive): {key!r}")
        seen_lower.add(lowered)

        if asset.kind not in (ASSET_KIND_AUTO, ASSET_KIND_SAMPLE, ASSET_KIND_WAVETABLE):
            raise ValueError(f"Invalid asset kind {asset.kind} for {key!r}")
        if asset.encoding != ASSET_ENCODING_RAW:
            raise ValueError(f"Unsupported asset encoding {asset.encoding} for {key!r}")
        if not isinstance(asset.data, (bytes, bytearray, memoryview)):
            raise TypeError(f"Asset data must be bytes-like for {key!r}")
        data_bytes = bytes(asset.data)
        if not (1 <= len(data_bytes) <= MAX_EMBEDDED_ASSET_BYTES):
            raise ValueError(
                f"Embedded asset data length {len(data_bytes)} out of bounds "
                f"[1, {MAX_EMBEDDED_ASSET_BYTES}] for {key!r}"
            )
        total_asset_bytes += len(data_bytes)
        if total_asset_bytes > MAX_EMBEDDED_TOTAL_BYTES:
            raise ValueError(
                f"Total embedded asset bytes {total_asset_bytes} exceeds "
                f"MAX_EMBEDDED_TOTAL_BYTES={MAX_EMBEDDED_TOTAL_BYTES}"
            )
        prepared.append((key, key_bytes, asset.kind, asset.encoding, data_bytes))

    prepared.sort(key=lambda item: _ascii_lower(item[0]))

    parts = [
        _DVST_HEADER_STRUCT.pack(
            DVST_MAGIC,
            DVST_VERSION,
            0,
            len(xml_bytes),
            len(prepared),
            0,
        ),
        xml_bytes,
    ]
    for _key, key_bytes, kind, encoding, data_bytes in prepared:
        parts.append(
            _DVST_ASSET_HEADER_STRUCT.pack(len(key_bytes), kind, encoding, len(data_bytes))
        )
        parts.append(key_bytes)
        parts.append(data_bytes)
    return b"".join(parts)


def parse_deluge_synth_comp_state(
    comp_bytes: bytes,
) -> tuple[str, tuple[EmbeddedAudioAsset, ...]]:
    """Parse a `Comp` chunk payload (plain v1 UTF-8 XML or `DVST` v2 binary envelope)."""
    if not isinstance(comp_bytes, (bytes, bytearray, memoryview)):
        raise TypeError("comp_bytes must be bytes-like")
    buf = bytes(comp_bytes)
    if not buf.startswith(DVST_MAGIC):
        try:
            return buf.decode("utf-8"), ()
        except UnicodeDecodeError as exc:
            raise ValueError("Invalid UTF-8 in v1 Comp state XML") from exc

    total_len = len(buf)
    if total_len < DVST_HEADER_SIZE:
        raise ValueError(
            f"Truncated DVST header: {total_len} bytes < {DVST_HEADER_SIZE}"
        )

    magic, version, flags, xml_length, asset_count, reserved = _DVST_HEADER_STRUCT.unpack_from(
        buf, 0
    )
    if magic != DVST_MAGIC:
        raise ValueError(f"Invalid DVST magic {magic!r}")
    if version != DVST_VERSION:
        raise ValueError(f"Unsupported DVST version {version}; expected {DVST_VERSION}")
    if flags != 0:
        raise ValueError(f"Unsupported non-zero DVST flags={flags}")
    if reserved != 0:
        raise ValueError(f"Unsupported non-zero DVST reserved={reserved}")
    if xml_length > MAX_EMBEDDED_XML_BYTES:
        raise ValueError(
            f"DVST xml_length={xml_length} exceeds MAX_EMBEDDED_XML_BYTES={MAX_EMBEDDED_XML_BYTES}"
        )
    if asset_count > MAX_EMBEDDED_ASSETS:
        raise ValueError(
            f"DVST asset_count={asset_count} exceeds MAX_EMBEDDED_ASSETS={MAX_EMBEDDED_ASSETS}"
        )

    offset = DVST_HEADER_SIZE
    if offset + xml_length > total_len:
        raise ValueError(
            f"Truncated DVST XML payload: need {offset + xml_length} bytes, have {total_len}"
        )
    try:
        state_xml = buf[offset : offset + xml_length].decode("utf-8")
    except UnicodeDecodeError as exc:
        raise ValueError("Invalid UTF-8 in DVST XML payload") from exc
    offset += xml_length

    assets: list[EmbeddedAudioAsset] = []
    seen_lower: set[str] = set()
    total_asset_bytes = 0
    for idx in range(asset_count):
        if offset + _DVST_ASSET_HEADER_STRUCT.size > total_len:
            raise ValueError(
                f"Truncated DVST asset record header at index {idx}: offset={offset}, total={total_len}"
            )
        key_length, kind, encoding, data_length = _DVST_ASSET_HEADER_STRUCT.unpack_from(
            buf, offset
        )
        offset += _DVST_ASSET_HEADER_STRUCT.size

        if not (1 <= key_length <= MAX_EMBEDDED_KEY_BYTES):
            raise ValueError(
                f"Invalid DVST asset key_length={key_length} at index {idx}"
            )
        if kind not in (ASSET_KIND_AUTO, ASSET_KIND_SAMPLE, ASSET_KIND_WAVETABLE):
            raise ValueError(f"Invalid DVST asset kind={kind} at index {idx}")
        if encoding != ASSET_ENCODING_RAW:
            raise ValueError(f"Unsupported DVST asset encoding={encoding} at index {idx}")
        if not (1 <= data_length <= MAX_EMBEDDED_ASSET_BYTES):
            raise ValueError(
                f"Invalid DVST asset data_length={data_length} at index {idx}"
            )
        total_asset_bytes += data_length
        if total_asset_bytes > MAX_EMBEDDED_TOTAL_BYTES:
            raise ValueError(
                f"DVST total asset payload {total_asset_bytes} exceeds "
                f"MAX_EMBEDDED_TOTAL_BYTES={MAX_EMBEDDED_TOTAL_BYTES}"
            )
        if offset + key_length + data_length > total_len:
            raise ValueError(
                f"Truncated DVST asset body at index {idx}: need {offset + key_length + data_length}, have {total_len}"
            )

        raw_key_bytes = buf[offset : offset + key_length]
        offset += key_length
        if b"\x00" in raw_key_bytes:
            raise ValueError(f"DVST asset key at index {idx} contains NUL byte")
        try:
            decoded_key = raw_key_bytes.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise ValueError(f"Invalid UTF-8 in DVST asset key at index {idx}") from exc

        canon_key = canonicalize_embedded_asset_key(decoded_key)
        if not canon_key or len(canon_key.encode("utf-8")) > MAX_EMBEDDED_KEY_BYTES:
            raise ValueError(f"Invalid empty/oversized DVST asset key at index {idx}: {decoded_key!r}")
        lowered = _ascii_lower(canon_key)
        if lowered in seen_lower:
            raise ValueError(f"Duplicate DVST asset key (case-insensitive): {canon_key!r}")
        seen_lower.add(lowered)

        data_bytes = buf[offset : offset + data_length]
        offset += data_length
        assets.append(
            EmbeddedAudioAsset(
                key=canon_key,
                kind=kind,
                data=data_bytes,
                encoding=encoding,
            )
        )

    if offset != total_len:
        raise ValueError(
            f"Trailing unexpected bytes after DVST v2 payload: {total_len - offset} bytes"
        )

    return state_xml, tuple(assets)
