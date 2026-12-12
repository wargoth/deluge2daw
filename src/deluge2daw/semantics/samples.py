"""WS4.1: Sample path resolution, WAV/AIFF header inspection, AIFF->WAV conversion, and PCM frame reversal."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import math
from pathlib import Path
import re
import struct

_ASCII_WHITESPACE = " \t\r\n\f\v"
_SLUG_INVALID_RE: re.Pattern[str] = re.compile(r"[^A-Za-z0-9_-]+")

# WAVE_FORMAT_EXTENSIBLE SubFormat GUID prefixes (first 4 bytes little-endian)
_KSDATAFORMAT_SUBTYPE_PCM_TAG = 1
_KSDATAFORMAT_SUBTYPE_IEEE_FLOAT_TAG = 3


@dataclass(frozen=True)
class AudioFileInfo:
    """Detailed audio header metadata extracted from a WAV (RIFF/RF64) or AIFF/AIFC file."""

    channels: int = 2
    sample_rate: int = 44100
    num_frames: int = 0
    duration_sec: float = 0.0
    bit_depth: int = 16
    sample_format: str = "pcm"  # "pcm" | "float"
    container_format: str = "wav"  # "wav" | "aiff"


def normalize_deluge_sample_path(raw_path: str) -> str:
    """Normalize a Deluge SD-card sample path (`\\` -> `/`, strip leading slashes, collapse `//`)."""
    raw = raw_path or ""
    if "\x00" in raw:
        raise ValueError("Sample path must not contain NUL bytes")
    cleaned = raw.strip(_ASCII_WHITESPACE).replace("\\", "/")
    cleaned = re.sub(r"/+", "/", cleaned)
    while cleaned.startswith("/"):
        cleaned = cleaned[1:]
    return cleaned


def sanitize_archive_sample_path(deluge_path: str, *, reversed: bool = False) -> str:
    """Convert a Deluge relative sample path into a safe ZIP archive entry path under `audio/`."""
    norm = normalize_deluge_sample_path(deluge_path)
    if not norm:
        return ""
    p = Path(norm)
    stem_parts = [re.sub(r"[^A-Za-z0-9_.-]+", "_", part) for part in p.parts]
    rel_flat = "_".join(stem_parts)
    if rel_flat.lower().endswith((".aif", ".aiff", ".wav")):
        base_stem = rel_flat.rsplit(".", 1)[0]
    else:
        base_stem = rel_flat
    suffix = "_rev.wav" if reversed else ".wav"
    return f"audio/{base_stem}{suffix}"


def format_bundled_audio_path(
    raw_path: str,
    ext: str | None = None,
    *,
    reversed: bool = False,
) -> str:
    """Format a deterministic bundled audio path `audio/<slug>__<sha1_8>.<ext>` (or `<slug>_rev__<sha1_8>.<ext>`)."""
    norm = normalize_deluge_sample_path(raw_path)
    p = Path(norm) if norm else Path("sample.wav")
    slug = _SLUG_INVALID_RE.sub("_", p.stem).strip("_") or "sample"
    if reversed and not slug.endswith("_rev"):
        slug = f"{slug}_rev"
    hash_input = f"{norm}#rev" if reversed else norm
    sha1_8 = hashlib.sha1(hash_input.encode("utf-8")).hexdigest()[:8]

    if ext is not None:
        clean_ext = ext.lstrip(".").lower() or "wav"
    else:
        raw_ext = p.suffix.lstrip(".").lower()
        clean_ext = "wav" if (reversed or raw_ext in ("", "aif", "aiff")) else raw_ext
    return f"audio/{slug}__{sha1_8}.{clean_ext}"


def resolve_sd_path(
    deluge_path: str,
    sd_root: str | Path | None,
) -> Path | None:
    """Case-insensitively resolve a Deluge sample path (`SAMPLES/...`) under `sd_root`."""
    if sd_root is None:
        return None
    norm = normalize_deluge_sample_path(deluge_path)
    if not norm:
        return None

    root_dir = Path(sd_root)
    if not root_dir.exists() or not root_dir.is_dir():
        return None

    def _walk_case_insensitive(base: Path, parts: tuple[str, ...]) -> Path | None:
        curr = base
        for part in parts:
            if not part or part == ".":
                continue
            if part == "..":
                return None
            exact = curr / part
            if exact.exists():
                curr = exact
                continue
            if not curr.is_dir():
                return None
            lowered = part.lower()
            matched: Path | None = None
            try:
                for entry in sorted(curr.iterdir(), key=lambda e: e.name):
                    if entry.name.lower() == lowered:
                        matched = entry
                        break
            except OSError:
                return None
            if matched is None:
                return None
            curr = matched
        return curr if curr.is_file() else None

    rel_parts = Path(norm).parts
    resolved = _walk_case_insensitive(root_dir, rel_parts)
    if resolved is not None:
        return resolved

    # Fallback if sd_root already points directly at the SAMPLES directory
    if len(rel_parts) > 1 and rel_parts[0].lower() == "samples":
        return _walk_case_insensitive(root_dir, rel_parts[1:])
    return None


def _parse_ieee_extended_80(data: bytes) -> float:
    """Decode an 80-bit big-endian IEEE 754 extended float (used in AIFF `COMM` sampleRate)."""
    if len(data) < 10:
        return 44100.0
    expon, hi_mant, lo_mant = struct.unpack(">HII", data[:10])
    sign = -1.0 if (expon & 0x8000) else 1.0
    expon &= 0x7FFF
    if expon == 0 and hi_mant == 0 and lo_mant == 0:
        return 0.0
    if expon == 0x7FFF:
        return 44100.0
    expon -= 16383
    val = hi_mant * math.ldexp(1.0, expon - 31) + lo_mant * math.ldexp(1.0, expon - 63)
    return sign * val


def inspect_audio_metadata(source: str | Path | bytes) -> AudioFileInfo:
    """Inspect WAV (8/16/24/32-bit PCM, 32/64-bit IEEE float) or AIFF/AIFC header metadata."""
    if isinstance(source, bytes):
        raw = source
    else:
        try:
            raw = Path(source).read_bytes()
        except OSError:
            return AudioFileInfo()

    if len(raw) < 12:
        return AudioFileInfo()

    magic = raw[0:4]
    form_type = raw[8:12]

    # RIFF / RF64 WAVE
    if magic in (b"RIFF", b"RF64") and form_type == b"WAVE":
        offset = 12
        channels = 2
        sample_rate = 44100
        bit_depth = 16
        block_align = 4
        sample_format = "pcm"
        data_bytes = 0

        while offset + 8 <= len(raw):
            chunk_id = raw[offset : offset + 4]
            chunk_size = struct.unpack("<I", raw[offset + 4 : offset + 8])[0]
            body_start = offset + 8
            body_end = min(len(raw), body_start + chunk_size)

            if chunk_id == b"fmt " and body_end - body_start >= 16:
                fmt_tag, ch, sr, _, ba, bps = struct.unpack(
                    "<HHIIHH", raw[body_start : body_start + 16]
                )
                channels = max(1, ch)
                sample_rate = max(1, sr)
                bit_depth = max(8, bps)
                block_align = max(1, ba)
                if fmt_tag == 3:
                    sample_format = "float"
                elif fmt_tag == 0xFFFE and body_end - body_start >= 40:
                    subformat_tag = struct.unpack("<I", raw[body_start + 24 : body_start + 28])[0]
                    if subformat_tag == _KSDATAFORMAT_SUBTYPE_IEEE_FLOAT_TAG:
                        sample_format = "float"
                    else:
                        sample_format = "pcm"
                else:
                    sample_format = "pcm"
            elif chunk_id == b"data":
                data_bytes = min(chunk_size, max(0, len(raw) - body_start))
                break

            offset = body_start + chunk_size + (chunk_size & 1)

        if block_align <= 0:
            block_align = max(1, channels * ((bit_depth + 7) // 8))
        num_frames = data_bytes // block_align if block_align > 0 else 0
        dur_sec = num_frames / float(sample_rate) if sample_rate > 0 else 0.0
        return AudioFileInfo(
            channels=channels,
            sample_rate=sample_rate,
            num_frames=num_frames,
            duration_sec=dur_sec,
            bit_depth=bit_depth,
            sample_format=sample_format,
            container_format="wav",
        )

    # FORM AIFF / AIFC
    if magic == b"FORM" and form_type in (b"AIFF", b"AIFC"):
        offset = 12
        channels = 1
        sample_rate = 44100
        bit_depth = 16
        num_frames = 0
        sample_format = "pcm"

        while offset + 8 <= len(raw):
            chunk_id = raw[offset : offset + 4]
            chunk_size = struct.unpack(">I", raw[offset + 4 : offset + 8])[0]
            body_start = offset + 8
            body_end = min(len(raw), body_start + chunk_size)

            if chunk_id == b"COMM" and body_end - body_start >= 18:
                ch, frames, bps = struct.unpack(">hIh", raw[body_start : body_start + 8])
                sr_float = _parse_ieee_extended_80(raw[body_start + 8 : body_start + 18])
                channels = max(1, ch)
                num_frames = max(0, frames)
                bit_depth = max(8, bps)
                sample_rate = max(1, int(round(sr_float)))
                if form_type == b"AIFC" and body_end - body_start >= 22:
                    comp_type = raw[body_start + 18 : body_start + 22]
                    if comp_type in (b"fl32", b"FL32", b"fl64", b"FL64"):
                        sample_format = "float"
                break

            offset = body_start + chunk_size + (chunk_size & 1)

        dur_sec = num_frames / float(sample_rate) if sample_rate > 0 else 0.0
        return AudioFileInfo(
            channels=channels,
            sample_rate=sample_rate,
            num_frames=num_frames,
            duration_sec=dur_sec,
            bit_depth=bit_depth,
            sample_format=sample_format,
            container_format="aiff",
        )

    return AudioFileInfo()


def inspect_audio_file(source: str | Path | bytes) -> tuple[int, int, int, float]:
    """Read WAV or AIFF header and return `(channels, sample_rate, num_frames, duration_sec)`.

    Supports 8/16/24/32-bit PCM and 32-bit IEEE float WAVs as well as AIFF/AIFC.
    Falls back to `(2, 44100, 0, 0.0)` on missing or unreadable files without raising.
    """
    info = inspect_audio_metadata(source)
    return info.channels, info.sample_rate, info.num_frames, info.duration_sec


def aiff_to_wav_bytes(raw: bytes) -> bytes:
    """Convert AIFF/AIFC bytes to canonical little-endian RIFF WAVE bytes (returns WAV bytes unchanged)."""
    if len(raw) >= 12 and raw[0:4] in (b"RIFF", b"RF64") and raw[8:12] == b"WAVE":
        return raw
    if len(raw) < 12 or raw[0:4] != b"FORM" or raw[8:12] not in (b"AIFF", b"AIFC"):
        return raw

    form_type = raw[8:12]
    offset = 12
    channels = 1
    sample_rate = 44100
    bit_depth = 16
    num_frames = 0
    comp_type = b"NONE"
    ssnd_payload = b""

    while offset + 8 <= len(raw):
        chunk_id = raw[offset : offset + 4]
        chunk_size = struct.unpack(">I", raw[offset + 4 : offset + 8])[0]
        body_start = offset + 8
        body_end = min(len(raw), body_start + chunk_size)

        if chunk_id == b"COMM" and body_end - body_start >= 18:
            ch, frames, bps = struct.unpack(">hIh", raw[body_start : body_start + 8])
            sr_float = _parse_ieee_extended_80(raw[body_start + 8 : body_start + 18])
            channels = max(1, ch)
            num_frames = max(0, frames)
            bit_depth = max(8, bps)
            sample_rate = max(1, int(round(sr_float)))
            if form_type == b"AIFC" and body_end - body_start >= 22:
                comp_type = raw[body_start + 18 : body_start + 22]
        elif chunk_id == b"SSND" and body_end - body_start >= 8:
            ssnd_offset = struct.unpack(">I", raw[body_start : body_start + 4])[0]
            pcm_start = body_start + 8 + ssnd_offset
            if pcm_start <= body_end:
                ssnd_payload = raw[pcm_start:body_end]

        offset = body_start + chunk_size + (chunk_size & 1)

    bytes_per_sample = max(1, (bit_depth + 7) // 8)
    block_align = channels * bytes_per_sample
    expected_bytes = num_frames * block_align
    pcm_raw = ssnd_payload[:expected_bytes] if len(ssnd_payload) >= expected_bytes else ssnd_payload.ljust(expected_bytes, b"\x00")

    is_float = comp_type in (b"fl32", b"FL32", b"fl64", b"FL64")
    is_little_endian = comp_type == b"sowt"

    if is_little_endian:
        le_data = pcm_raw
    elif bytes_per_sample == 1:
        # AIFF 8-bit is signed int8; WAV 8-bit is unsigned uint8
        le_data = bytes(((b + 128) & 0xFF) for b in pcm_raw)
    else:
        # Swap big-endian sample words to little-endian
        n_samples = len(pcm_raw) // bytes_per_sample
        out_ba = bytearray(n_samples * bytes_per_sample)
        for b_idx in range(bytes_per_sample):
            out_ba[b_idx::bytes_per_sample] = pcm_raw[
                bytes_per_sample - 1 - b_idx : n_samples * bytes_per_sample : bytes_per_sample
            ]
        le_data = bytes(out_ba)

    fmt_tag = 3 if is_float else 1
    byte_rate = sample_rate * block_align
    fmt_chunk = struct.pack(
        "<4sIHHIIHH",
        b"fmt ",
        16,
        fmt_tag,
        channels,
        sample_rate,
        byte_rate,
        block_align,
        bytes_per_sample * 8,
    )
    data_header = struct.pack("<4sI", b"data", len(le_data))
    pad = b"\x00" if (len(le_data) & 1) else b""
    riff_size = 4 + len(fmt_chunk) + len(data_header) + len(le_data) + len(pad)
    return struct.pack("<4sI4s", b"RIFF", riff_size, b"WAVE") + fmt_chunk + data_header + le_data + pad


def reverse_wav_bytes(audio_bytes: bytes) -> bytes:
    """Deterministically reverse the PCM/float frame order of a WAV (or AIFF) byte stream.

    Satisfies `reverse_wav_bytes(reverse_wav_bytes(wav_bytes)) == wav_bytes` on canonical WAVs
     across 8/16/24/32-bit PCM and 32-bit IEEE float formats.
    """
    wav_raw = aiff_to_wav_bytes(audio_bytes)
    if len(wav_raw) < 12 or wav_raw[0:4] not in (b"RIFF", b"RF64") or wav_raw[8:12] != b"WAVE":
        return wav_raw

    offset = 12
    channels = 2
    bit_depth = 16
    block_align = 4
    data_body_start: int | None = None
    data_body_len = 0

    while offset + 8 <= len(wav_raw):
        chunk_id = wav_raw[offset : offset + 4]
        chunk_size = struct.unpack("<I", wav_raw[offset + 4 : offset + 8])[0]
        body_start = offset + 8
        body_end = min(len(wav_raw), body_start + chunk_size)

        if chunk_id == b"fmt " and body_end - body_start >= 16:
            _, ch, _, _, ba, bps = struct.unpack("<HHIIHH", wav_raw[body_start : body_start + 16])
            channels = max(1, ch)
            bit_depth = max(8, bps)
            block_align = max(1, ba)
        elif chunk_id == b"data":
            data_body_start = body_start
            data_body_len = min(chunk_size, max(0, len(wav_raw) - body_start))
            break

        offset = body_start + chunk_size + (chunk_size & 1)

    if data_body_start is None or data_body_len <= 0:
        return wav_raw

    if block_align <= 0:
        block_align = max(1, channels * ((bit_depth + 7) // 8))

    num_frames = data_body_len // block_align
    if num_frames <= 1:
        return wav_raw

    usable_len = num_frames * block_align
    pcm_slice = wav_raw[data_body_start : data_body_start + usable_len]
    reversed_frames = b"".join(
        pcm_slice[i * block_align : (i + 1) * block_align]
        for i in range(num_frames - 1, -1, -1)
    )

    return (
        wav_raw[:data_body_start]
        + reversed_frames
        + wav_raw[data_body_start + usable_len :]
    )


def ensure_reversed_sample(
    source_path: str | Path,
    output_dir: str | Path | None = None,
) -> Path:
    """Render and write a frame-reversed WAV copy (`<stem>_rev.wav`) for `source_path`."""
    src = Path(source_path)
    if output_dir is not None:
        out_cand = Path(output_dir)
        if out_cand.suffix.lower() == ".wav":
            target = out_cand
        else:
            out_cand.mkdir(parents=True, exist_ok=True)
            stem = src.stem if not src.stem.endswith("_rev") else src.stem
            target = out_cand / f"{stem}_rev.wav"
    else:
        stem = src.stem if not src.stem.endswith("_rev") else src.stem
        target = src.with_name(f"{stem}_rev.wav")

    raw_bytes = src.read_bytes()
    rev_bytes = reverse_wav_bytes(raw_bytes)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(rev_bytes)
    return target
