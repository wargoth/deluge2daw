"""Option K1 Session kit loop audio decoder, PCM stitcher, and content-addressed naming."""

from __future__ import annotations

import hashlib
import math
from pathlib import Path
import re
import struct

from deluge2daw.semantics.ir_plan import KitDrumPlan, NotePlan
from deluge2daw.semantics.samples import aiff_to_wav_bytes, reverse_wav_bytes

_KSDATAFORMAT_SUBTYPE_PCM_TAG = 1
_KSDATAFORMAT_SUBTYPE_IEEE_FLOAT_TAG = 3
_SLUG_INVALID_RE: re.Pattern[str] = re.compile(r"[^A-Za-z0-9_-]+")
_ANTI_CLICK_FADE_SEC = 0.002


def _decode_sample_word(
    raw: bytes,
    offset: int,
    container_bits: int,
    valid_bits: int,
    is_float: bool,
) -> float:
    if is_float:
        if container_bits == 32:
            return float(struct.unpack_from("<f", raw, offset)[0])
        if container_bits == 64:
            return float(struct.unpack_from("<d", raw, offset)[0])
        raise ValueError(f"Unsupported IEEE float bit depth: {container_bits}")

    if container_bits == 8:
        # Canonical 8-bit WAV PCM is unsigned [0..255] with 128 center
        return (raw[offset] - 128) / 128.0
    if container_bits == 16:
        return struct.unpack_from("<h", raw, offset)[0] / 32768.0
    if container_bits == 24:
        b0 = raw[offset]
        b1 = raw[offset + 1]
        b2 = raw[offset + 2]
        val = b0 | (b1 << 8) | (b2 << 16)
        if val & 0x800000:
            val -= 0x1000000
        return val / 8388608.0
    if container_bits == 32:
        raw_i32 = struct.unpack_from("<i", raw, offset)[0]
        if 0 < valid_bits < 32:
            shift = 32 - valid_bits
            return (raw_i32 >> shift) / float(1 << (valid_bits - 1))
        return raw_i32 / 2147483648.0
    raise ValueError(f"Unsupported PCM bit depth: {container_bits}")


def decode_wav_to_float_frames(wav_bytes: bytes) -> tuple[list[list[float]], int, int]:
    """Decode RIFF/RF64 WAV bytes into `(frames, channels, sample_rate)`.

    Supports 8/16/24/32-bit PCM (`fmt_tag=1`), 32/64-bit IEEE float (`fmt_tag=3`),
    and `0xFFFE` (`WAVE_FORMAT_EXTENSIBLE`) PCM/IEEE-float subformats.
    Returns `frames` as `[frame_idx][channel_idx]` floats nominally in `[-1.0, 1.0]`.
    """
    if len(wav_bytes) < 12 or wav_bytes[0:4] not in (b"RIFF", b"RF64") or wav_bytes[8:12] != b"WAVE":
        raise ValueError("Invalid WAV container: expected RIFF/RF64 WAVE header")

    offset = 12
    channels = 0
    sample_rate = 0
    bit_depth = 0
    valid_bits = 0
    block_align = 0
    is_float = False
    found_fmt = False
    data_start: int | None = None
    data_size = 0

    while offset + 8 <= len(wav_bytes):
        chunk_id = wav_bytes[offset : offset + 4]
        chunk_size = struct.unpack_from("<I", wav_bytes, offset + 4)[0]
        body_start = offset + 8
        body_end = min(len(wav_bytes), body_start + chunk_size)

        if chunk_id == b"fmt " and body_end - body_start >= 16:
            fmt_tag, ch, sr, _, ba, bps = struct.unpack_from("<HHIIHH", wav_bytes, body_start)
            channels = int(ch)
            sample_rate = int(sr)
            block_align = int(ba)
            bit_depth = int(bps)
            valid_bits = bit_depth
            if fmt_tag == 1:
                is_float = False
            elif fmt_tag == 3:
                is_float = True
            elif fmt_tag == 0xFFFE:
                if body_end - body_start < 40:
                    raise ValueError("Truncated WAVE_FORMAT_EXTENSIBLE fmt chunk")
                ext_valid = struct.unpack_from("<H", wav_bytes, body_start + 18)[0]
                if ext_valid > 0:
                    valid_bits = int(ext_valid)
                subformat_tag = struct.unpack_from("<I", wav_bytes, body_start + 24)[0]
                if subformat_tag == _KSDATAFORMAT_SUBTYPE_PCM_TAG:
                    is_float = False
                elif subformat_tag == _KSDATAFORMAT_SUBTYPE_IEEE_FLOAT_TAG:
                    is_float = True
                else:
                    raise ValueError(f"Unsupported WAVE_FORMAT_EXTENSIBLE subformat tag: {subformat_tag}")
            else:
                raise ValueError(f"Unsupported WAV format tag: {fmt_tag}")
            found_fmt = True
        elif chunk_id == b"data":
            data_start = body_start
            data_size = min(chunk_size, max(0, len(wav_bytes) - body_start))
            if found_fmt:
                break

        offset = body_start + chunk_size + (chunk_size & 1)

    if not found_fmt or channels <= 0 or sample_rate <= 0:
        raise ValueError("WAV missing valid fmt chunk")
    if data_start is None:
        return [], channels, sample_rate

    bytes_per_sample = max(1, (bit_depth + 7) // 8)
    eff_block_align = block_align if block_align >= channels * bytes_per_sample else channels * bytes_per_sample
    num_frames = data_size // eff_block_align

    frames: list[list[float]] = []
    for frame_idx in range(num_frames):
        base = data_start + frame_idx * eff_block_align
        frame = [
            _decode_sample_word(wav_bytes, base + ch_idx * bytes_per_sample, bit_depth, valid_bits, is_float)
            for ch_idx in range(channels)
        ]
        frames.append(frame)
    return frames, channels, sample_rate


def encode_float_frames_to_wav(
    frames: list[list[float]],
    channels: int,
    sample_rate: int,
    *,
    bit_depth: int = 16,
) -> bytes:
    """Encode float frames `[-1.0, 1.0]` into canonical 16-bit or 24-bit PCM RIFF WAV bytes."""
    if bit_depth not in (16, 24):
        raise ValueError(f"Unsupported PCM output bit_depth={bit_depth}; expected 16 or 24")
    if channels <= 0 or sample_rate <= 0:
        raise ValueError(f"Invalid audio format channels={channels}, sample_rate={sample_rate}")

    bytes_per_sample = bit_depth // 8
    block_align = channels * bytes_per_sample
    byte_rate = sample_rate * block_align
    pcm_buf = bytearray(len(frames) * block_align)

    if bit_depth == 16:
        pos = 0
        for frame in frames:
            for ch_idx in range(channels):
                sample = frame[ch_idx] if ch_idx < len(frame) else 0.0
                if not math.isfinite(sample):
                    sample = 0.0
                clamped = max(-1.0, min(1.0, sample))
                val = int(round(clamped * 32767.0))
                val = max(-32768, min(32767, val))
                struct.pack_into("<h", pcm_buf, pos, val)
                pos += 2
    else:
        pos = 0
        for frame in frames:
            for ch_idx in range(channels):
                sample = frame[ch_idx] if ch_idx < len(frame) else 0.0
                if not math.isfinite(sample):
                    sample = 0.0
                clamped = max(-1.0, min(1.0, sample))
                val = int(round(clamped * 8388607.0))
                val = max(-8388608, min(8388607, val))
                uval = val & 0xFFFFFF
                pcm_buf[pos] = uval & 0xFF
                pcm_buf[pos + 1] = (uval >> 8) & 0xFF
                pcm_buf[pos + 2] = (uval >> 16) & 0xFF
                pos += 3

    fmt_chunk = struct.pack(
        "<4sIHHIIHH",
        b"fmt ",
        16,
        1,
        channels,
        sample_rate,
        byte_rate,
        block_align,
        bit_depth,
    )
    data_header = struct.pack("<4sI", b"data", len(pcm_buf))
    pad = b"\x00" if (len(pcm_buf) & 1) else b""
    riff_size = 4 + len(fmt_chunk) + len(data_header) + len(pcm_buf) + len(pad)
    return (
        struct.pack("<4sI4s", b"RIFF", riff_size, b"WAVE")
        + fmt_chunk
        + data_header
        + bytes(pcm_buf)
        + pad
    )


def _soft_clamp(sample: float) -> float:
    if abs(sample) <= 1.0:
        return sample
    return math.tanh(sample)


def kit_loop_cache_key(
    *,
    drum: KitDrumPlan,
    hits: tuple[NotePlan, ...],
    duration_beats: float,
    loop_start_beats: float,
    loop_end_beats: float,
    has_first_prelude: bool,
    bpm: float,
) -> tuple:
    """Build deterministic content-addressed deduplication key for a Session kit drum loop WAV."""
    sample_key = (
        drum.sample_asset.deluge_path
        if drum.sample_asset is not None and drum.sample_asset.deluge_path
        else drum.file_name
    )
    hits_tuple = tuple(
        (
            round(h.start_beats, 9),
            round(h.duration_beats, 9),
            int(h.velocity),
            bool(h.is_enabled),
        )
        for h in hits
    )
    return (
        sample_key,
        round(drum.zone_start_sec, 9),
        round(drum.zone_end_sec, 9),
        bool(drum.reversed),
        int(drum.transpose),
        int(drum.cents),
        round(float(bpm), 9),
        round(float(duration_beats), 9),
        round(float(loop_start_beats), 9),
        round(float(loop_end_beats), 9),
        bool(has_first_prelude),
        hits_tuple,
    )


def kit_loop_archive_name(drum_slug: str, cache_key: tuple) -> str:
    """Return deterministic `Samples/Imported/kit_loops/<slug>__<sha1_10>.wav` relative path."""
    cleaned = _SLUG_INVALID_RE.sub("_", drum_slug or "drum").strip("_") or "drum"
    digest = hashlib.sha1(repr(cache_key).encode("utf-8")).hexdigest()[:10]
    return f"Samples/Imported/kit_loops/{cleaned}__{digest}.wav"


def render_kit_drum_loop_wav(
    source_wav_bytes: bytes,
    *,
    drum: KitDrumPlan,
    hits: tuple[NotePlan, ...],
    duration_beats: float,
    bpm: float,
    decoded_cache: dict[tuple[str, bool], tuple[list[list[float]], int, int]] | None = None,
    cache_id: str = "",
) -> tuple[bytes, int, int, int]:
    """Render a Session kit drum loop across `[0, duration_beats]` into canonical PCM WAV bytes.

    Handles AIFF->WAV normalization, optional sample reversal, `[zone_start_sec, zone_end_sec]`
    slicing, `hit.is_enabled` filtering, sample-accurate beat-to-frame onset placement,
    `hit.velocity / 127.0` gain, linear-interpolated resampling for `transpose`/`cents`,
    2 ms anti-click fade-out on truncated/choked tails, and soft-clamped accumulation.

    Returns `(wav_bytes, channels, sample_rate, num_frames)`.
    """
    safe_bpm = float(bpm) if float(bpm) > 0.0 else 120.0
    safe_dur_beats = max(1e-6, float(duration_beats))

    cache_key = (cache_id, bool(drum.reversed))
    if decoded_cache is not None and cache_id and cache_key in decoded_cache:
        src_frames, channels, sample_rate = decoded_cache[cache_key]
    else:
        wav_bytes = aiff_to_wav_bytes(source_wav_bytes)
        if drum.reversed:
            wav_bytes = reverse_wav_bytes(wav_bytes)
        src_frames, channels, sample_rate = decode_wav_to_float_frames(wav_bytes)
        if decoded_cache is not None and cache_id:
            decoded_cache[cache_key] = (src_frames, channels, sample_rate)

    out_num_frames = max(1, int(round(safe_dur_beats * (60.0 / safe_bpm) * sample_rate)))
    out_frames: list[list[float]] = [[0.0] * channels for _ in range(out_num_frames)]

    if not src_frames:
        out_bit_depth = 24 if (drum.sample_asset and drum.sample_asset.bit_depth == 24) else 16
        return (
            encode_float_frames_to_wav(out_frames, channels, sample_rate, bit_depth=out_bit_depth),
            channels,
            sample_rate,
            out_num_frames,
        )

    total_src = len(src_frames)
    z_start_idx = max(0, min(total_src, int(round(drum.zone_start_sec * sample_rate))))
    if drum.zone_end_sec > drum.zone_start_sec:
        z_end_idx = max(z_start_idx, min(total_src, int(round(drum.zone_end_sec * sample_rate))))
    else:
        z_end_idx = total_src

    zone_len = max(0, z_end_idx - z_start_idx)
    if zone_len == 0:
        out_bit_depth = 24 if (drum.sample_asset and drum.sample_asset.bit_depth == 24) else 16
        return (
            encode_float_frames_to_wav(out_frames, channels, sample_rate, bit_depth=out_bit_depth),
            channels,
            sample_rate,
            out_num_frames,
        )

    semi_shift = float(drum.transpose) + float(drum.cents) / 100.0
    pitch_step = 2.0 ** (semi_shift / 12.0)
    fade_samples = max(1, int(round(_ANTI_CLICK_FADE_SEC * sample_rate)))

    for hit in hits:
        if not hit.is_enabled:
            continue
        onset_frame = int(round(hit.start_beats * (60.0 / safe_bpm) * sample_rate))
        if onset_frame < 0 or onset_frame >= out_num_frames:
            continue

        hit_frames = max(0, int(round(hit.duration_beats * (60.0 / safe_bpm) * sample_rate)))
        if hit_frames <= 0:
            continue

        # Natural duration of the zone after resampling
        max_resampled_frames = int(math.ceil(zone_len / pitch_step)) if pitch_step > 0 else zone_len
        render_len = min(hit_frames, max_resampled_frames, out_num_frames - onset_frame)
        if render_len <= 0:
            continue

        was_truncated = render_len < max_resampled_frames
        eff_fade = min(fade_samples, render_len) if was_truncated else 0
        gain = max(0.0, min(1.0, float(hit.velocity) / 127.0))
        if gain <= 0.0:
            continue

        for rel_i in range(render_len):
            src_pos = rel_i * pitch_step
            idx0 = int(math.floor(src_pos))
            if idx0 >= zone_len:
                break
            frac = src_pos - idx0
            abs_i0 = z_start_idx + idx0
            abs_i1 = z_start_idx + min(zone_len - 1, idx0 + 1)

            env_gain = gain
            if eff_fade > 0 and rel_i >= render_len - eff_fade:
                rem = render_len - 1 - rel_i
                env_gain *= rem / float(eff_fade)

            out_row = out_frames[onset_frame + rel_i]
            row0 = src_frames[abs_i0]
            row1 = src_frames[abs_i1]
            for ch in range(channels):
                sample_val = row0[ch] + frac * (row1[ch] - row0[ch])
                out_row[ch] += sample_val * env_gain

    for frame in out_frames:
        for ch in range(channels):
            frame[ch] = _soft_clamp(frame[ch])

    out_bit_depth = 24 if (drum.sample_asset and drum.sample_asset.bit_depth == 24) else 16
    wav_out = encode_float_frames_to_wav(out_frames, channels, sample_rate, bit_depth=out_bit_depth)
    return wav_out, channels, sample_rate, out_num_frames


def render_kit_drum_loop_from_path(
    resolved_path: str | Path,
    *,
    drum: KitDrumPlan,
    hits: tuple[NotePlan, ...],
    duration_beats: float,
    bpm: float,
    decoded_cache: dict[tuple[str, bool], tuple[list[list[float]], int, int]] | None = None,
) -> tuple[bytes, int, int, int]:
    """Read `resolved_path` and render its Session kit drum loop WAV."""
    src_bytes = Path(resolved_path).read_bytes()
    return render_kit_drum_loop_wav(
        src_bytes,
        drum=drum,
        hits=hits,
        duration_beats=duration_beats,
        bpm=bpm,
        decoded_cache=decoded_cache,
        cache_id=str(resolved_path),
    )


__all__ = [
    "decode_wav_to_float_frames",
    "encode_float_frames_to_wav",
    "kit_loop_archive_name",
    "kit_loop_cache_key",
    "render_kit_drum_loop_from_path",
    "render_kit_drum_loop_wav",
]
