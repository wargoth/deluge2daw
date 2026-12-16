"""Slice 1b tests for `deluge2daw.ableton.kit_audio` (WAV decoding, resampling, choke, FIRST prelude, determinism)."""

from __future__ import annotations

import math
from pathlib import Path
import struct

import pytest

from deluge2daw.ableton.kit_audio import (
    decode_wav_to_float_frames,
    encode_float_frames_to_wav,
    kit_loop_archive_name,
    kit_loop_cache_key,
    render_kit_drum_loop_wav,
)
from deluge2daw.semantics.ir_plan import KitDrumPlan, NotePlan, SampleAssetPlan

SD_ROOT_DIR = Path(__file__).resolve().parent / "fixtures" / "sd_root"


def _make_pcm_wav(frames: list[tuple[int, ...]], sample_rate: int = 44100, bit_depth: int = 16) -> bytes:
    channels = len(frames[0]) if frames else 1
    bps = bit_depth // 8
    block_align = channels * bps
    buf = bytearray()
    for fr in frames:
        for s in fr:
            if bit_depth == 8:
                buf.extend(struct.pack("<B", s & 0xFF))
            elif bit_depth == 16:
                buf.extend(struct.pack("<h", s))
            elif bit_depth == 24:
                val = s & 0xFFFFFF
                buf.extend(bytes((val & 0xFF, (val >> 8) & 0xFF, (val >> 16) & 0xFF)))
            elif bit_depth == 32:
                buf.extend(struct.pack("<i", s))
            else:
                raise ValueError(bit_depth)
    fmt = struct.pack("<4sIHHIIHH", b"fmt ", 16, 1, channels, sample_rate, sample_rate * block_align, block_align, bit_depth)
    data = struct.pack("<4sI", b"data", len(buf)) + bytes(buf)
    pad = b"\x00" if (len(buf) & 1) else b""
    return struct.pack("<4sI4s", b"RIFF", 4 + len(fmt) + len(data) + len(pad), b"WAVE") + fmt + data + pad


def _make_float_wav(frames: list[tuple[float, ...]], sample_rate: int = 48000, bit_depth: int = 32) -> bytes:
    channels = len(frames[0]) if frames else 1
    bps = bit_depth // 8
    block_align = channels * bps
    code = "<f" if bit_depth == 32 else "<d"
    pcm = b"".join(struct.pack(code, s) for fr in frames for s in fr)
    fmt = struct.pack("<4sIHHIIHH", b"fmt ", 16, 3, channels, sample_rate, sample_rate * block_align, block_align, bit_depth)
    data = struct.pack("<4sI", b"data", len(pcm)) + pcm
    return struct.pack("<4sI4s", b"RIFF", 4 + len(fmt) + len(data), b"WAVE") + fmt + data


def _make_extensible_wav(
    frames: list[tuple[int | float, ...]],
    *,
    sample_rate: int,
    bit_depth: int,
    subformat_tag: int,
    valid_bits: int | None = None,
) -> bytes:
    channels = len(frames[0]) if frames else 1
    bps = bit_depth // 8
    block_align = channels * bps
    if subformat_tag == 3:
        pcm = b"".join(struct.pack("<f", float(s)) for fr in frames for s in fr)
    elif bit_depth == 32:
        pcm = b"".join(struct.pack("<i", int(s)) for fr in frames for s in fr)
    else:
        pcm = b"".join(struct.pack("<h", int(s)) for fr in frames for s in fr)
    vbits = valid_bits if valid_bits is not None else bit_depth
    guid_tail = b"\x00\x00\x10\x00\x80\x00\x00\xaa\x00\x38\x9b\x71"
    subformat = struct.pack("<I", subformat_tag) + guid_tail
    fmt_body = struct.pack("<HHIIHHHHI", 0xFFFE, channels, sample_rate, sample_rate * block_align, block_align, bit_depth, 22, vbits, 3) + subformat
    fmt = struct.pack("<4sI", b"fmt ", len(fmt_body)) + fmt_body
    data = struct.pack("<4sI", b"data", len(pcm)) + pcm
    return struct.pack("<4sI4s", b"RIFF", 4 + len(fmt) + len(data), b"WAVE") + fmt + data


def test_decode_wav_8_16_24_32_pcm_float_and_extensible() -> None:
    # 8-bit unsigned PCM
    f8, ch8, sr8 = decode_wav_to_float_frames(_make_pcm_wav([(128,), (255,), (0,)], sample_rate=22050, bit_depth=8))
    assert (ch8, sr8) == (1, 22050)
    assert f8[0][0] == pytest.approx(0.0)
    assert f8[1][0] == pytest.approx(127 / 128.0)
    assert f8[2][0] == pytest.approx(-1.0)

    # 16-bit & 24-bit & 32-bit PCM
    f16, ch16, sr16 = decode_wav_to_float_frames(_make_pcm_wav([(16384, -16384)], sample_rate=44100, bit_depth=16))
    assert (ch16, sr16) == (2, 44100)
    assert f16[0] == pytest.approx([0.5, -0.5])

    f24, ch24, _ = decode_wav_to_float_frames(_make_pcm_wav([(0x400000,)], sample_rate=48000, bit_depth=24))
    assert ch24 == 1
    assert f24[0][0] == pytest.approx(0.5)

    f32i, ch32i, _ = decode_wav_to_float_frames(_make_pcm_wav([(0x40000000,)], sample_rate=48000, bit_depth=32))
    assert ch32i == 1
    assert f32i[0][0] == pytest.approx(0.5)

    # 32-bit and 64-bit IEEE float
    f32f, ch32f, sr32f = decode_wav_to_float_frames(_make_float_wav([(0.25, -0.75)], sample_rate=48000, bit_depth=32))
    assert (ch32f, sr32f) == (2, 48000)
    assert f32f[0] == pytest.approx([0.25, -0.75])

    f64f, _, _ = decode_wav_to_float_frames(_make_float_wav([(-0.125,)], sample_rate=44100, bit_depth=64))
    assert f64f[0][0] == pytest.approx(-0.125)

    # 0xFFFE WAVE_FORMAT_EXTENSIBLE (PCM & IEEE float)
    fe_pcm, ch_ep, _ = decode_wav_to_float_frames(_make_extensible_wav([(16384, -8192)], sample_rate=44100, bit_depth=16, subformat_tag=1))
    assert ch_ep == 2
    assert fe_pcm[0] == pytest.approx([0.5, -0.25])

    fe_flt, ch_ef, _ = decode_wav_to_float_frames(_make_extensible_wav([(0.5, -0.5)], sample_rate=48000, bit_depth=32, subformat_tag=3))
    assert ch_ef == 2
    assert fe_flt[0] == pytest.approx([0.5, -0.5])

    # 24-bit valid bits inside a 32-bit container (MSB-aligned per WAVE_FORMAT_EXTENSIBLE spec)
    fe_24in32, ch_24in32, _ = decode_wav_to_float_frames(
        _make_extensible_wav(
            [(1 << 30, -(1 << 30)), (1 << 20, -(1 << 20))],
            sample_rate=48000,
            bit_depth=32,
            valid_bits=24,
            subformat_tag=1,
        )
    )
    assert ch_24in32 == 2
    assert fe_24in32[0] == pytest.approx([0.5, -0.5])
    assert fe_24in32[1] == pytest.approx([1.0 / 2048.0, -1.0 / 2048.0])


def test_render_kit_drum_loop_onset_silence_velocity_choke_fade_and_pitch() -> None:
    sr = 1000  # 1000 Hz => 1 frame = 1 ms; 120 BPM => 500 frames/beat
    # 400-frame constant 0.8 impulse source
    src_frames = [(0.8, -0.8)] * 400
    src_wav = _make_pcm_wav([tuple(int(round(x * 32767)) for x in fr) for fr in src_frames], sample_rate=sr, bit_depth=16)

    drum = KitDrumPlan(
        drum_index=0,
        pad_note=36,
        name="Kick",
        drum_type="sample",
        file_name="SAMPLES/DRUMS/kick.wav",
        zone_start_sec=0.0,
        zone_end_sec=0.4,
    )
    hits = (
        NotePlan(pitch=36, start_beats=1.0, duration_beats=0.2, velocity=127),   # 0.1s = 100 frames (choked/truncated) at frame 500..600
        NotePlan(pitch=36, start_beats=2.0, duration_beats=0.5, velocity=64),    # ~half velocity at frame 1000
        NotePlan(pitch=36, start_beats=3.0, duration_beats=0.5, velocity=127, is_enabled=False),  # disabled -> skipped!
    )
    out_wav, ch, out_sr, num_frames = render_kit_drum_loop_wav(
        src_wav,
        drum=drum,
        hits=hits,
        duration_beats=4.0,
        bpm=120.0,
    )
    assert (ch, out_sr, num_frames) == (2, 1000, 2000)
    decoded, dec_ch, dec_sr = decode_wav_to_float_frames(out_wav)
    assert (dec_ch, dec_sr, len(decoded)) == (2, 1000, 2000)

    # Silence before beat 1.0 (frame 0..499) and at skipped beat 3.0 (frame 1500..1999)
    assert all(abs(decoded[i][0]) < 1e-6 for i in range(500))
    assert all(abs(decoded[i][0]) < 1e-6 for i in range(1500, 2000))

    # Sample-accurate onset at frame 500 with full velocity (~0.8)
    assert decoded[500][0] == pytest.approx(0.8, abs=1e-3)
    assert decoded[500][1] == pytest.approx(-0.8, abs=1e-3)
    # 2 ms anti-click fade-out on truncated hit ending at frame 599
    assert abs(decoded[599][0]) < 1e-3
    assert all(abs(decoded[i][0]) < 1e-6 for i in range(600, 1000))

    # Velocity scaling on beat 2.0 (64/127 * 0.8 ~ 0.403)
    assert decoded[1000][0] == pytest.approx(0.8 * (64.0 / 127.0), abs=2e-3)

    # Pitch transposition (+12 semitones -> 2x faster => half duration)
    pitched_drum = KitDrumPlan(
        drum_index=0,
        pad_note=36,
        name="KickUp",
        drum_type="sample",
        zone_start_sec=0.0,
        zone_end_sec=0.4,
        transpose=12,
        cents=0,
    )
    pitched_wav, _, _, _ = render_kit_drum_loop_wav(
        src_wav,
        drum=pitched_drum,
        hits=(NotePlan(pitch=36, start_beats=0.0, duration_beats=2.0, velocity=127),),
        duration_beats=2.0,
        bpm=120.0,
    )
    p_frames, _, _ = decode_wav_to_float_frames(pitched_wav)
    non_zero = [i for i, fr in enumerate(p_frames) if abs(fr[0]) > 0.05]
    # 400ms sample at +12st plays in ~200ms = 200 frames
    assert 195 <= len(non_zero) <= 205


def test_render_kit_drum_loop_aiff_reversed_first_prelude_and_cache_dedup() -> None:
    aiff_bytes = (SD_ROOT_DIR / "SAMPLES" / "SYNTH" / "pad.aif").read_bytes()
    drum = KitDrumPlan(
        drum_index=0,
        pad_note=36,
        name="Pad Hit!",
        drum_type="sample",
        file_name="SAMPLES/SYNTH/pad.aif",
        sample_asset=SampleAssetPlan(
            deluge_path="SAMPLES/SYNTH/pad.aif",
            exists=True,
            channels=1,
            sample_rate=44100,
            num_frames=22050,
            duration_sec=0.5,
            bit_depth=16,
            format="aiff",
            reversed_variant_needed=True,
        ),
        reversed=True,
        zone_start_sec=0.0,
        zone_end_sec=0.5,
    )
    # has_first_prelude=True: 2*L = 8.0 beats at 120 BPM (4.0 sec = 176400 frames)
    hits = (
        NotePlan(pitch=36, start_beats=0.0, duration_beats=1.0, velocity=100),  # prelude hit
        NotePlan(pitch=36, start_beats=4.0, duration_beats=1.0, velocity=100),  # loop hit
    )
    wav1, ch1, sr1, n1 = render_kit_drum_loop_wav(aiff_bytes, drum=drum, hits=hits, duration_beats=8.0, bpm=120.0)
    wav2, ch2, sr2, n2 = render_kit_drum_loop_wav(aiff_bytes, drum=drum, hits=hits, duration_beats=8.0, bpm=120.0)
    assert wav1 == wav2
    assert (ch1, sr1, n1) == (1, 44100, 176400)
    assert (ch2, sr2, n2) == (1, 44100, 176400)

    k1 = kit_loop_cache_key(
        drum=drum,
        hits=hits,
        duration_beats=8.0,
        loop_start_beats=4.0,
        loop_end_beats=8.0,
        has_first_prelude=True,
        bpm=120.0,
    )
    k2 = kit_loop_cache_key(
        drum=drum,
        hits=hits,
        duration_beats=8.0,
        loop_start_beats=4.0,
        loop_end_beats=8.0,
        has_first_prelude=False,
        bpm=120.0,
    )
    assert kit_loop_archive_name("Pad Hit!", k1).startswith("Samples/Imported/kit_loops/Pad_Hit__")
    assert kit_loop_archive_name("Pad Hit!", k1) != kit_loop_archive_name("Pad Hit!", k2)

    # Encode 24-bit round-trip sanity
    w24 = encode_float_frames_to_wav([[0.5, -0.5], [0.0, 0.25]], 2, 48000, bit_depth=24)
    d24, ch24, sr24 = decode_wav_to_float_frames(w24)
    assert (ch24, sr24) == (2, 48000)
    assert math.isclose(d24[0][0], 0.5, abs_tol=1e-5)
    assert math.isclose(d24[1][1], 0.25, abs_tol=1e-5)
