"""WS4 (Audio Clips, Sample Bundling & Kit Hybrid Translation -> Milestone M2) comprehensive tests."""

from __future__ import annotations

import copy
from pathlib import Path
import struct
import zipfile

import pytest

from deluge2daw.dawproject import (
    assert_song_plan_roundtrip,
    build_dawproject_bytes,
    build_metadata_xml,
    build_project_element,
    build_project_xml,
    format_bundled_audio_path,
    read_dawproject,
    serialize_xml_element,
    validate_dawproject_zip,
    validate_metadata_xml,
    validate_project_xml,
    write_dawproject,
)
from deluge2daw.dawproject.validate import _import_xmlschema
from deluge2daw.deluge import parse_song_file, parse_song_xml
from deluge2daw.semantics import (
    AudioClipPlan,
    SemanticPolicy,
    aiff_to_wav_bytes,
    build_song_plan,
    compute_drum_hit_duration_beats,
    deluge_audio_clip_attack_to_sec,
    deluge_pan_to_norm,
    deluge_volume_to_linear,
    ensure_reversed_sample,
    resolve_sd_path,
    reverse_wav_bytes,
)
from deluge2daw.semantics.samples import (
    inspect_audio_file,
    inspect_audio_metadata,
)

FIXTURES_DIR = Path(__file__).resolve().parent / "fixtures"
SYNTHETIC_DIR = FIXTURES_DIR / "synthetic"
REAL_DIR = FIXTURES_DIR / "real"
SD_ROOT_DIR = FIXTURES_DIR / "sd_root"


def _make_pcm_wav_bytes(
    frames: list[tuple[int, ...]],
    sample_rate: int = 44100,
    bit_depth: int = 16,
) -> bytes:
    """Build canonical RIFF WAVE bytes for 8/16/24/32-bit PCM frames."""
    channels = len(frames[0]) if frames else 1
    bytes_per_sample = bit_depth // 8
    block_align = channels * bytes_per_sample
    byte_rate = sample_rate * block_align

    pcm_chunks: list[bytes] = []
    for frame in frames:
        for sample in frame:
            if bit_depth == 8:
                pcm_chunks.append(struct.pack("<B", sample & 0xFF))
            elif bit_depth == 16:
                pcm_chunks.append(struct.pack("<h", sample))
            elif bit_depth == 24:
                val = sample & 0xFFFFFF
                pcm_chunks.append(bytes((val & 0xFF, (val >> 8) & 0xFF, (val >> 16) & 0xFF)))
            elif bit_depth == 32:
                pcm_chunks.append(struct.pack("<i", sample))
            else:
                raise ValueError(f"Unsupported bit_depth={bit_depth}")

    pcm_data = b"".join(pcm_chunks)
    fmt_chunk = struct.pack(
        "<4sIHHIIHH",
        b"fmt ",
        16,
        1,  # PCM
        channels,
        sample_rate,
        byte_rate,
        block_align,
        bit_depth,
    )
    data_chunk = struct.pack("<4sI", b"data", len(pcm_data)) + pcm_data
    riff_size = 4 + len(fmt_chunk) + len(data_chunk)
    return struct.pack("<4sI4s", b"RIFF", riff_size, b"WAVE") + fmt_chunk + data_chunk


def _make_float32_wav_bytes(
    frames: list[tuple[float, ...]],
    sample_rate: int = 48000,
) -> bytes:
    """Build canonical RIFF WAVE bytes for 32-bit IEEE float (`wFormatTag=3`) frames."""
    channels = len(frames[0]) if frames else 1
    block_align = channels * 4
    byte_rate = sample_rate * block_align
    pcm_data = b"".join(struct.pack("<f", s) for frame in frames for s in frame)
    fmt_chunk = struct.pack(
        "<4sIHHIIHH",
        b"fmt ",
        16,
        3,  # IEEE float
        channels,
        sample_rate,
        byte_rate,
        block_align,
        32,
    )
    data_chunk = struct.pack("<4sI", b"data", len(pcm_data)) + pcm_data
    riff_size = 4 + len(fmt_chunk) + len(data_chunk)
    return struct.pack("<4sI4s", b"RIFF", riff_size, b"WAVE") + fmt_chunk + data_chunk


# ---------------------------------------------------------------------------
# WS4.1: samples.py (Header Inspection, AIFF->WAV, Reversal, Case-Insensitive Path)
# ---------------------------------------------------------------------------


def test_ws41_inspect_audio_file_16_24_32f_wav_and_aiff(tmp_path: Path) -> None:
    """Verify inspect_audio_file on 16-bit PCM, 24-bit PCM, 32-bit float WAVs, AIFF, and missing files."""
    # 1. 16-bit stereo WAV (100 frames @ 44100 Hz)
    wav16 = _make_pcm_wav_bytes([(100, -100)] * 100, sample_rate=44100, bit_depth=16)
    p16 = tmp_path / "stereo16.wav"
    p16.write_bytes(wav16)
    ch, sr, frames, dur = inspect_audio_file(p16)
    assert (ch, sr, frames) == (2, 44100, 100)
    assert dur == pytest.approx(100 / 44100.0)
    meta16 = inspect_audio_metadata(p16)
    assert (meta16.bit_depth, meta16.sample_format, meta16.container_format) == (16, "pcm", "wav")

    # 2. 24-bit mono WAV (240 frames @ 48000 Hz)
    wav24 = _make_pcm_wav_bytes([(0x123456,)] * 240, sample_rate=48000, bit_depth=24)
    p24 = tmp_path / "mono24.wav"
    p24.write_bytes(wav24)
    ch24, sr24, frames24, dur24 = inspect_audio_file(p24)
    assert (ch24, sr24, frames24) == (1, 48000, 240)
    assert dur24 == pytest.approx(240 / 48000.0)
    meta24 = inspect_audio_metadata(p24)
    assert (meta24.bit_depth, meta24.sample_format, meta24.container_format) == (24, "pcm", "wav")

    # 3. 32-bit IEEE float stereo WAV (480 frames @ 48000 Hz = 0.01s)
    wav32f = _make_float32_wav_bytes([(0.25, -0.75)] * 480, sample_rate=48000)
    p32f = tmp_path / "float32.wav"
    p32f.write_bytes(wav32f)
    ch32f, sr32f, frames32f, dur32f = inspect_audio_file(p32f)
    assert (ch32f, sr32f, frames32f) == (2, 48000, 480)
    assert dur32f == pytest.approx(0.01)
    meta32f = inspect_audio_metadata(p32f)
    assert (meta32f.bit_depth, meta32f.sample_format, meta32f.container_format) == (32, "float", "wav")

    # 4. AIFF fixture inspection + AIFF -> WAV conversion preserving frames & rate
    aif_path = SD_ROOT_DIR / "SAMPLES" / "SYNTH" / "pad.aif"
    ch_aif, sr_aif, frames_aif, dur_aif = inspect_audio_file(aif_path)
    assert (ch_aif, sr_aif, frames_aif) == (1, 44100, 22050)
    assert dur_aif == pytest.approx(0.5)

    converted_wav = aiff_to_wav_bytes(aif_path.read_bytes())
    assert converted_wav[:4] == b"RIFF" and converted_wav[8:12] == b"WAVE"
    ch_conv, sr_conv, frames_conv, dur_conv = inspect_audio_file(converted_wav)
    assert (ch_conv, sr_conv, frames_conv) == (1, 44100, 22050)
    assert dur_conv == pytest.approx(0.5)

    # 5. Missing file fallback (never crashes)
    ch_m, sr_m, frames_m, dur_m = inspect_audio_file(tmp_path / "nonexistent.wav")
    assert (ch_m, sr_m, frames_m, dur_m) == (2, 44100, 0, 0.0)


def test_ws41_reverse_wav_bytes_double_reverse_identity_and_ensure_reversed_sample(
    tmp_path: Path,
) -> None:
    """Verify PCM frame-order reversal and double-reverse identity across 16-bit, 24-bit, and 32f WAVs."""
    # 1. 16-bit stereo frames: (1, 2), (3, 4), (5, 6), (7, 8)
    frames_16 = [(1, 2), (3, 4), (5, 6), (7, 8)]
    wav16 = _make_pcm_wav_bytes(frames_16, sample_rate=44100, bit_depth=16)
    rev16 = reverse_wav_bytes(wav16)
    expected_rev16 = _make_pcm_wav_bytes(list(reversed(frames_16)), sample_rate=44100, bit_depth=16)
    assert rev16 == expected_rev16
    assert reverse_wav_bytes(rev16) == wav16

    # 2. 24-bit stereo frames
    frames_24 = [(0x010203, 0x040506), (0x111213, 0x141516), (0x212223, 0x242526)]
    wav24 = _make_pcm_wav_bytes(frames_24, sample_rate=48000, bit_depth=24)
    rev24 = reverse_wav_bytes(wav24)
    expected_rev24 = _make_pcm_wav_bytes(list(reversed(frames_24)), sample_rate=48000, bit_depth=24)
    assert rev24 == expected_rev24
    assert reverse_wav_bytes(rev24) == wav24

    # 3. 32-bit float frames
    frames_32f = [(0.125, -0.25), (0.5, -0.5), (0.875, -0.75)]
    wav32f = _make_float32_wav_bytes(frames_32f, sample_rate=48000)
    rev32f = reverse_wav_bytes(wav32f)
    expected_rev32f = _make_float32_wav_bytes(list(reversed(frames_32f)), sample_rate=48000)
    assert rev32f == expected_rev32f
    assert reverse_wav_bytes(rev32f) == wav32f

    # 4. ensure_reversed_sample creates <stem>_rev.wav on disk
    src_file = tmp_path / "kick_sample.wav"
    src_file.write_bytes(wav16)
    rev_file = ensure_reversed_sample(src_file, tmp_path / "out")
    assert rev_file.name == "kick_sample_rev.wav"
    assert rev_file.read_bytes() == expected_rev16
    assert reverse_wav_bytes(rev_file.read_bytes()) == wav16


def test_ws41_case_insensitive_sd_path_resolution_and_missing_sample_notice() -> None:
    """Verify resolve_sd_path across mixed casing, backslashes, direct SAMPLES root, and missing files."""
    # Mixed case + backslashes
    p1 = resolve_sd_path(r"samples\drums\KICK.WAV", SD_ROOT_DIR)
    assert p1 is not None and p1.is_file() and p1.name == "kick.wav"

    # sd_root pointing directly at SAMPLES directory
    p2 = resolve_sd_path("SAMPLES/AUDIO/LOOP1.WAV", SD_ROOT_DIR / "SAMPLES")
    assert p2 is not None and p2.is_file() and p2.name == "loop1.wav"

    # Path traversal rejected
    assert resolve_sd_path("../outside.wav", SD_ROOT_DIR) is None
    assert resolve_sd_path("SAMPLES/DRUMS/missing_drum.wav", SD_ROOT_DIR) is None

    # Bundled path formatting (forward and reversed)
    fwd_bundle = format_bundled_audio_path("SAMPLES/DRUMS/kick.wav")
    rev_bundle = format_bundled_audio_path("SAMPLES/DRUMS/kick.wav", reversed=True)
    assert fwd_bundle.startswith("audio/kick__") and fwd_bundle.endswith(".wav")
    assert rev_bundle.startswith("audio/kick_rev__") and rev_bundle.endswith(".wav")

    # Missing sample produces MISSING_SAMPLE warning and fallback metadata (ch=2, sr=44100)
    xml_missing = """<?xml version="1.0" encoding="UTF-8"?>
<song firmwareVersion="c1.3.0" timePerTimerTick="229" timerTickFraction="-1342177280" inputTickMagnitude="2">
    <instruments>
        <audioTrack name="AUD1" />
    </instruments>
    <sections><section id="0" numRepeats="1" /></sections>
    <sessionClips>
        <audioClip trackName="AUD1" filePath="SAMPLES/AUDIO/DOES_NOT_EXIST.WAV"
                   startSamplePos="0" endSamplePos="44100" length="384" section="0" />
    </sessionClips>
</song>"""
    song = parse_song_xml(xml_missing)
    plan = build_song_plan(song, sd_root=SD_ROOT_DIR)
    assert len(plan.samples) == 1
    assert plan.samples[0].exists is False
    assert plan.samples[0].channels == 2
    assert plan.samples[0].sample_rate == 44100
    assert any(n.code == "MISSING_SAMPLE" and n.level == "warning" for n in plan.notices)
    validate_project_xml(build_project_xml(plan))


# ---------------------------------------------------------------------------
# WS4.2: Audio Clip Translation (Warps, Transpose Lanes, Reversed Zone, Overdubs)
# ---------------------------------------------------------------------------


def test_ws42_audio_clip_warps_transpose_lanes_reversed_zone_and_overdubs(
    tmp_path: Path,
) -> None:
    """Verify AudioClip <Warps>, transpose <Lanes>, reversed zone mirroring, overdubs, and external flag."""
    xml = """<?xml version="1.0" encoding="UTF-8"?>
<song firmwareVersion="c1.3.0" timePerTimerTick="229" timerTickFraction="-1342177280" inputTickMagnitude="2">
    <instruments>
        <audioTrack name="REV_TRK" clipInstances="0x000000000000018000000000" />
    </instruments>
    <sections>
        <section id="0" numRepeats="2" />
    </sections>
    <sessionClips>
        <!-- loop1.wav has 88200 frames (2.0s @ 44100 Hz).
             Sub-region [0, 22050] (first 0.5s) with reversed=1 must mirror to [66150, 88200] = [1.5s, 2.0s]!
             transpose=-3, cents=50 -> -2.5 semitones wrapped in <Lanes timeUnit="beats">.
             attack=0 -> fade_in_sec = 8388608 / (4096 * 44100) ~= 0.0464399s. overdubs=1, playStart=96 ticks (1.0 beat). -->
        <audioClip
            trackName="REV_TRK"
            filePath="SAMPLES/AUDIO/loop1.wav"
            startSamplePos="0"
            endSamplePos="22050"
            pitchSpeedIndependent="0"
            reversed="1"
            attack="0"
            transpose="-3"
            cents="50"
            overdubs="1"
            playStart="96"
            length="384"
            section="0" />
    </sessionClips>
</song>"""
    song = parse_song_xml(xml)
    plan = build_song_plan(song, sd_root=SD_ROOT_DIR, title="Audio Reversed Test")

    aclip = plan.tracks[0].session_clips[0]
    assert isinstance(aclip, AudioClipPlan)
    assert aclip.reversed is True
    assert aclip.overdubs is True
    assert aclip.warp_algorithm == "repitch"
    assert aclip.start_sample_pos == 66150
    assert aclip.end_sample_pos == 88200
    assert aclip.zone_start_sec == pytest.approx(1.5)
    assert aclip.zone_end_sec == pytest.approx(2.0)
    expected_fade_in_sec = 0.046439909297052155
    assert aclip.attack_raw == 0
    assert aclip.fade_in_sec == pytest.approx(expected_fade_in_sec, rel=1e-7)
    assert aclip.play_start_beats == pytest.approx(1.0)
    assert aclip.loop_start_beats == pytest.approx(0.0)
    assert aclip.loop_end_beats == pytest.approx(4.0)

    # Build and validate .dawproject archive with bundled reversed WAV
    out_zip = write_dawproject(plan, tmp_path / "audio_rev.dawproject")
    validate_dawproject_zip(out_zip)

    with zipfile.ZipFile(out_zip, "r") as zf:
        names = zf.namelist()
        rev_entries = [n for n in names if n.endswith("_rev.wav")]
        assert len(rev_entries) == 1
        orig_bytes = (SD_ROOT_DIR / "SAMPLES" / "AUDIO" / "loop1.wav").read_bytes()
        assert zf.read(rev_entries[0]) == reverse_wav_bytes(orig_bytes)

    proj_el, _ = build_project_element(plan)
    sc_clip_el = proj_el.find("./Scenes/Scene/Lanes/ClipSlot/Clip")
    assert sc_clip_el is not None
    assert sc_clip_el.attrib["fadeTimeUnit"] == "seconds"
    assert float(sc_clip_el.attrib["fadeInTime"]) == pytest.approx(expected_fade_in_sec)
    assert float(sc_clip_el.attrib["playStart"]) == pytest.approx(1.0)
    assert float(sc_clip_el.attrib["loopStart"]) == pytest.approx(0.0)
    assert float(sc_clip_el.attrib["loopEnd"]) == pytest.approx(4.0)

    # Single-child rule on <Clip>: <Lanes timeUnit="beats"> wrapping <Warps> and transpose <Points>
    assert len(list(sc_clip_el)) == 1
    lanes_el = sc_clip_el.find("Lanes")
    assert lanes_el is not None and lanes_el.attrib.get("timeUnit") == "beats"
    warps_el = lanes_el.find("Warps")
    assert warps_el is not None
    assert warps_el.attrib["timeUnit"] == "beats"
    assert warps_el.attrib["contentTimeUnit"] == "seconds"
    audio_el = warps_el.find("Audio")
    assert audio_el is not None
    assert audio_el.attrib["algorithm"] == "repitch"
    assert float(audio_el.attrib["duration"]) == pytest.approx(2.0)
    file_el = audio_el.find("File")
    assert file_el is not None
    assert file_el.attrib["path"].endswith("_rev.wav")
    assert file_el.attrib["external"] == "false"

    warp_els = warps_el.findall("Warp")
    assert len(warp_els) == 2
    assert float(warp_els[0].attrib["time"]) == pytest.approx(0.0)
    assert float(warp_els[0].attrib["contentTime"]) == pytest.approx(1.5)
    assert float(warp_els[1].attrib["time"]) == pytest.approx(4.0)
    assert float(warp_els[1].attrib["contentTime"]) == pytest.approx(2.0)

    pts_el = lanes_el.find("Points")
    assert pts_el is not None
    assert pts_el.attrib["unit"] == "semitones"
    target_el = pts_el.find("Target")
    assert target_el is not None and target_el.attrib["expression"] == "transpose"
    rp_el = pts_el.find("RealPoint")
    assert rp_el is not None
    assert float(rp_el.attrib["time"]) == pytest.approx(0.0)
    assert float(rp_el.attrib["value"]) == pytest.approx(-2.5)
    assert rp_el.attrib["interpolation"] == "hold"

    # Verify round-trip via reader.py
    read_proj = read_dawproject(out_zip)
    assert_song_plan_roundtrip(plan, read_proj)

    # Verify bundle_audio=False (--no-bundle-audio): external="true" and no audio/* in ZIP
    unbundled_bytes = build_dawproject_bytes(plan, bundle_audio=False)
    read_unbundled = read_dawproject(unbundled_bytes)
    assert read_unbundled.archive_entries == ("project.xml", "metadata.xml")
    unbundled_sc_clip = read_unbundled.scenes[0].slots[0].clip
    assert unbundled_sc_clip is not None and unbundled_sc_clip.audio is not None
    assert unbundled_sc_clip.audio.external is True


@pytest.mark.parametrize(
    ("attack_raw", "expected_sec"),
    [
        (-2147483649, 0.0),
        (-2147483648, 0.0),
        (-2147483647, 0.00018140589756529668),
        (-1546188233, 0.0008569561141696815),
        (0, 0.046439909297052155),
        (2147483647, 11.888616657251422),
        (1 << 40, 11.888616657251422),
    ],
)
def test_ws42_deluge_audio_clip_attack_to_sec_curve(attack_raw: int, expected_sec: float) -> None:
    """Verify Deluge exponential AudioClip::attack curve across clamped bounds, pre-margin default, and midpoint."""
    assert deluge_audio_clip_attack_to_sec(attack_raw) == pytest.approx(expected_sec, rel=1e-9)


def test_ws42_audio_clip_fade_in_emission_and_roundtrip() -> None:
    """Verify end-to-end fadeInTime XML emission and round-trip for no-attack and pre-margin default."""
    xml = """<?xml version="1.0" encoding="UTF-8"?>
<song firmwareVersion="c1.3.0" timePerTimerTick="229" timerTickFraction="-1342177280" inputTickMagnitude="2">
    <instruments>
        <audioTrack name="DRY_TRK" />
        <audioTrack name="PREMARGIN_TRK" />
    </instruments>
    <sections>
        <section id="0" numRepeats="1" />
    </sections>
    <sessionClips>
        <audioClip
            trackName="DRY_TRK"
            filePath="SAMPLES/AUDIO/loop1.wav"
            startSamplePos="0"
            endSamplePos="88200"
            attack="-2147483648"
            length="384"
            section="0" />
        <audioClip
            trackName="PREMARGIN_TRK"
            filePath="SAMPLES/AUDIO/loop1.wav"
            startSamplePos="2086"
            endSamplePos="88200"
            attack="-1546188233"
            length="384"
            section="0" />
    </sessionClips>
</song>"""
    song = parse_song_xml(xml)
    plan = build_song_plan(song, sd_root=SD_ROOT_DIR, title="Audio FadeIn Test")

    dry_clip = plan.tracks[0].session_clips[0]
    pre_clip = plan.tracks[1].session_clips[0]
    assert isinstance(dry_clip, AudioClipPlan)
    assert isinstance(pre_clip, AudioClipPlan)
    assert dry_clip.attack_raw == -2147483648
    assert dry_clip.fade_in_sec == 0.0
    assert pre_clip.attack_raw == -1546188233
    assert pre_clip.fade_in_sec == pytest.approx(0.0008569561141696815, rel=1e-9)

    proj_el, _ = build_project_element(plan)
    validate_project_xml(serialize_xml_element(proj_el))
    clip_els = proj_el.findall("./Scenes/Scene/Lanes/ClipSlot/Clip")
    assert len(clip_els) == 2
    assert "fadeInTime" not in clip_els[0].attrib
    assert "fadeTimeUnit" not in clip_els[0].attrib
    assert clip_els[1].attrib["fadeTimeUnit"] == "seconds"
    assert float(clip_els[1].attrib["fadeInTime"]) == pytest.approx(0.0008569561141696815, rel=1e-6)

    read_proj = read_dawproject(build_dawproject_bytes(plan, bundle_audio=False))
    assert_song_plan_roundtrip(plan, read_proj)


# ---------------------------------------------------------------------------
# WS4.3: Kit Hybrid Translation (both / group-audio / group-notes, Duration Math, Choke, XSD)
# ---------------------------------------------------------------------------


def test_ws43_kit_hit_duration_math_and_pitch_scaling() -> None:
    """Verify 0.5s @ 120 BPM = 1.0 beat, +12st = 0.5 beat, -12st = 2.0 beats, and cut vs once."""
    # 0.5s at 120 BPM, transpose 0 -> 1.0 beat
    assert compute_drum_hit_duration_beats(
        region_sec=0.5, bpm=120.0, transpose=0, cents=0, loop_mode="once"
    ) == pytest.approx(1.0)

    # 0.5s at 120 BPM, transpose +12 -> 0.5 beat
    assert compute_drum_hit_duration_beats(
        region_sec=0.5, bpm=120.0, transpose=12, cents=0, loop_mode="once"
    ) == pytest.approx(0.5)

    # 0.5s at 120 BPM, transpose -12 -> 2.0 beats
    assert compute_drum_hit_duration_beats(
        region_sec=0.5, bpm=120.0, transpose=-12, cents=0, loop_mode="once"
    ) == pytest.approx(2.0)

    # loopMode="cut" clamps to note_duration_beats when note is shorter than region_beats
    assert compute_drum_hit_duration_beats(
        region_sec=0.5,
        bpm=120.0,
        transpose=0,
        cents=0,
        loop_mode="cut",
        note_duration_beats=0.25,
    ) == pytest.approx(0.25)

    # loopMode="once" ignores shorter note_duration_beats and plays full region_beats
    assert compute_drum_hit_duration_beats(
        region_sec=0.5,
        bpm=120.0,
        transpose=0,
        cents=0,
        loop_mode="once",
        note_duration_beats=0.25,
    ) == pytest.approx(1.0)


@pytest.mark.parametrize("kit_mode", ["both", "group-audio", "group-notes"])
def test_ws43_kit_modes_on_fixture_08_structure_choke_mixer_and_xsd(
    kit_mode: str,
    tmp_path: Path,
) -> None:
    """Verify Kit group track, child tracks, container clips, choke truncation, and XSD across all 3 kit modes."""
    song = parse_song_file(SYNTHETIC_DIR / "08_kit_drumindex_and_choke.xml")
    plan = build_song_plan(
        song,
        policy=SemanticPolicy(kit_mode=kit_mode),
        sd_root=SD_ROOT_DIR,
        title=f"Kit {kit_mode}",
    )

    out_zip = write_dawproject(plan, tmp_path / f"kit_{kit_mode}.dawproject")
    validate_dawproject_zip(out_zip)

    read_proj = read_dawproject(out_zip)
    assert_song_plan_roundtrip(plan, read_proj)

    assert len(read_proj.tracks) == 1
    kit_group = read_proj.tracks[0]
    assert kit_group.content_type == "tracks"
    assert kit_group.role == "submix"
    assert read_proj.master_track is not None
    assert kit_group.destination == read_proj.master_track.channel_id

    if kit_mode == "both":
        # 4 sample drums + 1 MIDI child track = 5 children
        assert len(kit_group.child_tracks) == 5
        audio_children = [ct for ct in kit_group.child_tracks if ct.content_type == "audio"]
        notes_children = [ct for ct in kit_group.child_tracks if ct.content_type == "notes"]
        assert len(audio_children) == 4
        assert len(notes_children) == 1
        assert notes_children[0].name == f"{kit_group.name} (MIDI)"
        assert notes_children[0].muted is True
    elif kit_mode == "group-audio":
        assert len(kit_group.child_tracks) == 4
        assert all(ct.content_type == "audio" for ct in kit_group.child_tracks)
    else:
        assert len(kit_group.child_tracks) == 1
        assert kit_group.child_tracks[0].content_type == "notes"
        assert kit_group.child_tracks[0].name == f"{kit_group.name} (MIDI)"
        assert kit_group.child_tracks[0].muted is False

    if kit_mode in ("both", "group-audio"):
        # Verify per-drum mixer values on child channels (from active Clip A)
        d2_trk = next(ct for ct in kit_group.child_tracks if ct.id == "t0_d2")
        d3_trk = next(ct for ct in kit_group.child_tracks if ct.id == "t0_d3")
        assert d2_trk.pan_norm == pytest.approx(deluge_pan_to_norm(0x10000000), abs=1e-5)
        assert d3_trk.pan_norm == pytest.approx(deluge_pan_to_norm(-0x10000000), abs=1e-5)

        # Verify Scene 0 container clips and choke truncation on Drum 3 (HAT_OP choked at 1.0 beat by HAT_CL)
        sc0_slots = {s.track_id: s for s in read_proj.scenes[0].slots}
        d0_clip = sc0_slots["t0_d0"].clip
        assert d0_clip is not None
        assert d0_clip.content_time_unit == "beats"
        assert d0_clip.loop_start == pytest.approx(0.0)
        assert d0_clip.loop_end == pytest.approx(4.0)
        # Drum 0 (KICK) has 2 hits in Clip A -> 2 per-hit clips inside 1 outer container clip!
        assert len(d0_clip.clips) == 2
        assert [h.time for h in d0_clip.clips] == pytest.approx([0.0, 2.0])
        for h in d0_clip.clips:
            assert h.content_time_unit == "beats"
            assert h.play_start == pytest.approx(0.0)
            assert h.play_stop is None
            assert h.duration == pytest.approx(1.0)  # 0.5s @ 120 BPM = 1.0 beat
            assert h.audio is not None
            assert h.audio.algorithm == "stretch"
            assert len(h.audio.warps) == 2
            assert h.audio.warps[0].time == pytest.approx(0.0)
            assert h.audio.warps[0].content_time == pytest.approx(0.0)
            assert h.audio.warps[1].time == pytest.approx(1.0)
            assert h.audio.warps[1].content_time == pytest.approx(0.5)

        # Drum 3 (HAT_OP): 1.0s sample (2.0 beats @ 120 BPM) starting at 0.0, choked by Drum 2 at beat 1.0 -> duration = 1.0 beat!
        d3_clip = sc0_slots["t0_d3"].clip
        assert d3_clip is not None
        assert len(d3_clip.clips) == 1
        assert d3_clip.clips[0].time == pytest.approx(0.0)
        assert d3_clip.clips[0].duration == pytest.approx(1.0)
        assert d3_clip.clips[0].play_start == pytest.approx(0.0)
        assert d3_clip.clips[0].play_stop is None
        assert d3_clip.clips[0].audio is not None
        assert len(d3_clip.clips[0].audio.warps) == 2
        assert d3_clip.clips[0].audio.warps[1].time == pytest.approx(1.0)
        assert d3_clip.clips[0].audio.warps[1].content_time == pytest.approx(0.5)

        # Scene 1 (Clip B): Drum 0 has no hits -> empty ClipSlot (clip is None); Drum 1 has 1 hit at beat 1.0
        sc1_slots = {s.track_id: s for s in read_proj.scenes[1].slots}
        assert sc1_slots["t0_d0"].clip is None
        assert sc1_slots["t0_d1"].clip is not None
        assert len(sc1_slots["t0_d1"].clip.clips) == 1
        assert sc1_slots["t0_d1"].clip.clips[0].time == pytest.approx(1.0)

        # Verify Clip B's differing volume on Drum 1 produces child-channel Points in Arrangement with unit="linear"
        d1_arr_envs = read_proj.arrangement_envelopes_by_track.get("t0_d1", ())
        assert len(d1_arr_envs) == 1
        assert d1_arr_envs[0].parameter == "t0_d1_ch_vol"
        assert d1_arr_envs[0].unit == "linear"
        assert len(d1_arr_envs[0].points) == 2
        assert d1_arr_envs[0].points[1].time == pytest.approx(4.0)
        assert d1_arr_envs[0].points[1].value == pytest.approx(
            deluge_volume_to_linear(0x20000000), abs=1e-5
        )


def test_ws43_kit_non_sample_drums_pitched_sample_drum_and_negative_xsd_mutation() -> None:
    """Verify pitched SampleDrum (+12st -> 0.5 beat & Lanes transpose), Synth/MIDI/Gate notices, and XSD mutation."""
    xml = """<?xml version="1.0" encoding="UTF-8"?>
<song firmwareVersion="c1.3.0" timePerTimerTick="229" timerTickFraction="-1342177280" inputTickMagnitude="2">
    <instruments>
        <kit presetName="HYBRID_KIT" presetFolder="KITS">
            <soundSources>
                <sound name="PITCHED_KICK" polyphonic="poly" mode="subtractive">
                    <osc1 type="sample" loopMode="once" reversed="0" fileName="SAMPLES/DRUMS/kick.wav" transpose="12" cents="0">
                        <zone startSamplePos="0" endSamplePos="22050" />
                    </osc1>
                </sound>
                <sound name="SYNTH_TOM" polyphonic="poly" mode="subtractive">
                    <osc1 type="square" transpose="0" cents="0" />
                </sound>
                <midiOutput channel="9" note="42" />
                <gateOutput channel="2" />
            </soundSources>
        </kit>
    </instruments>
    <sections><section id="0" numRepeats="1" /></sections>
    <sessionClips>
        <instrumentClip instrumentPresetName="HYBRID_KIT" instrumentPresetFolder="KITS" isPlaying="1" length="384" section="0">
            <noteRows>
                <noteRow drumIndex="0" muted="1" noteDataWithSplitProb="0x0000000000000060644014000000000000C000000060644014000000">
                    <soundParams volume="0x40000000" pan="0x00000000" />
                </noteRow>
                <noteRow drumIndex="1" muted="0" noteDataWithSplitProb="0x0000006000000060644014000000" />
                <noteRow drumIndex="2" muted="0" noteDataWithSplitProb="0x000000C000000060644014000000" />
                <noteRow drumIndex="3" muted="0" noteDataWithSplitProb="0x0000012000000060644014000000" />
                <noteRow drumIndex="65535" muted="0" noteDataWithSplitProb="0x0000000000000060644014000000" />
            </noteRows>
        </instrumentClip>
    </sessionClips>
</song>"""
    song = parse_song_xml(xml)
    plan = build_song_plan(song, sd_root=SD_ROOT_DIR, title="Hybrid Kit")

    # Notices for SynthDrum, MidiDrum, GateDrum, and unassigned 65535 row
    non_sample_notices = [n for n in plan.notices if n.code == "NON_SAMPLE_KIT_DRUM"]
    assert len(non_sample_notices) == 3
    assert any(n.code == "UNASSIGNED_DRUM_INDEX" for n in plan.notices)

    proj_el, _ = build_project_element(plan)
    proj_xml = serialize_xml_element(proj_el)
    validate_project_xml(proj_xml)

    # Every <Points> with <RealPoint> in the document has unit= set
    for pts_el in proj_el.iter("Points"):
        if pts_el.find("RealPoint") is not None:
            assert pts_el.attrib.get("unit"), "<Points> containing <RealPoint> must specify unit="

    read_proj = read_dawproject(build_dawproject_bytes(plan))
    assert_song_plan_roundtrip(plan, read_proj)

    # Only 1 SampleDrum (drumIndex=0) + 1 MIDI child track
    kit_group = read_proj.tracks[0]
    assert [ct.id for ct in kit_group.child_tracks] == ["t0_d0", "t0_midi"]
    d0_trk = kit_group.child_tracks[0]
    assert d0_trk.muted is True

    # Pitched sample drum: 0.5s @ 120 BPM with transpose=+12 -> duration = 0.5 beats, wrapped in <Lanes timeUnit="beats">
    sc0_slots = {s.track_id: s for s in read_proj.scenes[0].slots}
    d0_cont = sc0_slots["t0_d0"].clip
    assert d0_cont is not None
    assert len(d0_cont.clips) == 2
    for hit_clip in d0_cont.clips:
        assert hit_clip.duration == pytest.approx(0.5)
        assert len(hit_clip.envelopes) == 1
        assert hit_clip.envelopes[0].expression == "transpose"
        assert hit_clip.envelopes[0].unit == "semitones"
        assert hit_clip.envelopes[0].points[0].value == pytest.approx(12.0)

    # group-notes MIDI child holds all 4 valid drum rows at keys 36, 37, 38, 39 (unassigned 65535 excluded)
    midi_clip = sc0_slots["t0_midi"].clip
    assert midi_clip is not None
    assert sorted({n.key for n in midi_clip.notes}) == [36, 37, 38, 39]

    # Negative XSD mutation test: placing 2 <Clip> elements directly inside <ClipSlot> must fail Project.xsd!
    xmlschema = _import_xmlschema()
    mutated_el = copy.deepcopy(proj_el)
    d0_slot_el = mutated_el.find("./Scenes/Scene/Lanes/ClipSlot[@track='t0_d0']")
    assert d0_slot_el is not None
    existing_clip_el = d0_slot_el.find("Clip")
    assert existing_clip_el is not None
    d0_slot_el.append(copy.deepcopy(existing_clip_el))
    with pytest.raises(xmlschema.XMLSchemaValidationError):
        validate_project_xml(serialize_xml_element(mutated_el))


def test_ws43_kit_fill_scene_and_last_iterance_choke_consistency() -> None:
    """Verify Kit [FILL] scene recomputes drum_audio_hits (OFF + FILL, excluding NOT_FILL) and LAST iterance chokes both audio & MIDI."""
    xml = """<?xml version="1.0" encoding="UTF-8"?>
<song firmwareVersion="c1.3.0" timePerTimerTick="229" timerTickFraction="-1342177280" inputTickMagnitude="2">
    <instruments>
        <kit presetName="FILL_KIT" presetFolder="KITS"
             clipInstances="0x000000000000030000000000">
            <soundSources>
                <sound name="HAT_CL" polyphonic="choke" mode="subtractive">
                    <osc1 type="sample" loopMode="cut" reversed="0" fileName="SAMPLES/DRUMS/hat_closed.wav" transpose="0" cents="0">
                        <zone startSamplePos="0" endSamplePos="11025" />
                    </osc1>
                </sound>
                <sound name="HAT_OP" polyphonic="choke" mode="subtractive">
                    <osc1 type="sample" loopMode="once" reversed="0" fileName="SAMPLES/DRUMS/hat_open.wav" transpose="0" cents="0">
                        <zone startSamplePos="0" endSamplePos="44100" />
                    </osc1>
                </sound>
            </soundSources>
        </kit>
    </instruments>
    <sections><section id="0" numRepeats="2" /></sections>
    <sessionClips>
        <!-- Drum 0 (HAT_CL): pos 0 OFF (0000 00), pos 96 NOT_FILL (0000 01), pos 192 FILL (0000 02), pos 288 (beat 3.0) LAST (0002 00)
             Drum 1 (HAT_OP): pos 192 (beat 2.0) LAST (len 192 = 2.0 beats; in final pass [4,8), starts at 6.0 and is choked by Drum 0 LAST at 7.0 -> dur 1.0) -->
        <instrumentClip instrumentPresetName="FILL_KIT" instrumentPresetFolder="KITS" isPlaying="1" length="384" section="0">
            <noteRows>
                <noteRow drumIndex="0" muted="0"
                         noteDataWithSplitProb="0x00000000000000606440140000000000006000000060644014000001000000C0000000606440140000020000012000000060644014000200" />
                <noteRow drumIndex="1" muted="0"
                         noteDataWithSplitProb="0x000000C0000000C0644014000200" />
            </noteRows>
        </instrumentClip>
    </sessionClips>
</song>"""
    song = parse_song_xml(xml)
    plan = build_song_plan(
        song,
        policy=SemanticPolicy(fill_mode="fill-scene", kit_mode="both"),
        sd_root=SD_ROOT_DIR,
        title="Kit Fill & LAST Test",
    )

    zip_bytes = build_dawproject_bytes(plan)
    validate_project_xml(build_project_xml(plan))
    read_proj = read_dawproject(zip_bytes)
    assert_song_plan_roundtrip(plan, read_proj)

    # Scene 0 (normal): Drum 0 has OFF (0.0) + NOT_FILL (1.0) -> [0.0, 1.0]
    sc0_slots = {s.track_id: s for s in read_proj.scenes[0].slots}
    d0_sc0 = sc0_slots["t0_d0"].clip
    assert d0_sc0 is not None
    assert [h.time for h in d0_sc0.clips] == pytest.approx([0.0, 1.0])

    # Scene 1 ([FILL]): Drum 0 has OFF (0.0) + FILL (2.0), NOT_FILL (1.0) excluded -> [0.0, 2.0]
    sc1_slots = {s.track_id: s for s in read_proj.scenes[1].slots}
    d0_sc1 = sc1_slots["t0_d0"].clip
    assert d0_sc1 is not None
    assert [h.time for h in d0_sc1.clips] == pytest.approx([0.0, 2.0])

    # Arrangement instance (length 768 ticks = 8.0 beats = 2 passes):
    # In pass 1 [4.0, 8.0), Drum 1 LAST at 6.0 (2.0 beats) is choked by Drum 0 LAST at 7.0 -> duration = 1.0 beat in both audio & MIDI!
    d1_arr = read_proj.arrangement_clips_by_track["t0_d1"][0]
    assert len(d1_arr.clips) == 1
    assert d1_arr.clips[0].time == pytest.approx(6.0)
    assert d1_arr.clips[0].duration == pytest.approx(1.0)

    midi_arr = read_proj.arrangement_clips_by_track["t0_midi"][0]
    hat_op_midi = [n for n in midi_arr.notes if n.key == 37]
    assert len(hat_op_midi) == 1
    assert hat_op_midi[0].time == pytest.approx(6.0)
    assert hat_op_midi[0].duration == pytest.approx(1.0)


def test_ws4_no_absolute_host_paths_in_generated_archives(tmp_path: Path) -> None:
    """Verify S1: no absolute host filesystem paths appear anywhere in project.xml or metadata.xml."""
    for fixture_name in ("08_kit_drumindex_and_choke.xml", "10_audio_clip_and_arranger.xml"):
        song = parse_song_file(SYNTHETIC_DIR / fixture_name)
        plan = build_song_plan(song, sd_root=SD_ROOT_DIR, title=fixture_name)
        proj_xml = build_project_xml(plan)
        meta_xml = build_metadata_xml(plan)
        assert str(SD_ROOT_DIR) not in proj_xml
        assert str(SD_ROOT_DIR) not in meta_xml
        assert "/home/" not in proj_xml
        validate_project_xml(proj_xml)
        validate_metadata_xml(meta_xml)
        out_zip = write_dawproject(plan, tmp_path / f"{fixture_name}.dawproject")
        validate_dawproject_zip(out_zip)


def test_ws4_scene_clipslots_timeunit_beats_and_no_drum_param_leak() -> None:
    """Verify Scene <ClipSlot>s set timeUnit='beats' and per-drum param diffs don't leak onto kit buses."""
    xml = """<?xml version="1.0" encoding="UTF-8"?>
<song firmwareVersion="4.1.4-alpha" timePerTimerTick="224" timerTickFraction="366643550" inputTickMagnitude="2">
    <instruments>
        <kit presetName="89" presetFolder="KITS">
            <soundSources>
                <sound name="KICK" polyphonic="poly" mode="subtractive">
                    <osc1 type="sample" loopMode="cut" reversed="0" fileName="SAMPLES/DRUMS/kick.wav">
                        <zone startSamplePos="0" endSamplePos="22050" />
                    </osc1>
                    <defaultParams hpfFrequency="-2147483648" hpfResonance="-2147483648" />
                </sound>
            </soundSources>
        </kit>
    </instruments>
    <sections>
        <section id="0" numRepeats="0" />
        <section id="1" numRepeats="0" />
    </sections>
    <sessionClips>
        <instrumentClip instrumentPresetName="89" instrumentPresetFolder="KITS" isPlaying="1" length="384" section="1">
            <noteRows>
                <noteRow drumIndex="0" noteDataWithSplitProb="0x00000000000000306440140000000000006000000030644014000000">
                    <soundParams hpfFrequency="-2147483648" hpfResonance="-2147483648" />
                </noteRow>
            </noteRows>
        </instrumentClip>
        <instrumentClip instrumentPresetName="89" instrumentPresetFolder="KITS" isPlaying="1" length="384" section="0">
            <noteRows>
                <noteRow drumIndex="0" noteDataWithSplitProb="0x00000000000000306440140000000000006000000030644014000000">
                    <soundParams hpfFrequency="-1073741824" hpfResonance="0" />
                </noteRow>
            </noteRows>
        </instrumentClip>
    </sessionClips>
</song>"""
    song = parse_song_xml(xml)
    plan = build_song_plan(song, sd_root=SD_ROOT_DIR, title="Kit Loop & Diff Test")

    # Per-drum static diff must not leak onto the parent kit track envelopes or inject a spurious Equalizer
    kit_trk = plan.tracks[0]
    assert kit_trk.envelopes == ()
    assert kit_trk.devices == ()
    assert any(n.code == "MULTI_CLIP_DRUM_PARAM_DIFF" for n in plan.notices)

    proj_el, _ = build_project_element(plan)
    proj_xml = serialize_xml_element(proj_el)
    validate_project_xml(proj_xml)

    # Every <ClipSlot> in <Scenes> must declare timeUnit="beats" so hosts do not interpret duration as seconds
    slot_els = proj_el.findall("./Scenes/Scene/Lanes/ClipSlot")
    assert len(slot_els) > 0
    assert all(slot_el.attrib.get("timeUnit") == "beats" for slot_el in slot_els)

    # Every inner kit drum hit clip across both scenes (2 scenes x 2 hits) must use beat-timed
    # <Warps> (contentTimeUnit="beats") so Bitwig treats the enclosing launcher <Clip><Clips> length
    # and loop bounds in beats.
    d0_hit_els = proj_el.findall("./Scenes/Scene/Lanes/ClipSlot[@track='t0_d0']/Clip/Clips/Clip")
    assert len(d0_hit_els) == 4
    for hit_el in d0_hit_els:
        assert hit_el.attrib.get("contentTimeUnit") == "beats"
        assert hit_el.attrib.get("playStart") == "0"
        assert "playStop" not in hit_el.attrib
        warps_el = hit_el.find("Warps")
        assert warps_el is not None
        assert warps_el.attrib.get("timeUnit") == "beats"
        assert warps_el.attrib.get("contentTimeUnit") == "seconds"
        audio_el = warps_el.find("Audio")
        assert audio_el is not None and audio_el.attrib.get("algorithm") == "stretch"

    read_proj = read_dawproject(build_dawproject_bytes(plan))
    assert_song_plan_roundtrip(plan, read_proj)
    assert read_proj.tracks[0].devices == ()
    assert read_proj.arrangement_envelopes_by_track.get("t0", ()) == ()
