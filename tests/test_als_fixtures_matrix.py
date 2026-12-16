"""Slice 1c 20-fixture verification matrix & Option K1 round-trip tests for Ableton `.als`."""

from __future__ import annotations

from pathlib import Path

import pytest

from deluge2daw.ableton import (
    AlsTemplateLibrary,
    assert_song_plan_als_roundtrip,
    read_als,
    validate_als_file,
    write_als_project,
)
from deluge2daw.deluge import parse_song_file
from deluge2daw.semantics import VALID_KIT_MODES, build_song_plan
from tests.helpers.faux_live import write_faux_live_als

FIXTURES_DIR = Path(__file__).resolve().parent / "fixtures"
SYNTHETIC_DIR = FIXTURES_DIR / "synthetic"
REAL_DIR = FIXTURES_DIR / "real"
SD_ROOT_DIR = FIXTURES_DIR / "sd_root"

SYNTHETIC_FIXTURES = sorted(SYNTHETIC_DIR.glob("*.xml"))
REAL_FIXTURES = sorted(REAL_DIR.glob("*.[xX][mM][lL]"))
ALL_20_FIXTURES = (*SYNTHETIC_FIXTURES, *REAL_FIXTURES)

KIT_FIXTURES = (
    SYNTHETIC_DIR / "08_kit_drumindex_and_choke.xml",
    REAL_DIR / "Doot.XML",
    REAL_DIR / "Test 2.XML",
    REAL_DIR / "SONG001.XML",
    REAL_DIR / "SONG009.XML",
)


@pytest.fixture(scope="module")
def live12_template(tmp_path_factory: pytest.TempPathFactory) -> AlsTemplateLibrary:
    tpl_path = tmp_path_factory.mktemp("als_tpl12") / "faux_live12.als"
    return AlsTemplateLibrary.from_als_path(write_faux_live_als(tpl_path, live_version=12))


@pytest.fixture(scope="module")
def live11_template(tmp_path_factory: pytest.TempPathFactory) -> AlsTemplateLibrary:
    tpl_path = tmp_path_factory.mktemp("als_tpl11") / "faux_live11.als"
    return AlsTemplateLibrary.from_als_path(write_faux_live_als(tpl_path, live_version=11))


def test_als_fixture_discovery_count() -> None:
    assert len(SYNTHETIC_FIXTURES) == 10
    assert len(REAL_FIXTURES) == 10
    assert len(ALL_20_FIXTURES) == 20


@pytest.mark.parametrize(
    ("mode_label", "synth_plugin", "fx_plugin"),
    [
        ("default", "deluge-vst", "deluge-fx"),
        ("native", "none", "native"),
    ],
)
@pytest.mark.parametrize("fixture_path", ALL_20_FIXTURES, ids=lambda p: p.name)
def test_als_all_20_fixtures_validate_and_roundtrip(
    fixture_path: Path,
    mode_label: str,
    synth_plugin: str,
    fx_plugin: str,
    live12_template: AlsTemplateLibrary,
    tmp_path: Path,
) -> None:
    """All 20 synthetic & real fixtures pass validate_als_file and assert_song_plan_als_roundtrip."""
    song = parse_song_file(fixture_path)
    plan = build_song_plan(
        song,
        sd_root=SD_ROOT_DIR,
        title=fixture_path.stem,
        synth_plugin=synth_plugin,
        fx_plugin=fx_plugin,
    )
    out_als = tmp_path / f"{fixture_path.stem}_{mode_label}.als"
    als_path, _ = write_als_project(plan, out_als, live12_template)
    validate_als_file(als_path)

    read_proj = read_als(als_path)
    assert read_proj.is_live_12 is True
    assert_song_plan_als_roundtrip(plan, read_proj, als_path.parent)


@pytest.mark.parametrize("kit_mode", VALID_KIT_MODES)
@pytest.mark.parametrize("fixture_path", KIT_FIXTURES, ids=lambda p: p.name)
def test_als_kit_fixtures_all_kit_modes_roundtrip(
    fixture_path: Path,
    kit_mode: str,
    live12_template: AlsTemplateLibrary,
    tmp_path: Path,
) -> None:
    """Kit fixtures pass Option K1 validation & round-trip across both, group-audio, and group-notes."""
    song = parse_song_file(fixture_path)
    plan = build_song_plan(
        song,
        sd_root=SD_ROOT_DIR,
        title=fixture_path.stem,
        kit_mode=kit_mode,
    )
    out_als = tmp_path / f"{fixture_path.stem}_{kit_mode}.als"
    als_path, _ = write_als_project(plan, out_als, live12_template, kit_mode=kit_mode)
    validate_als_file(als_path)

    read_proj = read_als(als_path)
    assert_song_plan_als_roundtrip(plan, read_proj, als_path.parent, kit_mode=kit_mode)


@pytest.mark.parametrize(
    "fixture_path",
    [
        SYNTHETIC_DIR / "08_kit_drumindex_and_choke.xml",
        SYNTHETIC_DIR / "10_audio_clip_and_arranger.xml",
        REAL_DIR / "Test 2.XML",
    ],
    ids=lambda p: p.name,
)
def test_als_live11_template_smoke_roundtrip(
    fixture_path: Path,
    live11_template: AlsTemplateLibrary,
    tmp_path: Path,
) -> None:
    """Smoke pass verifying Live 11 dialect (<MasterTrack>, Active sends, ScaleInformation) round-trips."""
    song = parse_song_file(fixture_path)
    plan = build_song_plan(
        song,
        sd_root=SD_ROOT_DIR,
        title=fixture_path.stem,
        synth_plugin="none",
        fx_plugin="native",
    )
    out_als = tmp_path / f"{fixture_path.stem}_live11.als"
    als_path, _ = write_als_project(plan, out_als, live11_template)
    validate_als_file(als_path)

    read_proj = read_als(als_path)
    assert read_proj.is_live_12 is False
    assert read_proj.master_tag == "MasterTrack"
    assert_song_plan_als_roundtrip(plan, read_proj, als_path.parent)


def test_als_roundtrip_negative_mutations_fail_cleanly(
    live12_template: AlsTemplateLibrary,
    tmp_path: Path,
) -> None:
    """Negative red-then-green checks proving assert_song_plan_als_roundtrip catches mismatches."""
    import gzip
    import xml.etree.ElementTree as ET
    from deluge2daw.ableton.package import compress_als_xml, serialize_als_xml

    song = parse_song_file(SYNTHETIC_DIR / "08_kit_drumindex_and_choke.xml")
    plan = build_song_plan(song, sd_root=SD_ROOT_DIR, title="NegKit", kit_mode="both")
    als_path, _ = write_als_project(plan, tmp_path / "neg.als", live12_template)
    read_ok = read_als(als_path)
    assert_song_plan_als_roundtrip(plan, read_ok, als_path.parent)

    # 1. Corrupt Session kit WAV on disk -> truncated frame count & same-length silent WAV energy checks fail
    kit_wav = next((als_path.parent / "Samples" / "Imported" / "kit_loops").glob("*.wav"))
    orig_bytes = kit_wav.read_bytes()
    try:
        from deluge2daw.ableton.kit_audio import (
            decode_wav_to_float_frames,
            encode_float_frames_to_wav,
        )

        orig_frames, orig_ch, orig_sr = decode_wav_to_float_frames(orig_bytes)

        kit_wav.write_bytes(encode_float_frames_to_wav([[0.0] * orig_ch] * 10, orig_ch, orig_sr))
        with pytest.raises(AssertionError, match="frame count"):
            assert_song_plan_als_roundtrip(plan, read_ok, als_path.parent)

        # Same frame count, zero PCM energy -> exercises energy assertion independently
        kit_wav.write_bytes(
            encode_float_frames_to_wav([[0.0] * orig_ch] * len(orig_frames), orig_ch, orig_sr)
        )
        with pytest.raises(AssertionError, match="energy="):
            assert_song_plan_als_roundtrip(plan, read_ok, als_path.parent)
    finally:
        kit_wav.write_bytes(orig_bytes)

    # 2. Mutate NoteId / MIDI pitch -> assert_song_plan_als_roundtrip catches note mismatch
    root = ET.fromstring(gzip.decompress(als_path.read_bytes()))
    note_kt = root.find(".//MidiClip/Notes/KeyTracks/KeyTrack/MidiKey")
    assert note_kt is not None
    note_kt.set("Value", "99")
    bad_als = tmp_path / "bad_note.als"
    bad_als.write_bytes(compress_als_xml(serialize_als_xml(root)))
    with pytest.raises(AssertionError):
        assert_song_plan_als_roundtrip(plan, read_als(bad_als), als_path.parent)

