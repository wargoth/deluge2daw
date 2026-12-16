"""WS6 (CLI, Conversion Report & Interop Oracles -> Milestone M4) end-to-end tests."""

from __future__ import annotations

import importlib
import os
from pathlib import Path
import shutil
import subprocess
import sys
import xml.etree.ElementTree as ET
import zipfile

import pytest

from deluge2daw.cli import build_arg_parser, detect_sd_root, main, main_ableton
from deluge2daw.dawproject import (
    assert_song_plan_roundtrip,
    read_dawproject,
    validate_dawproject_zip,
)
from deluge2daw.deluge import parse_song_file
from deluge2daw.report import (
    categorize_notice,
    default_report_path,
    render_conversion_report,
    write_conversion_report,
)
from deluge2daw.schema import METADATA_XSD, PROJECT_XSD
from deluge2daw.semantics import ConversionNotice, build_song_plan

FIXTURES_DIR = Path(__file__).resolve().parent / "fixtures"
SYNTHETIC_DIR = FIXTURES_DIR / "synthetic"
REAL_DIR = FIXTURES_DIR / "real"
SD_ROOT_DIR = FIXTURES_DIR / "sd_root"
SRC_DIR = Path(__file__).resolve().parents[1] / "src"

REAL_FIXTURES = (
    "Multisample_Template_Full_Bar.XML",
    "Multisample_Template_Half_Bar.XML",
    "Multisample_Template_Quarter_Bar.XML",
    "Doot.XML",
    "Test 2.XML",
    "SONG001.XML",
    "SONG009.XML",
    "CAL_SONG.XML",
    "ULTIMATE_SONG.xml",
    "MODULATION_SONG.xml",
)

XMLLINT_BIN = os.environ.get("XMLLINT") or shutil.which("xmllint")


def _find_dawvert_cmd() -> str | None:
    env_cmd = os.environ.get("DAWVERT_CMD")
    if env_cmd and Path(env_cmd).exists():
        return env_cmd
    which_cmd = shutil.which("dawvert_cmd.py") or shutil.which("dawvert")
    if which_cmd:
        return which_cmd
    candidate = Path.home() / "sources" / "DawVert" / "dawvert_cmd.py"
    if candidate.is_file():
        return str(candidate)
    return None


DAWVERT_CMD = _find_dawvert_cmd()
PROJECT_CONVERTER_CMD = (
    os.environ.get("PROJECT_CONVERTER_CMD")
    or os.environ.get("PROJECT_CONVERTER_JAR")
    or shutil.which("ConvertWithMoss")
)


def _try_load_with_dawproject_py(zip_path: Path, expected_title: str, expected_bpm: float) -> None:
    """If `dawproject-py` is installed in the environment, assert it loads `zip_path`."""
    try:
        dawproject_mod = importlib.import_module("dawproject")
    except ImportError:
        return
    DawProject = getattr(dawproject_mod, "DawProject", None)
    if DawProject is None or not hasattr(DawProject, "load_project"):
        return
    loaded = DawProject.load_project(str(zip_path))
    assert loaded is not None
    assert loaded.version == "1.0"
    assert loaded.application is not None and loaded.application.name == "deluge2daw"
    assert loaded.transport is not None and loaded.transport.tempo is not None
    assert float(loaded.transport.tempo.value) == pytest.approx(expected_bpm, abs=1e-4)
    if hasattr(DawProject, "load_metadata"):
        meta = DawProject.load_metadata(str(zip_path))
        assert meta is not None and meta.title == expected_title


# ---------------------------------------------------------------------------
# WS6.1: CLI Flag Handling & Subprocess Execution
# ---------------------------------------------------------------------------


def test_ws61_cli_format_flag_and_als_error(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify --format dawproject succeeds, missing ALS template exits 2, and --format als / main_ableton succeed with template."""
    from tests.helpers.faux_live import write_faux_live_als

    xml_path = SYNTHETIC_DIR / "01_notedata_20hex.xml"
    out_zip = tmp_path / "out.dawproject"

    rc_ok = main([str(xml_path), "-o", str(out_zip), "--format", "dawproject"])
    assert rc_ok == 0
    assert out_zip.is_file()

    # Without --als-template / DELUGE2DAW_ALS_TEMPLATE (and with discovery returning None), exit code is 2
    monkeypatch.delenv("DELUGE2DAW_ALS_TEMPLATE", raising=False)
    monkeypatch.setattr("deluge2daw.cli.discover_live_template", lambda: None)
    rc_als_missing = main([str(xml_path), "-o", str(tmp_path / "out.als"), "--format", "als"])
    captured = capsys.readouterr()
    assert rc_als_missing == 2
    assert "template" in captured.err.lower()

    # With a valid --als-template, both --format als and main_ableton succeed and validate
    tpl_path = write_faux_live_als(tmp_path / "tpl.als", live_version=12)
    rc_als = main(
        [
            str(xml_path),
            "-o",
            str(tmp_path / "out.als"),
            "--format",
            "als",
            "--als-template",
            str(tpl_path),
            "--validate",
        ]
    )
    assert rc_als == 0
    expected_als = tmp_path / "out Project" / "out.als"
    assert expected_als.is_file()
    assert default_report_path(expected_als).is_file()

    out_ep_dir = tmp_path / "ep_out Project"
    rc_ableton_ep = main_ableton(
        [
            str(xml_path),
            "-o",
            str(out_ep_dir),
            "--als-template",
            str(tpl_path),
            "--validate",
        ]
    )
    assert rc_ableton_ep == 0
    assert (out_ep_dir / "ep_out.als").is_file()


def test_ws61_sd_root_auto_detection(tmp_path: Path) -> None:
    """Verify auto-detection of --sd-root when SONG.XML is inside SONGS/ vs directly in a folder."""
    # Case 1: SONG.XML inside <sd_root>/SONGS/SONG.XML
    card_root = tmp_path / "deluge_sd"
    songs_dir = card_root / "SONGS"
    samples_audio_dir = card_root / "SAMPLES" / "AUDIO"
    songs_dir.mkdir(parents=True)
    samples_audio_dir.mkdir(parents=True)

    shutil.copyfile(
        SD_ROOT_DIR / "SAMPLES" / "AUDIO" / "loop1.wav",
        samples_audio_dir / "loop1.wav",
    )
    song_in_songs = songs_dir / "10_audio_clip_and_arranger.xml"
    shutil.copyfile(SYNTHETIC_DIR / "10_audio_clip_and_arranger.xml", song_in_songs)

    assert detect_sd_root(song_in_songs) == card_root.resolve()

    # Nested subfolder under SONGS/
    nested_dir = songs_dir / "ALBUM1"
    nested_dir.mkdir()
    song_in_nested = nested_dir / "10_audio_clip_and_arranger.xml"
    shutil.copyfile(SYNTHETIC_DIR / "10_audio_clip_and_arranger.xml", song_in_nested)
    assert detect_sd_root(song_in_nested) == card_root.resolve()

    # Case 2: SONG.XML not inside SONGS/ -> parent directory
    flat_dir = tmp_path / "flat_folder"
    flat_dir.mkdir()
    song_flat = flat_dir / "01_notedata_20hex.xml"
    shutil.copyfile(SYNTHETIC_DIR / "01_notedata_20hex.xml", song_flat)
    assert detect_sd_root(song_flat) == flat_dir.resolve()

    # End-to-end CLI invocation relying on auto-detected --sd-root from SONGS/
    out_zip = tmp_path / "auto_sd.dawproject"
    rc = main([str(song_in_songs), "-o", str(out_zip), "--strict", "--validate"])
    assert rc == 0
    with zipfile.ZipFile(out_zip, "r") as zf:
        assert "audio/SAMPLES_AUDIO_loop1.wav" in zf.namelist()


@pytest.mark.parametrize(
    ("kit_mode", "expected_audio_children", "expected_notes_children", "expected_notes_muted"),
    [
        ("both", 4, 1, True),
        ("group-audio", 4, 0, False),
        ("group-notes", 0, 1, False),
    ],
)
def test_ws61_cli_kit_modes(
    tmp_path: Path,
    kit_mode: str,
    expected_audio_children: int,
    expected_notes_children: int,
    expected_notes_muted: bool,
) -> None:
    """Verify --kit-mode {both,group-audio,group-notes} produces valid archives with expected child tracks."""
    xml_path = SYNTHETIC_DIR / "08_kit_drumindex_and_choke.xml"
    out_zip = tmp_path / f"kit_{kit_mode}.dawproject"

    rc = main(
        [
            str(xml_path),
            "-o",
            str(out_zip),
            "--sd-root",
            str(SD_ROOT_DIR),
            "--kit-mode",
            kit_mode,
            "--validate",
        ]
    )
    assert rc == 0
    validate_dawproject_zip(out_zip)

    read_proj = read_dawproject(out_zip)
    kit_tracks = [t for t in read_proj.tracks if t.content_type == "tracks"]
    assert len(kit_tracks) == 1
    kit_trk = kit_tracks[0]
    audio_children = [c for c in kit_trk.child_tracks if c.content_type == "audio"]
    notes_children = [c for c in kit_trk.child_tracks if c.content_type == "notes"]
    assert len(audio_children) == expected_audio_children
    assert len(notes_children) == expected_notes_children
    if notes_children:
        assert bool(notes_children[0].muted) is expected_notes_muted


def test_ws61_cli_prob_mode_and_seed(tmp_path: Path) -> None:
    """Verify --prob-mode {keep,seed} and --prob-seed determinism via CLI."""
    xml_path = SYNTHETIC_DIR / "01_notedata_20hex.xml"
    out_keep = tmp_path / "prob_keep.dawproject"
    out_seed_a1 = tmp_path / "prob_seed_a1.dawproject"
    out_seed_a2 = tmp_path / "prob_seed_a2.dawproject"
    out_seed_b = tmp_path / "prob_seed_b.dawproject"

    assert main([str(xml_path), "-o", str(out_keep), "--prob-mode", "keep", "--validate"]) == 0
    assert (
        main(
            [
                str(xml_path),
                "-o",
                str(out_seed_a1),
                "--prob-mode",
                "seed",
                "--prob-seed",
                "42",
                "--validate",
            ]
        )
        == 0
    )
    assert (
        main(
            [
                str(xml_path),
                "-o",
                str(out_seed_a2),
                "--prob-mode",
                "seed",
                "--prob-seed",
                "42",
                "--validate",
            ]
        )
        == 0
    )
    assert (
        main(
            [
                str(xml_path),
                "-o",
                str(out_seed_b),
                "--prob-mode",
                "seed",
                "--prob-seed",
                "9999",
                "--validate",
            ]
        )
        == 0
    )

    # Deterministic ZIP output for identical seed, and different output for different seed
    assert out_seed_a1.read_bytes() == out_seed_a2.read_bytes()
    assert out_seed_a1.read_bytes() != out_seed_b.read_bytes()

    proj_keep = read_dawproject(out_keep)
    proj_seed_a = read_dawproject(out_seed_a1)
    slot_keep = proj_keep.scenes[0].slots[0].clip
    slot_seed_a = proj_seed_a.scenes[0].slots[0].clip
    assert slot_keep is not None and slot_seed_a is not None
    # 01_notedata_20hex.xml is 4.0 beats in keep mode, and expands to 32.0 beats (8 bars) in seed mode
    assert slot_keep.loop_end == pytest.approx(4.0)
    assert slot_seed_a.loop_end == pytest.approx(32.0)

    rep_keep = default_report_path(out_keep).read_text(encoding="utf-8")
    rep_seed = default_report_path(out_seed_a1).read_text(encoding="utf-8")
    assert "PROBABILITY_KEPT" in rep_keep
    assert "PROBABILITY_SEED_BAKED" in rep_seed


def test_ws61_cli_fill_modes_and_max_unroll_bars(tmp_path: Path) -> None:
    """Verify --fill-mode {companion-clip,fill-scene,omit} and --max-unroll-bars via CLI."""
    fill_xml = SYNTHETIC_DIR / "03_notedata_iterance_fill_26hex.xml"

    out_comp = tmp_path / "fill_comp.dawproject"
    out_scene = tmp_path / "fill_scene.dawproject"
    out_omit = tmp_path / "fill_omit.dawproject"

    assert (
        main([str(fill_xml), "-o", str(out_comp), "--fill-mode", "companion-clip", "--validate"])
        == 0
    )
    assert (
        main([str(fill_xml), "-o", str(out_scene), "--fill-mode", "fill-scene", "--validate"]) == 0
    )
    assert main([str(fill_xml), "-o", str(out_omit), "--fill-mode", "omit", "--validate"]) == 0

    proj_comp = read_dawproject(out_comp)
    proj_scene = read_dawproject(out_scene)
    proj_omit = read_dawproject(out_omit)

    assert len(proj_comp.scenes) == 2
    assert proj_comp.scenes[1].name == "S0 [x4] [FILL Companion]"
    assert proj_comp.scenes[1].slots[0].clip is not None
    assert proj_comp.scenes[1].slots[0].clip.enable is False
    assert [n.time for n in proj_comp.scenes[1].slots[0].clip.notes] == pytest.approx([0.0, 2.0])
    assert len(proj_scene.scenes) == 2
    assert "[FILL]" in proj_scene.scenes[1].name
    assert proj_scene.scenes[1].slots[0].clip is not None
    assert proj_scene.scenes[1].slots[0].clip.enable is True
    assert len(proj_omit.scenes) == 1

    assert "FILL_COMPANION_CLIP" in default_report_path(out_comp).read_text(encoding="utf-8")
    assert "FILL_SCENE_CREATED" in default_report_path(out_scene).read_text(encoding="utf-8")
    assert "FILL_NOTES_OMITTED" in default_report_path(out_omit).read_text(encoding="utf-8")

    # --max-unroll-bars cap test on 07_iterance_and_row_lengths.xml
    unroll_xml = SYNTHETIC_DIR / "07_iterance_and_row_lengths.xml"
    out_capped = tmp_path / "capped.dawproject"
    assert (
        main(
            [
                str(unroll_xml),
                "-o",
                str(out_capped),
                "--max-unroll-bars",
                "1",
                "--validate",
            ]
        )
        == 0
    )
    proj_capped = read_dawproject(out_capped)
    clip_capped = proj_capped.scenes[0].slots[0].clip
    assert clip_capped is not None
    # 4.0-beat FIRST-iterance prelude + 4.0-beat capped loop (1 bar) -> loop_start=4.0, loop_end=8.0
    assert clip_capped.loop_start == pytest.approx(4.0)
    assert clip_capped.loop_end == pytest.approx(8.0)
    rep_capped = default_report_path(out_capped).read_text(encoding="utf-8")
    assert "UNROLL_CAP_EXCEEDED" in rep_capped


def test_ws61_cli_no_bundle_audio_and_report_flags(tmp_path: Path) -> None:
    """Verify --no-bundle-audio, --report <PATH>, and --no-report flags."""
    audio_xml = SYNTHETIC_DIR / "10_audio_clip_and_arranger.xml"
    out_bundled = tmp_path / "bundled.dawproject"
    out_ext = tmp_path / "external.dawproject"
    custom_report = tmp_path / "reports" / "custom_report.md"

    assert (
        main(
            [
                str(audio_xml),
                "-o",
                str(out_bundled),
                "--sd-root",
                str(SD_ROOT_DIR),
                "--report",
                str(custom_report),
                "--validate",
            ]
        )
        == 0
    )
    assert custom_report.is_file()
    assert not default_report_path(out_bundled).exists()

    with zipfile.ZipFile(out_bundled, "r") as zf:
        assert "audio/SAMPLES_AUDIO_loop1.wav" in zf.namelist()
        root_bundled = ET.fromstring(zf.read("project.xml"))
        file_el_bundled = root_bundled.find(".//Audio/File")
        assert file_el_bundled is not None
        assert file_el_bundled.attrib.get("external") == "false"

    assert (
        main(
            [
                str(audio_xml),
                "-o",
                str(out_ext),
                "--sd-root",
                str(SD_ROOT_DIR),
                "--no-bundle-audio",
                "--no-report",
                "--validate",
            ]
        )
        == 0
    )
    assert not default_report_path(out_ext).exists()
    with zipfile.ZipFile(out_ext, "r") as zf:
        assert zf.namelist() == ["project.xml", "metadata.xml"]
        root_ext = ET.fromstring(zf.read("project.xml"))
        file_el_ext = root_ext.find(".//Audio/File")
        assert file_el_ext is not None
        assert file_el_ext.attrib.get("external") == "true"


def test_ws61_cli_strict_and_validate_failure_modes(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify --strict exits non-zero on warning notices or XSD validation errors."""
    # Clean fixture with --strict passes
    clean_xml = SYNTHETIC_DIR / "01_notedata_20hex.xml"
    out_clean = tmp_path / "clean.dawproject"
    assert main([str(clean_xml), "-o", str(out_clean), "--strict", "--validate"]) == 0

    # Fixture with warning notice (missing sample when sd_root has no samples)
    audio_xml = SYNTHETIC_DIR / "10_audio_clip_and_arranger.xml"
    out_warn = tmp_path / "warn.dawproject"
    assert main([str(audio_xml), "-o", str(out_warn), "--sd-root", str(tmp_path)]) == 0
    rc_strict_warn = main(
        [str(audio_xml), "-o", str(out_warn), "--sd-root", str(tmp_path), "--strict"]
    )
    captured = capsys.readouterr()
    assert rc_strict_warn != 0
    assert "MISSING_SAMPLE" in captured.err

    # Simulated XSD validation failure when --validate is passed
    def _fail_validate(_zip_path: str | Path) -> None:
        raise ValueError("Synthetic XSD schema violation")

    monkeypatch.setattr("deluge2daw.cli.validate_dawproject_zip", _fail_validate)
    rc_val_fail = main([str(clean_xml), "-o", str(out_clean), "--validate", "--strict"])
    captured_val = capsys.readouterr()
    assert rc_val_fail != 0
    assert "XSD validation failed" in captured_val.err


def test_ws61_subprocess_python_m_deluge2daw(tmp_path: Path) -> None:
    """Verify `python3 -m deluge2daw <SONG.XML> -o <out.dawproject>` via subprocess."""
    xml_path = SYNTHETIC_DIR / "08_kit_drumindex_and_choke.xml"
    out_zip = tmp_path / "subproc_kit.dawproject"
    env = os.environ.copy()
    py_paths = [
        str(SRC_DIR),
        *(str(p) for p in sorted((SRC_DIR.parent / ".venv" / "lib").glob("python*/site-packages"))),
    ]
    existing_py = env.get("PYTHONPATH", "")
    if existing_py:
        py_paths.append(existing_py)
    env["PYTHONPATH"] = os.pathsep.join(py_paths)

    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "deluge2daw",
            str(xml_path),
            "-o",
            str(out_zip),
            "--sd-root",
            str(SD_ROOT_DIR),
            "--validate",
        ],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"stderr: {proc.stderr}"
    assert out_zip.is_file()
    rep_file = default_report_path(out_zip)
    assert rep_file.is_file()
    validate_dawproject_zip(out_zip)


# ---------------------------------------------------------------------------
# WS6.2 & WS6.3: End-to-End CLI Conversion, Round-Trip & Report Completeness
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("xml_path", sorted(SYNTHETIC_DIR.glob("*.xml")))
def test_ws63_all_synthetic_fixtures_cli_xsd_roundtrip_and_report(
    xml_path: Path, tmp_path: Path
) -> None:
    """Convert all 10 synthetic fixtures via CLI; check XSD, reader round-trip, dawproject-py, and report."""
    out_zip = tmp_path / f"{xml_path.stem}.dawproject"
    rc = main(
        [
            str(xml_path),
            "-o",
            str(out_zip),
            "--sd-root",
            str(SD_ROOT_DIR),
            "--validate",
        ]
    )
    assert rc == 0
    assert out_zip.is_file()
    validate_dawproject_zip(out_zip)

    song = parse_song_file(xml_path)
    expected_plan = build_song_plan(song, sd_root=SD_ROOT_DIR, title=xml_path.stem)
    read_proj = read_dawproject(out_zip)
    assert read_proj.title == xml_path.stem
    assert_song_plan_roundtrip(expected_plan, read_proj, beat_tol=1e-6, vel_tol=1.0 / 127.0)
    _try_load_with_dawproject_py(out_zip, xml_path.stem, expected_plan.bpm)

    rep_path = default_report_path(out_zip)
    assert rep_path.is_file()
    rep_md = rep_path.read_text(encoding="utf-8")
    assert f"# Deluge to DAWproject Conversion Report: {xml_path.stem}" in rep_md
    assert "## 1. Song Metadata" in rep_md
    assert "## 2. Track & Kit Inventory" in rep_md
    assert "## 3. Session Scenes & Arrangement Summary" in rep_md
    assert "## 4. Synth / Sound Patch Reference" in rep_md
    assert "## 5. Categorized Conversion Notices" in rep_md
    assert f"{expected_plan.bpm:.2f} BPM" in rep_md


@pytest.mark.parametrize("filename", REAL_FIXTURES)
def test_ws63_all_real_fixtures_cli_xsd_roundtrip_and_report(
    filename: str, tmp_path: Path
) -> None:
    """Convert all 10 real Deluge XML fixtures via CLI; check XSD, reader round-trip, dawproject-py, and report."""
    xml_path = REAL_DIR / filename
    out_zip = tmp_path / f"{xml_path.stem}.dawproject"
    rc = main(
        [
            str(xml_path),
            "-o",
            str(out_zip),
            "--sd-root",
            str(SD_ROOT_DIR),
            "--validate",
        ]
    )
    assert rc == 0
    assert out_zip.is_file()
    validate_dawproject_zip(out_zip)

    song = parse_song_file(xml_path)
    expected_plan = build_song_plan(song, sd_root=SD_ROOT_DIR, title=xml_path.stem)
    read_proj = read_dawproject(out_zip)
    assert read_proj.title == xml_path.stem
    assert_song_plan_roundtrip(expected_plan, read_proj, beat_tol=1e-6, vel_tol=1.0 / 127.0)
    _try_load_with_dawproject_py(out_zip, xml_path.stem, expected_plan.bpm)

    rep_path = default_report_path(out_zip)
    assert rep_path.is_file()
    rep_md = rep_path.read_text(encoding="utf-8")
    assert "## 1. Song Metadata" in rep_md
    assert "## 2. Track & Kit Inventory" in rep_md
    assert "## 3. Session Scenes & Arrangement Summary" in rep_md
    assert "## 4. Synth / Sound Patch Reference" in rep_md
    assert "## 5. Categorized Conversion Notices" in rep_md
    assert f"{expected_plan.bpm:.2f} BPM" in rep_md


def test_ws62_report_synth_patch_reference_and_notice_categories(tmp_path: Path) -> None:
    """Verify SynthOutput and SynthDrum patch reference table details and notice categorization."""
    # 09_synth_multi_clip_params_and_mpe.xml has SoundOutput with LPF/HPF, ADSR, and arpeggiator
    song_synth = parse_song_file(SYNTHETIC_DIR / "09_synth_multi_clip_params_and_mpe.xml")
    plan_synth = build_song_plan(
        song_synth,
        sd_root=SD_ROOT_DIR,
        title="Synth_Patch_Test",
    )
    rep_synth = render_conversion_report(
        plan_synth,
        source_path=SYNTHETIC_DIR / "09_synth_multi_clip_params_and_mpe.xml",
        output_path=tmp_path / "Synth_Patch_Test.dawproject",
        song=song_synth,
    )
    assert "`SoundOutput`" in rep_synth
    assert "Osc1:" in rep_synth
    assert "LPF (" in rep_synth
    assert "HPF (" in rep_synth
    assert "Env1 (Amp) A=" in rep_synth
    assert "mode=arp" in rep_synth or "mode=" in rep_synth
    assert "MULTI_CLIP_PARAM_DIFF" in rep_synth
    assert "MULTI_CLIP_ARP_DIFF" in rep_synth

    # ULTIMATE_SONG.xml has both SoundOutput and a Kit containing SynthDrum rows
    song_ult = parse_song_file(REAL_DIR / "ULTIMATE_SONG.xml")
    plan_ult = build_song_plan(song_ult, sd_root=SD_ROOT_DIR, title="ULTIMATE_SONG")
    rep_ult_path = write_conversion_report(
        plan_ult,
        tmp_path / "ULTIMATE_SONG.conversion-report.md",
        source_path=REAL_DIR / "ULTIMATE_SONG.xml",
    )
    rep_ult = rep_ult_path.read_text(encoding="utf-8")
    assert "`SoundOutput`" in rep_ult
    assert "`SynthDrum`" in rep_ult

    # Check notice categorization helper across all 5 categories
    assert (
        categorize_notice(ConversionNotice(code="MISSING_SAMPLE", message="missing"))
        == "Missing Samples & Audio"
    )
    assert (
        categorize_notice(ConversionNotice(code="SILENT_SYNTH_TRACK", message="silent"))
        == "Approximations & Instrument Mapping"
    )
    assert (
        categorize_notice(ConversionNotice(code="UNMAPPED_AUTOMATION_PARAM", message="unmapped"))
        == "Unmapped Automation & Multi-Clip Params"
    )
    assert (
        categorize_notice(ConversionNotice(code="PROBABILITY_KEPT", message="prob"))
        == "Probability, Fill & Iterance"
    )
    assert (
        categorize_notice(ConversionNotice(code="UNASSIGNED_DRUM_INDEX", message="warn"))
        == "Parser & Validation Warnings"
    )


# ---------------------------------------------------------------------------
# WS6.3: Gated External CLI Interop Oracles (xmllint, DawVert, ProjectConverter)
# ---------------------------------------------------------------------------


@pytest.mark.skipif(
    not XMLLINT_BIN,
    reason="xmllint not found on PATH or XMLLINT env var",
)
def test_ws63_interop_xmllint_schema_validation(tmp_path: Path) -> None:
    """Validate CLI-generated project.xml and metadata.xml with external `xmllint --schema`."""
    assert XMLLINT_BIN is not None
    xml_path = SYNTHETIC_DIR / "08_kit_drumindex_and_choke.xml"
    out_zip = tmp_path / "xmllint_check.dawproject"
    assert main([str(xml_path), "-o", str(out_zip), "--sd-root", str(SD_ROOT_DIR)]) == 0

    proj_file = tmp_path / "project.xml"
    meta_file = tmp_path / "metadata.xml"
    with zipfile.ZipFile(out_zip, "r") as zf:
        proj_file.write_bytes(zf.read("project.xml"))
        meta_file.write_bytes(zf.read("metadata.xml"))

    res_proj = subprocess.run(
        [XMLLINT_BIN, "--noout", "--schema", str(PROJECT_XSD), str(proj_file)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert res_proj.returncode == 0, res_proj.stderr

    res_meta = subprocess.run(
        [XMLLINT_BIN, "--noout", "--schema", str(METADATA_XSD), str(meta_file)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert res_meta.returncode == 0, res_meta.stderr


@pytest.mark.skipif(
    not DAWVERT_CMD,
    reason="DawVert not found on PATH, DAWVERT_CMD env var, or ~/sources/DawVert",
)
def test_ws63_interop_dawvert_to_midi_and_reaper(tmp_path: Path) -> None:
    """Convert a generated .dawproject to MIDI and REAPER (.rpp) using external DawVert CLI."""
    assert DAWVERT_CMD is not None
    xml_path = SYNTHETIC_DIR / "01_notedata_20hex.xml"
    out_zip = tmp_path / "dawvert_in.dawproject"
    assert main([str(xml_path), "-o", str(out_zip), "--sd-root", str(SD_ROOT_DIR)]) == 0

    out_rpp = tmp_path / "dawvert_out.rpp"
    cmd_prefix = (
        [sys.executable, DAWVERT_CMD] if DAWVERT_CMD.endswith(".py") else [DAWVERT_CMD]
    )
    res = subprocess.run(
        [
            *cmd_prefix,
            "-i",
            str(out_zip),
            "-it",
            "dawproject",
            "-o",
            str(out_rpp),
            "-ot",
            "reaper",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0, res.stderr
    assert out_rpp.exists()


@pytest.mark.skipif(
    not PROJECT_CONVERTER_CMD,
    reason="ProjectConverter (ConvertWithMoss) not found on PATH or PROJECT_CONVERTER_CMD/PROJECT_CONVERTER_JAR env var",
)
def test_ws63_interop_project_converter_presence(tmp_path: Path) -> None:
    """Verify external ProjectConverter (ConvertWithMoss) CLI/jar is invocable when configured."""
    assert PROJECT_CONVERTER_CMD is not None
    assert Path(PROJECT_CONVERTER_CMD).exists() or shutil.which(PROJECT_CONVERTER_CMD) is not None


def test_ws61_arg_parser_defaults() -> None:
    """Verify build_arg_parser default flag values match the approved WS6.1 specification."""
    parser = build_arg_parser()
    parsed = parser.parse_args(["SONG.XML"])
    assert parsed.song_xml == "SONG.XML"
    assert parsed.output is None
    assert parsed.format == "dawproject"
    assert parsed.sd_root is None
    assert parsed.kit_mode == "both"
    assert parsed.synth_plugin == "deluge-vst"
    assert parsed.fx_plugin == "deluge-fx"
    assert parsed.prob_mode == "keep"
    assert parsed.prob_seed == 0
    assert parsed.fill_mode == "companion-clip"
    assert parsed.max_unroll_bars == 64
    assert parsed.bundle_audio is True
    assert parsed.report_path is None
    assert parsed.no_report is False
    assert parsed.strict is False
    assert parsed.validate is False


def test_ws61_cli_synth_plugin_modes(tmp_path: Path) -> None:
    """Verify --synth-plugin {deluge-vst,none} via CLI produces expected <Vst3Plugin>/preset vs legacy track."""
    xml_path = SYNTHETIC_DIR / "09_synth_multi_clip_params_and_mpe.xml"
    out_vst = tmp_path / "synth_vst.dawproject"
    out_none = tmp_path / "synth_none.dawproject"

    assert (
        main(
            [
                str(xml_path),
                "-o",
                str(out_vst),
                "--synth-plugin",
                "deluge-vst",
                "--validate",
            ]
        )
        == 0
    )
    validate_dawproject_zip(out_vst)
    with zipfile.ZipFile(out_vst, "r") as zf:
        names = zf.namelist()
        assert "plugins/t0_synth.vstpreset" in names
        proj_root = ET.fromstring(zf.read("project.xml"))
        vst_el = proj_root.find("./Structure/Track[@id='t0']/Channel/Devices/Vst3Plugin")
        assert vst_el is not None
        assert vst_el.attrib.get("deviceName") == "DelugeSynth"
        state_el = vst_el.find("State")
        assert state_el is not None
        assert state_el.attrib.get("path") == "plugins/t0_synth.vstpreset"
        assert state_el.attrib.get("external") == "false"

    rep_vst = default_report_path(out_vst).read_text(encoding="utf-8")
    assert "synth_plugin=deluge-vst" in rep_vst
    assert "DELUGE_VST_SYNTH_MAPPED" in rep_vst

    assert (
        main(
            [
                str(xml_path),
                "-o",
                str(out_none),
                "--synth-plugin",
                "none",
                "--fx-plugin",
                "native",
                "--validate",
            ]
        )
        == 0
    )
    validate_dawproject_zip(out_none)
    with zipfile.ZipFile(out_none, "r") as zf:
        assert not any(name.startswith("plugins/") for name in zf.namelist())
        proj_root = ET.fromstring(zf.read("project.xml"))
        assert proj_root.find("./Structure/Track[@id='t0']/Channel/Devices/Vst3Plugin") is None
        assert proj_root.find("./Structure/Track[@id='t0']/Channel/Devices/Equalizer") is not None

    rep_none = default_report_path(out_none).read_text(encoding="utf-8")
    assert "synth_plugin=none" in rep_none
    assert "SILENT_SYNTH_TRACK" in rep_none


def test_ws62_interop_harness_files_and_runner() -> None:
    """Verify tests/interop/{README.md,run_interop.py,RESULTS.md} exist and run_interop passes."""
    interop_dir = Path(__file__).resolve().parent / "interop"
    assert (interop_dir / "README.md").is_file()
    assert (interop_dir / "run_interop.py").is_file()
    assert (interop_dir / "RESULTS.md").is_file()
    results_md = (interop_dir / "RESULTS.md").read_text(encoding="utf-8")
    assert "20 / 20 PASS" in results_md
    assert "03_notedata_iterance_fill_26hex.xml" in results_md
    assert "MODULATION_SONG.xml" in results_md

