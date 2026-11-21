"""WS3 (.dawproject Core Builder, Container, Reader & M1 Gate) comprehensive tests."""

from __future__ import annotations

from dataclasses import replace
import importlib
from pathlib import Path
import xml.etree.ElementTree as ET
import zipfile

import pytest

from deluge2daw.dawproject import (
    FIXED_ZIP_DATE_TIME,
    IdAllocator,
    assert_song_plan_roundtrip,
    build_dawproject_bytes,
    build_metadata_xml,
    build_project_element,
    build_project_xml,
    format_bundled_audio_path,
    is_valid_xs_id,
    package_dawproject_bytes,
    read_dawproject,
    sanitize_xs_id,
    serialize_xml_element,
    validate_dawproject_zip,
    validate_metadata_xml,
    validate_project_xml,
    write_dawproject,
)
from deluge2daw.dawproject.validate import _import_xmlschema
from deluge2daw.deluge import parse_song_file
from deluge2daw.semantics import (
    MpePointPlan,
    NoteClipPlan,
    NotePlan,
    SemanticPolicy,
    build_song_plan,
)

FIXTURES_DIR = Path(__file__).resolve().parent / "fixtures"
SYNTHETIC_DIR = FIXTURES_DIR / "synthetic"
REAL_DIR = FIXTURES_DIR / "real"
SD_ROOT_DIR = FIXTURES_DIR / "sd_root"

REAL_FIXTURES = (
    "CAL_SONG.XML",
    "ULTIMATE_SONG.xml",
    "Doot.XML",
    "Test 2.XML",
    "Multisample_Template_Full_Bar.XML",
    "Multisample_Template_Half_Bar.XML",
    "Multisample_Template_Quarter_Bar.XML",
    "MODULATION_SONG.xml",
    "SONG001.XML",
    "SONG009.XML",
)


# ---------------------------------------------------------------------------
# WS3.1: Deterministic xs:ID / xs:IDREF Allocator Tests
# ---------------------------------------------------------------------------


def test_ws31_xs_id_sanitization_and_collision_free_allocation() -> None:
    """Verify xs:ID regex validation, sanitization, collision resolution, and target lookup."""
    assert is_valid_xs_id("t0")
    assert is_valid_xs_id("_master.ch-1")
    assert not is_valid_xs_id("")
    assert not is_valid_xs_id("0track")
    assert not is_valid_xs_id("track 1")

    assert sanitize_xs_id("0track", prefix="t") == "t_0track"
    assert sanitize_xs_id("Synth #1 / Lead", prefix="trk") == "Synth_1_Lead"
    assert sanitize_xs_id("", prefix="9bad") == "id_9bad"

    alloc = IdAllocator()
    id1 = alloc.allocate("t0", kind="track", scope="track", key="t0")
    id2 = alloc.allocate("t0", kind="track", scope="track", key="t0_dup")
    id3 = alloc.allocate("t0", kind="track", scope="track", key="t0_dup2")
    assert (id1, id2, id3) == ("t0", "t0_2", "t0_3")
    assert alloc.all_ids == ("t0", "t0_2", "t0_3")

    # get_or_allocate returns existing ID for same (scope, key)
    assert alloc.get_or_allocate("track", "t0", kind="track") == "t0"
    assert alloc.resolve("t0", expected_kind="track") == "t0"
    assert alloc.resolve_target("track", "t0", expected_kind="track") == "t0"

    # Parameter unit registration
    vol_id = alloc.param_id("t0", "volume", unit="linear", candidate="t0_ch_vol")
    assert vol_id == "t0_ch_vol"
    assert alloc.get_param_unit(vol_id) == "linear"

    # Strict registration and dangling reference failures
    alloc.register("unique_id", kind="scene")
    with pytest.raises(ValueError, match="Duplicate xs:ID"):
        alloc.register("unique_id", kind="scene")
    with pytest.raises(ValueError, match="Invalid xs:ID"):
        alloc.register("123invalid", kind="scene")
    with pytest.raises(KeyError, match="Dangling xs:IDREF"):
        alloc.resolve("missing_id")
    with pytest.raises(KeyError, match="Unregistered target"):
        alloc.resolve_target("track", "nonexistent")
    with pytest.raises(ValueError, match="expected 'channel'"):
        alloc.resolve("t0", expected_kind="channel")


# ---------------------------------------------------------------------------
# WS3.2 & WS3.3: XML Builder, Single-Child Rules, MPE, and Mutation Tests
# ---------------------------------------------------------------------------


def test_ws32_ws33_note_single_vs_multi_mpe_and_clip_cc1_lanes_wrapping() -> None:
    """Verify <Note> and <Clip> single-child XSD rules for 0, 1, and multiple MPE/expression lanes."""
    song = parse_song_file(SYNTHETIC_DIR / "09_synth_multi_clip_params_and_mpe.xml")
    plan = build_song_plan(song, title="MPE Test")

    # Fixture 09 Clip 0 has 3 MPE dimensions on Note 0 (pitchBend, timbre, pressure)
    # and clip-level CC1 yExpression + pitchBend + channelPressure envelopes.
    proj_el, _ = build_project_element(plan)
    proj_xml = serialize_xml_element(proj_el)
    validate_project_xml(proj_xml)

    # Inspect Scene 0 ClipSlot 0 Clip: must wrap <Notes> and <Points> inside a single <Lanes> child
    sc_clip_el = proj_el.find("./Scenes/Scene/Lanes/ClipSlot/Clip")
    assert sc_clip_el is not None
    assert len(list(sc_clip_el)) == 1, "<Clip> must have at most 1 direct child element"
    clip_lanes_el = sc_clip_el.find("Lanes")
    assert clip_lanes_el is not None
    assert clip_lanes_el.find("Notes") is not None
    clip_pts_els = clip_lanes_el.findall("Points")
    assert len(clip_pts_els) == 3

    cc1_targets = [
        target_el
        for pe in clip_pts_els
        if (target_el := pe.find("Target")) is not None
        and target_el.attrib.get("expression") == "channelController"
    ]
    assert len(cc1_targets) == 1
    assert cc1_targets[0].attrib.get("controller") == "1"
    assert cc1_targets[0].attrib.get("channel") == "0"

    # Inspect Note 0 inside <Notes>: has 3 MPE dimensions -> wrapped in single <Lanes> child
    note0_el = clip_lanes_el.find("./Notes/Note")
    assert note0_el is not None
    assert len(list(note0_el)) == 1, "<Note> must have at most 1 direct child element"
    note_lanes_el = note0_el.find("Lanes")
    assert note_lanes_el is not None
    note_pts_exprs = [
        target_el.attrib["expression"]
        for pe in note_lanes_el.findall("Points")
        if (target_el := pe.find("Target")) is not None
    ]
    assert note_pts_exprs == ["pitchBend", "timbre", "pressure"]

    # Now test a Note with exactly 1 MPE dimension -> single <Points> child directly under <Note> (no <Lanes>)
    single_mpe_note = NotePlan(
        pitch=60,
        start_beats=0.0,
        duration_beats=1.0,
        velocity=100,
        lift=64,
        timbre_points=(MpePointPlan(time_beats=0.0, value=0.5, is_interpolated=True),),
    )
    clip0 = plan.tracks[0].session_clips[0]
    assert isinstance(clip0, NoteClipPlan)
    single_mpe_clip = replace(clip0, notes=(single_mpe_note,), envelopes=())
    new_slot = replace(plan.scenes[0].slots[0], clip=single_mpe_clip)
    new_scene = replace(plan.scenes[0], slots=(new_slot, *plan.scenes[0].slots[1:]))
    single_plan = replace(plan, scenes=(new_scene,))

    single_proj_el, _ = build_project_element(single_plan)
    validate_project_xml(serialize_xml_element(single_proj_el))
    s_clip_el = single_proj_el.find("./Scenes/Scene/Lanes/ClipSlot/Clip")
    assert s_clip_el is not None
    assert len(list(s_clip_el)) == 1
    assert s_clip_el.find("Notes") is not None, "Note-only clip should have direct <Notes> child"
    s_note_el = s_clip_el.find("./Notes/Note")
    assert s_note_el is not None
    assert len(list(s_note_el)) == 1
    direct_pts = s_note_el.find("Points")
    assert direct_pts is not None, "Single-dimension MPE note should have direct <Points> child"
    assert direct_pts.attrib["unit"] == "normalized"
    direct_target = direct_pts.find("Target")
    assert direct_target is not None
    assert direct_target.attrib["expression"] == "timbre"


def test_ws32_negative_mutations_rejected_by_xsd() -> None:
    """Verify negative mutations on generated project.xml fail Project.xsd validation."""
    xmlschema = _import_xmlschema()
    song = parse_song_file(SYNTHETIC_DIR / "01_notedata_20hex.xml")
    plan = build_song_plan(song)

    # 1. Dangling ClipSlot track IDREF
    proj_el, _ = build_project_element(plan)
    slot_el = proj_el.find("./Scenes/Scene/Lanes/ClipSlot")
    assert slot_el is not None
    slot_el.set("track", "dangling_nonexistent_track")
    with pytest.raises(xmlschema.XMLSchemaValidationError):
        validate_project_xml(serialize_xml_element(proj_el))

    # 2. Dangling Channel destination IDREF
    proj_el2, _ = build_project_element(plan)
    ch_el = proj_el2.find("./Structure/Track[@id='t0']/Channel")
    assert ch_el is not None
    ch_el.set("destination", "dangling_master_ch")
    with pytest.raises(xmlschema.XMLSchemaValidationError):
        validate_project_xml(serialize_xml_element(proj_el2))

    # 3. Missing required unit attribute on <Tempo>
    proj_el3, _ = build_project_element(plan)
    tempo_el = proj_el3.find("./Transport/Tempo")
    assert tempo_el is not None
    del tempo_el.attrib["unit"]
    with pytest.raises(xmlschema.XMLSchemaValidationError):
        validate_project_xml(serialize_xml_element(proj_el3))

    # 4. Two direct <Points> children inside <Note> without <Lanes> wrapper
    proj_el4, _ = build_project_element(plan)
    note_el = proj_el4.find("./Scenes/Scene/Lanes/ClipSlot/Clip/Notes/Note")
    assert note_el is not None
    for expr, unit in (("pitchBend", "semitones"), ("timbre", "normalized")):
        p_el = ET.SubElement(note_el, "Points", {"unit": unit})
        ET.SubElement(p_el, "Target", {"expression": expr})
    with pytest.raises(xmlschema.XMLSchemaValidationError):
        validate_project_xml(serialize_xml_element(proj_el4))


# ---------------------------------------------------------------------------
# WS3.4: Deterministic .dawproject ZIP Packaging Tests
# ---------------------------------------------------------------------------


def test_ws34_deterministic_dawproject_zip_packaging(tmp_path: Path) -> None:
    """Verify byte-identical ZIP output across runs, sorted entries, and fixed timestamps."""
    bundled = format_bundled_audio_path("SAMPLES/DRUMS/kick.wav")
    assert bundled.startswith("audio/kick__") and bundled.endswith(".wav")
    assert len(bundled.split("__")[1].split(".")[0]) == 8

    song = parse_song_file(SYNTHETIC_DIR / "10_audio_clip_and_arranger.xml")
    plan = build_song_plan(song, sd_root=SD_ROOT_DIR, title="Audio Zip Test")

    out1 = write_dawproject(
        plan,
        tmp_path / "run1.dawproject",
        audio_files={
            "audio/zeta__11111111.wav": b"RIFF_ZETA",
            "audio/alpha__22222222.wav": b"RIFF_ALPHA",
        },
    )
    out2 = write_dawproject(
        plan,
        tmp_path / "run2.dawproject",
        audio_files={
            "audio/alpha__22222222.wav": b"RIFF_ALPHA",
            "audio/zeta__11111111.wav": b"RIFF_ZETA",
        },
    )

    bytes1 = out1.read_bytes()
    bytes2 = out2.read_bytes()
    assert bytes1 == bytes2, "Two runs with identical inputs must produce byte-identical .dawproject archives"

    validate_dawproject_zip(out1)

    with zipfile.ZipFile(out1, "r") as zf:
        names = zf.namelist()
        assert names[:2] == ["project.xml", "metadata.xml"]
        audio_names = names[2:]
        assert audio_names == sorted(audio_names)
        assert "audio/alpha__22222222.wav" in audio_names
        assert "audio/zeta__11111111.wav" in audio_names
        assert any("loop1.wav" in n for n in audio_names)
        for info in zf.infolist():
            assert info.date_time == FIXED_ZIP_DATE_TIME
            assert info.compress_type == zipfile.ZIP_DEFLATED


# ---------------------------------------------------------------------------
# WS3.5: Reader Round-Trip & XSD Validation on All Synthetic and Real Fixtures
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("xml_path", sorted(SYNTHETIC_DIR.glob("*.xml")))
def test_ws35_all_synthetic_fixtures_xsd_and_roundtrip(xml_path: Path, tmp_path: Path) -> None:
    """Verify all 10 synthetic fixtures validate against Project.xsd/MetaData.xsd and round-trip via reader.py."""
    song = parse_song_file(xml_path)
    plan = build_song_plan(song, sd_root=SD_ROOT_DIR, title=xml_path.stem)

    out_zip = write_dawproject(plan, tmp_path / f"{xml_path.stem}.dawproject")
    validate_dawproject_zip(out_zip)

    read_proj = read_dawproject(out_zip)
    assert read_proj.title == xml_path.stem
    assert "Converted by deluge2daw" in read_proj.comment
    assert_song_plan_roundtrip(plan, read_proj, beat_tol=1e-6, vel_tol=1.0 / 127.0)


def test_ws35_fill_scene_and_seed_probability_policies_roundtrip() -> None:
    """Verify fill_mode='companion-clip', fill_mode='fill-scene', and prob_mode='seed' validate and round-trip cleanly."""
    song_fill = parse_song_file(SYNTHETIC_DIR / "03_notedata_iterance_fill_26hex.xml")

    # 1. Default fill_mode='companion-clip': emits disabled companion clip (enable="false") in companion scene
    plan_comp = build_song_plan(
        song_fill,
        policy=SemanticPolicy(fill_mode="companion-clip"),
        title="Companion Clip Fill Test",
    )
    assert len(plan_comp.scenes) == 2
    assert plan_comp.scenes[0].name == "S0 [x4]"
    assert plan_comp.scenes[1].name == "S0 [x4] [FILL Companion]"
    comp_xml = build_project_xml(plan_comp)
    validate_project_xml(comp_xml)
    assert 'enable="false"' in comp_xml
    read_comp = read_dawproject(build_dawproject_bytes(plan_comp))
    assert_song_plan_roundtrip(plan_comp, read_comp)
    assert len(read_comp.scenes) == 2
    primary_clip = read_comp.scenes[0].slots[0].clip
    companion_clip = read_comp.scenes[1].slots[0].clip
    assert primary_clip is not None and primary_clip.enable is True
    assert [n.time for n in primary_clip.notes] == pytest.approx([0.0, 1.0])
    assert companion_clip is not None and companion_clip.enable is False
    assert [n.time for n in companion_clip.notes] == pytest.approx([0.0, 2.0])

    # 2. fill_mode='fill-scene': emits enabled [FILL] scene (enable="true")
    plan_fill = build_song_plan(
        song_fill,
        policy=SemanticPolicy(fill_mode="fill-scene"),
        title="Fill Scene Test",
    )
    assert any(sc.is_fill_scene for sc in plan_fill.scenes)
    zip_bytes = build_dawproject_bytes(plan_fill)
    validate_project_xml(build_project_xml(plan_fill))
    validate_metadata_xml(build_metadata_xml(plan_fill))
    read_fill = read_dawproject(zip_bytes)
    assert_song_plan_roundtrip(plan_fill, read_fill)

    song_prob = parse_song_file(SYNTHETIC_DIR / "04_notedata_splitprob_28hex.xml")
    plan_prob = build_song_plan(
        song_prob,
        policy=SemanticPolicy(prob_mode="seed", seed=12345),
        title="Prob Seed Test",
    )
    zip_prob = build_dawproject_bytes(plan_prob)
    read_prob = read_dawproject(zip_prob)
    assert_song_plan_roundtrip(plan_prob, read_prob)


@pytest.mark.parametrize("filename", REAL_FIXTURES)
def test_ws35_all_real_fixtures_xsd_and_roundtrip(filename: str) -> None:
    """Verify all 10 real Deluge XML fixtures validate against XSD and round-trip via reader.py."""
    song = parse_song_file(REAL_DIR / filename)
    plan = build_song_plan(song, title=filename)

    proj_xml = build_project_xml(plan)
    meta_xml = build_metadata_xml(plan)
    validate_project_xml(proj_xml)
    validate_metadata_xml(meta_xml)

    zip_bytes = package_dawproject_bytes(proj_xml, meta_xml)
    read_proj = read_dawproject(zip_bytes)
    assert read_proj.title == filename
    assert_song_plan_roundtrip(plan, read_proj, beat_tol=1e-6, vel_tol=1.0 / 127.0)


def test_ws35_optional_dawproject_py_interop(tmp_path: Path) -> None:
    """Optional interop check: if dawproject-py is installed, verify it loads our .dawproject archive."""
    try:
        dawproject_mod = importlib.import_module("dawproject")
    except ImportError:
        pytest.skip("dawproject-py is not installed in the test environment")

    DawProject = getattr(dawproject_mod, "DawProject", None)
    if DawProject is None or not hasattr(DawProject, "load_project"):
        pytest.skip("Installed dawproject module does not expose DawProject.load_project")

    for fixture_name in (
        "01_notedata_20hex.xml",
        "07_iterance_and_row_lengths.xml",
        "09_synth_multi_clip_params_and_mpe.xml",
        "10_audio_clip_and_arranger.xml",
    ):
        song = parse_song_file(SYNTHETIC_DIR / fixture_name)
        plan = build_song_plan(song, sd_root=SD_ROOT_DIR, title=fixture_name)
        out_zip = write_dawproject(plan, tmp_path / f"{fixture_name}.dawproject")

        loaded = DawProject.load_project(str(out_zip))
        assert loaded is not None
        assert loaded.version == "1.0"
        assert loaded.application is not None and loaded.application.name == "deluge2daw"
        assert loaded.transport is not None and loaded.transport.tempo is not None
        assert float(loaded.transport.tempo.value) == pytest.approx(plan.bpm, abs=1e-4)
        if hasattr(DawProject, "load_metadata"):
            meta = DawProject.load_metadata(str(out_zip))
            assert meta is not None and meta.title == fixture_name

