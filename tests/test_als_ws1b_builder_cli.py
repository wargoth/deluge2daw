"""Slice 1b tests for `ableton/builder.py`, `ableton/package.py`, `cli.py`, and `report.py`."""

from __future__ import annotations

import gzip
import hashlib
from pathlib import Path
import xml.etree.ElementTree as ET

import pytest

from deluge2daw.ableton import (
    AlsTemplateLibrary,
    TemplateError,
    resolve_als_output_path,
    validate_als_file,
    write_als_project,
)
from deluge2daw.cli import main, main_ableton
from deluge2daw.deluge import parse_song_file, parse_song_xml
from deluge2daw.report import categorize_notice, default_report_path
from deluge2daw.semantics import ConversionNotice, SemanticPolicy, build_song_plan
from tests.helpers.faux_live import write_faux_live_als

FIXTURES_DIR = Path(__file__).resolve().parent / "fixtures"
SYNTHETIC_DIR = FIXTURES_DIR / "synthetic"
REAL_DIR = FIXTURES_DIR / "real"
SD_ROOT_DIR = FIXTURES_DIR / "sd_root"


def _read_als_xml(als_path: Path) -> ET.Element:
    return ET.fromstring(gzip.decompress(als_path.read_bytes()))


def test_resolve_als_output_path_rules(tmp_path: Path) -> None:
    song = tmp_path / "SONGS" / "MyTrack.XML"
    assert resolve_als_output_path(None, song_path=song, title="MyTrack") == (
        tmp_path / "SONGS" / "MyTrack Project" / "MyTrack.als"
    )
    assert resolve_als_output_path(tmp_path / "OutSet.als", song_path=song) == (
        tmp_path / "OutSet Project" / "OutSet.als"
    )
    assert resolve_als_output_path(tmp_path / "OutSet Project" / "Custom.als", song_path=song) == (
        tmp_path / "OutSet Project" / "Custom.als"
    )
    assert resolve_als_output_path(tmp_path / "CustomDir", song_path=song) == (
        tmp_path / "CustomDir" / "MyTrack.als"
    )
    assert resolve_als_output_path(tmp_path / "Named Project", song_path=song) == (
        tmp_path / "Named Project" / "Named.als"
    )


def test_write_als_determinism_live12_and_live11_and_preserves_asd(tmp_path: Path) -> None:
    tpl12 = AlsTemplateLibrary.from_als_path(write_faux_live_als(tmp_path / "t12.als", live_version=12))
    tpl11 = AlsTemplateLibrary.from_als_path(write_faux_live_als(tmp_path / "t11.als", live_version=11))

    song = parse_song_file(SYNTHETIC_DIR / "08_kit_drumindex_and_choke.xml")
    plan = build_song_plan(song, sd_root=SD_ROOT_DIR, title="Kit8", kit_mode="both")

    als_a, notices_a = write_als_project(plan, tmp_path / "run_a" / "Kit8.als", tpl12)
    als_b, notices_b = write_als_project(plan, tmp_path / "run_b" / "Kit8.als", tpl12)

    assert hashlib.sha256(als_a.read_bytes()).hexdigest() == hashlib.sha256(als_b.read_bytes()).hexdigest()
    assert notices_a == notices_b
    validate_als_file(als_a)

    # Check deterministic Samples/Imported + kit_loops WAVs
    kit_loops_a = sorted((als_a.parent / "Samples" / "Imported" / "kit_loops").glob("*.wav"))
    kit_loops_b = sorted((als_b.parent / "Samples" / "Imported" / "kit_loops").glob("*.wav"))
    assert len(kit_loops_a) >= 1
    assert [p.name for p in kit_loops_a] == [p.name for p in kit_loops_b]
    for pa, pb in zip(kit_loops_a, kit_loops_b):
        assert pa.read_bytes() == pb.read_bytes()

    # Re-export preserves Ableton-owned Backup/, Ableton Project Info/, and *.asd files
    backup_file = als_a.parent / "Backup" / "old.als"
    backup_file.parent.mkdir(parents=True)
    backup_file.write_bytes(b"backup")
    info_file = als_a.parent / "Ableton Project Info" / "info.cfg"
    info_file.parent.mkdir(parents=True)
    info_file.write_bytes(b"info")
    asd_file = als_a.parent / "Samples" / "Imported" / "kick.wav.asd"
    asd_file.write_bytes(b"asd-analysis")

    write_als_project(plan, als_a, tpl12)
    assert backup_file.read_bytes() == b"backup"
    assert info_file.read_bytes() == b"info"
    assert asd_file.read_bytes() == b"asd-analysis"

    # Live 11 dialect also validates cleanly (using a fixture with ReturnTracks to verify Active tag)
    plan_ret11 = build_song_plan(
        parse_song_file(REAL_DIR / "Test 2.XML"),
        sd_root=SD_ROOT_DIR,
        title="Ret11",
        synth_plugin="none",
        fx_plugin="native",
    )
    assert len(plan_ret11.return_tracks) > 0
    als11, _ = write_als_project(plan_ret11, tmp_path / "run11" / "Ret11.als", tpl11)
    validate_als_file(als11)
    root11 = _read_als_xml(als11)
    assert root11.find("LiveSet/MasterTrack") is not None
    assert root11.find(".//TrackSendHolder/Active") is not None


@pytest.mark.parametrize(
    ("kit_mode", "exp_audio", "exp_midi", "exp_midi_muted"),
    [
        ("both", 4, 1, True),
        ("group-audio", 4, 0, False),
        ("group-notes", 0, 1, False),
    ],
)
def test_als_kit_modes_option_k1_and_arrangement_tiling(
    tmp_path: Path,
    kit_mode: str,
    exp_audio: int,
    exp_midi: int,
    exp_midi_muted: bool,
) -> None:
    tpl12 = AlsTemplateLibrary.from_als_path(write_faux_live_als(tmp_path / "t12.als", live_version=12))
    song = parse_song_file(SYNTHETIC_DIR / "08_kit_drumindex_and_choke.xml")
    plan = build_song_plan(song, sd_root=SD_ROOT_DIR, title="KitModes", kit_mode=kit_mode)

    als_path, _ = write_als_project(plan, tmp_path / f"k_{kit_mode}.als", tpl12, kit_mode=kit_mode)
    validate_als_file(als_path)
    root = _read_als_xml(als_path)

    groups = root.findall("LiveSet/Tracks/GroupTrack")
    assert len(groups) == 1
    grp_id = groups[0].attrib["Id"]
    child_audio = [
        t for t in root.findall("LiveSet/Tracks/AudioTrack")
        if (tg := t.find("TrackGroupId")) is not None and tg.attrib["Value"] == grp_id
    ]
    child_midi = [
        t for t in root.findall("LiveSet/Tracks/MidiTrack")
        if (tg := t.find("TrackGroupId")) is not None and tg.attrib["Value"] == grp_id
    ]
    assert len(child_audio) == exp_audio
    assert len(child_midi) == exp_midi
    if child_midi:
        speaker = child_midi[0].find("DeviceChain/Mixer/Speaker/Manual")
        assert speaker is not None
        assert speaker.attrib["Value"] == ("false" if exp_midi_muted else "true")


def test_als_first_prelude_fill_companion_and_muted_arrangement(tmp_path: Path) -> None:
    tpl12 = AlsTemplateLibrary.from_als_path(write_faux_live_als(tmp_path / "t12.als", live_version=12))

    # 1. FIRST prelude on kit & synth (07_iterance_and_row_lengths.xml)
    song_iter = parse_song_file(SYNTHETIC_DIR / "07_iterance_and_row_lengths.xml")
    plan_iter = build_song_plan(song_iter, sd_root=SD_ROOT_DIR, title="Iter")
    als_iter, _ = write_als_project(plan_iter, tmp_path / "iter.als", tpl12)
    validate_als_file(als_iter)
    root_iter = _read_als_xml(als_iter)
    mclip = root_iter.find(".//MidiTrack/DeviceChain/MainSequencer/ClipSlotList/ClipSlot/ClipSlot/Value/MidiClip")
    assert mclip is not None
    loop_el = mclip.find("Loop")
    assert loop_el is not None
    loop_start_el = loop_el.find("LoopStart")
    start_rel_el = loop_el.find("StartRelative")
    assert loop_start_el is not None and start_rel_el is not None
    loop_start = float(loop_start_el.attrib["Value"])
    play_rel = float(start_rel_el.attrib["Value"])
    if loop_start > 0.0:
        assert play_rel == pytest.approx(-loop_start)

    # 2. Fill companion clip (Disabled="true")
    song_fill = parse_song_file(SYNTHETIC_DIR / "03_notedata_iterance_fill_26hex.xml")
    plan_fill = build_song_plan(song_fill, policy=SemanticPolicy(fill_mode="companion-clip"))
    als_fill, _ = write_als_project(plan_fill, tmp_path / "fill.als", tpl12)
    validate_als_file(als_fill)
    root_fill = _read_als_xml(als_fill)
    slots = root_fill.findall(".//MidiTrack/DeviceChain/MainSequencer/ClipSlotList/ClipSlot")
    assert len(slots) == 2
    comp_clip = slots[1].find("ClipSlot/Value/MidiClip")
    assert comp_clip is not None
    disabled_el = comp_clip.find("Disabled")
    assert disabled_el is not None and disabled_el.attrib["Value"] == "true"

    # 3. Muted arrangement clip & audio clip (10_audio_clip_and_arranger.xml)
    song_aud = parse_song_file(SYNTHETIC_DIR / "10_audio_clip_and_arranger.xml")
    plan_aud = build_song_plan(song_aud, sd_root=SD_ROOT_DIR, title="Aud")
    als_aud, _ = write_als_project(plan_aud, tmp_path / "aud.als", tpl12)
    validate_als_file(als_aud)

    # 4. Kit Arrangement hit tiling across multiple loops + clamping to inst.end_beats
    kit_xml = """<?xml version="1.0" encoding="UTF-8"?>
<song firmwareVersion="c1.3.0" timePerTimerTick="229" timerTickFraction="-1342177280" inputTickMagnitude="2">
    <instruments>
        <kit presetName="TILE_KIT" presetFolder="KITS"
             clipInstances="0x000000000000048000000000">
            <soundSources>
                <sound name="KICK" polyphonic="poly" mode="subtractive">
                    <osc1 type="sample" loopMode="once" reversed="0" fileName="SAMPLES/DRUMS/kick.wav" transpose="0" cents="0">
                        <zone startSamplePos="0" endSamplePos="22050" />
                    </osc1>
                </sound>
            </soundSources>
        </kit>
    </instruments>
    <sections><section id="0" numRepeats="0" /></sections>
    <sessionClips>
        <instrumentClip instrumentPresetName="TILE_KIT" instrumentPresetFolder="KITS" isPlaying="1" length="384" section="0">
            <noteRows>
                <noteRow drumIndex="0" muted="0" noteDataWithSplitProb="0x00000000000000606440140000000000012000000060644014000000" />
            </noteRows>
        </instrumentClip>
    </sessionClips>
</song>"""
    # length=384 ticks (4 beats), hits at 0.0 and 3.0; inst length=0x480=1152 ticks (12 beats -> 3 passes!)
    plan_tile = build_song_plan(parse_song_xml(kit_xml), sd_root=SD_ROOT_DIR, title="TileKit")
    als_tile, _ = write_als_project(plan_tile, tmp_path / "tile.als", tpl12)
    validate_als_file(als_tile)
    root_tile = _read_als_xml(als_tile)
    arr_events = root_tile.findall("LiveSet/Tracks/AudioTrack/DeviceChain/MainSequencer/Sample/ArrangerAutomation/Events/AudioClip")
    assert len(arr_events) == 6
    starts = []
    for c in arr_events:
        cs = c.find("CurrentStart")
        assert cs is not None
        starts.append(float(cs.attrib["Value"]))
    assert starts == pytest.approx([0.0, 3.0, 4.0, 7.0, 8.0, 11.0])


def test_als_no_bundle_audio_missing_sample_and_zero_return_template(tmp_path: Path) -> None:
    tpl12 = AlsTemplateLibrary.from_als_path(write_faux_live_als(tmp_path / "t12.als", live_version=12))
    tpl0 = AlsTemplateLibrary.from_als_path(write_faux_live_als(tmp_path / "t0.als", live_version=12, num_returns=0))

    # --no-bundle-audio on kit skips Session kit WAVs and emits ALS_KIT_SESSION_AUDIO_SKIPPED
    song_kit = parse_song_file(SYNTHETIC_DIR / "08_kit_drumindex_and_choke.xml")
    plan_kit_ext = build_song_plan(song_kit, sd_root=SD_ROOT_DIR, bundle_audio=False)
    als_ext, notices_ext = write_als_project(plan_kit_ext, tmp_path / "kit_ext.als", tpl12, bundle_audio=False)
    validate_als_file(als_ext)
    assert not (als_ext.parent / "Samples" / "Imported").exists()
    assert any(n.code == "ALS_KIT_SESSION_AUDIO_SKIPPED" for n in notices_ext)

    # Missing sample fallback never emits Path="None"
    plan_missing = build_song_plan(parse_song_file(SYNTHETIC_DIR / "10_audio_clip_and_arranger.xml"), sd_root=tmp_path)
    als_missing, _ = write_als_project(plan_missing, tmp_path / "missing_s.als", tpl12)
    validate_als_file(als_missing)
    root_missing = _read_als_xml(als_missing)
    for path_el in root_missing.findall(".//AudioClip/SampleRef/FileRef/Path"):
        assert path_el.attrib.get("Value") != "None"

    # bundle_in_audio_dir=False excludes embedded-only samples from Samples/Imported/ & emits RelativePathType="0"
    from dataclasses import replace as dc_replace
    from deluge2daw.semantics.ir_plan import AudioClipPlan

    plan_with_sample = build_song_plan(parse_song_file(SYNTHETIC_DIR / "10_audio_clip_and_arranger.xml"), sd_root=SD_ROOT_DIR)
    excl_samples = tuple(dc_replace(s, bundle_in_audio_dir=False) for s in plan_with_sample.samples)
    assert plan_with_sample.scenes and plan_with_sample.scenes[0].slots
    first_sc = plan_with_sample.scenes[0]
    first_slot = first_sc.slots[0]
    assert isinstance(first_slot.clip, AudioClipPlan)
    assert first_slot.clip.sample_asset is not None
    excl_clip = dc_replace(
        first_slot.clip,
        sample_asset=dc_replace(first_slot.clip.sample_asset, bundle_in_audio_dir=False),
    )
    excl_slots = (dc_replace(first_slot, clip=excl_clip), *first_sc.slots[1:])
    plan_excl = dc_replace(
        plan_with_sample,
        samples=excl_samples,
        scenes=(dc_replace(first_sc, slots=excl_slots), *plan_with_sample.scenes[1:]),
        arrangement_clips=(),
    )
    als_excl, _ = write_als_project(plan_excl, tmp_path / "excl_s.als", tpl12)
    validate_als_file(als_excl)
    assert not (als_excl.parent / "Samples" / "Imported").exists()
    rel_t = _read_als_xml(als_excl).find(".//AudioClip/SampleRef/FileRef/RelativePathType")
    assert rel_t is not None and rel_t.attrib.get("Value") == "0"

    # has_stop=False is propagated onto Session ClipSlot/HasStop (both populated and empty slots across 2 scenes)
    scene0_no_stop = dc_replace(first_sc, slots=(dc_replace(first_sc.slots[0], has_stop=False),))
    scene1_no_stop = dc_replace(
        first_sc,
        scene_id="s1",
        scene_index=1,
        name="S1",
        slots=(dc_replace(first_sc.slots[0], scene_index=1, clip=None, has_stop=False),),
    )
    plan_no_stop = dc_replace(plan_with_sample, scenes=(scene0_no_stop, scene1_no_stop))
    als_no_stop, _ = write_als_project(plan_no_stop, tmp_path / "no_stop.als", tpl12)
    validate_als_file(als_no_stop)
    clip_slots = _read_als_xml(als_no_stop).findall(
        ".//AudioTrack/DeviceChain/MainSequencer/ClipSlotList/ClipSlot"
    )
    assert len(clip_slots) == 2
    for cs in clip_slots:
        hs = cs.find("HasStop")
        assert hs is not None and hs.attrib.get("Value") == "false"
    val0 = clip_slots[0].find("ClipSlot/Value")
    val1 = clip_slots[1].find("ClipSlot/Value")
    assert val0 is not None and val0.find("AudioClip") is not None
    assert val1 is not None and len(list(val1)) == 0

    # 0-return template succeeds when plan has no return tracks, fails clearly when returns needed
    plan_no_ret = build_song_plan(parse_song_file(SYNTHETIC_DIR / "01_notedata_20hex.xml"))
    als_no_ret, _ = write_als_project(plan_no_ret, tmp_path / "no_ret.als", tpl0)
    validate_als_file(als_no_ret)

    plan_with_ret = build_song_plan(
        parse_song_file(REAL_DIR / "Test 2.XML"),
        synth_plugin="none",
        fx_plugin="native",
    )
    assert len(plan_with_ret.return_tracks) > 0
    with pytest.raises(TemplateError, match="return_track"):
        write_als_project(plan_with_ret, tmp_path / "needs_ret.als", tpl0)


def test_cli_als_edition_limits_strict_report_and_template_discovery(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    tpl_path = write_faux_live_als(tmp_path / "tpl12.als", live_version=12)
    # Build a synthetic 9-track XML so Lite's 8-track limit is exceeded cleanly
    tracks_xml = "".join(
        f'<sound name="S{i}" polyphonic="poly" mode="subtractive"><osc1 type="saw" /></sound>'
        for i in range(9)
    )
    clips_xml = "".join(
        f'<instrumentClip instrumentPresetName="S{i}" isPlaying="1" length="384" section="0">'
        f'<noteRows><noteRow y="60" noteDataWithSplitProb="0x0000000000000060644014000000" /></noteRows>'
        f'</instrumentClip>'
        for i in range(9)
    )
    nine_track_song = tmp_path / "NineTracks.xml"
    nine_track_song.write_text(
        f"""<?xml version="1.0" encoding="UTF-8"?>
<song firmwareVersion="c1.3.0" timePerTimerTick="229" timerTickFraction="-1342177280" inputTickMagnitude="2">
    <instruments>{tracks_xml}</instruments>
    <sections><section id="0" numRepeats="0" /></sections>
    <sessionClips>{clips_xml}</sessionClips>
</song>""",
        encoding="utf-8",
    )
    rc = main_ableton(
        [
            str(nine_track_song),
            "-o",
            str(tmp_path / "nine.als"),
            "--als-template",
            str(tpl_path),
            "--live-edition",
            "lite",
            "--validate",
        ]
    )
    assert rc == 0
    out_als = tmp_path / "nine Project" / "nine.als"
    rep_path = default_report_path(out_als)
    assert rep_path.parent == out_als.parent
    rep_md = rep_path.read_text(encoding="utf-8")
    assert "# Deluge to Ableton Live Conversion Report:" in rep_md
    assert "Ableton Live Track / Group Structure" in rep_md
    assert "ALS_EDITION_LIMIT_EXCEEDED" in rep_md

    # --strict catches ALS_EDITION_LIMIT_EXCEEDED warning!
    rc_strict = main(
        [
            str(nine_track_song),
            "-o",
            str(tmp_path / "nine_strict.als"),
            "--format",
            "als",
            "--als-template",
            str(tpl_path),
            "--live-edition",
            "lite",
            "--strict",
        ]
    )
    err_txt = capsys.readouterr().err
    assert rc_strict != 0
    assert "ALS_EDITION_LIMIT_EXCEEDED" in err_txt

    # Verify ALS_ARPEGGIATOR_SKIPPED and DELUGE_VST_SYNTH_MAPPED on ULTIMATE_SONG.xml (no deferred VST3 notice)
    rc_ult = main_ableton(
        [
            str(REAL_DIR / "ULTIMATE_SONG.xml"),
            "-o",
            str(tmp_path / "ult.als"),
            "--als-template",
            str(tpl_path),
            "--validate",
        ]
    )
    assert rc_ult == 0
    ult_rep = default_report_path(tmp_path / "ult Project" / "ult.als").read_text(encoding="utf-8")
    assert "ALS_ARPEGGIATOR_SKIPPED" in ult_rep
    assert "DELUGE_VST_SYNTH_MAPPED" in ult_rep
    assert "ALS_VST3_NOT_YET_SUPPORTED" not in ult_rep

    # DELUGE2DAW_ALS_TEMPLATE env var discovery works without --als-template
    monkeypatch.setenv("DELUGE2DAW_ALS_TEMPLATE", str(tpl_path))
    rc_env = main([str(SYNTHETIC_DIR / "01_notedata_20hex.xml"), "--format", "als", "-o", str(tmp_path / "env.als"), "--validate"])
    assert rc_env == 0

    assert categorize_notice(ConversionNotice(code="ALS_EDITION_LIMIT_EXCEEDED", message="x")) == "Approximations & Instrument Mapping"
    assert categorize_notice(ConversionNotice(code="ALS_KIT_SESSION_AUDIO_SKIPPED", message="x")) == "Missing Samples & Audio"


def test_default_liveset_shape_and_dirty_audioclip_and_kit_nonloop_tiling(tmp_path: Path) -> None:
    """Verify DefaultLiveSet.als (0 Track clips + GroovePool MidiClip), dirty AudioClip cleanup, and kit non-looped/play_start>=loop_end."""
    from deluge2daw.ableton.reader import ReadAlsAudioClip, assert_song_plan_als_roundtrip, read_als
    from deluge2daw.semantics.ir_plan import ArrangerClipPlan
    from tests.helpers.faux_live import build_faux_live_tree

    # 1. DefaultLiveSet.als shape: 0 AudioClips/MidiClips in Tracks, MidiClip inside GroovePool
    dls_root = build_faux_live_tree(live_version=12, num_returns=2, include_devices=True)
    for slot_val in dls_root.findall("LiveSet/Tracks//ClipSlot/ClipSlot/Value"):
        slot_val.clear()
    ls_el = dls_root.find("LiveSet")
    assert ls_el is not None
    gp = ET.SubElement(ls_el, "GroovePool")
    g_val = ET.SubElement(ET.SubElement(ET.SubElement(gp, "Grooves"), "Groove", {"Id": "0"}), "Clip")
    g_mc = ET.SubElement(ET.SubElement(g_val, "Value"), "MidiClip", {"Id": "0", "Time": "0"})
    ET.SubElement(g_mc, "Name", {"Value": "GROOVE_POOL_POISON"})
    dls_tpl = AlsTemplateLibrary.from_xml_bytes(ET.tostring(dls_root, encoding="utf-8"))

    # Export both MIDI (01) and Audio (10) songs cleanly using DefaultLiveSet-shaped template
    for song_path, out_name in (
        (SYNTHETIC_DIR / "01_notedata_20hex.xml", "dls_midi.als"),
        (SYNTHETIC_DIR / "10_audio_clip_and_arranger.xml", "dls_audio.als"),
    ):
        plan = build_song_plan(parse_song_file(song_path), sd_root=SD_ROOT_DIR)
        als_out, _ = write_als_project(plan, tmp_path / out_name, dls_tpl)
        validate_als_file(als_out)
        assert_song_plan_als_roundtrip(plan, read_als(als_out), als_out.parent)

    # 2. Dirty AudioClip template cleanup: LivePackName, LivePackId, SampleRef/SourceContext,
    #    SavedWarpMarkersForStretched, SampleVolume, FreezeStart/FreezeEnd, Fade must all be reset!
    dirty_root = build_faux_live_tree(live_version=12, num_returns=2, include_devices=True)
    ac = dirty_root.find("LiveSet/Tracks/AudioTrack//AudioClip")
    assert ac is not None
    ET.SubElement(ac, "FreezeStart", {"Value": "12"})
    ET.SubElement(ac, "FreezeEnd", {"Value": "24"})
    ET.SubElement(ac, "Fade", {"Value": "true"})
    sv_el = ac.find("SampleVolume")
    assert sv_el is not None
    sv_el.set("Value", "0.42")
    swm = ET.SubElement(ac, "SavedWarpMarkersForStretched")
    ET.SubElement(swm, "WarpMarker", {"Id": "0", "SecTime": "9", "BeatTime": "9"})
    sref = ac.find("SampleRef")
    assert sref is not None
    fref = sref.find("FileRef")
    assert fref is not None
    ET.SubElement(fref, "LivePackName", {"Value": "Core Library"})
    ET.SubElement(fref, "LivePackId", {"Value": "com.ableton.core"})
    sc_el = ET.SubElement(sref, "SourceContext")
    ET.SubElement(ET.SubElement(sc_el, "Value"), "BranchSourceContext", {"Id": "0"})
    dirty_tpl = AlsTemplateLibrary.from_xml_bytes(ET.tostring(dirty_root, encoding="utf-8"))

    plan_aud = build_song_plan(parse_song_file(SYNTHETIC_DIR / "10_audio_clip_and_arranger.xml"), sd_root=SD_ROOT_DIR)
    als_clean, _ = write_als_project(plan_aud, tmp_path / "dirty_audio_clean.als", dirty_tpl)
    validate_als_file(als_clean)
    clean_xml = _read_als_xml(als_clean)
    out_ac = clean_xml.find("LiveSet/Tracks/AudioTrack//AudioClip")
    assert out_ac is not None
    fs_el = out_ac.find("FreezeStart")
    fe_el = out_ac.find("FreezeEnd")
    fade_el = out_ac.find("Fade")
    out_sv = out_ac.find("SampleVolume")
    out_swm = out_ac.find("SavedWarpMarkersForStretched")
    lpn_el = out_ac.find("SampleRef/FileRef/LivePackName")
    lpi_el = out_ac.find("SampleRef/FileRef/LivePackId")
    out_sc = out_ac.find("SampleRef/SourceContext")
    assert fs_el is not None and fs_el.attrib["Value"] == "0"
    assert fe_el is not None and fe_el.attrib["Value"] == "0"
    assert fade_el is not None and fade_el.attrib["Value"] == "false"
    assert out_sv is not None and out_sv.attrib["Value"] == "1"
    assert out_swm is not None and len(list(out_swm)) == 0
    assert lpn_el is not None and lpn_el.attrib["Value"] == ""
    assert lpi_el is not None and lpi_el.attrib["Value"] == ""
    assert out_sc is not None and len(list(out_sc)) == 0

    # 3. _tile_kit_drum_arrangement_hits: is_looped=False emits only 1 pass; play_start >= loop_end uses loop_start
    from deluge2daw.ableton.builder import _tile_kit_drum_arrangement_hits
    from deluge2daw.semantics.ir_plan import NoteClipPlan, NotePlan

    hit_note = NotePlan(pitch=36, start_beats=0.5, duration_beats=0.5, velocity=100)
    clip_stub = NoteClipPlan(clip_id="c", name="c", track_id="t0", output_index=0, source_clip_index=0)

    nonloop_inst = ArrangerClipPlan(
        instance_id="i0",
        track_id="t0",
        output_index=0,
        start_beats=0.0,
        length_beats=12.0,
        end_beats=12.0,
        play_start_beats=0.0,
        loop_start_beats=0.0,
        loop_end_beats=4.0,
        is_looped=False,
        clip=clip_stub,
    )
    nonloop_hits = _tile_kit_drum_arrangement_hits(nonloop_inst, (hit_note,))
    assert len(nonloop_hits) == 1
    assert nonloop_hits[0][0] == pytest.approx(0.5)

    # play_start_beats >= loop_end_beats must NOT break immediately; falls back to loop_start
    past_end_inst = ArrangerClipPlan(
        instance_id="i1",
        track_id="t0",
        output_index=0,
        start_beats=0.0,
        length_beats=8.0,
        end_beats=8.0,
        play_start_beats=6.0,
        loop_start_beats=0.0,
        loop_end_beats=4.0,
        is_looped=True,
        clip=clip_stub,
    )
    past_hits = _tile_kit_drum_arrangement_hits(past_end_inst, (hit_note,))
    assert [round(h[0], 4) for h in past_hits] == [0.5, 4.5]

    # Kit drum time_stretch_enable=False + transpose=0 -> WarpMode=4 (Re-Pitch); time_stretch_enable=True -> WarpMode=6 (Complex)
    from dataclasses import replace as dc_replace

    song_kit = parse_song_file(SYNTHETIC_DIR / "08_kit_drumindex_and_choke.xml")
    plan_kit = build_song_plan(song_kit, sd_root=SD_ROOT_DIR, title="KitWarp")
    kit_trk = plan_kit.tracks[0]
    stretched_drum0 = dc_replace(kit_trk.kit_drums[0], time_stretch_enable=True, transpose=0, cents=0)
    plan_kit_stretch = dc_replace(
        plan_kit,
        tracks=(dc_replace(kit_trk, kit_drums=(stretched_drum0, *kit_trk.kit_drums[1:])), *plan_kit.tracks[1:]),
    )
    als_kw, _ = write_als_project(plan_kit_stretch, tmp_path / "kit_warp.als", dls_tpl)
    read_kw = read_als(als_kw)
    assert_song_plan_als_roundtrip(plan_kit_stretch, read_kw, als_kw.parent)
    d0_clip = read_kw.tracks[0].child_tracks[0].arrangement_clips[0]
    d1_clip = read_kw.tracks[0].child_tracks[1].arrangement_clips[0]
    assert isinstance(d0_clip, ReadAlsAudioClip) and d0_clip.warp_mode == 6  # stretch
    assert isinstance(d1_clip, ReadAlsAudioClip) and d1_clip.warp_mode == 4  # repitch (transpose=0)
