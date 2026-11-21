"""WS0 schema, digest, and XSD validation tests (positive and negative)."""

from __future__ import annotations

import hashlib
from pathlib import Path
import wave
import xml.etree.ElementTree as ET
import zipfile


import pytest

from deluge2daw.dawproject.validate import (
    _import_xmlschema,
    get_metadata_schema,
    get_project_schema,
    validate_dawproject_zip,
    validate_metadata_xml,
    validate_project_xml,
)
from deluge2daw.schema import METADATA_XSD, PROJECT_XSD, SCHEMA_DIR

XS_NS = "{http://www.w3.org/2001/XMLSchema}schema"

EXPECTED_SHA256 = {
    "Project.xsd": "58e2fd9864772850aac3eab1f3de8693857dc5384df6d29fbc320ae1de2347cc",
    "MetaData.xsd": "fb3ba378271770dddbcced8990aba537de3d36ff2d58573523460a699221c99f",
    "LICENSE": "3aaee5877c9df985f935e40f42f4452182df9e8a8308dcc6cf1a2341458cdfeb",
}


def test_vendored_schema_files_and_digests() -> None:
    """Verify vendored Project.xsd, MetaData.xsd, and MIT LICENSE exist and match SHA-256."""
    for filename, expected_hash in EXPECTED_SHA256.items():
        path = SCHEMA_DIR / filename
        assert path.is_file(), f"Missing vendored file: {path}"
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        assert digest == expected_hash, f"SHA-256 mismatch for {filename}: {digest}"

    assert ET.parse(PROJECT_XSD).getroot().tag == XS_NS
    assert ET.parse(METADATA_XSD).getroot().tag == XS_NS
    license_text = (SCHEMA_DIR / "LICENSE").read_text(encoding="utf-8")
    assert "MIT License" in license_text
    assert "Copyright (c) 2020 Bitwig" in license_text


def test_minimal_valid_project_and_metadata_xml(tmp_path: Path) -> None:
    """Positive test: minimal valid Project and MetaData XML validate cleanly."""
    project_xml = """<?xml version="1.0" encoding="UTF-8"?>
<Project version="1.0">
  <Application name="deluge2daw" version="0.1.0"/>
  <Transport>
    <Tempo id="tempo" unit="bpm" value="120.0"/>
    <TimeSignature id="ts" numerator="4" denominator="4"/>
  </Transport>
  <Structure>
    <Track id="master" name="Master" contentType="">
      <Channel id="master_ch" role="master" audioChannels="2"/>
    </Track>
    <Track id="t0" name="Synth 1" color="#ff5500" contentType="notes">
      <Channel id="t0_ch" role="regular" audioChannels="2" destination="master_ch">
        <Mute value="false"/>
        <Pan unit="normalized" value="0.5"/>
        <Volume unit="linear" value="1.0"/>
      </Channel>
    </Track>
  </Structure>
  <Arrangement id="arr">
    <Lanes timeUnit="beats">
      <Lanes track="t0">
        <Clips>
          <Clip time="0" duration="4" contentTimeUnit="beats" playStart="0" loopStart="0" loopEnd="4">
            <Notes>
              <Note time="0" duration="1" channel="0" key="60" vel="0.8" rel="0.5"/>
            </Notes>
          </Clip>
        </Clips>
      </Lanes>
    </Lanes>
  </Arrangement>
  <Scenes>
    <Scene id="sc0" name="S0 x4">
      <Lanes>
        <ClipSlot track="t0" hasStop="true">
          <Clip time="0" duration="4" contentTimeUnit="beats" playStart="0" loopStart="0" loopEnd="4">
            <Notes>
              <Note time="0" duration="1" channel="0" key="60" vel="0.8" rel="0.5"/>
            </Notes>
          </Clip>
        </ClipSlot>
      </Lanes>
    </Scene>
  </Scenes>
</Project>
"""
    metadata_xml = """<?xml version="1.0" encoding="UTF-8"?>
<MetaData>
  <Title>Test Song</Title>
  <Comment>Converted by deluge2daw from SONG.XML (firmware c1.x)</Comment>
</MetaData>
"""
    assert get_project_schema().is_valid(project_xml)
    assert get_metadata_schema().is_valid(metadata_xml)
    validate_project_xml(project_xml)
    validate_metadata_xml(metadata_xml)

    zip_path = tmp_path / "minimal.dawproject"
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("project.xml", project_xml)
        zf.writestr("metadata.xml", metadata_xml)
    validate_dawproject_zip(zip_path)


def test_negative_project_xml_bad_attribute_and_dangling_idref() -> None:
    """Negative test: bad attribute (<Clips enable=...>) and dangling xs:IDREF fail validation."""
    xmlschema = _import_xmlschema()

    # 1. Dangling xs:IDREF on ClipSlot track="missing_track"
    dangling_idref_xml = """<?xml version="1.0" encoding="UTF-8"?>
<Project version="1.0">
  <Application name="deluge2daw" version="0.1.0"/>
  <Structure>
    <Track id="t0" name="Synth 1" contentType="notes">
      <Channel id="t0_ch" role="regular" audioChannels="2"/>
    </Track>
  </Structure>
  <Scenes>
    <Scene id="sc0" name="S0">
      <Lanes>
        <ClipSlot track="missing_track" hasStop="true"/>
      </Lanes>
    </Scene>
  </Scenes>
</Project>
"""
    with pytest.raises(xmlschema.XMLSchemaValidationError):
        validate_project_xml(dangling_idref_xml)

    # 2. Disallowed attribute `enable` on <Clips> (only valid on <Clip>)
    bad_attr_xml = """<?xml version="1.0" encoding="UTF-8"?>
<Project version="1.0">
  <Application name="deluge2daw" version="0.1.0"/>
  <Arrangement id="arr">
    <Clips enable="false"/>
  </Arrangement>
</Project>
"""
    with pytest.raises(xmlschema.XMLSchemaValidationError):
        validate_project_xml(bad_attr_xml)

    # 3. Missing required `version` attribute on <Project>
    missing_version_xml = """<?xml version="1.0" encoding="UTF-8"?>
<Project>
  <Application name="deluge2daw" version="0.1.0"/>
</Project>
"""
    with pytest.raises(xmlschema.XMLSchemaValidationError):
        validate_project_xml(missing_version_xml)

    # 4. Invalid element inside <MetaData>
    bad_metadata_xml = """<?xml version="1.0" encoding="UTF-8"?>
<MetaData>
  <NotAValidMetaDataField>oops</NotAValidMetaDataField>
</MetaData>
"""
    with pytest.raises(xmlschema.XMLSchemaValidationError):
        validate_metadata_xml(bad_metadata_xml)


def test_ws03_fixtures_present_and_valid() -> None:
    """Verify real c1.3.0 XMLs, synthetic XMLs, and WAV/AIFF fixtures exist under tests/fixtures/."""
    fixtures_dir = Path(__file__).resolve().parent / "fixtures"
    assert (fixtures_dir / "README.md").is_file()

    real_dir = fixtures_dir / "real"
    for name in (
        "Multisample_Template_Full_Bar.XML",
        "Multisample_Template_Half_Bar.XML",
        "Multisample_Template_Quarter_Bar.XML",
    ):
        p = real_dir / name
        assert p.is_file() and p.stat().st_size > 100_000, f"Missing/empty real fixture: {p}"

    synth_dir = fixtures_dir / "synthetic"
    synth_files = sorted(synth_dir.glob("*.xml"))
    assert len(synth_files) >= 10

    samples_dir = fixtures_dir / "sd_root" / "SAMPLES"
    expected_wavs = {
        "DRUMS/kick.wav": (1, 2, 44100, 22050),
        "DRUMS/snare.wav": (2, 2, 44100, 22050),
        "DRUMS/hat_closed.wav": (1, 2, 44100, 11025),
        "DRUMS/hat_open.wav": (1, 3, 44100, 44100),
        "AUDIO/loop1.wav": (2, 2, 44100, 88200),
    }
    for rel, (nch, sw, sr, nframes) in expected_wavs.items():
        wav_path = samples_dir / rel
        assert wav_path.is_file(), f"Missing WAV fixture: {wav_path}"
        with wave.open(str(wav_path), "rb") as wf:
            assert (wf.getnchannels(), wf.getsampwidth(), wf.getframerate(), wf.getnframes()) == (
                nch,
                sw,
                sr,
                nframes,
            )

    aif_path = samples_dir / "SYNTH" / "pad.aif"
    assert aif_path.is_file() and aif_path.read_bytes()[:4] == b"FORM"

