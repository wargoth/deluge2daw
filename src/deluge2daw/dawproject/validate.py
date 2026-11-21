"""XSD validation helpers for DAWproject 1.0 (Project.xsd and MetaData.xsd)."""

from __future__ import annotations

from functools import lru_cache
import io
from pathlib import Path
import xml.etree.ElementTree as ET
import zipfile

from deluge2daw.schema import METADATA_XSD, PROJECT_XSD


def _import_xmlschema():
    try:
        import xmlschema
    except ImportError as exc:
        raise ImportError(
            "xmlschema is required for XSD validation; install with: pip install deluge2daw[dev]"
        ) from exc
    return xmlschema



@lru_cache(maxsize=1)
def get_project_schema():
    """Return the cached XMLSchema instance for Project.xsd."""
    xmlschema = _import_xmlschema()
    return xmlschema.XMLSchema(str(PROJECT_XSD))


@lru_cache(maxsize=1)
def get_metadata_schema():
    """Return the cached XMLSchema instance for MetaData.xsd."""
    xmlschema = _import_xmlschema()
    return xmlschema.XMLSchema(str(METADATA_XSD))


def _normalize_xml_source(xml_source: str | bytes | Path | ET.Element):
    if isinstance(xml_source, Path):
        return io.BytesIO(xml_source.read_bytes())
    if isinstance(xml_source, bytes):
        return io.BytesIO(xml_source)
    return xml_source


def validate_project_xml(xml_source: str | bytes | Path | ET.Element) -> None:
    """Validate a DAWproject project.xml payload against Project.xsd."""
    get_project_schema().validate(_normalize_xml_source(xml_source))


def validate_metadata_xml(xml_source: str | bytes | Path | ET.Element) -> None:
    """Validate a DAWproject metadata.xml payload against MetaData.xsd."""
    get_metadata_schema().validate(_normalize_xml_source(xml_source))


def validate_dawproject_zip(zip_path: str | Path) -> None:
    """Validate both project.xml and metadata.xml inside a .dawproject archive."""
    with zipfile.ZipFile(zip_path, "r") as zf:
        validate_project_xml(zf.read("project.xml"))
        validate_metadata_xml(zf.read("metadata.xml"))
