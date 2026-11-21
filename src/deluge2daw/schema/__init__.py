"""Vendored DAWproject 1.0 XSD schemas (Project.xsd, MetaData.xsd)."""

from pathlib import Path

SCHEMA_DIR = Path(__file__).resolve().parent
PROJECT_XSD = SCHEMA_DIR / "Project.xsd"
METADATA_XSD = SCHEMA_DIR / "MetaData.xsd"
