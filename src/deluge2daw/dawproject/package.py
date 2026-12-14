"""Deterministic `.dawproject` ZIP container packager (WS3.4)."""

from __future__ import annotations

from collections.abc import Mapping
import io
from pathlib import Path
import xml.etree.ElementTree as ET
import zipfile

from deluge2daw.dawproject.builder import (
    build_metadata_xml,
    build_project_element,
    serialize_xml_element,
)
from deluge2daw.semantics.ir_plan import SongPlan
from deluge2daw.semantics.samples import (
    aiff_to_wav_bytes,
    format_bundled_audio_path,
    reverse_wav_bytes,
    sanitize_archive_sample_path,
)

FIXED_ZIP_DATE_TIME: tuple[int, int, int, int, int, int] = (2020, 1, 1, 0, 0, 0)


def _normalize_archive_audio_path(arcname: str) -> str:
    cleaned = arcname.strip().replace("\\", "/").lstrip("/")
    if not cleaned.startswith("audio/"):
        cleaned = f"audio/{cleaned}"
    return cleaned


def _normalize_archive_extra_path(arcname: str) -> str:
    raw = arcname.strip()
    if not raw or raw.startswith(("/", "\\")):
        raise ValueError(f"Archive path must be relative without leading '/': {arcname!r}")
    if "\\" in raw:
        raise ValueError(f"Archive path must use POSIX '/' separators: {arcname!r}")
    parts = raw.split("/")
    if any(part in ("", ".", "..") for part in parts) or ":" in parts[0]:
        raise ValueError(f"Unsafe relative archive path: {arcname!r}")
    if raw in ("project.xml", "metadata.xml"):
        raise ValueError(f"Archive extra path cannot overwrite root entry {raw!r}")
    return raw


def _write_deterministic_entry(
    zf: zipfile.ZipFile,
    arcname: str,
    payload: bytes,
) -> None:
    """Write a single file entry into `zf` with fixed timestamp, permissions, and deflate level."""
    zinfo = zipfile.ZipInfo(filename=arcname, date_time=FIXED_ZIP_DATE_TIME)
    zinfo.compress_type = zipfile.ZIP_DEFLATED
    zinfo.create_system = 3
    zinfo.external_attr = 0o644 << 16
    zf.writestr(zinfo, payload, compress_type=zipfile.ZIP_DEFLATED, compresslevel=6)


def _collect_audio_payloads(
    plan: SongPlan | None,
    audio_files: Mapping[str, bytes | str | Path] | None,
    bundle_plan_samples: bool,
) -> dict[str, bytes]:
    collected: dict[str, bytes] = {}

    if bundle_plan_samples and plan is not None:
        for sample in plan.samples:
            if not sample.bundle_in_audio_dir:
                continue
            if not sample.exists or not sample.resolved_path:
                continue
            resolved = Path(sample.resolved_path)
            if not resolved.is_file():
                continue
            raw_bytes = resolved.read_bytes()
            wav_bytes = aiff_to_wav_bytes(raw_bytes)

            if sample.forward_variant_needed or not sample.reversed_variant_needed:
                arc_path = (
                    _normalize_archive_audio_path(sample.archive_path)
                    if sample.archive_path
                    else format_bundled_audio_path(sample.deluge_path, reversed=False)
                )
                collected[arc_path] = wav_bytes

            if sample.reversed_variant_needed:
                rev_arc_path = (
                    _normalize_archive_audio_path(sample.reversed_archive_path)
                    if sample.reversed_archive_path
                    else sanitize_archive_sample_path(sample.deluge_path, reversed=True)
                )
                collected[rev_arc_path] = reverse_wav_bytes(wav_bytes)

    if audio_files:
        for raw_arcname, source in audio_files.items():
            arc_path = _normalize_archive_audio_path(raw_arcname)
            if isinstance(source, bytes):
                collected[arc_path] = source
            else:
                collected[arc_path] = Path(source).read_bytes()

    return collected


def _collect_referenced_state_paths(project_el: ET.Element) -> set[str]:
    """Collect all internal `<State external="false" path="..."/>` archive paths from `project_el`."""
    paths: set[str] = set()
    for state_el in project_el.iter("State"):
        raw_path = state_el.attrib.get("path", "")
        is_external = state_el.attrib.get("external", "false").strip().lower() == "true"
        if raw_path and not is_external:
            paths.add(_normalize_archive_extra_path(raw_path))
    return paths


def _collect_extra_payloads(
    plan: SongPlan | None,
    extra_files: Mapping[str, bytes | str | Path] | None,
    *,
    referenced_state_paths: set[str] | None = None,
) -> dict[str, bytes]:
    collected: dict[str, bytes] = {}

    if plan is not None:
        for plugin_state in plan.plugin_states:
            arc_path = _normalize_archive_extra_path(plugin_state.archive_path)
            if referenced_state_paths is not None and arc_path not in referenced_state_paths:
                continue
            collected[arc_path] = bytes(plugin_state.preset_bytes)

    if extra_files:
        for raw_arcname, source in extra_files.items():
            arc_path = _normalize_archive_extra_path(raw_arcname)
            if isinstance(source, bytes):
                collected[arc_path] = source
            else:
                collected[arc_path] = Path(source).read_bytes()

    return collected


def package_dawproject_bytes(
    project_xml: str | bytes,
    metadata_xml: str | bytes,
    *,
    audio_files: Mapping[str, bytes | str | Path] | None = None,
    extra_files: Mapping[str, bytes | str | Path] | None = None,
) -> bytes:
    """Package `project.xml`, `metadata.xml`, and sorted `audio/...` / `plugins/...` files into deterministic ZIP bytes."""
    proj_bytes = project_xml.encode("utf-8") if isinstance(project_xml, str) else project_xml
    meta_bytes = metadata_xml.encode("utf-8") if isinstance(metadata_xml, str) else metadata_xml
    audio_payloads = _collect_audio_payloads(None, audio_files, bundle_plan_samples=False)
    extra_payloads = _collect_extra_payloads(None, extra_files)
    all_payloads = {**audio_payloads, **extra_payloads}

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
        _write_deterministic_entry(zf, "project.xml", proj_bytes)
        _write_deterministic_entry(zf, "metadata.xml", meta_bytes)
        for arcname in sorted(all_payloads.keys()):
            _write_deterministic_entry(zf, arcname, all_payloads[arcname])
    return buf.getvalue()


def package_dawproject_files(
    output_path: str | Path,
    project_xml: str | bytes,
    metadata_xml: str | bytes,
    *,
    audio_files: Mapping[str, bytes | str | Path] | None = None,
    extra_files: Mapping[str, bytes | str | Path] | None = None,
) -> Path:
    """Write pre-rendered `project.xml`, `metadata.xml`, and `audio/...` / extra files to `output_path`."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(
        package_dawproject_bytes(
            project_xml,
            metadata_xml,
            audio_files=audio_files,
            extra_files=extra_files,
        )
    )
    return out


def build_dawproject_bytes(
    plan: SongPlan,
    *,
    audio_files: Mapping[str, bytes | str | Path] | None = None,
    extra_files: Mapping[str, bytes | str | Path] | None = None,
    bundle_plan_samples: bool = True,
    kit_mode: str | None = None,
    bundle_audio: bool | None = None,
) -> bytes:
    """Build `project.xml`, `metadata.xml`, and bundled sample/plugin entries from `plan` into deterministic ZIP bytes."""
    eff_bundle = (
        bool(bundle_audio)
        if bundle_audio is not None
        else (bool(plan.bundle_audio) and bool(bundle_plan_samples))
    )
    proj_el, _ = build_project_element(plan, kit_mode=kit_mode, bundle_audio=eff_bundle)
    proj_xml = serialize_xml_element(proj_el)
    meta_xml = build_metadata_xml(plan)
    referenced_states = _collect_referenced_state_paths(proj_el)
    merged_audio = _collect_audio_payloads(
        plan,
        audio_files,
        bundle_plan_samples=eff_bundle and bool(bundle_plan_samples),
    )
    merged_extra = _collect_extra_payloads(
        plan,
        extra_files,
        referenced_state_paths=referenced_states,
    )
    return package_dawproject_bytes(
        proj_xml,
        meta_xml,
        audio_files=merged_audio,
        extra_files=merged_extra,
    )


def write_dawproject(
    plan: SongPlan,
    output_path: str | Path,
    *,
    audio_files: Mapping[str, bytes | str | Path] | None = None,
    extra_files: Mapping[str, bytes | str | Path] | None = None,
    bundle_plan_samples: bool = True,
    kit_mode: str | None = None,
    bundle_audio: bool | None = None,
) -> Path:
    """Build and write a deterministic `.dawproject` archive for `plan` to `output_path`."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(
        build_dawproject_bytes(
            plan,
            audio_files=audio_files,
            extra_files=extra_files,
            bundle_plan_samples=bundle_plan_samples,
            kit_mode=kit_mode,
            bundle_audio=bundle_audio,
        )
    )
    return out
