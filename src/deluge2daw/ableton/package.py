"""Ableton Live (`.als`) isolated project folder packager and deterministic atomic writer."""

from __future__ import annotations

from collections.abc import Mapping
import gzip
import io
import os
from pathlib import Path
import re
import tempfile
import xml.etree.ElementTree as ET

from deluge2daw.ableton.builder import build_als_element
from deluge2daw.ableton.template import AlsTemplateLibrary
from deluge2daw.semantics.ir_plan import ConversionNotice, SongPlan
from deluge2daw.semantics.samples import (
    aiff_to_wav_bytes,
    reverse_wav_bytes,
    sanitize_archive_sample_path,
)

_SAFE_STEM_RE: re.Pattern[str] = re.compile(r"[^\w\-. ]+", re.ASCII)


def _sanitize_project_name(raw: str) -> str:
    cleaned = _SAFE_STEM_RE.sub("_", (raw or "").strip()).strip(". ")
    return cleaned or "Untitled"


def resolve_als_output_path(output_path: str | Path | None, song_path: str | Path | None = None, title: str = "Untitled") -> Path:
    """Resolve isolated `<Song> Project/<Stem>.als` output path per §1.2 A4.

    Rules:
      - `output_path is None`: `<song_dir>/<SONG_STEM> Project/<SONG_STEM>.als`.
      - `output_path` without `.als` suffix (a directory target):
        - If dir name ends with ` Project`: `<dir>/<stem_without_Project>.als`
        - Else: `<dir>/<SONG_STEM>.als`
      - `output_path` ending in `.als`:
        - If parent dir name already ends with ` Project`: keep `<parent>/<Stem>.als`
        - Else: normalize to `<parent>/<Stem> Project/<Stem>.als`
    """
    song_stem = _sanitize_project_name(Path(song_path).stem if song_path is not None else title)

    if output_path is None:
        base_dir = Path(song_path).parent if song_path is not None else Path(".")
        return base_dir / f"{song_stem} Project" / f"{song_stem}.als"

    out = Path(output_path)
    if out.suffix.lower() == ".als":
        als_stem = _sanitize_project_name(out.stem)
        if out.parent.name.endswith(" Project"):
            return out.parent / f"{als_stem}.als"
        return out.parent / f"{als_stem} Project" / f"{als_stem}.als"

    # Directory path passed to `-o` (no `.als` suffix)
    if out.name.endswith(" Project"):
        stem = _sanitize_project_name(out.name[: -len(" Project")])
        return out / f"{stem}.als"
    return out / f"{song_stem}.als"


def serialize_als_xml(root: ET.Element) -> bytes:
    """Serialize `<Ableton>` root deterministically to UTF-8 XML bytes."""
    tree_copy = ET.fromstring(ET.tostring(root, encoding="utf-8"))
    ET.indent(tree_copy, space="\t")
    buf = io.BytesIO()
    ET.ElementTree(tree_copy).write(buf, encoding="UTF-8", xml_declaration=True)
    return buf.getvalue() + b"\n"


def compress_als_xml(xml_bytes: bytes) -> bytes:
    """Compress `.als` XML bytes deterministically using gzip (`mtime=0`)."""
    gz_buf = io.BytesIO()
    with gzip.GzipFile(filename="", mode="wb", fileobj=gz_buf, compresslevel=6, mtime=0) as gz:
        gz.write(xml_bytes)
    return gz_buf.getvalue()


def _atomic_write_bytes(target: Path, data: bytes) -> None:
    """Write `data` to `target` atomically via a same-directory temp file + `os.replace`."""
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{target.name}.",
        suffix=".tmp",
        dir=str(target.parent),
    )
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, target)
    except BaseException:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def _normalize_samples_rel_path(rel_path: str) -> str:
    cleaned = rel_path.strip().replace("\\", "/").lstrip("/")
    if cleaned.startswith("audio/"):
        cleaned = f"Samples/Imported/{cleaned.removeprefix('audio/')}"
    elif not cleaned.startswith("Samples/"):
        cleaned = f"Samples/Imported/{cleaned}"
    parts = cleaned.split("/")
    if any(part in ("", ".", "..") for part in parts) or ":" in parts[0]:
        raise ValueError(f"Unsafe relative sample path: {rel_path!r}")
    return cleaned


def _collect_als_sample_payloads(
    plan: SongPlan,
    generated_wavs: Mapping[str, bytes],
    *,
    bundle_audio: bool,
) -> dict[str, bytes]:
    payloads: dict[str, bytes] = {}
    if bundle_audio:
        for sample in plan.samples:
            if not sample.bundle_in_audio_dir:
                continue
            if not sample.exists or not sample.resolved_path:
                continue
            resolved = Path(sample.resolved_path)
            if not resolved.is_file():
                continue
            wav_bytes = aiff_to_wav_bytes(resolved.read_bytes())

            if sample.forward_variant_needed or not sample.reversed_variant_needed:
                arc = (
                    sample.archive_path
                    if sample.archive_path
                    else sanitize_archive_sample_path(sample.deluge_path, reversed=False)
                )
                payloads[_normalize_samples_rel_path(arc)] = wav_bytes

            if sample.reversed_variant_needed:
                rev_arc = (
                    sample.reversed_archive_path
                    if sample.reversed_archive_path
                    else sanitize_archive_sample_path(sample.deluge_path, reversed=True)
                )
                payloads[_normalize_samples_rel_path(rev_arc)] = reverse_wav_bytes(wav_bytes)

    for raw_rel, data in generated_wavs.items():
        payloads[_normalize_samples_rel_path(raw_rel)] = data

    return payloads


def build_als_project_payload(
    plan: SongPlan,
    template: AlsTemplateLibrary,
    *,
    kit_mode: str | None = None,
    bundle_audio: bool | None = None,
    live_edition: str = "suite",
) -> tuple[bytes, dict[str, bytes], list[ConversionNotice]]:
    """Build deterministic gzipped `.als` bytes, `Samples/Imported/...` payloads, and notices."""
    eff_bundle = bool(bundle_audio) if bundle_audio is not None else bool(plan.bundle_audio)
    root, generated_wavs, als_notices = build_als_element(
        plan,
        template,
        kit_mode=kit_mode,
        bundle_audio=eff_bundle,
        live_edition=live_edition,
    )
    als_bytes = compress_als_xml(serialize_als_xml(root))
    sample_payloads = _collect_als_sample_payloads(
        plan,
        generated_wavs,
        bundle_audio=eff_bundle,
    )
    return als_bytes, sample_payloads, als_notices


def write_als_project(
    plan: SongPlan,
    output_path: str | Path | None,
    template: AlsTemplateLibrary,
    *,
    song_path: str | Path | None = None,
    kit_mode: str | None = None,
    bundle_audio: bool | None = None,
    live_edition: str = "suite",
) -> tuple[Path, list[ConversionNotice]]:
    """Write an isolated `<Song> Project/<Stem>.als` + `Samples/Imported/` atomically.

    Preserves any existing Live-owned `Backup/`, `Ableton Project Info/`, and `*.asd` files.
    Returns `(resolved_als_path, als_notices)`.
    """
    resolved_als = resolve_als_output_path(output_path, song_path=song_path, title=plan.title)
    project_dir = resolved_als.parent
    als_bytes, sample_payloads, als_notices = build_als_project_payload(
        plan,
        template,
        kit_mode=kit_mode,
        bundle_audio=bundle_audio,
        live_edition=live_edition,
    )

    project_dir.mkdir(parents=True, exist_ok=True)
    for rel_path in sorted(sample_payloads):
        _atomic_write_bytes(project_dir / rel_path, sample_payloads[rel_path])
    _atomic_write_bytes(resolved_als, als_bytes)

    return resolved_als, als_notices


__all__ = [
    "build_als_project_payload",
    "compress_als_xml",
    "resolve_als_output_path",
    "serialize_als_xml",
    "write_als_project",
]
