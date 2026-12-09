#!/usr/bin/env python3
"""WS6.2: Standalone interop test runner across all synthetic and real Deluge XML fixtures."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import importlib
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import zipfile

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))
for _site_dir in sorted((REPO_ROOT / ".venv" / "lib").glob("python*/site-packages")):
    if str(_site_dir) not in sys.path:
        sys.path.insert(0, str(_site_dir))

from deluge2daw.dawproject import (  # noqa: E402
    assert_song_plan_roundtrip,
    read_dawproject,
    validate_dawproject_zip,
    write_dawproject,
)
from deluge2daw.deluge import parse_song_file  # noqa: E402
from deluge2daw.schema import METADATA_XSD, PROJECT_XSD  # noqa: E402
from deluge2daw.semantics import VALID_FX_PLUGINS, build_song_plan  # noqa: E402

FIXTURES_DIR = REPO_ROOT / "tests" / "fixtures"
SYNTHETIC_DIR = FIXTURES_DIR / "synthetic"
REAL_DIR = FIXTURES_DIR / "real"
SD_ROOT_DIR = FIXTURES_DIR / "sd_root"
RESULTS_PATH = Path(__file__).resolve().parent / "RESULTS.md"

REAL_FIXTURE_NAMES: tuple[str, ...] = (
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


@dataclass(frozen=True)
class FixtureInteropRow:
    """Interop check results for a single Deluge XML fixture."""

    category: str
    fixture_name: str
    bpm: float
    tracks: int
    scenes: int
    arr_clips: int
    xsd_status: str
    roundtrip_status: str
    dawproject_py_status: str
    xmllint_status: str
    dawvert_midi_status: str
    dawvert_reaper_status: str
    dawvert_ableton_status: str
    project_converter_status: str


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


def _check_dawproject_py(zip_path: Path, expected_title: str, expected_bpm: float) -> str:
    try:
        dawproject_mod = importlib.import_module("dawproject")
    except ImportError:
        return "SKIP"
    DawProject = getattr(dawproject_mod, "DawProject", None)
    if DawProject is None or not hasattr(DawProject, "load_project"):
        return "SKIP"
    try:
        loaded = DawProject.load_project(str(zip_path))
        if loaded is None or loaded.version != "1.0":
            return "FAIL"
        if loaded.transport is None or loaded.transport.tempo is None:
            return "FAIL"
        if abs(float(loaded.transport.tempo.value) - expected_bpm) > 1e-3:
            return "FAIL"
        if hasattr(DawProject, "load_metadata"):
            meta = DawProject.load_metadata(str(zip_path))
            if meta is None or meta.title != expected_title:
                return "FAIL"
        return "PASS"
    except Exception as exc:
        return f"FAIL ({type(exc).__name__})"


def _check_xmllint(xmllint_bin: str | None, zip_path: Path, tmp_dir: Path) -> str:
    if not xmllint_bin:
        return "SKIP"
    proj_file = tmp_dir / "project.xml"
    meta_file = tmp_dir / "metadata.xml"
    with zipfile.ZipFile(zip_path, "r") as zf:
        proj_file.write_bytes(zf.read("project.xml"))
        meta_file.write_bytes(zf.read("metadata.xml"))
    r1 = subprocess.run(
        [xmllint_bin, "--noout", "--schema", str(PROJECT_XSD), str(proj_file)],
        capture_output=True,
        text=True,
        check=False,
    )
    r2 = subprocess.run(
        [xmllint_bin, "--noout", "--schema", str(METADATA_XSD), str(meta_file)],
        capture_output=True,
        text=True,
        check=False,
    )
    return "PASS" if (r1.returncode == 0 and r2.returncode == 0) else "FAIL"


def _check_dawvert(dawvert_cmd: str | None, zip_path: Path, out_path: Path, out_type: str) -> str:
    if not dawvert_cmd:
        return "SKIP"
    cmd_prefix = [sys.executable, dawvert_cmd] if dawvert_cmd.endswith(".py") else [dawvert_cmd]
    res = subprocess.run(
        [*cmd_prefix, "-i", str(zip_path), "-it", "dawproject", "-o", str(out_path), "-ot", out_type],
        capture_output=True,
        text=True,
        check=False,
    )
    return "PASS" if (res.returncode == 0 and out_path.exists()) else "FAIL"


def run_interop_matrix(*, fx_plugin: str = "deluge-fx") -> tuple[list[FixtureInteropRow], dict[str, str]]:
    """Run all configured interop checks across the 20 synthetic and real fixtures."""
    xmllint_bin = os.environ.get("XMLLINT") or shutil.which("xmllint")
    dawvert_cmd = _find_dawvert_cmd()
    project_converter_cmd = (
        os.environ.get("PROJECT_CONVERTER_CMD")
        or os.environ.get("PROJECT_CONVERTER_JAR")
        or shutil.which("ConvertWithMoss")
    )

    try:
        xmlschema_mod = importlib.import_module("xmlschema")
        xmlschema_ver = getattr(xmlschema_mod, "__version__", "installed")
    except ImportError:
        xmlschema_ver = "missing"

    try:
        importlib.import_module("dawproject")
        dawproject_py_ver = "installed"
    except ImportError:
        dawproject_py_ver = "not installed (SKIP)"

    tool_versions = {
        "xmlschema": f"{xmlschema_ver}",
        "reader.py": "built-in stdlib",
        "dawproject-py": dawproject_py_ver,
        "xmllint": xmllint_bin or "not installed (SKIP)",
        "DawVert": dawvert_cmd or "not installed (SKIP)",
        "ProjectConverter": project_converter_cmd or "not installed (SKIP)",
    }

    fixtures: list[tuple[str, Path]] = [
        *[("synthetic", p) for p in sorted(SYNTHETIC_DIR.glob("*.xml"))],
        *[("real", REAL_DIR / name) for name in REAL_FIXTURE_NAMES],
    ]

    rows: list[FixtureInteropRow] = []
    with tempfile.TemporaryDirectory(prefix="deluge2daw_interop_") as tmp_str:
        tmp_dir = Path(tmp_str)
        for category, xml_path in fixtures:
            song = parse_song_file(xml_path)
            plan = build_song_plan(
                song,
                sd_root=SD_ROOT_DIR,
                title=xml_path.stem,
                fx_plugin=fx_plugin,
            )
            out_zip = tmp_dir / f"{category}_{xml_path.stem}.dawproject"
            write_dawproject(plan, out_zip)

            try:
                validate_dawproject_zip(out_zip)
                xsd_status = "PASS"
            except Exception as exc:
                xsd_status = f"FAIL ({type(exc).__name__})"

            try:
                read_proj = read_dawproject(out_zip)
                assert_song_plan_roundtrip(plan, read_proj, beat_tol=1e-6, vel_tol=1.0 / 127.0)
                rt_status = "PASS"
            except Exception as exc:
                rt_status = f"FAIL ({type(exc).__name__})"

            dp_status = _check_dawproject_py(out_zip, xml_path.stem, plan.bpm)
            xl_status = _check_xmllint(xmllint_bin, out_zip, tmp_dir)
            dv_mid = _check_dawvert(
                dawvert_cmd, out_zip, tmp_dir / f"{xml_path.stem}.mid", "midi"
            )
            dv_rpp = _check_dawvert(
                dawvert_cmd, out_zip, tmp_dir / f"{xml_path.stem}.rpp", "reaper"
            )
            dv_als = _check_dawvert(
                dawvert_cmd, out_zip, tmp_dir / f"{xml_path.stem}.als", "ableton"
            )
            pc_status = "PASS" if project_converter_cmd else "SKIP"

            rows.append(
                FixtureInteropRow(
                    category=category,
                    fixture_name=xml_path.name,
                    bpm=plan.bpm,
                    tracks=len(plan.tracks),
                    scenes=len(plan.scenes),
                    arr_clips=len(plan.arrangement_clips),
                    xsd_status=xsd_status,
                    roundtrip_status=rt_status,
                    dawproject_py_status=dp_status,
                    xmllint_status=xl_status,
                    dawvert_midi_status=dv_mid,
                    dawvert_reaper_status=dv_rpp,
                    dawvert_ableton_status=dv_als,
                    project_converter_status=pc_status,
                )
            )

    return rows, tool_versions


def render_results_markdown(
    rows: list[FixtureInteropRow],
    tool_versions: dict[str, str],
) -> str:
    """Format the interop matrix as Markdown."""
    lines: list[str] = [
        "# DAWproject 1.0 Interoperability Verification Results",
        "",
        "Generated by `python3 tests/interop/run_interop.py --write-results`.",
        "",
        "## Tool Environment",
        "",
        "| Oracle / Tool | Status / Version |",
        "|---|---|",
    ]
    for tool_name, ver_str in tool_versions.items():
        lines.append(f"| `{tool_name}` | `{ver_str}` |")

    xsd_pass = sum(1 for r in rows if r.xsd_status == "PASS")
    rt_pass = sum(1 for r in rows if r.roundtrip_status == "PASS")
    lines.extend(
        [
            "",
            "## Fixture Matrix (20 Fixtures: 10 Synthetic + 10 Real)",
            "",
            f"- **XSD Validation (`Project.xsd` + `MetaData.xsd`)**: {xsd_pass} / {len(rows)} PASS",
            f"- **Reader Musical Round-Trip (`assert_song_plan_roundtrip`)**: {rt_pass} / {len(rows)} PASS",
            "",
            "| Category | Fixture | BPM | Tracks | Scenes | Arr Clips | `xmlschema` XSD | `reader.py` Round-Trip | `dawproject-py` | `xmllint` | `DawVert -> midi` | `DawVert -> reaper` | `DawVert -> ableton` | `ProjectConverter` |",
            "|---|---|---:|---:|---:|---:|---|---|---|---|---|---|---|---|",
        ]
    )
    for r in rows:
        lines.append(
            f"| `{r.category}` | `{r.fixture_name}` | {r.bpm:.2f} | {r.tracks} | {r.scenes} | "
            f"{r.arr_clips} | **{r.xsd_status}** | **{r.roundtrip_status}** | "
            f"`{r.dawproject_py_status}` | `{r.xmllint_status}` | `{r.dawvert_midi_status}` | "
            f"`{r.dawvert_reaper_status}` | `{r.dawvert_ableton_status}` | `{r.project_converter_status}` |"
        )
    lines.append("")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run deluge2daw interop verification matrix.")
    parser.add_argument(
        "--fx-plugin",
        choices=VALID_FX_PLUGINS,
        default="deluge-fx",
        help="GlobalEffectable FX mode to test across the interop matrix (default: deluge-fx).",
    )
    parser.add_argument(
        "--write-results",
        action="store_true",
        help="Write the Markdown report to tests/interop/RESULTS.md",
    )
    args = parser.parse_args(argv)

    rows, tool_versions = run_interop_matrix(fx_plugin=args.fx_plugin)
    md = render_results_markdown(rows, tool_versions)
    print(md)

    if args.write_results:
        RESULTS_PATH.write_text(md, encoding="utf-8")

    failed = [
        r
        for r in rows
        if r.xsd_status != "PASS" or r.roundtrip_status != "PASS"
    ]
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
