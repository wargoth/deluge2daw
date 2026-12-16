"""WS6.1: Command-line interface for `deluge2daw`."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path
import sys
import xml.etree.ElementTree as ET

from deluge2daw import __version__
from deluge2daw.ableton import (
    LIVE_EDITION_LIMITS,
    AlsTemplateLibrary,
    TemplateError,
    discover_live_template,
    validate_als_file,
    write_als_project,
)
from deluge2daw.dawproject.package import write_dawproject
from deluge2daw.dawproject.validate import validate_dawproject_zip
from deluge2daw.deluge.parse import parse_song_file
from deluge2daw.report import default_report_path, write_conversion_report
from deluge2daw.semantics.policy import (
    VALID_FX_PLUGINS,
    VALID_KIT_MODES,
    VALID_SYNTH_PLUGINS,
    SemanticPolicy,
)
from deluge2daw.semantics.transform import build_song_plan
from deluge2daw.semantics.unroll import MAX_UNROLL_BARS_DEFAULT


def detect_sd_root(song_xml_path: str | Path) -> Path:
    """Auto-detect the Deluge SD card root directory from `song_xml_path`.

    If `SONG.XML` is inside a `SONGS/` directory (e.g. `<SD_ROOT>/SONGS/SONG.XML` or
    `<SD_ROOT>/SONGS/SUBDIR/SONG.XML`), returns the parent of `SONGS/`. Otherwise returns
    `SONG.XML`'s immediate parent directory.
    """
    song_path = Path(song_xml_path).resolve()
    for parent in list(song_path.parents)[:3]:
        if parent.name.upper() == "SONGS" and parent.parent != parent:
            return parent.parent
    return song_path.parent


def build_arg_parser() -> argparse.ArgumentParser:
    """Construct the `ArgumentParser` for `deluge2daw`."""
    parser = argparse.ArgumentParser(
        prog="deluge2daw",
        description=(
            "Convert a Synthstrom Deluge song XML (SONG.XML) to DAWproject (.dawproject) "
            "or Ableton Live (.als)."
        ),
    )
    parser.add_argument(
        "song_xml",
        metavar="SONG.XML",
        help="Path to the input Deluge song XML file.",
    )
    parser.add_argument(
        "-o",
        "--out",
        "--output",
        dest="output",
        metavar="OUT",
        default=None,
        help=(
            "Output path (default: <SONG_STEM>.dawproject next to SONG.XML for dawproject, "
            "or <SONG_STEM> Project/<SONG_STEM>.als for als)."
        ),
    )
    parser.add_argument(
        "--format",
        dest="format",
        default="dawproject",
        metavar="{dawproject,als}",
        help="Output project format: 'dawproject' (default) or 'als' (alias 'ableton').",
    )
    parser.add_argument(
        "--als-template",
        dest="als_template",
        metavar="PATH",
        default=None,
        help=(
            "Path to a clean Ableton Live .als template (or set DELUGE2DAW_ALS_TEMPLATE; "
            "auto-discovered from local Live install on macOS/Windows)."
        ),
    )
    parser.add_argument(
        "--live-edition",
        dest="live_edition",
        choices=tuple(LIVE_EDITION_LIMITS.keys()),
        default="suite",
        help="Target Ableton Live edition for track/scene limit warnings (default: suite).",
    )
    parser.add_argument(
        "--sd-root",
        dest="sd_root",
        metavar="DIR",
        default=None,
        help=(
            "Deluge SD card root directory for resolving SAMPLES/ "
            "(default: parent of SONGS/ if SONG.XML is inside SONGS/, else SONG.XML's parent directory)."
        ),
    )
    parser.add_argument(
        "--kit-mode",
        dest="kit_mode",
        choices=VALID_KIT_MODES,
        default="both",
        help="Kit track representation mode (default: both).",
    )
    parser.add_argument(
        "--synth-plugin",
        dest="synth_plugin",
        choices=VALID_SYNTH_PLUGINS,
        default="deluge-vst",
        help=(
            "Synth instrument mapping mode: 'deluge-vst' embeds DelugeSynth VST3 presets "
            "(default), or 'none' for silent notes tracks with EQ/Comp/sends."
        ),
    )
    parser.add_argument(
        "--fx-plugin",
        dest="fx_plugin",
        choices=VALID_FX_PLUGINS,
        default="deluge-fx",
        help=(
            "GlobalEffectable FX mapping mode: 'deluge-fx' embeds DelugeFX VST3 presets "
            "for non-neutral Audio/Kit/Master/silent-Synth tracks (default), or 'native' "
            "for native Equalizer/Compressor/return sends."
        ),
    )
    parser.add_argument(
        "--prob-mode",
        dest="prob_mode",
        choices=("keep", "seed"),
        default="keep",
        help="Probability handling mode for notes with probability < 100%% (default: keep).",
    )
    parser.add_argument(
        "--prob-seed",
        "--seed",
        dest="prob_seed",
        type=int,
        default=0,
        metavar="INT",
        help="Deterministic PRNG seed when --prob-mode=seed (default: 0).",
    )
    parser.add_argument(
        "--fill-mode",
        dest="fill_mode",
        choices=("companion-clip", "fill-scene", "omit"),
        default="companion-clip",
        help="Handling of Deluge FILL-conditional notes in Session View (default: companion-clip).",
    )
    parser.add_argument(
        "--max-unroll-bars",
        "--iterance-cap-bars",
        dest="max_unroll_bars",
        type=int,
        default=MAX_UNROLL_BARS_DEFAULT,
        metavar="INT",
        help=f"Maximum unrolled clip length in 4/4 bars before capping (default: {MAX_UNROLL_BARS_DEFAULT}).",
    )
    bundle_group = parser.add_mutually_exclusive_group()
    bundle_group.add_argument(
        "--no-bundle-audio",
        dest="bundle_audio",
        action="store_false",
        help=(
            "Emit external sample references instead of bundling WAV files inside the "
            ".dawproject ZIP or Samples/Imported/ folder."
        ),
    )
    bundle_group.add_argument(
        "--bundle-audio",
        dest="bundle_audio",
        action="store_true",
        help=(
            "Bundle resolved audio samples as WAV files inside the .dawproject ZIP or "
            "Ableton Samples/Imported/ folder (default)."
        ),
    )
    parser.set_defaults(bundle_audio=True)

    report_group = parser.add_mutually_exclusive_group()
    report_group.add_argument(
        "--report",
        dest="report_path",
        metavar="PATH",
        default=None,
        help="Path to write Markdown conversion report (default: <out_stem>.conversion-report.md).",
    )
    report_group.add_argument(
        "--no-report",
        dest="no_report",
        action="store_true",
        default=False,
        help="Suppress writing the Markdown conversion report.",
    )
    parser.add_argument(
        "--strict",
        dest="strict",
        action="store_true",
        default=False,
        help=(
            "Exit non-zero if any error or warning notice is emitted, "
            "or if validation fails when --validate is passed."
        ),
    )
    parser.add_argument(
        "--validate",
        dest="validate",
        action="store_true",
        default=False,
        help=(
            "Validate generated .dawproject archive (Project.xsd/MetaData.xsd) "
            "or .als XML structural invariants."
        ),
    )
    parser.add_argument(
        "--version",
        action="version",
        version=f"%(prog)s {__version__}",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point for `deluge2daw`. Returns POSIX exit code (`0` on success)."""
    parser = build_arg_parser()
    try:
        args = parser.parse_args(list(argv) if argv is not None else None)
    except SystemExit as exc:
        if isinstance(exc.code, int):
            return exc.code
        return 1 if exc.code else 0

    fmt = (args.format or "dawproject").strip().lower()
    if fmt == "ableton":
        fmt = "als"
    if fmt not in ("dawproject", "als"):
        print(
            f"Error: Unsupported output format {args.format!r}. Supported formats: "
            "'dawproject', 'als' (alias 'ableton').",
            file=sys.stderr,
        )
        return 2

    if args.max_unroll_bars < 1:
        print(
            f"Error: --max-unroll-bars must be >= 1 (got {args.max_unroll_bars}).",
            file=sys.stderr,
        )
        return 2

    song_path = Path(args.song_xml)
    if not song_path.is_file():
        print(f"Error: Input Deluge XML file not found: {song_path}", file=sys.stderr)
        return 1

    als_template: AlsTemplateLibrary | None = None
    if fmt == "als":
        if args.als_template is not None:
            tpl_path = Path(args.als_template)
        else:
            install = discover_live_template()
            tpl_path = install.template_path if install is not None else None
        if tpl_path is None:
            print(
                "Error: No Ableton Live (.als) template found. Pass --als-template PATH or set "
                "DELUGE2DAW_ALS_TEMPLATE to an empty Live 11/12 .als set (e.g. DefaultLiveSet.als).",
                file=sys.stderr,
            )
            return 2
        try:
            als_template = AlsTemplateLibrary.from_als_path(tpl_path)
        except TemplateError as exc:
            print(f"Error: Invalid Ableton template {tpl_path}: {exc}", file=sys.stderr)
            return 2

    sd_root = (
        Path(args.sd_root)
        if args.sd_root is not None
        else detect_sd_root(song_path)
    )

    try:
        song = parse_song_file(song_path)
    except (ET.ParseError, ValueError, OSError) as exc:
        print(f"Error: Failed to parse {song_path}: {exc}", file=sys.stderr)
        return 1

    policy = SemanticPolicy(
        prob_mode=args.prob_mode,
        seed=args.prob_seed,
        fill_mode=args.fill_mode,
        kit_mode=args.kit_mode,
        synth_plugin=args.synth_plugin,
        fx_plugin=args.fx_plugin,
        bundle_audio=bool(args.bundle_audio),
        max_unroll_bars=args.max_unroll_bars,
    )

    try:
        plan = build_song_plan(
            song,
            policy=policy,
            sd_root=sd_root,
            title=song_path.stem,
            kit_mode=args.kit_mode,
            synth_plugin=args.synth_plugin,
            fx_plugin=args.fx_plugin,
            bundle_audio=bool(args.bundle_audio),
        )
        if fmt == "als":
            assert als_template is not None
            out_path, als_notices = write_als_project(
                plan,
                args.output,
                als_template,
                song_path=song_path,
                kit_mode=args.kit_mode,
                bundle_audio=bool(args.bundle_audio),
                live_edition=args.live_edition,
            )
            if als_notices:
                plan = replace(plan, notices=(*plan.notices, *als_notices))
        else:
            out_path = (
                Path(args.output)
                if args.output is not None
                else song_path.with_suffix(".dawproject")
            )
            write_dawproject(
                plan,
                out_path,
                kit_mode=args.kit_mode,
                bundle_audio=bool(args.bundle_audio),
            )
    except TemplateError as exc:
        print(f"Error: Ableton template is incompatible with {song_path}: {exc}", file=sys.stderr)
        return 2
    except Exception as exc:
        target_desc = "Ableton Live project" if fmt == "als" else "DAWproject archive"
        print(f"Error: Failed to build {target_desc}: {exc}", file=sys.stderr)
        return 1

    if not args.no_report:
        rep_path = (
            Path(args.report_path)
            if args.report_path is not None
            else default_report_path(out_path)
        )
        try:
            write_conversion_report(
                plan,
                rep_path,
                source_path=song_path,
                output_path=out_path,
                song=song,
                target_format=fmt,
            )
        except OSError as exc:
            print(f"Error: Failed to write conversion report {rep_path}: {exc}", file=sys.stderr)
            return 1

    validation_failed = False
    if args.validate:
        if fmt == "als":
            try:
                validate_als_file(out_path)
            except Exception as exc:
                print(f"Error: ALS validation failed for {out_path}: {exc}", file=sys.stderr)
                validation_failed = True
        else:
            try:
                validate_dawproject_zip(out_path)
            except ImportError as exc:
                msg = f"Warning: xmlschema is not available for --validate ({exc})."
                print(msg, file=sys.stderr)
                if args.strict:
                    validation_failed = True
            except Exception as exc:
                print(f"Error: XSD validation failed for {out_path}: {exc}", file=sys.stderr)
                validation_failed = True

    if validation_failed:
        return 1

    if args.strict:
        strict_notices = [
            n for n in plan.notices if n.level.lower() in ("error", "warning")
        ]
        if strict_notices:
            print(
                f"Error: --strict mode failed with {len(strict_notices)} warning/error notice(s):",
                file=sys.stderr,
            )
            for n in strict_notices:
                print(f"  [{n.level.upper()}] {n.code}: {n.message}", file=sys.stderr)
            return 1

    return 0


def main_ableton(argv: Sequence[str] | None = None) -> int:
    """Entry point for `deluge2ableton` (equivalent to `deluge2daw --format als`)."""
    args_list = list(argv) if argv is not None else sys.argv[1:]
    return main(["--format", "als", *args_list])


__all__ = [
    "build_arg_parser",
    "detect_sd_root",
    "main",
    "main_ableton",
]
