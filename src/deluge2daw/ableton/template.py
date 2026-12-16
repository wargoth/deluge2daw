"""Ableton Live (.als) template discovery, dialect detection, and snippet extraction."""

from __future__ import annotations

import copy
from dataclasses import dataclass
import gzip
import os
from pathlib import Path
import re
import sys
import xml.etree.ElementTree as ET
import zlib

from deluge2daw.ableton.ids import PointeeAllocator

LIVE_EDITION_LIMITS: dict[str, tuple[int | None, int | None]] = {
    "suite": (None, None),
    "standard": (None, None),
    "intro": (16, 16),
    "lite": (8, 16),
}

_EDITIONS_ORDER: tuple[str, ...] = ("Suite", "Trial", "Standard", "Intro", "Lite")
_LIVE_VERSION_RE: re.Pattern[str] = re.compile(r"Live\s+(\d+(?:\.\d+)*)(?:\s+(\w+))?")
_CLEAR_CHILDREN_UNDER: tuple[str, ...] = ("Tracks", "Scenes", "SendsPre", "Locators/Locators")


class TemplateError(ValueError):
    """Raised when an Ableton `.als` template is missing, corrupt, or lacks required snippets."""


@dataclass(frozen=True)
class LiveInstall:
    """Detected local Ableton Live installation / template metadata."""

    template_path: Path
    version: str = ""
    edition: str = ""

    @property
    def max_tracks(self) -> int | None:
        return LIVE_EDITION_LIMITS.get(self.edition.lower(), (None, None))[0]

    @property
    def max_scenes(self) -> int | None:
        return LIVE_EDITION_LIMITS.get(self.edition.lower(), (None, None))[1]


def _extract_version_and_edition(path: Path) -> tuple[str, str]:
    match = _LIVE_VERSION_RE.search(str(path))
    if not match:
        return "", ""
    return match.group(1) or "", match.group(2) or ""


def _candidate_live_template_paths(platform_name: str | None = None) -> list[Path]:
    plat = platform_name or sys.platform
    candidates: list[Path] = []
    if plat == "darwin":
        for major in (12, 11):
            for ed in _EDITIONS_ORDER:
                candidates.append(
                    Path(
                        f"/Applications/Ableton Live {major} {ed}.app"
                        "/Contents/App-Resources/Builtin/Templates/DefaultLiveSet.als"
                    )
                )
        app_dir = Path("/Applications")
        if app_dir.is_dir():
            for app in sorted(app_dir.glob("Ableton Live *.app"), reverse=True):
                cand = app / "Contents" / "App-Resources" / "Builtin" / "Templates" / "DefaultLiveSet.als"
                if cand not in candidates:
                    candidates.append(cand)
    elif plat == "win32":
        program_data = Path(os.environ.get("PROGRAMDATA", "C:/ProgramData"))
        ableton_root = program_data / "Ableton"
        for major in (12, 11):
            for ed in _EDITIONS_ORDER:
                candidates.append(
                    ableton_root
                    / f"Live {major} {ed}"
                    / "Resources"
                    / "Builtin"
                    / "Templates"
                    / "DefaultLiveSet.als"
                )
        if ableton_root.is_dir():
            for live_dir in sorted(ableton_root.glob("Live *"), reverse=True):
                cand = live_dir / "Resources" / "Builtin" / "Templates" / "DefaultLiveSet.als"
                if cand not in candidates:
                    candidates.append(cand)
    return candidates


def discover_live_template(
    *,
    env: dict[str, str] | None = None,
    platform_name: str | None = None,
    extra_candidates: tuple[Path, ...] = (),
) -> LiveInstall | None:
    """Discover a usable Ableton `.als` template from `DELUGE2DAW_ALS_TEMPLATE` or local Live install.

    Returns `None` cleanly on Linux/WSL when `DELUGE2DAW_ALS_TEMPLATE` is unset.
    """
    env_map = os.environ if env is None else env
    env_path = env_map.get("DELUGE2DAW_ALS_TEMPLATE", "").strip()
    if env_path:
        cand = Path(env_path).expanduser()
        if cand.is_file():
            ver, ed = _extract_version_and_edition(cand)
            return LiveInstall(template_path=cand, version=ver, edition=ed)
        return None

    for cand in (*extra_candidates, *_candidate_live_template_paths(platform_name=platform_name)):
        if cand.is_file():
            ver, ed = _extract_version_and_edition(cand)
            return LiveInstall(template_path=cand, version=ver, edition=ed)
    return None


def _strip_track_clips_and_devices(track: ET.Element, main_out_target: str) -> ET.Element:
    """Normalize a template `MidiTrack`/`AudioTrack`/`ReturnTrack` into a clean reusable prototype."""
    cleaned = copy.deepcopy(track)
    group_id = cleaned.find("TrackGroupId")
    if group_id is not None:
        group_id.set("Value", "-1")
    routing = cleaned.find("DeviceChain/AudioOutputRouting")
    if routing is not None:
        target = routing.find("Target")
        if target is not None and target.get("Value") == "AudioOut/GroupTrack":
            target.set("Value", main_out_target)
            upper = routing.find("UpperDisplayString")
            if upper is not None:
                upper.set("Value", "Main" if main_out_target == "AudioOut/Main" else "Master")
            lower = routing.find("LowerDisplayString")
            if lower is not None:
                lower.set("Value", "")
    envelopes = cleaned.find("AutomationEnvelopes/Envelopes")
    if envelopes is not None:
        envelopes.clear()
    for path in (
        "DeviceChain/MainSequencer/ClipSlotList",
        "DeviceChain/MainSequencer/ClipTimeable/ArrangerAutomation/Events",
        "DeviceChain/MainSequencer/Sample/ArrangerAutomation/Events",
        "DeviceChain/FreezeSequencer/ClipSlotList",
        "DeviceChain/FreezeSequencer/Sample/ArrangerAutomation/Events",
        "DeviceChain/DeviceChain/Devices",
    ):
        node = cleaned.find(path)
        if node is not None:
            node.clear()
    return cleaned


def _find_first_device(root: ET.Element, tag: str) -> ET.Element | None:
    for elem in root.iter(tag):
        return copy.deepcopy(elem)
    return None


def _find_first_vst3_plugin_device(root: ET.Element) -> ET.Element | None:
    for dev in root.iter("PluginDevice"):
        if dev.find("PluginDesc/Vst3PluginInfo") is not None:
            return copy.deepcopy(dev)
    return None


def _val_sub(parent: ET.Element, tag: str, value: object) -> ET.Element:
    elem = ET.SubElement(parent, tag)
    elem.set("Value", str(value))
    return elem


def _synthesize_minimal_midi_clip(is_live_12: bool) -> ET.Element:
    """Build a clean-room minimal Live 11/12 `<MidiClip>` skeleton when template Tracks lack one."""
    clip = ET.Element("MidiClip", {"Id": "0", "Time": "0"})
    _val_sub(clip, "LomId", "0")
    _val_sub(clip, "LomIdView", "0")
    _val_sub(clip, "CurrentStart", "0")
    _val_sub(clip, "CurrentEnd", "4")
    loop = ET.SubElement(clip, "Loop")
    _val_sub(loop, "LoopStart", "0")
    _val_sub(loop, "LoopEnd", "4")
    _val_sub(loop, "StartRelative", "0")
    _val_sub(loop, "LoopOn", "true")
    _val_sub(loop, "OutMarker", "4")
    _val_sub(loop, "HiddenLoopStart", "0")
    _val_sub(loop, "HiddenLoopEnd", "4")
    _val_sub(clip, "Name", "")
    _val_sub(clip, "Annotation", "")
    _val_sub(clip, "Color", "0")
    _val_sub(clip, "LaunchMode", "0")
    _val_sub(clip, "LaunchQuantisation", "0")
    ts = ET.SubElement(clip, "TimeSignature")
    ts_list = ET.SubElement(ts, "TimeSignatures")
    rem = ET.SubElement(ts_list, "RemoteableTimeSignature", {"Id": "0"})
    _val_sub(rem, "Numerator", "4")
    _val_sub(rem, "Denominator", "4")
    _val_sub(rem, "Time", "0")
    envs = ET.SubElement(clip, "Envelopes")
    ET.SubElement(envs, "Envelopes")
    scroller = ET.SubElement(clip, "ScrollerTimePreserver")
    _val_sub(scroller, "LeftTime", "0")
    _val_sub(scroller, "RightTime", "4")
    tsel = ET.SubElement(clip, "TimeSelection")
    _val_sub(tsel, "AnchorTime", "0")
    _val_sub(tsel, "OtherTime", "0")
    _val_sub(clip, "Legato", "false")
    _val_sub(clip, "Ram", "false")
    groove = ET.SubElement(clip, "GrooveSettings")
    _val_sub(groove, "GrooveId", "-1")
    _val_sub(clip, "Disabled", "false")
    _val_sub(clip, "VelocityAmount", "0")
    follow = ET.SubElement(clip, "FollowAction")
    _val_sub(follow, "FollowTime", "4")
    _val_sub(follow, "IsLinked", "true")
    _val_sub(follow, "LoopIterations", "1")
    _val_sub(follow, "FollowActionA", "4")
    _val_sub(follow, "FollowActionB", "0")
    _val_sub(follow, "FollowChanceA", "100")
    _val_sub(follow, "FollowChanceB", "0")
    _val_sub(follow, "JumpIndexA", "1")
    _val_sub(follow, "JumpIndexB", "1")
    _val_sub(follow, "FollowActionEnabled", "false")
    grid = ET.SubElement(clip, "Grid")
    _val_sub(grid, "FixedNumerator", "1")
    _val_sub(grid, "FixedDenominator", "16")
    _val_sub(grid, "GridIntervalPixel", "20")
    _val_sub(grid, "Ntoles", "2")
    _val_sub(grid, "SnapToGrid", "true")
    _val_sub(grid, "Fixed", "false")
    _val_sub(clip, "FreezeStart", "0")
    _val_sub(clip, "FreezeEnd", "0")
    _val_sub(clip, "IsWarped", "true")
    _val_sub(clip, "TakeId", "1")
    notes = ET.SubElement(clip, "Notes")
    ET.SubElement(notes, "KeyTracks")
    pnes = ET.SubElement(notes, "PerNoteEventStore")
    ET.SubElement(pnes, "EventLists")
    note_gen = ET.SubElement(notes, "NoteIdGenerator")
    _val_sub(note_gen, "NextId", "1")
    _val_sub(clip, "BankSelectCoarse", "-1")
    _val_sub(clip, "BankSelectFine", "-1")
    _val_sub(clip, "ProgramChange", "-1")
    scale = ET.SubElement(clip, "ScaleInformation")
    if is_live_12:
        _val_sub(scale, "Root", "0")
        _val_sub(scale, "Name", "0")
    else:
        _val_sub(scale, "RootNote", "0")
        _val_sub(scale, "Name", "Major")
    _val_sub(clip, "IsInKey", "false")
    _val_sub(clip, "NoteSpellingPreference", "3")
    _val_sub(clip, "PreferFlatRootNote", "false")
    expr_grid = ET.SubElement(clip, "ExpressionGrid")
    _val_sub(expr_grid, "FixedNumerator", "1")
    _val_sub(expr_grid, "FixedDenominator", "16")
    _val_sub(expr_grid, "GridIntervalPixel", "20")
    _val_sub(expr_grid, "Ntoles", "2")
    _val_sub(expr_grid, "SnapToGrid", "false")
    _val_sub(expr_grid, "Fixed", "false")
    return clip


def _synthesize_minimal_audio_clip() -> ET.Element:
    """Build a clean-room minimal Live 11/12 `<AudioClip>` skeleton when template Tracks lack one."""
    clip = ET.Element("AudioClip", {"Id": "0", "Time": "0"})
    _val_sub(clip, "LomId", "0")
    _val_sub(clip, "LomIdView", "0")
    _val_sub(clip, "CurrentStart", "0")
    _val_sub(clip, "CurrentEnd", "4")
    loop = ET.SubElement(clip, "Loop")
    _val_sub(loop, "LoopStart", "0")
    _val_sub(loop, "LoopEnd", "4")
    _val_sub(loop, "StartRelative", "0")
    _val_sub(loop, "LoopOn", "true")
    _val_sub(loop, "OutMarker", "4")
    _val_sub(loop, "HiddenLoopStart", "0")
    _val_sub(loop, "HiddenLoopEnd", "4")
    _val_sub(clip, "Name", "")
    _val_sub(clip, "Annotation", "")
    _val_sub(clip, "Color", "0")
    _val_sub(clip, "LaunchMode", "0")
    _val_sub(clip, "LaunchQuantisation", "0")
    ts = ET.SubElement(clip, "TimeSignature")
    ts_list = ET.SubElement(ts, "TimeSignatures")
    rem = ET.SubElement(ts_list, "RemoteableTimeSignature", {"Id": "0"})
    _val_sub(rem, "Numerator", "4")
    _val_sub(rem, "Denominator", "4")
    _val_sub(rem, "Time", "0")
    envs = ET.SubElement(clip, "Envelopes")
    ET.SubElement(envs, "Envelopes")
    scroller = ET.SubElement(clip, "ScrollerTimePreserver")
    _val_sub(scroller, "LeftTime", "0")
    _val_sub(scroller, "RightTime", "4")
    tsel = ET.SubElement(clip, "TimeSelection")
    _val_sub(tsel, "AnchorTime", "0")
    _val_sub(tsel, "OtherTime", "0")
    _val_sub(clip, "Legato", "false")
    _val_sub(clip, "Ram", "false")
    groove = ET.SubElement(clip, "GrooveSettings")
    _val_sub(groove, "GrooveId", "-1")
    _val_sub(clip, "Disabled", "false")
    _val_sub(clip, "VelocityAmount", "0")
    follow = ET.SubElement(clip, "FollowAction")
    _val_sub(follow, "FollowTime", "4")
    _val_sub(follow, "IsLinked", "true")
    _val_sub(follow, "LoopIterations", "1")
    _val_sub(follow, "FollowActionA", "4")
    _val_sub(follow, "FollowActionB", "0")
    _val_sub(follow, "FollowChanceA", "100")
    _val_sub(follow, "FollowChanceB", "0")
    _val_sub(follow, "JumpIndexA", "1")
    _val_sub(follow, "JumpIndexB", "1")
    _val_sub(follow, "FollowActionEnabled", "false")
    grid = ET.SubElement(clip, "Grid")
    _val_sub(grid, "FixedNumerator", "1")
    _val_sub(grid, "FixedDenominator", "16")
    _val_sub(grid, "GridIntervalPixel", "20")
    _val_sub(grid, "Ntoles", "2")
    _val_sub(grid, "SnapToGrid", "true")
    _val_sub(grid, "Fixed", "false")
    _val_sub(clip, "FreezeStart", "0")
    _val_sub(clip, "FreezeEnd", "0")
    _val_sub(clip, "IsWarped", "true")
    _val_sub(clip, "TakeId", "1")
    sref = ET.SubElement(clip, "SampleRef")
    fref = ET.SubElement(sref, "FileRef")
    _val_sub(fref, "RelativePathType", "0")
    _val_sub(fref, "RelativePath", "")
    _val_sub(fref, "Path", "")
    _val_sub(fref, "Type", "1")
    _val_sub(fref, "LivePackName", "")
    _val_sub(fref, "LivePackId", "")
    _val_sub(fref, "OriginalFileSize", "0")
    _val_sub(fref, "OriginalCrc", "0")
    _val_sub(sref, "LastModDate", "0")
    ET.SubElement(sref, "SourceContext")
    _val_sub(sref, "SampleUsageHint", "0")
    _val_sub(sref, "DefaultDuration", "0")
    _val_sub(sref, "DefaultSampleRate", "44100")
    onsets = ET.SubElement(clip, "Onsets")
    ET.SubElement(onsets, "UserOnsets")
    _val_sub(onsets, "HasUserOnsets", "false")
    _val_sub(clip, "WarpMode", "0")
    _val_sub(clip, "Fade", "false")
    fades = ET.SubElement(clip, "Fades")
    _val_sub(fades, "FadeInLength", "0")
    _val_sub(fades, "FadeOutLength", "0")
    _val_sub(fades, "ClipFadesAreInitialized", "true")
    _val_sub(fades, "IsDefaultFadeIn", "true")
    _val_sub(fades, "IsDefaultFadeOut", "true")
    _val_sub(clip, "PitchCoarse", "0")
    _val_sub(clip, "PitchFine", "0")
    _val_sub(clip, "SampleVolume", "1")
    ET.SubElement(clip, "WarpMarkers")
    ET.SubElement(clip, "SavedWarpMarkersForStretched")
    _val_sub(clip, "MarkersGenerated", "false")
    _val_sub(clip, "IsSongTempoMaster", "false")
    return clip


def _find_first_clip(root: ET.Element, tag: str) -> ET.Element | None:
    def _clean_clip(clip: ET.Element) -> ET.Element:
        cloned = copy.deepcopy(clip)
        envs = cloned.find("Envelopes/Envelopes")
        if envs is not None:
            envs.clear()
        return cloned

    tracks = root.find("LiveSet/Tracks")
    if tracks is not None:
        for seq in tracks.iter("MainSequencer"):
            for elem in seq.iter(tag):
                return _clean_clip(elem)
        for elem in tracks.iter(tag):
            return _clean_clip(elem)
    return None


def _reset_envelope_to_sentinel(
    env: ET.Element,
    *,
    fallback_value: str | None,
    event_tag: str,
) -> None:
    """Prune an AutomationEnvelope down to a single `-63072000` sentinel event."""
    events = env.find("Automation/Events")
    if events is None:
        return
    sentinel = None
    for ev in list(events):
        if sentinel is None and ev.get("Time") == "-63072000":
            sentinel = ev
    events.clear()
    if sentinel is None:
        sentinel = ET.Element(event_tag, {"Id": "0", "Time": "-63072000", "Value": fallback_value or "0"})
    elif fallback_value is not None:
        sentinel.set("Value", fallback_value)
    events.append(sentinel)


def _detect_send_enabled_tag(root: ET.Element, is_live_12: bool) -> str:
    holder = root.find(".//TrackSendHolder")
    if holder is not None:
        if holder.find("EnabledByUser") is not None:
            return "EnabledByUser"
        if holder.find("Active") is not None:
            return "Active"
    return "EnabledByUser" if is_live_12 else "Active"


class AlsTemplateLibrary:
    """Parsed Ableton Live `.als` template yielding immutable cloned structural snippets."""

    def __init__(
        self,
        *,
        base_set: ET.Element,
        is_live_12: bool,
        master_tag: str,
        main_out_target: str,
        send_enabled_tag: str,
        snippets: dict[str, ET.Element | None],
        source_path: Path | None = None,
    ) -> None:
        self._base_set = base_set
        self.is_live_12 = is_live_12
        self.master_tag = master_tag
        self.main_out_target = main_out_target
        self.send_enabled_tag = send_enabled_tag
        self._snippets = snippets
        self.source_path = source_path

    @property
    def available_snippets(self) -> frozenset[str]:
        return frozenset(k for k, v in self._snippets.items() if v is not None)

    def has_snippet(self, key: str) -> bool:
        return self._snippets.get(key) is not None

    def clone_base_set(self) -> ET.Element:
        """Return a deep copy of the cleaned `<Ableton>` root element."""
        return copy.deepcopy(self._base_set)

    def clone_snippet(self, key: str, allocator: PointeeAllocator | None = None) -> ET.Element:
        """Return a deep copy of snippet `key`, optionally renumbering pointees via `allocator`."""
        snippet = self._snippets.get(key)
        if snippet is None:
            self.require_snippets((key,))
            raise AssertionError("unreachable")
        cloned = copy.deepcopy(snippet)
        if allocator is not None:
            allocator.renumber_subtree(cloned)
        return cloned

    def require_snippets(self, keys: set[str] | frozenset[str] | tuple[str, ...]) -> None:
        """Raise `TemplateError` if any snippet in `keys` is absent from this template."""
        missing = sorted(k for k in keys if self._snippets.get(k) is None)
        if missing:
            loc = f" ({self.source_path})" if self.source_path is not None else ""
            raise TemplateError(
                f"Ableton template{loc} is missing required snippet(s): {', '.join(missing)}. "
                "Provide a template `.als` containing those elements (for example, Live's DefaultLiveSet.als "
                "or a template saved with an Audio track, MIDI track, Return track, and needed plugins/devices)."
            )

    @classmethod
    def from_als_path(cls, als_path: str | Path) -> AlsTemplateLibrary:
        """Load and validate an Ableton `.als` (gzip-compressed XML) template file."""
        path = Path(als_path)
        if not path.is_file():
            raise TemplateError(f"Ableton template file not found: {path}")
        try:
            raw = path.read_bytes()
        except OSError as exc:
            raise TemplateError(f"Unable to read Ableton template {path}: {exc}") from exc
        return cls.from_als_bytes(raw, source_path=path)

    @classmethod
    def from_als_bytes(cls, data: bytes, *, source_path: Path | None = None) -> AlsTemplateLibrary:
        """Load from gzip-compressed `.als` bytes (or uncompressed XML bytes)."""
        if data[:2] == b"\x1f\x8b":
            try:
                xml_bytes = gzip.decompress(data)
            except (OSError, EOFError, zlib.error) as exc:
                loc = f" ({source_path})" if source_path is not None else ""
                raise TemplateError(f"Corrupt gzip data in Ableton template{loc}: {exc}") from exc
        else:
            stripped = data.lstrip()
            if stripped.startswith(b"<"):
                xml_bytes = data
            else:
                loc = f" ({source_path})" if source_path is not None else ""
                raise TemplateError(
                    f"Invalid Ableton template{loc}: expected gzip-compressed .als or XML content."
                )
        return cls.from_xml_bytes(xml_bytes, source_path=source_path)

    @classmethod
    def from_xml_bytes(
        cls, xml_bytes: bytes | str, *, source_path: Path | None = None
    ) -> AlsTemplateLibrary:
        """Parse uncompressed `.als` XML bytes into an `AlsTemplateLibrary`."""
        loc = f" ({source_path})" if source_path is not None else ""
        try:
            root = ET.fromstring(xml_bytes)
        except ET.ParseError as exc:
            raise TemplateError(f"Malformed XML in Ableton template{loc}: {exc}") from exc

        if root.tag != "Ableton":
            raise TemplateError(
                f"Invalid Ableton template{loc}: expected root <Ableton>, found <{root.tag}>."
            )
        live_set = root.find("LiveSet")
        if live_set is None:
            raise TemplateError(f"Invalid Ableton template{loc}: missing <LiveSet> element.")

        main_track = live_set.find("MainTrack")
        master_track = live_set.find("MasterTrack")
        if main_track is not None and master_track is not None:
            raise TemplateError(
                f"Invalid Ableton template{loc}: ambiguous master track (both <MainTrack> and <MasterTrack> present)."
            )
        if main_track is not None:
            is_live_12 = True
            master_tag = "MainTrack"
            main_out_target = "AudioOut/Main"
        elif master_track is not None:
            is_live_12 = False
            master_tag = "MasterTrack"
            main_out_target = "AudioOut/Master"
        else:
            raise TemplateError(
                f"Invalid Ableton template{loc}: missing <MainTrack> (Live 12) or <MasterTrack> (Live 11)."
            )

        tracks_elem = live_set.find("Tracks")
        if tracks_elem is None:
            raise TemplateError(f"Invalid Ableton template{loc}: missing <LiveSet><Tracks>.")

        midi_raw = tracks_elem.find("MidiTrack")
        audio_raw = tracks_elem.find("AudioTrack")
        if midi_raw is None or audio_raw is None:
            missing_tracks = [
                tag for tag, node in (("MidiTrack", midi_raw), ("AudioTrack", audio_raw)) if node is None
            ]
            raise TemplateError(
                f"Ableton template{loc} must contain at least one MidiTrack and one AudioTrack "
                f"(missing: {', '.join(missing_tracks)})."
            )

        return_raw = tracks_elem.find("ReturnTrack")
        send_holder_raw = root.find(".//TrackSendHolder")
        send_enabled_tag = _detect_send_enabled_tag(root, is_live_12)

        midi_clip_raw = _find_first_clip(root, "MidiClip")
        if midi_clip_raw is None:
            midi_clip_raw = _synthesize_minimal_midi_clip(is_live_12)
        audio_clip_raw = _find_first_clip(root, "AudioClip")
        if audio_clip_raw is None:
            audio_clip_raw = _synthesize_minimal_audio_clip()

        plugin_dev_raw = _find_first_vst3_plugin_device(root)
        eq8_raw = _find_first_device(root, "Eq8")
        comp2_raw = _find_first_device(root, "Compressor2")
        reverb_raw = _find_first_device(root, "Reverb")
        delay_raw = _find_first_device(root, "Delay")

        base_set = copy.deepcopy(root)
        base_ls = base_set.find("LiveSet")
        if base_ls is not None:
            for rel_path in _CLEAR_CHILDREN_UNDER:
                node = base_ls.find(rel_path)
                if node is not None:
                    node.clear()
            base_master = base_ls.find(master_tag)
            if base_master is not None:
                devices = base_master.find("DeviceChain/DeviceChain/Devices")
                if devices is not None:
                    devices.clear()
                envelopes = base_master.find("AutomationEnvelopes/Envelopes")
                if envelopes is not None:
                    # Keep Tempo and TimeSignature automation envelopes if present on Master/MainTrack,
                    # reset to initial single sentinel event matching Manual.
                    kept: list[ET.Element] = []
                    tempo_tid = base_master.find("DeviceChain/Mixer/Tempo/AutomationTarget")
                    tempo_manual = base_master.find("DeviceChain/Mixer/Tempo/Manual")
                    ts_tid = base_master.find("DeviceChain/Mixer/TimeSignature/AutomationTarget")
                    ts_manual = base_master.find("DeviceChain/Mixer/TimeSignature/Manual")
                    tempo_id = tempo_tid.get("Id") if tempo_tid is not None else None
                    ts_id = ts_tid.get("Id") if ts_tid is not None else None
                    for env in list(envelopes):
                        pid = env.find("EnvelopeTarget/PointeeId")
                        pid_val = pid.get("Value") if pid is not None else None
                        if pid_val is not None and pid_val == tempo_id:
                            _reset_envelope_to_sentinel(
                                env,
                                fallback_value=tempo_manual.get("Value") if tempo_manual is not None else None,
                                event_tag="FloatEvent",
                            )
                            kept.append(env)
                        elif pid_val is not None and pid_val == ts_id:
                            _reset_envelope_to_sentinel(
                                env,
                                fallback_value=ts_manual.get("Value") if ts_manual is not None else None,
                                event_tag="EnumEvent",
                            )
                            kept.append(env)
                    envelopes.clear()
                    for idx, env in enumerate(kept):
                        env.set("Id", str(idx))
                        envelopes.append(env)
            PointeeAllocator(base_ls)

        snippets: dict[str, ET.Element | None] = {
            "midi_track": _strip_track_clips_and_devices(midi_raw, main_out_target),
            "audio_track": _strip_track_clips_and_devices(audio_raw, main_out_target),
            "return_track": (
                _strip_track_clips_and_devices(return_raw, main_out_target)
                if return_raw is not None
                else None
            ),
            "track_send_holder": copy.deepcopy(send_holder_raw) if send_holder_raw is not None else None,
            "midi_clip": midi_clip_raw,
            "audio_clip": audio_clip_raw,
            "plugin_device": plugin_dev_raw,
            "eq8": eq8_raw,
            "compressor2": comp2_raw,
            "reverb": reverb_raw,
            "delay": delay_raw,
        }

        return cls(
            base_set=base_set,
            is_live_12=is_live_12,
            master_tag=master_tag,
            main_out_target=main_out_target,
            send_enabled_tag=send_enabled_tag,
            snippets=snippets,
            source_path=source_path,
        )
