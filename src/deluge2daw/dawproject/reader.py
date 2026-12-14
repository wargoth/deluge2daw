"""Lightweight stdlib reader and round-trip verifier for `.dawproject` archives (WS3.5)."""

from __future__ import annotations

from dataclasses import dataclass, field
import io
from pathlib import Path
import xml.etree.ElementTree as ET
import zipfile

from deluge2daw.semantics.ir_plan import (
    AudioClipPlan,
    DevicePlan,
    EnvelopePlan,
    KitDrumPlan,
    MpePointPlan,
    NoteClipPlan,
    NotePlan,
    SongPlan,
    TrackPlan,
)
from deluge2daw.semantics.policy import compute_drum_hit_warp_end_sec


@dataclass(frozen=True)
class ReadPoint:
    """Single automation or MPE point read from `<RealPoint>`."""

    time: float
    value: float
    interpolation: str = "hold"


@dataclass(frozen=True)
class ReadPointsEnvelope:
    """Automation or expression `<Points>` timeline read from a `<Clip>` or `<Note>`."""

    expression: str = ""
    parameter: str = ""
    unit: str = ""
    channel: int | None = None
    controller: int | None = None
    points: tuple[ReadPoint, ...] = ()


@dataclass(frozen=True)
class ReadNote:
    """Note event and nested MPE points read from `<Note>`."""

    time: float
    duration: float
    channel: int
    key: int
    vel: float
    rel: float
    pitch_bend_points: tuple[ReadPoint, ...] = ()
    timbre_points: tuple[ReadPoint, ...] = ()
    pressure_points: tuple[ReadPoint, ...] = ()


@dataclass(frozen=True)
class ReadAudioWarp:
    """Single `<Warp>` point read from `<Warps>`."""

    time: float
    content_time: float


@dataclass(frozen=True)
class ReadAudioContent:
    """Audio clip content read from `<Warps><Audio><File/></Audio><Warp/></Warps>`."""

    file_path: str
    external: bool
    channels: int
    sample_rate: int
    duration: float
    algorithm: str = ""
    warps: tuple[ReadAudioWarp, ...] = ()


@dataclass(frozen=True)
class ReadClip:
    """Clip read from a Session `<ClipSlot>` or Arrangement `<Clips>`."""

    name: str
    color: str
    time: float
    duration: float
    content_time_unit: str
    play_start: float
    loop_start: float
    loop_end: float
    enable: bool
    play_stop: float | None = None
    fade_time_unit: str = ""
    fade_in_time: float = 0.0
    notes: tuple[ReadNote, ...] = ()
    envelopes: tuple[ReadPointsEnvelope, ...] = ()
    audio: ReadAudioContent | None = None
    clips: tuple[ReadClip, ...] = ()


@dataclass(frozen=True)
class ReadClipSlot:
    """Session View `<ClipSlot>` read from a `<Scene>`."""

    track_id: str
    has_stop: bool
    clip: ReadClip | None = None
    time_unit: str = ""


@dataclass(frozen=True)
class ReadScene:
    """Session View `<Scene>` read from `<Scenes>`."""

    id: str
    name: str
    color: str
    slots: tuple[ReadClipSlot, ...] = ()


@dataclass(frozen=True)
class ReadEqBand:
    """Single `<Band>` read from `<Equalizer>`."""

    band_type: str
    order: int
    freq_id: str
    freq_hz: float
    gain_id: str
    gain_db: float
    q_id: str
    q: float
    enabled: bool


@dataclass(frozen=True)
class ReadPluginParameter:
    """Parameter declaration read from `<Device><Parameters>`."""

    id: str
    parameter_id: int | None
    name: str
    tag: str
    unit: str
    value: float | None
    min_value: float | None
    max_value: float | None


@dataclass(frozen=True)
class ReadDevice:
    """Device (`<Vst3Plugin>`, `<Equalizer>`, `<Compressor>`, etc.) read from `<Channel><Devices>`."""

    id: str
    device_tag: str
    device_name: str
    device_role: str
    enabled: bool
    bands: tuple[ReadEqBand, ...] = ()
    input_gain_db: float = 0.0
    output_gain_db: float = 0.0
    attack_sec: float = 0.0
    auto_makeup: bool = False
    ratio: float = 1.0
    release_sec: float = 0.0
    threshold_db: float = 0.0
    threshold_id: str = ""
    name: str = ""
    device_id: str = ""
    device_vendor: str = ""
    plugin_version: str = ""
    state_path: str = ""
    state_external: bool = False
    parameters: tuple[ReadPluginParameter, ...] = ()


@dataclass(frozen=True)
class ReadSend:
    """Single `<Send>` read from `<Channel><Sends>`."""

    id: str
    destination: str
    send_type: str
    enabled: bool
    pan_01: float
    volume_id: str
    volume_linear: float


@dataclass(frozen=True)
class ReadTrack:
    """Track and mixer channel summary read from `<Structure>`."""

    id: str
    name: str
    color: str
    content_type: str
    loaded: bool
    channel_id: str
    role: str
    audio_channels: int
    destination: str
    solo: bool
    muted: bool
    pan_01: float
    pan_norm: float
    volume_linear: float
    child_tracks: tuple[ReadTrack, ...] = ()
    devices: tuple[ReadDevice, ...] = ()
    sends: tuple[ReadSend, ...] = ()
    volume_id: str = ""
    pan_id: str = ""
    mute_id: str = ""


@dataclass(frozen=True)
class ReadMarker:
    """Arrangement `<Marker>` read from `<Markers>`."""

    time: float
    name: str
    color: str
    comment: str = ""


@dataclass(frozen=True)
class ReadDawProject:
    """Top-level summary structure parsed from a `.dawproject` archive or `project.xml`."""

    version: str
    application_name: str
    application_version: str
    title: str
    comment: str
    bpm: float
    time_sig_numerator: int
    time_sig_denominator: int
    master_track: ReadTrack | None
    tracks: tuple[ReadTrack, ...]
    scenes: tuple[ReadScene, ...]
    arrangement_clips_by_track: dict[str, tuple[ReadClip, ...]]
    arrangement_clips: tuple[tuple[str, ReadClip], ...]
    markers: tuple[ReadMarker, ...]
    archive_entries: tuple[str, ...] = ()
    arrangement_envelopes_by_track: dict[str, tuple[ReadPointsEnvelope, ...]] = field(
        default_factory=dict
    )
    return_tracks: tuple[ReadTrack, ...] = ()

    @property
    def effect_tracks(self) -> tuple[ReadTrack, ...]:
        return self.return_tracks


def _parse_bool(val: str | None, default: bool = False) -> bool:
    if val is None:
        return default
    return val.strip().lower() in ("true", "1")


def _parse_points_element(pts_el: ET.Element) -> ReadPointsEnvelope:
    target_el = pts_el.find("Target")
    expr = target_el.attrib.get("expression", "") if target_el is not None else ""
    param = target_el.attrib.get("parameter", "") if target_el is not None else ""
    ch_str = target_el.attrib.get("channel") if target_el is not None else None
    cc_str = target_el.attrib.get("controller") if target_el is not None else None

    pts: list[ReadPoint] = []
    for rp in pts_el.findall("RealPoint"):
        pts.append(
            ReadPoint(
                time=float(rp.attrib.get("time", "0")),
                value=float(rp.attrib.get("value", "0")),
                interpolation=rp.attrib.get("interpolation", "hold"),
            )
        )
    return ReadPointsEnvelope(
        expression=expr,
        parameter=param,
        unit=pts_el.attrib.get("unit", ""),
        channel=int(ch_str) if ch_str is not None else None,
        controller=int(cc_str) if cc_str is not None else None,
        points=tuple(pts),
    )


def _parse_note_element(note_el: ET.Element) -> ReadNote:
    pb_pts: tuple[ReadPoint, ...] = ()
    timbre_pts: tuple[ReadPoint, ...] = ()
    pressure_pts: tuple[ReadPoint, ...] = ()

    points_Els: list[ET.Element] = list(note_el.findall("Points"))
    lanes_el = note_el.find("Lanes")
    if lanes_el is not None:
        points_Els.extend(lanes_el.findall("Points"))

    for pe in points_Els:
        env = _parse_points_element(pe)
        if env.expression == "pitchBend":
            pb_pts = env.points
        elif env.expression == "timbre":
            timbre_pts = env.points
        elif env.expression == "pressure":
            pressure_pts = env.points

    return ReadNote(
        time=float(note_el.attrib["time"]),
        duration=float(note_el.attrib["duration"]),
        channel=int(note_el.attrib.get("channel", "0")),
        key=int(note_el.attrib["key"]),
        vel=float(note_el.attrib.get("vel", "0.5")),
        rel=float(note_el.attrib.get("rel", "0.5")),
        pitch_bend_points=pb_pts,
        timbre_points=timbre_pts,
        pressure_points=pressure_pts,
    )


def _parse_audio_element(
    audio_el: ET.Element,
    warps: tuple[ReadAudioWarp, ...] = (),
) -> ReadAudioContent:
    file_el = audio_el.find("File")
    file_path = file_el.attrib.get("path", "") if file_el is not None else ""
    external = (
        _parse_bool(file_el.attrib.get("external"), default=False)
        if file_el is not None
        else False
    )
    return ReadAudioContent(
        file_path=file_path,
        external=external,
        channels=int(audio_el.attrib.get("channels", "2")),
        sample_rate=int(audio_el.attrib.get("sampleRate", "44100")),
        duration=float(audio_el.attrib.get("duration", "0")),
        algorithm=audio_el.attrib.get("algorithm", ""),
        warps=warps,
    )


def _parse_warps_element(warps_el: ET.Element) -> ReadAudioContent | None:
    audio_el = warps_el.find("Audio")
    if audio_el is None:
        return None
    warps = tuple(
        ReadAudioWarp(
            time=float(w.attrib["time"]),
            content_time=float(w.attrib["contentTime"]),
        )
        for w in warps_el.findall("Warp")
    )
    return _parse_audio_element(audio_el, warps=warps)


def _parse_clip_element(clip_el: ET.Element) -> ReadClip:
    notes_el = clip_el.find("Notes")
    warps_el = clip_el.find("Warps")
    audio_el = clip_el.find("Audio")
    clips_el = clip_el.find("Clips")
    point_els: list[ET.Element] = list(clip_el.findall("Points"))

    lanes_el = clip_el.find("Lanes")
    if lanes_el is not None:
        if notes_el is None:
            notes_el = lanes_el.find("Notes")
        if warps_el is None:
            warps_el = lanes_el.find("Warps")
        if audio_el is None:
            audio_el = lanes_el.find("Audio")
        if clips_el is None:
            clips_el = lanes_el.find("Clips")
        point_els.extend(lanes_el.findall("Points"))

    notes: list[ReadNote] = []
    if notes_el is not None:
        for ne in notes_el.findall("Note"):
            notes.append(_parse_note_element(ne))

    nested_clips: list[ReadClip] = []
    if clips_el is not None:
        for ce in clips_el.findall("Clip"):
            nested_clips.append(_parse_clip_element(ce))

    envelopes = tuple(_parse_points_element(pe) for pe in point_els)
    if warps_el is not None:
        audio_content = _parse_warps_element(warps_el)
    elif audio_el is not None:
        audio_content = _parse_audio_element(audio_el, warps=())
    else:
        audio_content = None

    dur_str = clip_el.attrib.get("duration", "0")
    loop_end_str = clip_el.attrib.get("loopEnd", dur_str)
    play_stop_str = clip_el.attrib.get("playStop")
    return ReadClip(
        name=clip_el.attrib.get("name", ""),
        color=clip_el.attrib.get("color", ""),
        time=float(clip_el.attrib.get("time", "0")),
        duration=float(dur_str),
        content_time_unit=clip_el.attrib.get("contentTimeUnit", "beats"),
        play_start=float(clip_el.attrib.get("playStart", "0")),
        loop_start=float(clip_el.attrib.get("loopStart", "0")),
        loop_end=float(loop_end_str),
        enable=_parse_bool(clip_el.attrib.get("enable"), default=True),
        play_stop=float(play_stop_str) if play_stop_str is not None else None,
        fade_time_unit=clip_el.attrib.get("fadeTimeUnit", ""),
        fade_in_time=float(clip_el.attrib.get("fadeInTime", "0")),
        notes=tuple(notes),
        envelopes=envelopes,
        audio=audio_content,
        clips=tuple(nested_clips),
    )


def _parse_device_element(dev_el: ET.Element) -> ReadDevice:
    en_el = dev_el.find("Enabled")
    enabled = _parse_bool(en_el.attrib.get("value"), default=True) if en_el is not None else True
    ig_el = dev_el.find("InputGain")
    og_el = dev_el.find("OutputGain")
    in_gain = float(ig_el.attrib.get("value", "0")) if ig_el is not None else 0.0
    out_gain = float(og_el.attrib.get("value", "0")) if og_el is not None else 0.0

    bands: list[ReadEqBand] = []
    if dev_el.tag == "Equalizer":
        for b_el in dev_el.findall("Band"):
            f_el = b_el.find("Freq")
            g_el = b_el.find("Gain")
            q_el = b_el.find("Q")
            be_el = b_el.find("Enabled")
            bands.append(
                ReadEqBand(
                    band_type=b_el.attrib.get("type", ""),
                    order=int(b_el.attrib.get("order", "2")),
                    freq_id=f_el.attrib.get("id", "") if f_el is not None else "",
                    freq_hz=float(f_el.attrib.get("value", "1000")) if f_el is not None else 1000.0,
                    gain_id=g_el.attrib.get("id", "") if g_el is not None else "",
                    gain_db=float(g_el.attrib.get("value", "0")) if g_el is not None else 0.0,
                    q_id=q_el.attrib.get("id", "") if q_el is not None else "",
                    q=float(q_el.attrib.get("value", "0.707")) if q_el is not None else 0.707,
                    enabled=_parse_bool(be_el.attrib.get("value"), default=True)
                    if be_el is not None
                    else True,
                )
            )

    att_el = dev_el.find("Attack")
    am_el = dev_el.find("AutoMakeup")
    rat_el = dev_el.find("Ratio")
    rel_el = dev_el.find("Release")
    thr_el = dev_el.find("Threshold")
    state_el = dev_el.find("State")

    params_list: list[ReadPluginParameter] = []
    params_el = dev_el.find("Parameters")
    if params_el is not None:
        for p_el in list(params_el):
            pid_attr = p_el.attrib.get("parameterID")
            val_attr = p_el.attrib.get("value")
            min_attr = p_el.attrib.get("min")
            max_attr = p_el.attrib.get("max")
            try:
                parsed_val = float(val_attr) if val_attr is not None else None
            except ValueError:
                parsed_val = None
            try:
                parsed_min = float(min_attr) if min_attr is not None else None
            except ValueError:
                parsed_min = None
            try:
                parsed_max = float(max_attr) if max_attr is not None else None
            except ValueError:
                parsed_max = None
            params_list.append(
                ReadPluginParameter(
                    id=p_el.attrib.get("id", ""),
                    parameter_id=int(pid_attr) if pid_attr is not None else None,
                    name=p_el.attrib.get("name", ""),
                    tag=p_el.tag,
                    unit=p_el.attrib.get("unit", ""),
                    value=parsed_val,
                    min_value=parsed_min,
                    max_value=parsed_max,
                )
            )

    return ReadDevice(
        id=dev_el.attrib.get("id", ""),
        device_tag=dev_el.tag,
        device_name=dev_el.attrib.get("deviceName", ""),
        device_role=dev_el.attrib.get("deviceRole", ""),
        enabled=enabled,
        bands=tuple(bands),
        input_gain_db=in_gain,
        output_gain_db=out_gain,
        attack_sec=float(att_el.attrib.get("value", "0")) if att_el is not None else 0.0,
        auto_makeup=_parse_bool(am_el.attrib.get("value"), default=False)
        if am_el is not None
        else False,
        ratio=float(rat_el.attrib.get("value", "1")) if rat_el is not None else 1.0,
        release_sec=float(rel_el.attrib.get("value", "0")) if rel_el is not None else 0.0,
        threshold_db=float(thr_el.attrib.get("value", "0")) if thr_el is not None else 0.0,
        threshold_id=thr_el.attrib.get("id", "") if thr_el is not None else "",
        name=dev_el.attrib.get("name", ""),
        device_id=dev_el.attrib.get("deviceID", ""),
        device_vendor=dev_el.attrib.get("deviceVendor", ""),
        plugin_version=dev_el.attrib.get("pluginVersion", ""),
        state_path=state_el.attrib.get("path", "") if state_el is not None else "",
        state_external=(
            _parse_bool(state_el.attrib.get("external"), default=False)
            if state_el is not None
            else False
        ),
        parameters=tuple(params_list),
    )


def _parse_send_element(send_el: ET.Element) -> ReadSend:
    en_el = send_el.find("Enable")
    pan_el = send_el.find("Pan")
    vol_el = send_el.find("Volume")
    return ReadSend(
        id=send_el.attrib.get("id", ""),
        destination=send_el.attrib.get("destination", ""),
        send_type=send_el.attrib.get("type", "post"),
        enabled=_parse_bool(en_el.attrib.get("value"), default=True) if en_el is not None else True,
        pan_01=float(pan_el.attrib.get("value", "0.5")) if pan_el is not None else 0.5,
        volume_id=vol_el.attrib.get("id", "") if vol_el is not None else "",
        volume_linear=float(vol_el.attrib.get("value", "0")) if vol_el is not None else 0.0,
    )


def _parse_track_element(trk_el: ET.Element) -> ReadTrack:
    ch_el = trk_el.find("Channel")
    ch_id = ch_el.attrib.get("id", "") if ch_el is not None else ""
    role = ch_el.attrib.get("role", "regular") if ch_el is not None else "regular"
    audio_ch = int(ch_el.attrib.get("audioChannels", "2")) if ch_el is not None else 2
    dest = ch_el.attrib.get("destination", "") if ch_el is not None else ""
    solo = _parse_bool(ch_el.attrib.get("solo"), default=False) if ch_el is not None else False

    mute_el = ch_el.find("Mute") if ch_el is not None else None
    pan_el = ch_el.find("Pan") if ch_el is not None else None
    vol_el = ch_el.find("Volume") if ch_el is not None else None
    devs_el = ch_el.find("Devices") if ch_el is not None else None
    sends_el = ch_el.find("Sends") if ch_el is not None else None

    muted = _parse_bool(mute_el.attrib.get("value"), default=False) if mute_el is not None else False
    pan_01 = float(pan_el.attrib.get("value", "0.5")) if pan_el is not None else 0.5
    pan_norm = pan_01 * 2.0 - 1.0
    vol_lin = float(vol_el.attrib.get("value", "1.0")) if vol_el is not None else 1.0
    children = tuple(_parse_track_element(child_el) for child_el in trk_el.findall("Track"))
    devices = (
        tuple(_parse_device_element(de) for de in list(devs_el))
        if devs_el is not None
        else ()
    )
    sends = (
        tuple(_parse_send_element(se) for se in sends_el.findall("Send"))
        if sends_el is not None
        else ()
    )

    return ReadTrack(
        id=trk_el.attrib.get("id", ""),
        name=trk_el.attrib.get("name", ""),
        color=trk_el.attrib.get("color", ""),
        content_type=trk_el.attrib.get("contentType", ""),
        loaded=_parse_bool(trk_el.attrib.get("loaded"), default=True),
        channel_id=ch_id,
        role=role,
        audio_channels=audio_ch,
        destination=dest,
        solo=solo,
        muted=muted,
        pan_01=pan_01,
        pan_norm=pan_norm,
        volume_linear=vol_lin,
        child_tracks=children,
        devices=devices,
        sends=sends,
        volume_id=vol_el.attrib.get("id", "") if vol_el is not None else "",
        pan_id=pan_el.attrib.get("id", "") if pan_el is not None else "",
        mute_id=mute_el.attrib.get("id", "") if mute_el is not None else "",
    )


def read_metadata_xml(xml_source: str | bytes | ET.Element) -> tuple[str, str]:
    """Parse `metadata.xml` and return `(title, comment)`."""
    if isinstance(xml_source, ET.Element):
        root = xml_source
    elif isinstance(xml_source, bytes):
        root = ET.fromstring(xml_source.decode("utf-8"))
    else:
        root = ET.fromstring(xml_source)

    title_el = root.find("Title")
    comment_el = root.find("Comment")
    return (
        (title_el.text or "") if title_el is not None else "",
        (comment_el.text or "") if comment_el is not None else "",
    )


def read_project_xml(
    xml_source: str | bytes | ET.Element,
    *,
    title: str = "",
    comment: str = "",
    archive_entries: tuple[str, ...] = (),
) -> ReadDawProject:
    """Parse `project.xml` into a `ReadDawProject` summary structure."""
    if isinstance(xml_source, ET.Element):
        root = xml_source
    elif isinstance(xml_source, bytes):
        root = ET.fromstring(xml_source.decode("utf-8"))
    else:
        root = ET.fromstring(xml_source)

    version = root.attrib.get("version", "")
    app_el = root.find("Application")
    app_name = app_el.attrib.get("name", "") if app_el is not None else ""
    app_ver = app_el.attrib.get("version", "") if app_el is not None else ""

    transport_el = root.find("Transport")
    tempo_el = transport_el.find("Tempo") if transport_el is not None else None
    ts_el = transport_el.find("TimeSignature") if transport_el is not None else None
    bpm = float(tempo_el.attrib.get("value", "120.0")) if tempo_el is not None else 120.0
    ts_num = int(ts_el.attrib.get("numerator", "4")) if ts_el is not None else 4
    ts_den = int(ts_el.attrib.get("denominator", "4")) if ts_el is not None else 4

    master_track: ReadTrack | None = None
    regular_tracks: list[ReadTrack] = []
    return_tracks: list[ReadTrack] = []
    structure_el = root.find("Structure")
    if structure_el is not None:
        for trk_el in structure_el.findall("Track"):
            parsed_trk = _parse_track_element(trk_el)
            if parsed_trk.role == "master" or parsed_trk.id == "master":
                master_track = parsed_trk
            elif parsed_trk.role == "effect":
                return_tracks.append(parsed_trk)
            else:
                regular_tracks.append(parsed_trk)

    arr_by_track: dict[str, list[ReadClip]] = {t.id: [] for t in regular_tracks}
    for t in regular_tracks:
        for ct in t.child_tracks:
            arr_by_track.setdefault(ct.id, [])
    for rt in return_tracks:
        arr_by_track.setdefault(rt.id, [])
    arr_envs_by_track: dict[str, list[ReadPointsEnvelope]] = {}
    flat_arr_clips: list[tuple[str, ReadClip]] = []
    markers: list[ReadMarker] = []

    arr_el = root.find("Arrangement")
    if arr_el is not None:
        arr_lanes_el = arr_el.find("Lanes")
        if arr_lanes_el is not None:
            for trk_lane_el in arr_lanes_el.findall("Lanes"):
                trk_ref = trk_lane_el.attrib.get("track", "")
                for pe in trk_lane_el.findall("Points"):
                    arr_envs_by_track.setdefault(trk_ref, []).append(
                        _parse_points_element(pe)
                    )
                clips_el = trk_lane_el.find("Clips")
                if clips_el is None:
                    continue
                for clip_el in clips_el.findall("Clip"):
                    rc = _parse_clip_element(clip_el)
                    arr_by_track.setdefault(trk_ref, []).append(rc)
                    flat_arr_clips.append((trk_ref, rc))

        markers_el = arr_el.find("Markers")
        if markers_el is not None:
            for m_el in markers_el.findall("Marker"):
                markers.append(
                    ReadMarker(
                        time=float(m_el.attrib.get("time", "0")),
                        name=m_el.attrib.get("name", ""),
                        color=m_el.attrib.get("color", ""),
                        comment=m_el.attrib.get("comment", ""),
                    )
                )

    scenes: list[ReadScene] = []
    scenes_el = root.find("Scenes")
    if scenes_el is not None:
        for sc_el in scenes_el.findall("Scene"):
            slots: list[ReadClipSlot] = []
            sc_lanes = sc_el.find("Lanes")
            slot_parents = sc_lanes.findall("ClipSlot") if sc_lanes is not None else sc_el.findall("ClipSlot")
            for slot_el in slot_parents:
                clip_child = slot_el.find("Clip")
                slots.append(
                    ReadClipSlot(
                        track_id=slot_el.attrib.get("track", ""),
                        has_stop=_parse_bool(slot_el.attrib.get("hasStop"), default=True),
                        clip=_parse_clip_element(clip_child) if clip_child is not None else None,
                        time_unit=slot_el.attrib.get("timeUnit", ""),
                    )
                )
            scenes.append(
                ReadScene(
                    id=sc_el.attrib.get("id", ""),
                    name=sc_el.attrib.get("name", ""),
                    color=sc_el.attrib.get("color", ""),
                    slots=tuple(slots),
                )
            )

    return ReadDawProject(
        version=version,
        application_name=app_name,
        application_version=app_ver,
        title=title,
        comment=comment,
        bpm=bpm,
        time_sig_numerator=ts_num,
        time_sig_denominator=ts_den,
        master_track=master_track,
        tracks=tuple(regular_tracks),
        scenes=tuple(scenes),
        arrangement_clips_by_track={k: tuple(v) for k, v in arr_by_track.items()},
        arrangement_clips=tuple(flat_arr_clips),
        markers=tuple(markers),
        archive_entries=archive_entries,
        arrangement_envelopes_by_track={k: tuple(v) for k, v in arr_envs_by_track.items()},
        return_tracks=tuple(return_tracks),
    )


def read_dawproject(source: str | Path | bytes | io.BytesIO) -> ReadDawProject:
    """Read a `.dawproject` ZIP archive from disk or memory into a `ReadDawProject`."""
    zf_target: str | Path | io.BytesIO
    if isinstance(source, bytes):
        zf_target = io.BytesIO(source)
    else:
        zf_target = source

    with zipfile.ZipFile(zf_target, mode="r") as zf:
        entries = tuple(zf.namelist())
        proj_bytes = zf.read("project.xml")
        title = ""
        comment = ""
        if "metadata.xml" in entries:
            title, comment = read_metadata_xml(zf.read("metadata.xml"))
    return read_project_xml(
        proj_bytes,
        title=title,
        comment=comment,
        archive_entries=entries,
    )


def _assert_mpe_points_equal(
    expected: tuple[MpePointPlan, ...],
    actual: tuple[ReadPoint, ...],
    *,
    beat_tol: float,
    val_tol: float = 1e-5,
) -> None:
    assert len(actual) == len(expected), f"MPE point count mismatch: {len(actual)} != {len(expected)}"
    for exp_pt, act_pt in zip(expected, actual):
        assert abs(act_pt.time - exp_pt.time_beats) <= beat_tol
        assert abs(act_pt.value - exp_pt.value) <= val_tol
        exp_interp = "linear" if exp_pt.is_interpolated else "hold"
        assert act_pt.interpolation == exp_interp


def _assert_notes_equal(
    expected: tuple[NotePlan, ...],
    actual: tuple[ReadNote, ...],
    *,
    beat_tol: float,
    vel_tol: float,
) -> None:
    assert len(actual) == len(expected), f"Note count mismatch: {len(actual)} != {len(expected)}"
    for exp_n, act_n in zip(expected, actual):
        assert act_n.key == exp_n.pitch
        assert act_n.channel == exp_n.channel
        assert abs(act_n.time - exp_n.start_beats) <= beat_tol
        assert abs(act_n.duration - exp_n.duration_beats) <= beat_tol
        assert abs(act_n.vel - exp_n.vel_norm) <= vel_tol
        assert abs(act_n.rel - exp_n.rel_norm) <= vel_tol
        _assert_mpe_points_equal(exp_n.pitch_bend_points, act_n.pitch_bend_points, beat_tol=beat_tol)
        _assert_mpe_points_equal(exp_n.timbre_points, act_n.timbre_points, beat_tol=beat_tol)
        _assert_mpe_points_equal(exp_n.pressure_points, act_n.pressure_points, beat_tol=beat_tol)


def _assert_envelopes_match(
    expected_envs: list[EnvelopePlan],
    actual_envs: tuple[ReadPointsEnvelope, ...],
    *,
    beat_tol: float,
    valid_vst3_param_ids: set[str] | None = None,
) -> None:
    assert len(actual_envs) == len(expected_envs), (
        f"Envelope count mismatch: {len(actual_envs)} != {len(expected_envs)}"
    )
    for exp_env, act_env in zip(expected_envs, actual_envs):
        if exp_env.target_kind == "cc1":
            assert act_env.expression == "channelController"
            assert act_env.controller == (
                exp_env.controller if exp_env.controller is not None else 1
            )
            assert act_env.unit == "normalized"
        elif exp_env.target_kind == "pitch_bend":
            assert act_env.expression == "pitchBend"
            assert act_env.unit == "semitones"
        elif exp_env.target_kind == "channel_pressure":
            assert act_env.expression == "channelPressure"
            assert act_env.unit == "normalized"
        elif exp_env.target_kind == "transpose" or (
            exp_env.target_kind == "param" and exp_env.param_name in ("pitch", "transpose")
        ):
            assert act_env.expression == "transpose"
            assert act_env.unit == "semitones"
        elif exp_env.target_kind == "vst3_param":
            assert act_env.parameter != ""
            assert act_env.unit == "normalized"
            if valid_vst3_param_ids is not None:
                assert act_env.parameter in valid_vst3_param_ids, (
                    f"VST3 envelope target {act_env.parameter!r} not in declared VST3 parameters {sorted(valid_vst3_param_ids)}"
                )
        elif exp_env.target_kind == "param":
            assert act_env.parameter != ""
            assert act_env.unit == exp_env.unit
        assert len(act_env.points) == len(exp_env.points)
        for ep, ap in zip(exp_env.points, act_env.points):
            assert abs(ap.time - ep.time_beats) <= beat_tol
            assert abs(ap.value - ep.value) <= 1e-4
            exp_interp = "linear" if ep.is_interpolated else "hold"
            assert ap.interpolation == exp_interp


def _assert_clip_matches_plan(
    plan_clip: NoteClipPlan | AudioClipPlan,
    read_clip: ReadClip,
    *,
    expected_time: float,
    expected_duration: float,
    expected_play_start: float,
    expected_loop_start: float,
    expected_loop_end: float,
    expected_enable: bool,
    beat_tol: float,
    vel_tol: float,
    valid_vst3_param_ids: set[str] | None = None,
    expect_param_envelopes: bool = True,
) -> None:
    assert read_clip.name == plan_clip.name
    assert abs(read_clip.time - expected_time) <= beat_tol
    assert abs(read_clip.duration - expected_duration) <= beat_tol
    assert abs(read_clip.play_start - expected_play_start) <= beat_tol
    assert abs(read_clip.loop_start - expected_loop_start) <= beat_tol
    assert abs(read_clip.loop_end - expected_loop_end) <= beat_tol
    assert read_clip.enable == expected_enable

    allowed_kinds = (
        ("cc1", "pitch_bend", "channel_pressure", "param", "transpose", "vst3_param")
        if expect_param_envelopes
        else ("cc1", "pitch_bend", "channel_pressure")
    )

    if isinstance(plan_clip, NoteClipPlan):
        _assert_notes_equal(plan_clip.notes, read_clip.notes, beat_tol=beat_tol, vel_tol=vel_tol)
        exp_clip_envs = [
            e
            for e in plan_clip.envelopes
            if e.points
            and not e.is_static_override
            and e.target_kind in allowed_kinds
        ]
        _assert_envelopes_match(
            exp_clip_envs,
            read_clip.envelopes,
            beat_tol=beat_tol,
            valid_vst3_param_ids=valid_vst3_param_ids,
        )
    elif isinstance(plan_clip, AudioClipPlan):
        if plan_clip.fade_in_sec > 0.0:
            assert read_clip.fade_time_unit == "seconds"
            assert abs(read_clip.fade_in_time - plan_clip.fade_in_sec) <= 1e-6
        else:
            assert read_clip.fade_time_unit == ""
            assert abs(read_clip.fade_in_time) <= 1e-9
        assert read_clip.audio is not None
        assert len(read_clip.audio.warps) == 2
        assert abs(read_clip.audio.warps[0].time - 0.0) <= beat_tol
        assert abs(read_clip.audio.warps[0].content_time - plan_clip.zone_start_sec) <= 1e-6
        assert abs(read_clip.audio.warps[1].time - plan_clip.length_beats) <= beat_tol
        assert abs(read_clip.audio.warps[1].content_time - plan_clip.zone_end_sec) <= 1e-6
        semi_shift = float(plan_clip.transpose) + float(plan_clip.cents) / 100.0
        exp_audio_envs = [
            e
            for e in plan_clip.envelopes
            if e.points
            and not e.is_static_override
            and e.target_kind in allowed_kinds
        ]
        has_active_transpose_env = any(
            e.target_kind == "transpose"
            or (e.target_kind == "param" and e.param_name in ("pitch", "transpose"))
            for e in exp_audio_envs
        )
        emit_static_transpose = abs(semi_shift) > 1e-9 and not has_active_transpose_env
        expected_count = len(exp_audio_envs) + (1 if emit_static_transpose else 0)
        assert len(read_clip.envelopes) == expected_count
        if emit_static_transpose:
            assert read_clip.envelopes[0].expression == "transpose"
            assert read_clip.envelopes[0].unit == "semitones"
            assert abs(read_clip.envelopes[0].points[0].value - semi_shift) <= 1e-5
            _assert_envelopes_match(
                exp_audio_envs,
                read_clip.envelopes[1:],
                beat_tol=beat_tol,
                valid_vst3_param_ids=valid_vst3_param_ids,
            )
        else:
            _assert_envelopes_match(
                exp_audio_envs,
                read_clip.envelopes,
                beat_tol=beat_tol,
                valid_vst3_param_ids=valid_vst3_param_ids,
            )


def _assert_kit_drum_container_matches_plan(
    drum: KitDrumPlan,
    expected_hits: tuple[NotePlan, ...],
    read_clip: ReadClip | None,
    *,
    bpm: float,
    expected_time: float,
    expected_duration: float,
    expected_play_start: float,
    expected_loop_start: float,
    expected_loop_end: float,
    expected_enable: bool,
    beat_tol: float,
) -> None:
    if not expected_hits:
        assert read_clip is None
        return

    assert read_clip is not None
    assert read_clip.content_time_unit == "beats"
    assert abs(read_clip.time - expected_time) <= beat_tol
    assert abs(read_clip.duration - expected_duration) <= beat_tol
    assert abs(read_clip.play_start - expected_play_start) <= beat_tol
    assert abs(read_clip.loop_start - expected_loop_start) <= beat_tol
    assert abs(read_clip.loop_end - expected_loop_end) <= beat_tol
    assert read_clip.enable == expected_enable
    assert len(read_clip.clips) == len(expected_hits)

    semi_shift = float(drum.transpose) + float(drum.cents) / 100.0
    for exp_hit, act_hit in zip(expected_hits, read_clip.clips):
        assert act_hit.content_time_unit == "beats"
        assert abs(act_hit.time - exp_hit.start_beats) <= beat_tol
        assert abs(act_hit.duration - exp_hit.duration_beats) <= beat_tol
        assert abs(act_hit.play_start - 0.0) <= 1e-6
        assert act_hit.play_stop is None
        assert act_hit.audio is not None
        assert act_hit.audio.algorithm == "stretch"
        assert len(act_hit.audio.warps) == 2
        expected_warp_end = compute_drum_hit_warp_end_sec(
            drum.zone_start_sec,
            drum.zone_end_sec,
            exp_hit.duration_beats,
            bpm,
            transpose=drum.transpose,
            cents=drum.cents,
        )
        assert abs(act_hit.audio.warps[0].time - 0.0) <= beat_tol
        assert abs(act_hit.audio.warps[0].content_time - drum.zone_start_sec) <= 1e-6
        assert abs(act_hit.audio.warps[1].time - exp_hit.duration_beats) <= beat_tol
        assert abs(act_hit.audio.warps[1].content_time - expected_warp_end) <= 1e-6
        if abs(semi_shift) > 1e-9:
            assert len(act_hit.envelopes) == 1
            assert act_hit.envelopes[0].expression == "transpose"
            assert act_hit.envelopes[0].unit == "semitones"
            assert abs(act_hit.envelopes[0].points[0].value - semi_shift) <= 1e-5
        else:
            assert len(act_hit.envelopes) == 0


def _get_expected_drum_hits(clip: NoteClipPlan) -> dict[int, tuple[NotePlan, ...]]:
    return clip.drum_audio_hits


def _assert_channel_devices_match(
    expected_devices: tuple[DevicePlan, ...],
    read_devices: tuple[ReadDevice, ...],
    archive_entries: tuple[str, ...],
) -> None:
    expected_vst3_ids = {d.device_id for d in expected_devices if d.device_type == "vst3"}
    actual_vst3_list = [d.id for d in read_devices if d.device_tag == "Vst3Plugin"]
    assert len(actual_vst3_list) == len(expected_vst3_ids) and set(actual_vst3_list) == expected_vst3_ids, (
        f"Vst3Plugin ID mismatch: expected {sorted(expected_vst3_ids)}, got {sorted(actual_vst3_list)}"
    )
    expected_eq_ids = {d.device_id for d in expected_devices if d.device_type == "equalizer"}
    actual_eq_list = [d.id for d in read_devices if d.device_tag == "Equalizer"]
    assert len(actual_eq_list) == len(expected_eq_ids) and set(actual_eq_list) == expected_eq_ids, (
        f"Equalizer ID mismatch: expected {sorted(expected_eq_ids)}, got {sorted(actual_eq_list)}"
    )
    expected_comp_ids = {d.device_id for d in expected_devices if d.device_type == "compressor"}
    actual_comp_list = [d.id for d in read_devices if d.device_tag == "Compressor"]
    assert len(actual_comp_list) == len(expected_comp_ids) and set(actual_comp_list) == expected_comp_ids, (
        f"Compressor ID mismatch: expected {sorted(expected_comp_ids)}, got {sorted(actual_comp_list)}"
    )

    r_devs_by_id = {d.id: d for d in read_devices if d.id}
    r_devs_by_tag = {d.device_tag: d for d in read_devices}
    r_devs_by_tag_role = {(d.device_tag, d.device_role): d for d in read_devices}
    for p_dev in expected_devices:
        if p_dev.device_type == "vst3":
            r_vst = (
                r_devs_by_id.get(p_dev.device_id)
                or r_devs_by_tag_role.get(("Vst3Plugin", p_dev.device_role))
                or r_devs_by_tag.get("Vst3Plugin")
            )
            assert r_vst is not None, f"Missing Vst3Plugin device {p_dev.device_id!r}"
            assert r_vst.device_name == p_dev.device_name
            assert r_vst.device_role == p_dev.device_role
            assert r_vst.enabled == p_dev.enabled
            exp_display_name = str(p_dev.params.get("display_name", ""))
            if exp_display_name:
                assert r_vst.name == exp_display_name
            assert r_vst.device_id == str(p_dev.params.get("device_id", ""))
            assert r_vst.device_vendor == str(p_dev.params.get("device_vendor", ""))
            assert r_vst.plugin_version == str(p_dev.params.get("plugin_version", ""))
            exp_state_path = str(p_dev.params.get("state_path", ""))
            assert r_vst.state_path == exp_state_path
            assert r_vst.state_external == bool(p_dev.params.get("state_external", False))
            if exp_state_path and not r_vst.state_external and archive_entries:
                assert exp_state_path in archive_entries
            assert len(r_vst.parameters) == len(p_dev.vst3_parameters), (
                f"VST3 parameter count mismatch on {p_dev.device_id!r}: "
                f"{len(r_vst.parameters)} != {len(p_dev.vst3_parameters)}"
            )
            for exp_vp, act_vp in zip(p_dev.vst3_parameters, r_vst.parameters):
                assert act_vp.tag == "RealParameter"
                assert act_vp.id != ""
                assert act_vp.parameter_id == exp_vp.vst3_param_id
                assert act_vp.name == exp_vp.name
                assert act_vp.unit == exp_vp.unit
                assert act_vp.value is not None and abs(act_vp.value - exp_vp.value) <= 1e-5
                assert act_vp.min_value is not None and abs(act_vp.min_value - exp_vp.min_value) <= 1e-6
                assert act_vp.max_value is not None and abs(act_vp.max_value - exp_vp.max_value) <= 1e-6
        elif p_dev.device_type == "equalizer":
            r_eq = r_devs_by_id.get(p_dev.device_id) or r_devs_by_tag.get("Equalizer")
            assert r_eq is not None
            assert r_eq.device_name == p_dev.device_name
            assert r_eq.device_role == "audioFX"
            assert [b.band_type for b in r_eq.bands] == [
                "lowShelf",
                "highShelf",
                "lowPass",
                "highPass",
            ]
            assert abs(r_eq.bands[0].freq_hz - float(p_dev.params.get("low_shelf_freq_hz", 100.0))) <= 1e-4
            assert abs(r_eq.bands[0].gain_db - float(p_dev.params.get("low_shelf_gain_db", 0.0))) <= 1e-4
            assert abs(r_eq.bands[1].freq_hz - float(p_dev.params.get("high_shelf_freq_hz", 4000.0))) <= 1e-4
            assert abs(r_eq.bands[1].gain_db - float(p_dev.params.get("high_shelf_gain_db", 0.0))) <= 1e-4
            assert abs(r_eq.bands[2].freq_hz - float(p_dev.params.get("lpf_freq_hz", 20000.0))) <= 1e-4
            assert abs(r_eq.bands[2].q - float(p_dev.params.get("lpf_q", 0.707))) <= 1e-4
            assert abs(r_eq.bands[3].freq_hz - float(p_dev.params.get("hpf_freq_hz", 20.0))) <= 1e-4
            assert abs(r_eq.bands[3].q - float(p_dev.params.get("hpf_q", 0.707))) <= 1e-4
        elif p_dev.device_type == "compressor":
            r_comp = r_devs_by_id.get(p_dev.device_id) or r_devs_by_tag.get("Compressor")
            assert r_comp is not None
            assert r_comp.device_name == p_dev.device_name
            assert r_comp.device_role == "audioFX"
            assert abs(r_comp.attack_sec - float(p_dev.params.get("attack_sec", 0.01))) <= 1e-5
            assert abs(r_comp.ratio - float(p_dev.params.get("ratio", 4.0))) <= 1e-4
            assert abs(r_comp.release_sec - float(p_dev.params.get("release_sec", 0.1))) <= 1e-5
            assert abs(r_comp.threshold_db - float(p_dev.params.get("threshold_db", -18.0))) <= 1e-4


def assert_song_plan_roundtrip(
    plan: SongPlan,
    read_proj: ReadDawProject,
    *,
    beat_tol: float = 1e-6,
    vel_tol: float = 1.0 / 127.0,
) -> None:
    """Assert structural and musical round-trip equality between `plan` and `read_proj`."""
    assert read_proj.version == "1.0"
    assert abs(read_proj.bpm - plan.bpm) <= beat_tol
    assert read_proj.time_sig_numerator == plan.time_sig_numerator
    assert read_proj.time_sig_denominator == plan.time_sig_denominator

    assert read_proj.master_track is not None
    assert read_proj.master_track.role == "master"
    _assert_channel_devices_match(
        plan.devices,
        read_proj.master_track.devices,
        read_proj.archive_entries,
    )

    assert len(read_proj.tracks) == len(plan.tracks)
    assert len(read_proj.return_tracks) >= len(plan.return_tracks)
    for p_ret, r_ret in zip(plan.return_tracks, read_proj.return_tracks):
        assert r_ret.id == p_ret.track_id
        assert r_ret.name == p_ret.name
        assert r_ret.role == "effect"
        assert r_ret.content_type == "audio"
        assert r_ret.destination == read_proj.master_track.channel_id

    tracks_by_id: dict[str, TrackPlan] = {t.track_id: t for t in plan.tracks}
    read_tracks_by_id: dict[str, ReadTrack] = {t.id: t for t in read_proj.tracks}

    # Structural ownership & non-duplication invariants (Defect 3) — checked before track/clip envelope
    # count assertions so unauthorized parameter/transpose/duplicate <Points> fail with a clear diagnostic.
    for r_trk_id, r_envs in read_proj.arrangement_envelopes_by_track.items():
        seen_targets: set[tuple[str, str, int | None, int | None]] = set()
        for env in r_envs:
            t_key = (env.parameter, env.expression, env.channel, env.controller)
            assert t_key not in seen_targets, (
                f"Duplicate arrangement <Points> target {t_key!r} on track {r_trk_id!r}"
            )
            seen_targets.add(t_key)

    for r_trk_id, r_clips in read_proj.arrangement_clips_by_track.items():
        for r_clip in r_clips:
            assert all(env.parameter == "" for env in r_clip.envelopes), (
                f"Arrangement clip {r_clip.name!r} on track {r_trk_id!r} must not contain parameter <Points>"
            )
            transpose_envs = [env for env in r_clip.envelopes if env.expression == "transpose"]
            if r_clip.audio is None:
                assert not transpose_envs, (
                    f"Non-audio Arrangement clip {r_clip.name!r} on track {r_trk_id!r} must not contain transpose <Points>"
                )
            else:
                assert len(transpose_envs) <= 1, (
                    f"Audio Arrangement clip {r_clip.name!r} on track {r_trk_id!r} must have at most 1 transpose <Points>"
                )
                if transpose_envs:
                    t_env = transpose_envs[0]
                    assert len(t_env.points) == 1 and t_env.points[0].interpolation == "hold", (
                        f"Audio Arrangement clip {r_clip.name!r} on track {r_trk_id!r} may only contain static hold transpose <Points>"
                    )

    kit_midi_ids = {
        f"{t.track_id}_midi" for t in plan.tracks if t.track_type == "kit"
    }
    for r_sc in read_proj.scenes:
        for r_slot in r_sc.slots:
            if r_slot.clip is None:
                continue
            if r_slot.track_id in kit_midi_ids:
                assert all(
                    env.parameter == "" and env.expression != "transpose"
                    for env in r_slot.clip.envelopes
                ), (
                    f"Kit MIDI scene clip {r_slot.clip.name!r} on {r_slot.track_id!r} must not target parameters or transpose"
                )
            seen_clip_targets: set[tuple[str, str, int | None, int | None]] = set()
            for env in r_slot.clip.envelopes:
                c_key = (env.parameter, env.expression, env.channel, env.controller)
                assert c_key not in seen_clip_targets, (
                    f"Duplicate scene clip <Points> target {c_key!r} on track {r_slot.track_id!r} in scene {r_sc.name!r}"
                )
                seen_clip_targets.add(c_key)

    for p_trk, r_trk in zip(plan.tracks, read_proj.tracks):
        assert r_trk.id == p_trk.track_id
        assert r_trk.name == p_trk.name
        assert r_trk.destination == read_proj.master_track.channel_id
        assert r_trk.muted == p_trk.is_muted
        assert r_trk.solo == p_trk.is_solo
        assert abs(r_trk.volume_linear - p_trk.volume_linear) <= 1e-6
        assert abs(r_trk.pan_norm - p_trk.pan_norm) <= 1e-6

        # Verify instrument & audioFX devices (<Vst3Plugin>, <Equalizer>, <Compressor>) on track channel
        _assert_channel_devices_match(
            p_trk.devices,
            r_trk.devices,
            read_proj.archive_entries,
        )

        # Verify <Sends> on track channel
        r_sends_by_dest = {s.destination: s for s in r_trk.sends}
        if p_trk.has_reverb_send or p_trk.reverb_send_linear > 0.0:
            assert "reverb_return_ch" in r_sends_by_dest
            assert abs(r_sends_by_dest["reverb_return_ch"].volume_linear - p_trk.reverb_send_linear) <= 1e-6
        if p_trk.has_delay_send or p_trk.delay_send_linear > 0.0:
            assert "delay_return_ch" in r_sends_by_dest
            assert abs(r_sends_by_dest["delay_return_ch"].volume_linear - p_trk.delay_send_linear) <= 1e-6

        # Verify arrangement track-level automation envelopes
        track_vst_param_ids = {
            vp.id
            for d in r_trk.devices
            if d.device_tag == "Vst3Plugin"
            for vp in d.parameters
            if vp.id
        }
        exp_trk_envs = [
            e
            for e in p_trk.envelopes
            if e.points
            and not e.is_static_override
            and e.target_kind in ("param", "transpose", "vst3_param")
        ]
        act_trk_envs = read_proj.arrangement_envelopes_by_track.get(p_trk.track_id, ())
        _assert_envelopes_match(
            exp_trk_envs,
            act_trk_envs,
            beat_tol=beat_tol,
            valid_vst3_param_ids=track_vst_param_ids,
        )

        if p_trk.track_type == "kit":
            assert r_trk.content_type == "tracks"
            assert r_trk.role == "submix"
            child_by_id = {ct.id: ct for ct in r_trk.child_tracks}
            p_child_by_id = {pct.track_id: pct for pct in p_trk.child_tracks}
            sample_drums = [d for d in p_trk.kit_drums if d.drum_type == "sample"]
            for drum in sample_drums:
                d_id = f"{p_trk.track_id}_d{drum.drum_index}"
                if d_id in child_by_id:
                    ct = child_by_id[d_id]
                    assert ct.content_type == "audio"
                    assert ct.role == "regular"
                    assert ct.destination == r_trk.channel_id
                    assert ct.muted == drum.muted
                    assert abs(ct.volume_linear - drum.volume_linear) <= 1e-6
                    assert abs(ct.pan_norm - drum.pan_norm) <= 1e-6
                    p_ct = p_child_by_id.get(d_id)
                    if p_ct is not None:
                        _assert_channel_devices_match(
                            p_ct.devices,
                            ct.devices,
                            read_proj.archive_entries,
                        )
                        child_vst_param_ids = {
                            vp.id
                            for d in ct.devices
                            if d.device_tag == "Vst3Plugin"
                            for vp in d.parameters
                            if vp.id
                        }
                        exp_child_envs = [
                            e
                            for e in p_ct.envelopes
                            if e.points
                            and not e.is_static_override
                            and e.target_kind in ("param", "transpose", "vst3_param")
                        ]
                        act_child_envs = read_proj.arrangement_envelopes_by_track.get(d_id, ())
                        _assert_envelopes_match(
                            exp_child_envs,
                            act_child_envs,
                            beat_tol=beat_tol,
                            valid_vst3_param_ids=child_vst_param_ids,
                        )
            midi_id = f"{p_trk.track_id}_midi"
            if midi_id in child_by_id:
                m_ct = child_by_id[midi_id]
                assert m_ct.content_type == "notes"
                assert m_ct.role == "regular"
                assert m_ct.destination == r_trk.channel_id
                assert m_ct.name == f"{p_trk.name} (MIDI)"
                has_audio_children = any(ct.content_type == "audio" for ct in r_trk.child_tracks)
                expected_midi_muted = (
                    True
                    if (plan.kit_mode == "both" or has_audio_children)
                    else p_trk.is_muted
                )
                assert m_ct.muted == expected_midi_muted

    vst_param_ids_by_track: dict[str, set[str]] = {
        rt.id: {
            vp.id
            for d in rt.devices
            if d.device_tag == "Vst3Plugin"
            for vp in d.parameters
            if vp.id
        }
        for rt in read_proj.tracks
    }

    # Scenes & ClipSlots
    assert len(read_proj.scenes) == len(plan.scenes)
    for sc_idx, (p_sc, r_sc) in enumerate(zip(plan.scenes, read_proj.scenes)):
        assert r_sc.name == p_sc.name
        r_slots_by_trk = {s.track_id: s for s in r_sc.slots}

        for p_slot in p_sc.slots:
            if p_slot.companion_clip is not None:
                # Verify companion_clip was emitted in the following companion Scene with enable=False
                assert sc_idx + 1 < len(read_proj.scenes)
                comp_r_sc = read_proj.scenes[sc_idx + 1]
                comp_slots_by_trk = {s.track_id: s for s in comp_r_sc.slots}
                owner_trk_comp = tracks_by_id.get(p_slot.track_id)
                if owner_trk_comp is not None and owner_trk_comp.track_type == "kit":
                    midi_comp_id = f"{owner_trk_comp.track_id}_midi"
                    if midi_comp_id in comp_slots_by_trk:
                        comp_r_clip = comp_slots_by_trk[midi_comp_id].clip
                        assert comp_r_clip is not None
                        assert comp_r_clip.enable is False
                    for drum in owner_trk_comp.kit_drums:
                        if drum.drum_type != "sample":
                            continue
                        d_comp_id = f"{owner_trk_comp.track_id}_d{drum.drum_index}"
                        if d_comp_id in comp_slots_by_trk:
                            d_comp_clip = comp_slots_by_trk[d_comp_id].clip
                            assert d_comp_clip is None or d_comp_clip.enable is False
                else:
                    assert p_slot.track_id in comp_slots_by_trk
                    comp_r_clip = comp_slots_by_trk[p_slot.track_id].clip
                    assert comp_r_clip is not None
                    assert comp_r_clip.enable is False

            owner_trk = tracks_by_id.get(p_slot.track_id)
            if owner_trk is not None and owner_trk.track_type == "kit":
                r_parent = read_tracks_by_id[owner_trk.track_id]
                child_ids = {ct.id for ct in r_parent.child_tracks}
                hits_map = (
                    _get_expected_drum_hits(p_slot.clip)
                    if isinstance(p_slot.clip, NoteClipPlan)
                    else {}
                )
                for drum in owner_trk.kit_drums:
                    if drum.drum_type != "sample":
                        continue
                    d_id = f"{owner_trk.track_id}_d{drum.drum_index}"
                    if d_id not in child_ids:
                        continue
                    assert d_id in r_slots_by_trk
                    d_slot = r_slots_by_trk[d_id]
                    assert d_slot.has_stop == p_slot.has_stop
                    assert d_slot.time_unit == "beats"
                    if isinstance(p_slot.clip, NoteClipPlan):
                        _assert_kit_drum_container_matches_plan(
                            drum,
                            hits_map.get(drum.drum_index, ()),
                            d_slot.clip,
                            bpm=plan.bpm,
                            expected_time=0.0,
                            expected_duration=p_slot.clip.duration_beats,
                            expected_play_start=p_slot.clip.play_start_beats,
                            expected_loop_start=p_slot.clip.loop_start_beats,
                            expected_loop_end=p_slot.clip.loop_end_beats,
                            expected_enable=p_slot.clip.enable,
                            beat_tol=beat_tol,
                        )
                    else:
                        assert d_slot.clip is None

                midi_id = f"{owner_trk.track_id}_midi"
                if midi_id in child_ids:
                    assert midi_id in r_slots_by_trk
                    m_slot = r_slots_by_trk[midi_id]
                    assert m_slot.has_stop == p_slot.has_stop
                    assert m_slot.time_unit == "beats"
                    if p_slot.clip is None:
                        assert m_slot.clip is None
                    else:
                        assert m_slot.clip is not None
                        _assert_clip_matches_plan(
                            p_slot.clip,
                            m_slot.clip,
                            expected_time=0.0,
                            expected_duration=p_slot.clip.duration_beats,
                            expected_play_start=p_slot.clip.play_start_beats,
                            expected_loop_start=p_slot.clip.loop_start_beats,
                            expected_loop_end=p_slot.clip.loop_end_beats,
                            expected_enable=p_slot.clip.enable,
                            beat_tol=beat_tol,
                            vel_tol=vel_tol,
                            valid_vst3_param_ids=vst_param_ids_by_track.get(owner_trk.track_id, set()),
                            expect_param_envelopes=False,
                        )
                continue

            assert p_slot.track_id in r_slots_by_trk
            r_slot = r_slots_by_trk[p_slot.track_id]
            assert r_slot.has_stop == p_slot.has_stop
            assert r_slot.time_unit == "beats"
            if p_slot.clip is None:
                assert r_slot.clip is None
            else:
                assert r_slot.clip is not None
                _assert_clip_matches_plan(
                    p_slot.clip,
                    r_slot.clip,
                    expected_time=0.0,
                    expected_duration=p_slot.clip.duration_beats,
                    expected_play_start=p_slot.clip.play_start_beats,
                    expected_loop_start=p_slot.clip.loop_start_beats,
                    expected_loop_end=p_slot.clip.loop_end_beats,
                    expected_enable=p_slot.clip.enable,
                    beat_tol=beat_tol,
                    vel_tol=vel_tol,
                    valid_vst3_param_ids=vst_param_ids_by_track.get(p_slot.track_id, set()),
                    expect_param_envelopes=True,
                )

    # Arrangement instances per track
    for p_trk in plan.tracks:
        expected_insts = [i for i in p_trk.arrangement_instances if i.clip is not None]
        if p_trk.track_type == "kit":
            r_parent = read_tracks_by_id[p_trk.track_id]
            child_ids = {ct.id for ct in r_parent.child_tracks}
            for drum in p_trk.kit_drums:
                if drum.drum_type != "sample":
                    continue
                d_id = f"{p_trk.track_id}_d{drum.drum_index}"
                if d_id not in child_ids:
                    continue
                actual_d_clips = read_proj.arrangement_clips_by_track.get(d_id, ())
                expected_d_insts = []
                for p_inst in expected_insts:
                    if isinstance(p_inst.clip, NoteClipPlan):
                        hits = _get_expected_drum_hits(p_inst.clip).get(
                            drum.drum_index, ()
                        )
                        if hits:
                            expected_d_insts.append((p_inst, hits))
                assert len(actual_d_clips) == len(expected_d_insts)
                for (p_inst, exp_hits), r_clip in zip(expected_d_insts, actual_d_clips):
                    assert p_inst.clip is not None
                    exp_enable = (not p_inst.is_muted_in_arrangement) and p_inst.clip.enable
                    _assert_kit_drum_container_matches_plan(
                        drum,
                        exp_hits,
                        r_clip,
                        bpm=plan.bpm,
                        expected_time=p_inst.start_beats,
                        expected_duration=p_inst.length_beats,
                        expected_play_start=p_inst.play_start_beats,
                        expected_loop_start=p_inst.loop_start_beats,
                        expected_loop_end=p_inst.loop_end_beats,
                        expected_enable=exp_enable,
                        beat_tol=beat_tol,
                    )

            midi_id = f"{p_trk.track_id}_midi"
            if midi_id in child_ids:
                actual_m_clips = read_proj.arrangement_clips_by_track.get(midi_id, ())
                assert len(actual_m_clips) == len(expected_insts)
                for p_inst, r_clip in zip(expected_insts, actual_m_clips):
                    assert p_inst.clip is not None
                    exp_enable = (not p_inst.is_muted_in_arrangement) and p_inst.clip.enable
                    _assert_clip_matches_plan(
                        p_inst.clip,
                        r_clip,
                        expected_time=p_inst.start_beats,
                        expected_duration=p_inst.length_beats,
                        expected_play_start=p_inst.play_start_beats,
                        expected_loop_start=p_inst.loop_start_beats,
                        expected_loop_end=p_inst.loop_end_beats,
                        expected_enable=exp_enable,
                        beat_tol=beat_tol,
                        vel_tol=vel_tol,
                        valid_vst3_param_ids=vst_param_ids_by_track.get(p_trk.track_id, set()),
                        expect_param_envelopes=False,
                    )
            continue

        actual_clips = read_proj.arrangement_clips_by_track.get(p_trk.track_id, ())
        assert len(actual_clips) == len(expected_insts)
        for p_inst, r_clip in zip(expected_insts, actual_clips):
            assert p_inst.clip is not None
            exp_enable = (not p_inst.is_muted_in_arrangement) and p_inst.clip.enable
            _assert_clip_matches_plan(
                p_inst.clip,
                r_clip,
                expected_time=p_inst.start_beats,
                expected_duration=p_inst.length_beats,
                expected_play_start=p_inst.play_start_beats,
                expected_loop_start=p_inst.loop_start_beats,
                expected_loop_end=p_inst.loop_end_beats,
                expected_enable=exp_enable,
                beat_tol=beat_tol,
                vel_tol=vel_tol,
                valid_vst3_param_ids=vst_param_ids_by_track.get(p_trk.track_id, set()),
                expect_param_envelopes=False,
            )

    # Markers
    assert len(read_proj.markers) == len(plan.markers)
    for p_m, r_m in zip(plan.markers, read_proj.markers):
        assert abs(r_m.time - p_m.time_beats) <= beat_tol
        assert r_m.name == p_m.name
