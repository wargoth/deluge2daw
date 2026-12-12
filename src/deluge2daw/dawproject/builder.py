"""DAWproject 1.0 XML builders for `project.xml` and `metadata.xml` (WS3.2 & WS3.3)."""

from __future__ import annotations

import xml.etree.ElementTree as ET

from deluge2daw import __version__
from deluge2daw.dawproject.ids import IdAllocator
from deluge2daw.semantics.ir_plan import (
    ArrangerClipPlan,
    AudioClipPlan,
    DevicePlan,
    EnvelopePlan,
    KitDrumPlan,
    MpePointPlan,
    NoteClipPlan,
    NotePlan,
    SampleAssetPlan,
    SongPlan,
    TrackPlan,
)
from deluge2daw.semantics.policy import (
    VALID_KIT_MODES,
    compute_drum_hit_warp_end_sec,
)
from deluge2daw.semantics.samples import sanitize_archive_sample_path
from deluge2daw.semantics.transform import (
    deluge_pan_to_norm,
    deluge_volume_to_linear,
    scale_deluge_param_value,
)

DAWPROJECT_VERSION = "1.0"
APPLICATION_NAME = "deluge2daw"

_EQ_PARAM_NAMES: frozenset[str] = frozenset(
    {
        "bass",
        "treble",
        "bassFrequency",
        "bassFreq",
        "trebleFrequency",
        "trebleFreq",
        "lpfFrequency",
        "lpfResonance",
        "hpfFrequency",
        "hpfResonance",
    }
)
_COMP_PARAM_NAMES: frozenset[str] = frozenset(
    {"compressorThreshold", "sidechainCompressorVolume"}
)
_PARAM_KEY_ALIASES: dict[str, str] = {
    "bassFreq": "bassFrequency",
    "trebleFreq": "trebleFrequency",
    "volumePostFX": "volume",
    "volumePostReverbSend": "volume",
    "delayRate": "delayFeedback",
    "sidechainCompressorVolume": "compressorThreshold",
}


def fmt_float(value: float) -> str:
    """Format a float deterministically for DAWproject XML attributes."""
    val = float(value)
    if abs(val) < 1e-12:
        return "0"
    text = f"{val:.9f}".rstrip("0").rstrip(".")
    return text if (text and text != "-0") else "0"


def _build_mpe_points_element(
    expression: str,
    unit: str,
    points: tuple[MpePointPlan, ...],
) -> ET.Element:
    """Build a per-note `<Points>` timeline for a single MPE dimension."""
    pts_el = ET.Element(
        "Points",
        {
            "timeUnit": "beats",
            "unit": unit,
        },
    )
    ET.SubElement(pts_el, "Target", {"expression": expression})
    for pt in points:
        ET.SubElement(
            pts_el,
            "RealPoint",
            {
                "time": fmt_float(pt.time_beats),
                "value": fmt_float(pt.value),
                "interpolation": "linear" if pt.is_interpolated else "hold",
            },
        )
    return pts_el


def _build_note_element(note: NotePlan) -> ET.Element:
    """Build a `<Note>` element and any nested per-note MPE `<Points>` (or `<Lanes>` wrapper)."""
    note_el = ET.Element(
        "Note",
        {
            "time": fmt_float(note.start_beats),
            "duration": fmt_float(note.duration_beats),
            "channel": str(note.channel),
            "key": str(note.pitch),
            "vel": fmt_float(note.vel_norm),
            "rel": fmt_float(note.rel_norm),
        },
    )

    mpe_point_elements: list[ET.Element] = []
    if note.pitch_bend_points:
        mpe_point_elements.append(
            _build_mpe_points_element("pitchBend", "semitones", note.pitch_bend_points)
        )
    if note.timbre_points:
        mpe_point_elements.append(
            _build_mpe_points_element("timbre", "normalized", note.timbre_points)
        )
    if note.pressure_points:
        mpe_point_elements.append(
            _build_mpe_points_element("pressure", "normalized", note.pressure_points)
        )

    # Project.xsd: <Note> allows at most 1 child element (choice of Timeline/Lanes/Points/etc.)
    if len(mpe_point_elements) == 1:
        note_el.append(mpe_point_elements[0])
    elif len(mpe_point_elements) > 1:
        lanes_el = ET.SubElement(note_el, "Lanes", {"timeUnit": "beats"})
        for pe in mpe_point_elements:
            lanes_el.append(pe)

    return note_el


def _resolve_envelope_param_id(
    env: EnvelopePlan,
    ids: IdAllocator | None,
    owner_key: str | None,
) -> tuple[str, str] | None:
    """Resolve `(param_id, unit)` for a parameter `EnvelopePlan` on `owner_key`."""
    if ids is None or not owner_key:
        return None
    canon_key = _PARAM_KEY_ALIASES.get(env.param_name, env.param_name)
    mapped = scale_deluge_param_value(canon_key, 0)
    unit = env.unit or (mapped[2] if mapped is not None else "normalized")
    try:
        param_id = ids.resolve_target("parameter", f"{owner_key}:{canon_key}", expected_kind="parameter")
        reg_unit = ids.get_param_unit(param_id)
        return param_id, (reg_unit or unit)
    except KeyError:
        return None


def _build_clip_envelope_points_elements(
    envelopes: tuple[EnvelopePlan, ...],
    *,
    ids: IdAllocator | None = None,
    owner_key: str | None = None,
    include_param_envelopes: bool = True,
) -> list[ET.Element]:
    """Build clip-level `<Points>` elements for expression (`cc1`, `pitch_bend`, `channel_pressure`, `transpose`) and parameter automation."""
    elements: list[ET.Element] = []
    for env in envelopes:
        if not env.points or env.is_static_override:
            continue
        if not include_param_envelopes and (
            env.target_kind in ("param", "vst3_param", "transpose")
        ):
            continue
        if env.target_kind == "cc1":
            pts_el = ET.Element(
                "Points",
                {
                    "timeUnit": "beats",
                    "unit": "normalized",
                },
            )
            ET.SubElement(
                pts_el,
                "Target",
                {
                    "expression": "channelController",
                    "channel": str(env.channel),
                    "controller": str(env.controller if env.controller is not None else 1),
                },
            )
        elif env.target_kind == "pitch_bend":
            pts_el = ET.Element(
                "Points",
                {
                    "timeUnit": "beats",
                    "unit": "semitones",
                },
            )
            ET.SubElement(
                pts_el,
                "Target",
                {
                    "expression": "pitchBend",
                    "channel": str(env.channel),
                },
            )
        elif env.target_kind == "channel_pressure":
            pts_el = ET.Element(
                "Points",
                {
                    "timeUnit": "beats",
                    "unit": "normalized",
                },
            )
            ET.SubElement(
                pts_el,
                "Target",
                {
                    "expression": "channelPressure",
                    "channel": str(env.channel),
                },
            )
        elif env.target_kind == "transpose" or (
            env.target_kind == "param" and env.param_name in ("pitch", "transpose")
        ):
            pts_el = ET.Element(
                "Points",
                {
                    "timeUnit": "beats",
                    "unit": "semitones",
                },
            )
            ET.SubElement(pts_el, "Target", {"expression": "transpose"})
        elif env.target_kind == "vst3_param":
            if ids is None or not owner_key:
                raise KeyError(
                    f"Cannot resolve vst3_param {env.param_name!r} without IdAllocator and owner_key"
                )
            param_id = ids.resolve_target(
                "parameter", f"{owner_key}:{env.param_name}", expected_kind="parameter"
            )
            pts_el = ET.Element(
                "Points",
                {
                    "timeUnit": "beats",
                    "unit": env.unit or "normalized",
                },
            )
            ET.SubElement(pts_el, "Target", {"parameter": param_id})
        elif env.target_kind == "param":
            resolved = _resolve_envelope_param_id(env, ids, owner_key)
            if resolved is None:
                continue
            param_id, unit = resolved
            pts_el = ET.Element(
                "Points",
                {
                    "timeUnit": "beats",
                    "unit": unit,
                },
            )
            ET.SubElement(pts_el, "Target", {"parameter": param_id})
        else:
            continue

        for pt in env.points:
            ET.SubElement(
                pts_el,
                "RealPoint",
                {
                    "time": fmt_float(pt.time_beats),
                    "value": fmt_float(pt.value),
                    "interpolation": "linear" if pt.is_interpolated else "hold",
                },
            )
        elements.append(pts_el)
    return elements


def _build_note_clip_element(
    clip: NoteClipPlan,
    *,
    time_beats: float,
    duration_beats: float,
    play_start_beats: float,
    loop_start_beats: float,
    loop_end_beats: float,
    enable: bool,
    ids: IdAllocator | None = None,
    owner_key: str | None = None,
    include_param_envelopes: bool = True,
) -> ET.Element:
    """Build a `<Clip>` element for a `NoteClipPlan`, respecting the single-child `<Clip>` XSD rule."""
    attrs: dict[str, str] = {
        "time": fmt_float(time_beats),
        "duration": fmt_float(duration_beats),
        "contentTimeUnit": "beats",
        "playStart": fmt_float(play_start_beats),
        "loopStart": fmt_float(loop_start_beats),
        "loopEnd": fmt_float(loop_end_beats),
        "enable": "true" if enable else "false",
    }
    if clip.name:
        attrs["name"] = clip.name
    if clip.colour_hex:
        attrs["color"] = clip.colour_hex

    clip_el = ET.Element("Clip", attrs)

    notes_el = ET.Element("Notes", {"timeUnit": "beats"})
    for note in clip.notes:
        notes_el.append(_build_note_element(note))

    env_elements = _build_clip_envelope_points_elements(
        clip.envelopes,
        ids=ids,
        owner_key=owner_key or clip.track_id,
        include_param_envelopes=include_param_envelopes,
    )
    if not env_elements:
        clip_el.append(notes_el)
    else:
        lanes_el = ET.SubElement(clip_el, "Lanes", {"timeUnit": "beats"})
        lanes_el.append(notes_el)
        for env_el in env_elements:
            lanes_el.append(env_el)

    return clip_el


def _resolve_sample_file_path(
    asset: SampleAssetPlan | None,
    fallback_path: str,
    is_reversed: bool,
    bundle_audio: bool,
) -> str:
    """Resolve the `<File path="...">` attribute for an audio clip or kit drum sample."""
    if is_reversed:
        if asset is not None and asset.reversed_archive_path:
            return asset.reversed_archive_path
        if asset is not None and asset.deluge_path:
            return sanitize_archive_sample_path(asset.deluge_path, reversed=True)
        if fallback_path:
            return sanitize_archive_sample_path(fallback_path, reversed=True)
        return "audio/empty_rev.wav"

    if bundle_audio:
        if asset is not None and asset.archive_path:
            return asset.archive_path
        if asset is not None and asset.deluge_path:
            return sanitize_archive_sample_path(asset.deluge_path, reversed=False)
        if fallback_path:
            return sanitize_archive_sample_path(fallback_path, reversed=False)
        return "audio/empty.wav"

    # External reference (--no-bundle-audio / bundle_audio=False): relative Deluge path
    if asset is not None and asset.deluge_path:
        return asset.deluge_path
    if fallback_path:
        return fallback_path
    if asset is not None and asset.archive_path:
        return asset.archive_path
    return "audio/empty.wav"


def _resolve_sample_audio_metadata(
    asset: SampleAssetPlan | None,
    fallback_path: str,
    fallback_zone_end_sec: float,
    *,
    is_reversed: bool,
    bundle_audio: bool,
) -> tuple[str, int, int, float]:
    """Resolve `(archive_path, channels, sample_rate, file_dur_sec)` for an audio clip or kit drum hit."""
    archive_path = _resolve_sample_file_path(
        asset, fallback_path, is_reversed, bundle_audio
    )
    channels = asset.channels if (asset is not None and asset.channels > 0) else 2
    sample_rate = asset.sample_rate if (asset is not None and asset.sample_rate > 0) else 44100
    file_dur_sec = (
        asset.duration_sec
        if (asset is not None and asset.duration_sec > 0.0)
        else max(fallback_zone_end_sec, 0.0)
    )
    return archive_path, channels, sample_rate, file_dur_sec


def _build_warped_audio_elements(
    *,
    archive_path: str,
    channels: int,
    sample_rate: int,
    file_dur_sec: float,
    warp_duration_beats: float,
    warp_start_sec: float,
    warp_end_sec: float,
    algorithm: str,
    semi_shift: float,
    bundle_audio: bool,
) -> tuple[ET.Element, ET.Element | None]:
    """Build `<Warps timeUnit='beats' contentTimeUnit='seconds'>` and optional transpose `<Points>`."""
    warps_el = ET.Element(
        "Warps",
        {
            "timeUnit": "beats",
            "contentTimeUnit": "seconds",
        },
    )
    audio_attrs: dict[str, str] = {
        "timeUnit": "seconds",
        "channels": str(channels),
        "sampleRate": str(sample_rate),
        "duration": fmt_float(file_dur_sec),
    }
    if algorithm:
        audio_attrs["algorithm"] = algorithm
    audio_el = ET.SubElement(warps_el, "Audio", audio_attrs)
    ET.SubElement(
        audio_el,
        "File",
        {
            "path": archive_path,
            "external": "false" if bundle_audio else "true",
        },
    )
    ET.SubElement(
        warps_el,
        "Warp",
        {
            "time": "0",
            "contentTime": fmt_float(warp_start_sec),
        },
    )
    ET.SubElement(
        warps_el,
        "Warp",
        {
            "time": fmt_float(warp_duration_beats),
            "contentTime": fmt_float(warp_end_sec),
        },
    )
    transpose_pts_el: ET.Element | None = None
    if abs(semi_shift) > 1e-9:
        transpose_pts_el = ET.Element(
            "Points",
            {
                "timeUnit": "beats",
                "unit": "semitones",
            },
        )
        ET.SubElement(transpose_pts_el, "Target", {"expression": "transpose"})
        ET.SubElement(
            transpose_pts_el,
            "RealPoint",
            {
                "time": "0",
                "value": fmt_float(semi_shift),
                "interpolation": "hold",
            },
        )
    return warps_el, transpose_pts_el


def _build_audio_clip_element(
    clip: AudioClipPlan,
    *,
    time_beats: float,
    duration_beats: float,
    play_start_beats: float,
    loop_start_beats: float,
    loop_end_beats: float,
    enable: bool,
    bundle_audio: bool = True,
    ids: IdAllocator | None = None,
    owner_key: str | None = None,
    include_param_envelopes: bool = True,
) -> ET.Element:
    """Build a `<Clip>` element for an `AudioClipPlan` with `<Warps><Audio><File/></Audio><Warp/></Warps>`."""
    attrs: dict[str, str] = {
        "time": fmt_float(time_beats),
        "duration": fmt_float(duration_beats),
        "contentTimeUnit": "beats",
        "playStart": fmt_float(play_start_beats),
        "loopStart": fmt_float(loop_start_beats),
        "loopEnd": fmt_float(loop_end_beats),
        "enable": "true" if enable else "false",
    }
    if clip.fade_in_sec > 0.0:
        attrs["fadeTimeUnit"] = "seconds"
        attrs["fadeInTime"] = fmt_float(clip.fade_in_sec)
    if clip.name:
        attrs["name"] = clip.name
    if clip.colour_hex:
        attrs["color"] = clip.colour_hex

    clip_el = ET.Element("Clip", attrs)

    archive_path, channels, sample_rate, file_dur_sec = _resolve_sample_audio_metadata(
        clip.sample_asset,
        clip.file_path,
        clip.zone_end_sec,
        is_reversed=clip.reversed,
        bundle_audio=bundle_audio,
    )
    warps_el, transpose_pts_el = _build_warped_audio_elements(
        archive_path=archive_path,
        channels=channels,
        sample_rate=sample_rate,
        file_dur_sec=file_dur_sec,
        warp_duration_beats=clip.length_beats,
        warp_start_sec=clip.zone_start_sec,
        warp_end_sec=clip.zone_end_sec,
        algorithm=clip.warp_algorithm,
        semi_shift=float(clip.transpose) + float(clip.cents) / 100.0,
        bundle_audio=bundle_audio,
    )

    clip_env_els = _build_clip_envelope_points_elements(
        clip.envelopes,
        ids=ids,
        owner_key=owner_key or clip.track_id,
        include_param_envelopes=include_param_envelopes,
    )
    has_active_transpose_env = include_param_envelopes and any(
        env.points
        and not env.is_static_override
        and (
            env.target_kind == "transpose"
            or (env.target_kind == "param" and env.param_name in ("pitch", "transpose"))
        )
        for env in clip.envelopes
    )

    extra_pts_els: list[ET.Element] = []
    if transpose_pts_el is not None and not has_active_transpose_env:
        extra_pts_els.append(transpose_pts_el)
    extra_pts_els.extend(clip_env_els)

    if extra_pts_els:
        lanes_el = ET.SubElement(clip_el, "Lanes", {"timeUnit": "beats"})
        lanes_el.append(warps_el)
        for pe in extra_pts_els:
            lanes_el.append(pe)
    else:
        clip_el.append(warps_el)

    return clip_el


def _build_kit_drum_container_clip_element(
    drum: KitDrumPlan,
    hits: tuple[NotePlan, ...],
    *,
    bpm: float,
    clip_name: str,
    colour_hex: str,
    time_beats: float,
    duration_beats: float,
    play_start_beats: float,
    loop_start_beats: float,
    loop_end_beats: float,
    enable: bool,
    bundle_audio: bool = True,
) -> ET.Element | None:
    """Build the outer looping container `<Clip><Clips>` holding per-hit `<Clip><Warps>` elements for a `SampleDrum`."""
    if not hits:
        return None

    attrs: dict[str, str] = {
        "time": fmt_float(time_beats),
        "duration": fmt_float(duration_beats),
        "contentTimeUnit": "beats",
        "playStart": fmt_float(play_start_beats),
        "loopStart": fmt_float(loop_start_beats),
        "loopEnd": fmt_float(loop_end_beats),
        "enable": "true" if enable else "false",
    }
    if clip_name:
        attrs["name"] = clip_name
    if colour_hex:
        attrs["color"] = colour_hex

    container_el = ET.Element("Clip", attrs)
    inner_clips_el = ET.SubElement(container_el, "Clips", {"timeUnit": "beats"})

    archive_path, channels, sample_rate, file_dur_sec = _resolve_sample_audio_metadata(
        drum.sample_asset,
        drum.file_name,
        drum.zone_end_sec,
        is_reversed=drum.reversed,
        bundle_audio=bundle_audio,
    )
    semi_shift = float(drum.transpose) + float(drum.cents) / 100.0

    for hit in hits:
        hit_attrs: dict[str, str] = {
            "time": fmt_float(hit.start_beats),
            "duration": fmt_float(hit.duration_beats),
            "contentTimeUnit": "beats",
            "playStart": "0",
        }
        if drum.name:
            hit_attrs["name"] = drum.name

        hit_clip_el = ET.Element("Clip", hit_attrs)
        warp_end_sec = compute_drum_hit_warp_end_sec(
            drum.zone_start_sec,
            drum.zone_end_sec,
            hit.duration_beats,
            bpm,
            transpose=drum.transpose,
            cents=drum.cents,
        )
        # Bitwig Studio treats <ClipSlot><Clip><Clips> containing unwarped seconds <Audio> events
        # as seconds-timed (duration * bpm / 60) with looping disabled; beat-warped <Warps>
        # matching Bitwig's native launcher audio event layout preserves beat duration and Loop ON.
        warps_el, transpose_pts_el = _build_warped_audio_elements(
            archive_path=archive_path,
            channels=channels,
            sample_rate=sample_rate,
            file_dur_sec=file_dur_sec,
            warp_duration_beats=hit.duration_beats,
            warp_start_sec=drum.zone_start_sec,
            warp_end_sec=warp_end_sec,
            algorithm="stretch",
            semi_shift=semi_shift,
            bundle_audio=bundle_audio,
        )
        if transpose_pts_el is not None:
            lanes_el = ET.SubElement(hit_clip_el, "Lanes", {"timeUnit": "beats"})
            lanes_el.append(warps_el)
            lanes_el.append(transpose_pts_el)
        else:
            hit_clip_el.append(warps_el)

        inner_clips_el.append(hit_clip_el)

    return container_el


def _build_equalizer_element(
    dev: DevicePlan,
    owner_key: str,
    ids: IdAllocator,
) -> ET.Element:
    """Build an `<Equalizer>` element in strict `Project.xsd` (`device` -> `builtinDevice` -> `equalizer`) sequence order."""
    eq_id = ids.get_or_allocate(
        "device",
        f"{owner_key}:equalizer",
        candidate=dev.device_id or f"{owner_key}_eq",
        kind="device",
    )
    eq_el = ET.Element(
        "Equalizer",
        {
            "id": eq_id,
            "deviceName": dev.device_name or "Equalizer",
            "deviceRole": dev.device_role or "audioFX",
            "loaded": "true",
        },
    )
    en_id = ids.param_id(owner_key, "eq_enabled", candidate=f"{eq_id}_enabled")
    ET.SubElement(
        eq_el,
        "Enabled",
        {
            "id": en_id,
            "value": "true" if dev.enabled else "false",
        },
    )

    band_specs = (
        (
            "lowShelf",
            int(dev.params.get("low_shelf_order", 2)),
            "bassFrequency",
            f"{eq_id}_low_freq",
            float(dev.params.get("low_shelf_freq_hz", 100.0)),
            "bass",
            f"{eq_id}_low_gain",
            float(dev.params.get("low_shelf_gain_db", 0.0)),
            "eq_low_q",
            f"{eq_id}_low_q",
            float(dev.params.get("low_shelf_q", 0.707)),
            "eq_low_enabled",
            f"{eq_id}_low_enabled",
            bool(dev.params.get("low_shelf_enabled", True)),
        ),
        (
            "highShelf",
            int(dev.params.get("high_shelf_order", 2)),
            "trebleFrequency",
            f"{eq_id}_high_freq",
            float(dev.params.get("high_shelf_freq_hz", 4000.0)),
            "treble",
            f"{eq_id}_high_gain",
            float(dev.params.get("high_shelf_gain_db", 0.0)),
            "eq_high_q",
            f"{eq_id}_high_q",
            float(dev.params.get("high_shelf_q", 0.707)),
            "eq_high_enabled",
            f"{eq_id}_high_enabled",
            bool(dev.params.get("high_shelf_enabled", True)),
        ),
        (
            "lowPass",
            int(dev.params.get("lpf_order", 4)),
            "lpfFrequency",
            f"{eq_id}_lpf_freq",
            float(dev.params.get("lpf_freq_hz", 20000.0)),
            "eq_lpf_gain",
            f"{eq_id}_lpf_gain",
            float(dev.params.get("lpf_gain_db", 0.0)),
            "lpfResonance",
            f"{eq_id}_lpf_q",
            float(dev.params.get("lpf_q", 0.707)),
            "eq_lpf_enabled",
            f"{eq_id}_lpf_enabled",
            bool(dev.params.get("lpf_enabled", True)),
        ),
        (
            "highPass",
            int(dev.params.get("hpf_order", 4)),
            "hpfFrequency",
            f"{eq_id}_hpf_freq",
            float(dev.params.get("hpf_freq_hz", 20.0)),
            "eq_hpf_gain",
            f"{eq_id}_hpf_gain",
            float(dev.params.get("hpf_gain_db", 0.0)),
            "hpfResonance",
            f"{eq_id}_hpf_q",
            float(dev.params.get("hpf_q", 0.707)),
            "eq_hpf_enabled",
            f"{eq_id}_hpf_enabled",
            bool(dev.params.get("hpf_enabled", True)),
        ),
    )

    for (
        b_type,
        b_order,
        freq_key,
        freq_cand,
        freq_val,
        gain_key,
        gain_cand,
        gain_val,
        q_key,
        q_cand,
        q_val,
        en_key,
        en_cand,
        en_val,
    ) in band_specs:
        band_el = ET.SubElement(
            eq_el,
            "Band",
            {
                "type": b_type,
                "order": str(b_order),
            },
        )
        # Project.xsd eqBand sequence: Freq, Gain, Q, Enabled
        f_id = ids.param_id(owner_key, freq_key, unit="hertz", candidate=freq_cand)
        ET.SubElement(
            band_el,
            "Freq",
            {
                "id": f_id,
                "unit": "hertz",
                "min": "20",
                "max": "20000",
                "value": fmt_float(max(20.0, min(20000.0, freq_val))),
            },
        )
        g_id = ids.param_id(owner_key, gain_key, unit="decibel", candidate=gain_cand)
        ET.SubElement(
            band_el,
            "Gain",
            {
                "id": g_id,
                "unit": "decibel",
                "min": "-24",
                "max": "24",
                "value": fmt_float(max(-24.0, min(24.0, gain_val))),
            },
        )
        q_id = ids.param_id(owner_key, q_key, unit="linear", candidate=q_cand)
        ET.SubElement(
            band_el,
            "Q",
            {
                "id": q_id,
                "unit": "linear",
                "min": "0.1",
                "max": "20",
                "value": fmt_float(max(0.1, min(20.0, q_val))),
            },
        )
        be_id = ids.param_id(owner_key, en_key, candidate=en_cand)
        ET.SubElement(
            band_el,
            "Enabled",
            {
                "id": be_id,
                "value": "true" if en_val else "false",
            },
        )

    in_gain_id = ids.param_id(owner_key, "eq_in_gain", unit="decibel", candidate=f"{eq_id}_in_gain")
    ET.SubElement(
        eq_el,
        "InputGain",
        {
            "id": in_gain_id,
            "unit": "decibel",
            "value": fmt_float(float(dev.params.get("input_gain_db", 0.0))),
        },
    )
    out_gain_id = ids.param_id(owner_key, "eq_out_gain", unit="decibel", candidate=f"{eq_id}_out_gain")
    ET.SubElement(
        eq_el,
        "OutputGain",
        {
            "id": out_gain_id,
            "unit": "decibel",
            "value": fmt_float(float(dev.params.get("output_gain_db", 0.0))),
        },
    )
    return eq_el


def _build_compressor_element(
    dev: DevicePlan,
    owner_key: str,
    ids: IdAllocator,
) -> ET.Element:
    """Build a `<Compressor>` element in strict `Project.xsd` sequence order:
    base `Enabled`, then `Attack, AutoMakeup, InputGain, OutputGain, Ratio, Release, Threshold`.
    """
    comp_id = ids.get_or_allocate(
        "device",
        f"{owner_key}:compressor",
        candidate=dev.device_id or f"{owner_key}_comp",
        kind="device",
    )
    comp_el = ET.Element(
        "Compressor",
        {
            "id": comp_id,
            "deviceName": dev.device_name or "Compressor",
            "deviceRole": dev.device_role or "audioFX",
            "loaded": "true",
        },
    )
    en_id = ids.param_id(owner_key, "comp_enabled", candidate=f"{comp_id}_enabled")
    ET.SubElement(
        comp_el,
        "Enabled",
        {
            "id": en_id,
            "value": "true" if dev.enabled else "false",
        },
    )

    att_id = ids.param_id(owner_key, "comp_attack", unit="seconds", candidate=f"{comp_id}_attack")
    ET.SubElement(
        comp_el,
        "Attack",
        {
            "id": att_id,
            "unit": "seconds",
            "value": fmt_float(float(dev.params.get("attack_sec", 0.01))),
        },
    )
    am_id = ids.param_id(owner_key, "comp_automakeup", candidate=f"{comp_id}_automakeup")
    ET.SubElement(
        comp_el,
        "AutoMakeup",
        {
            "id": am_id,
            "value": "true" if bool(dev.params.get("auto_makeup", False)) else "false",
        },
    )
    ig_id = ids.param_id(owner_key, "comp_in_gain", unit="decibel", candidate=f"{comp_id}_in_gain")
    ET.SubElement(
        comp_el,
        "InputGain",
        {
            "id": ig_id,
            "unit": "decibel",
            "value": fmt_float(float(dev.params.get("input_gain_db", 0.0))),
        },
    )
    og_id = ids.param_id(owner_key, "comp_out_gain", unit="decibel", candidate=f"{comp_id}_out_gain")
    ET.SubElement(
        comp_el,
        "OutputGain",
        {
            "id": og_id,
            "unit": "decibel",
            "value": fmt_float(float(dev.params.get("output_gain_db", 0.0))),
        },
    )
    rat_id = ids.param_id(owner_key, "comp_ratio", unit="linear", candidate=f"{comp_id}_ratio")
    ET.SubElement(
        comp_el,
        "Ratio",
        {
            "id": rat_id,
            "unit": "linear",
            "value": fmt_float(float(dev.params.get("ratio", 4.0))),
        },
    )
    rel_id = ids.param_id(owner_key, "comp_release", unit="seconds", candidate=f"{comp_id}_release")
    ET.SubElement(
        comp_el,
        "Release",
        {
            "id": rel_id,
            "unit": "seconds",
            "value": fmt_float(float(dev.params.get("release_sec", 0.1))),
        },
    )
    thr_id = ids.param_id(owner_key, "compressorThreshold", unit="decibel", candidate=f"{comp_id}_threshold")
    ET.SubElement(
        comp_el,
        "Threshold",
        {
            "id": thr_id,
            "unit": "decibel",
            "value": fmt_float(float(dev.params.get("threshold_db", -18.0))),
        },
    )
    return comp_el


def _build_vst3_plugin_element(
    dev: DevicePlan,
    owner_key: str,
    ids: IdAllocator,
) -> ET.Element:
    """Build a `<Vst3Plugin>` element in strict `Project.xsd` (`device` -> `plugin` -> `vst3Plugin`) sequence."""
    dev_id = ids.get_or_allocate(
        "device",
        f"{owner_key}:vst3:{dev.device_role}:{dev.device_id}",
        candidate=dev.device_id or f"{owner_key}_synth",
        kind="device",
    )
    attrs: dict[str, str] = {
        "id": dev_id,
        "deviceName": dev.device_name or "DelugeSynth",
        "deviceRole": dev.device_role or "instrument",
        "loaded": "true",
    }
    display_name = dev.params.get("display_name")
    if display_name:
        attrs["name"] = str(display_name)
    device_vendor = dev.params.get("device_vendor")
    if device_vendor:
        attrs["deviceVendor"] = str(device_vendor)
    device_id = dev.params.get("device_id")
    if device_id:
        attrs["deviceID"] = str(device_id)
    plugin_version = dev.params.get("plugin_version")
    if plugin_version:
        attrs["pluginVersion"] = str(plugin_version)

    vst_el = ET.Element("Vst3Plugin", attrs)

    # Project.xsd device sequence: Parameters (omitted when empty), Enabled, State
    if dev.vst3_parameters:
        params_el = ET.SubElement(vst_el, "Parameters")
        for vp in dev.vst3_parameters:
            pid = ids.param_id(
                owner_key,
                vp.param_key,
                unit=vp.unit,
                candidate=f"{dev_id}_p_{vp.apvts_id}",
            )
            ET.SubElement(
                params_el,
                "RealParameter",
                {
                    "id": pid,
                    "parameterID": str(int(vp.vst3_param_id)),
                    "name": vp.name,
                    "unit": vp.unit,
                    "min": fmt_float(vp.min_value),
                    "max": fmt_float(vp.max_value),
                    "value": fmt_float(vp.value),
                },
            )

    en_id = ids.param_id(owner_key, f"{dev_id}_enabled", candidate=f"{dev_id}_enabled")
    ET.SubElement(
        vst_el,
        "Enabled",
        {
            "id": en_id,
            "value": "true" if dev.enabled else "false",
        },
    )
    state_path = dev.params.get("state_path")
    if state_path:
        state_external = bool(dev.params.get("state_external", False))
        ET.SubElement(
            vst_el,
            "State",
            {
                "path": str(state_path),
                "external": "true" if state_external else "false",
            },
        )
    return vst_el


def _append_channel_devices(
    ch_el: ET.Element,
    devices: tuple[DevicePlan, ...],
    owner_key: str,
    ids: IdAllocator,
) -> None:
    """Append `<Devices>` emitting `vst3` instruments first, `vst3` audioFX next, then `equalizer`, then `compressor`."""
    ordered = (
        *(d for d in devices if d.device_type == "vst3" and d.device_role == "instrument"),
        *(d for d in devices if d.device_type == "vst3" and d.device_role != "instrument"),
        *(d for d in devices if d.device_type == "equalizer"),
        *(d for d in devices if d.device_type == "compressor"),
    )
    dev_elements: list[ET.Element] = []
    for dev in ordered:
        if dev.device_type == "vst3":
            dev_elements.append(_build_vst3_plugin_element(dev, owner_key, ids))
        elif dev.device_type == "equalizer":
            dev_elements.append(_build_equalizer_element(dev, owner_key, ids))
        elif dev.device_type == "compressor":
            dev_elements.append(_build_compressor_element(dev, owner_key, ids))
    if dev_elements:
        devices_el = ET.SubElement(ch_el, "Devices")
        for de in dev_elements:
            devices_el.append(de)


def _append_channel_mixer_elements(
    ch_el: ET.Element,
    ids: IdAllocator,
    owner_key: str,
    ch_id: str,
    *,
    is_muted: bool,
    pan_norm: float,
    volume_linear: float,
    devices: tuple[DevicePlan, ...] = (),
    sends: tuple[tuple[str, str, float], ...] = (),
) -> None:
    """Append `<Devices>`, `<Mute>`, `<Pan>`, `<Sends>`, and `<Volume>` in strict `Project.xsd` sequence order."""
    if devices:
        _append_channel_devices(ch_el, devices, owner_key, ids)

    mute_id = ids.param_id(owner_key, "mute", candidate=f"{ch_id}_mute")
    ET.SubElement(
        ch_el,
        "Mute",
        {
            "id": mute_id,
            "value": "true" if is_muted else "false",
        },
    )

    pan_id = ids.param_id(owner_key, "pan", unit="normalized", candidate=f"{ch_id}_pan")
    pan_01 = max(0.0, min(1.0, (pan_norm + 1.0) * 0.5))
    ET.SubElement(
        ch_el,
        "Pan",
        {
            "id": pan_id,
            "unit": "normalized",
            "value": fmt_float(pan_01),
        },
    )

    if sends:
        sends_el = ET.SubElement(ch_el, "Sends")
        for send_kind, dest_ch_id, send_vol in sends:
            resolved_dest = ids.resolve(dest_ch_id, expected_kind="channel")
            send_id = ids.get_or_allocate(
                "send",
                f"{owner_key}:{send_kind}",
                candidate=f"{ch_id}_send_{send_kind}",
                kind="send",
            )
            send_el = ET.SubElement(
                sends_el,
                "Send",
                {
                    "id": send_id,
                    "destination": resolved_dest,
                    "type": "post",
                },
            )
            # Project.xsd send sequence: Enable, Pan, Volume
            en_id = ids.param_id(
                owner_key,
                f"send_{send_kind}_enable",
                candidate=f"{send_id}_enable",
            )
            ET.SubElement(
                send_el,
                "Enable",
                {
                    "id": en_id,
                    "value": "true",
                },
            )
            sp_id = ids.param_id(
                owner_key,
                f"send_{send_kind}_pan",
                unit="normalized",
                candidate=f"{send_id}_pan",
            )
            ET.SubElement(
                send_el,
                "Pan",
                {
                    "id": sp_id,
                    "unit": "normalized",
                    "value": "0.5",
                },
            )
            vol_param_key = "reverbAmount" if send_kind == "reverb" else "delayFeedback"
            sv_id = ids.param_id(
                owner_key,
                vol_param_key,
                unit="linear",
                candidate=f"{send_id}_vol",
            )
            ET.SubElement(
                send_el,
                "Volume",
                {
                    "id": sv_id,
                    "unit": "linear",
                    "value": fmt_float(max(0.0, min(1.0, send_vol))),
                },
            )

    vol_id = ids.param_id(owner_key, "volume", unit="linear", candidate=f"{ch_id}_vol")
    ET.SubElement(
        ch_el,
        "Volume",
        {
            "id": vol_id,
            "unit": "linear",
            "value": fmt_float(volume_linear),
        },
    )


def _collect_track_referenced_params(track: TrackPlan, plan: SongPlan) -> set[str]:
    """Return all canonical parameter names referenced by envelopes on `track` or its clips."""
    refs: set[str] = set()
    for env in track.envelopes:
        if env.points and env.target_kind in ("param", "static_diff"):
            refs.add(_PARAM_KEY_ALIASES.get(env.param_name, env.param_name))
    for clip in (*track.session_clips, *track.arrangement_only_clips):
        for env in clip.envelopes:
            if env.points and env.target_kind in ("param", "static_diff"):
                refs.add(_PARAM_KEY_ALIASES.get(env.param_name, env.param_name))
    for inst in plan.arrangement_clips:
        if inst.track_id == track.track_id and inst.clip is not None:
            for env in inst.clip.envelopes:
                if env.points and env.target_kind in ("param", "static_diff"):
                    refs.add(_PARAM_KEY_ALIASES.get(env.param_name, env.param_name))
    for sc in plan.scenes:
        for slot in sc.slots:
            if slot.track_id == track.track_id and slot.clip is not None:
                for env in slot.clip.envelopes:
                    if env.points and env.target_kind in ("param", "static_diff"):
                        refs.add(_PARAM_KEY_ALIASES.get(env.param_name, env.param_name))
    return refs


def _effective_track_devices(track: TrackPlan, referenced_params: set[str]) -> tuple[DevicePlan, ...]:
    """Return `track.devices` plus any auto-required Equalizer/Compressor for referenced automation targets."""
    devs = list(track.devices)
    if any(d.device_type == "vst3" for d in devs):
        return tuple(devs)
    if (referenced_params & _EQ_PARAM_NAMES) and not any(d.device_type == "equalizer" for d in devs):
        devs.append(
            DevicePlan(
                device_id=f"{track.track_id}_eq",
                device_type="equalizer",
                device_name="Equalizer",
                device_role="audioFX",
                enabled=True,
            )
        )
    if (referenced_params & _COMP_PARAM_NAMES) and not any(d.device_type == "compressor" for d in devs):
        devs.append(
            DevicePlan(
                device_id=f"{track.track_id}_comp",
                device_type="compressor",
                device_name="Compressor",
                device_role="audioFX",
                enabled=True,
            )
        )
    return tuple(devs)


def _build_return_track_element(
    ret_track: TrackPlan,
    ids: IdAllocator,
    master_channel_id: str,
) -> ET.Element:
    """Build an effect return `<Track contentType="audio"><Channel role="effect" destination="master_ch">`."""
    trk_id = ids.track_id(ret_track.track_id)
    ch_id = ids.channel_id(ret_track.track_id)
    dest_id = ids.resolve(master_channel_id, expected_kind="channel")

    trk_attrs: dict[str, str] = {
        "id": trk_id,
        "name": ret_track.name,
        "contentType": "audio",
        "loaded": "true",
    }
    if ret_track.colour_hex:
        trk_attrs["color"] = ret_track.colour_hex
    trk_el = ET.Element("Track", trk_attrs)

    ch_el = ET.SubElement(
        trk_el,
        "Channel",
        {
            "id": ch_id,
            "role": "effect",
            "audioChannels": "2",
            "destination": dest_id,
        },
    )
    _append_channel_mixer_elements(
        ch_el,
        ids,
        ret_track.track_id,
        ch_id,
        is_muted=ret_track.is_muted,
        pan_norm=ret_track.pan_norm,
        volume_linear=ret_track.volume_linear,
        devices=ret_track.devices,
    )
    return trk_el


def _build_track_element(
    track: TrackPlan,
    ids: IdAllocator,
    master_channel_id: str,
    *,
    kit_mode: str = "both",
    devices: tuple[DevicePlan, ...] | None = None,
    sends: tuple[tuple[str, str, float], ...] = (),
) -> ET.Element:
    """Build a `<Track>` and nested `<Channel>` (plus child `<Track>`s for Kits) in strict `Project.xsd` order."""
    trk_id = ids.track_id(track.track_id)
    ch_id = ids.channel_id(track.track_id)
    dest_id = ids.resolve(master_channel_id, expected_kind="channel")
    eff_devices = devices if devices is not None else track.devices

    if track.track_type == "kit":
        norm_kit_mode = (kit_mode or "both").strip().lower()
        trk_attrs: dict[str, str] = {
            "id": trk_id,
            "name": track.name,
            "contentType": "tracks",
            "loaded": "true",
        }
        if track.colour_hex:
            trk_attrs["color"] = track.colour_hex
        trk_el = ET.Element("Track", trk_attrs)

        ch_attrs: dict[str, str] = {
            "id": ch_id,
            "role": "submix",
            "audioChannels": "2",
            "destination": dest_id,
        }
        if track.is_solo:
            ch_attrs["solo"] = "true"
        ch_el = ET.SubElement(trk_el, "Channel", ch_attrs)
        _append_channel_mixer_elements(
            ch_el,
            ids,
            track.track_id,
            ch_id,
            is_muted=track.is_muted,
            pan_norm=track.pan_norm,
            volume_linear=track.volume_linear,
            devices=eff_devices,
            sends=sends,
        )

        # a. group-audio child tracks: one per SampleDrum
        if norm_kit_mode in ("both", "group-audio"):
            for drum in track.kit_drums:
                if drum.drum_type != "sample":
                    continue
                drum_key = f"{track.track_id}_d{drum.drum_index}"
                drum_trk_id = ids.track_id(drum_key)
                drum_ch_id = ids.channel_id(drum_key)
                d_attrs: dict[str, str] = {
                    "id": drum_trk_id,
                    "name": drum.name or f"Drum {drum.drum_index}",
                    "contentType": "audio",
                    "loaded": "true",
                }
                if track.colour_hex:
                    d_attrs["color"] = track.colour_hex
                d_trk_el = ET.SubElement(trk_el, "Track", d_attrs)
                d_ch_el = ET.SubElement(
                    d_trk_el,
                    "Channel",
                    {
                        "id": drum_ch_id,
                        "role": "regular",
                        "audioChannels": "2",
                        "destination": ch_id,
                    },
                )
                _append_channel_mixer_elements(
                    d_ch_el,
                    ids,
                    drum_key,
                    drum_ch_id,
                    is_muted=drum.muted,
                    pan_norm=drum.pan_norm,
                    volume_linear=drum.volume_linear,
                )

        # b. group-notes child track: unified MIDI clip where key = 36 + drumIndex
        if norm_kit_mode in ("both", "group-notes"):
            notes_key = f"{track.track_id}_midi"
            notes_trk_id = ids.track_id(notes_key)
            notes_ch_id = ids.channel_id(notes_key)
            n_attrs: dict[str, str] = {
                "id": notes_trk_id,
                "name": f"{track.name} (MIDI)",
                "contentType": "notes",
                "loaded": "true",
            }
            if track.colour_hex:
                n_attrs["color"] = track.colour_hex
            n_trk_el = ET.SubElement(trk_el, "Track", n_attrs)
            n_ch_el = ET.SubElement(
                n_trk_el,
                "Channel",
                {
                    "id": notes_ch_id,
                    "role": "regular",
                    "audioChannels": "2",
                    "destination": ch_id,
                },
            )
            notes_muted = True if norm_kit_mode == "both" else track.is_muted
            _append_channel_mixer_elements(
                n_ch_el,
                ids,
                notes_key,
                notes_ch_id,
                is_muted=notes_muted,
                pan_norm=0.0,
                volume_linear=1.0,
            )

        return trk_el

    content_type = "audio" if track.track_type == "audio" else "notes"
    trk_attrs = {
        "id": trk_id,
        "name": track.name,
        "contentType": content_type,
        "loaded": "true",
    }
    if track.colour_hex:
        trk_attrs["color"] = track.colour_hex

    trk_el = ET.Element("Track", trk_attrs)

    ch_attrs = {
        "id": ch_id,
        "role": "regular",
        "audioChannels": "2",
        "destination": dest_id,
    }
    if track.is_solo:
        ch_attrs["solo"] = "true"
    ch_el = ET.SubElement(trk_el, "Channel", ch_attrs)
    _append_channel_mixer_elements(
        ch_el,
        ids,
        track.track_id,
        ch_id,
        is_muted=track.is_muted,
        pan_norm=track.pan_norm,
        volume_linear=track.volume_linear,
        devices=eff_devices,
        sends=sends,
    )

    return trk_el


def _build_drum_diff_points_elements(
    track: TrackPlan,
    drum: KitDrumPlan,
    drum_key: str,
    inst_list: list[ArrangerClipPlan],
    ids: IdAllocator,
) -> list[ET.Element]:
    """Build child-channel `<Points>` automation elements when non-active kit clips have differing row volume/pan."""
    elements: list[ET.Element] = []
    all_note_clips = [
        c for c in (*track.session_clips, *track.arrangement_only_clips) if isinstance(c, NoteClipPlan)
    ]

    for pname in ("volume", "pan"):
        has_diff = any(
            pname in c.drum_param_diffs.get(drum.drum_index, {})
            for c in all_note_clips
        ) or any(
            isinstance(inst.clip, NoteClipPlan)
            and pname in inst.clip.drum_param_diffs.get(drum.drum_index, {})
            for inst in inst_list
        )
        if not has_diff:
            continue

        unit = "linear" if pname == "volume" else "normalized"
        param_id = ids.param_id(drum_key, pname, unit=unit)
        pts_el = ET.Element(
            "Points",
            {
                "timeUnit": "beats",
                "unit": unit,
            },
        )
        ET.SubElement(pts_el, "Target", {"parameter": param_id})

        default_val = (
            drum.volume_linear
            if pname == "volume"
            else max(0.0, min(1.0, (drum.pan_norm + 1.0) * 0.5))
        )

        def _scale_raw(raw_v: int) -> float:
            if pname == "volume":
                return deluge_volume_to_linear(raw_v)
            return max(0.0, min(1.0, (deluge_pan_to_norm(raw_v) + 1.0) * 0.5))

        emitted_any = False
        for inst in inst_list:
            if not isinstance(inst.clip, NoteClipPlan):
                continue
            d_diffs = inst.clip.drum_param_diffs.get(drum.drum_index, {})
            val = _scale_raw(d_diffs[pname]) if pname in d_diffs else default_val
            ET.SubElement(
                pts_el,
                "RealPoint",
                {
                    "time": fmt_float(inst.start_beats),
                    "value": fmt_float(val),
                    "interpolation": "hold",
                },
            )
            emitted_any = True

        if not emitted_any:
            for c in all_note_clips:
                d_diffs = c.drum_param_diffs.get(drum.drum_index, {})
                if pname in d_diffs:
                    ET.SubElement(
                        pts_el,
                        "RealPoint",
                        {
                            "time": "0",
                            "value": fmt_float(_scale_raw(d_diffs[pname])),
                            "interpolation": "hold",
                        },
                    )
                    break

        elements.append(pts_el)

    return elements


def _append_clip_slot_element(
    parent_lanes: ET.Element,
    *,
    track_ref: str,
    has_stop: bool,
) -> ET.Element:
    """Append a `<ClipSlot timeUnit="beats">` so hosts evaluate child clip `duration` in beats."""
    return ET.SubElement(
        parent_lanes,
        "ClipSlot",
        {
            "track": track_ref,
            "hasStop": "true" if has_stop else "false",
            "timeUnit": "beats",
        },
    )


def build_project_element(
    plan: SongPlan,
    ids: IdAllocator | None = None,
    *,
    kit_mode: str | None = None,
    bundle_audio: bool | None = None,
) -> tuple[ET.Element, IdAllocator]:
    """Build the `<Project version="1.0">` XML element tree and populated `IdAllocator` from a `SongPlan`."""
    alloc = ids if ids is not None else IdAllocator()
    eff_kit_mode = (kit_mode if kit_mode is not None else plan.kit_mode).strip().lower()
    if eff_kit_mode not in VALID_KIT_MODES:
        raise ValueError(
            f"Unsupported kit_mode {eff_kit_mode!r}; expected one of {VALID_KIT_MODES}"
        )
    eff_bundle_audio = (
        bool(bundle_audio) if bundle_audio is not None else bool(plan.bundle_audio)
    )

    project_el = ET.Element("Project", {"version": DAWPROJECT_VERSION})
    ET.SubElement(
        project_el,
        "Application",
        {
            "name": APPLICATION_NAME,
            "version": __version__,
        },
    )

    # 1. Transport
    transport_el = ET.SubElement(project_el, "Transport")
    tempo_id = alloc.param_id("transport", "tempo", unit="bpm", candidate="tempo")
    ET.SubElement(
        transport_el,
        "Tempo",
        {
            "id": tempo_id,
            "unit": "bpm",
            "value": fmt_float(plan.bpm),
        },
    )
    ts_id = alloc.param_id("transport", "timeSignature", candidate="ts")
    ET.SubElement(
        transport_el,
        "TimeSignature",
        {
            "id": ts_id,
            "numerator": str(plan.time_sig_numerator),
            "denominator": str(plan.time_sig_denominator),
        },
    )

    # 2. Structure (Master + regular/group tracks + effect return tracks)
    structure_el = ET.SubElement(project_el, "Structure")
    master_trk_id = alloc.track_id("master")
    master_ch_id = alloc.channel_id("master")
    master_trk_el = ET.SubElement(
        structure_el,
        "Track",
        {
            "id": master_trk_id,
            "name": "Master",
            "contentType": "",
        },
    )
    master_ch_el = ET.SubElement(
        master_trk_el,
        "Channel",
        {
            "id": master_ch_id,
            "role": "master",
            "audioChannels": "2",
        },
    )
    if plan.devices:
        _append_channel_devices(master_ch_el, plan.devices, "master", alloc)

    ref_params_by_track: dict[str, set[str]] = {
        t.track_id: _collect_track_referenced_params(t, plan) for t in plan.tracks
    }

    # SongPlan.return_tracks is the single source of truth for effect return tracks
    return_track_ids = {rt.track_id for rt in plan.return_tracks}
    for rt in plan.return_tracks:
        alloc.track_id(rt.track_id)
        alloc.channel_id(rt.track_id)

    tracks_by_id: dict[str, TrackPlan] = {t.track_id: t for t in plan.tracks}
    for trk in plan.tracks:
        t_refs = ref_params_by_track[trk.track_id]
        eff_devs = _effective_track_devices(trk, t_refs)
        has_vst3 = any(d.device_type == "vst3" for d in eff_devs)
        trk_sends: list[tuple[str, str, float]] = []
        if not has_vst3 and "reverb_return" in return_track_ids and (
            trk.has_reverb_send or trk.reverb_send_linear > 0.0 or "reverbAmount" in t_refs
        ):
            trk_sends.append(
                ("reverb", alloc.channel_id("reverb_return"), trk.reverb_send_linear)
            )
        if not has_vst3 and "delay_return" in return_track_ids and (
            trk.has_delay_send or trk.delay_send_linear > 0.0 or "delayFeedback" in t_refs
        ):
            trk_sends.append(
                ("delay", alloc.channel_id("delay_return"), trk.delay_send_linear)
            )
        structure_el.append(
            _build_track_element(
                trk,
                alloc,
                master_ch_id,
                kit_mode=eff_kit_mode,
                devices=eff_devs,
                sends=tuple(trk_sends),
            )
        )

    for rt in plan.return_tracks:
        structure_el.append(_build_return_track_element(rt, alloc, master_ch_id))

    # 3. Arrangement
    arr_id = alloc.allocate("arr", kind="arrangement", scope="arrangement", key="main")
    arr_el = ET.SubElement(project_el, "Arrangement", {"id": arr_id})
    arr_lanes_el = ET.SubElement(arr_el, "Lanes", {"timeUnit": "beats"})

    inst_by_track: dict[str, list[ArrangerClipPlan]] = {t.track_id: [] for t in plan.tracks}
    for inst in plan.arrangement_clips:
        inst_by_track.setdefault(inst.track_id, []).append(inst)

    for trk in plan.tracks:
        trk_insts = inst_by_track.get(trk.track_id, [])

        if trk.track_type == "kit":
            kit_env_els = _build_clip_envelope_points_elements(
                trk.envelopes,
                ids=alloc,
                owner_key=trk.track_id,
            )
            if kit_env_els:
                kit_parent_ref = alloc.resolve_target("track", trk.track_id, expected_kind="track")
                kit_parent_lane_el = ET.SubElement(
                    arr_lanes_el,
                    "Lanes",
                    {
                        "track": kit_parent_ref,
                        "timeUnit": "beats",
                    },
                )
                for ke_el in kit_env_els:
                    kit_parent_lane_el.append(ke_el)

            if eff_kit_mode in ("both", "group-audio"):
                for drum in trk.kit_drums:
                    if drum.drum_type != "sample":
                        continue
                    drum_key = f"{trk.track_id}_d{drum.drum_index}"
                    drum_ref = alloc.resolve_target("track", drum_key, expected_kind="track")
                    drum_lane_el = ET.SubElement(
                        arr_lanes_el,
                        "Lanes",
                        {
                            "track": drum_ref,
                            "timeUnit": "beats",
                        },
                    )
                    drum_clips_el = ET.SubElement(drum_lane_el, "Clips", {"timeUnit": "beats"})
                    for inst in trk_insts:
                        if not isinstance(inst.clip, NoteClipPlan):
                            continue
                        inst_enabled = (not inst.is_muted_in_arrangement) and inst.clip.enable
                        drum_hits = inst.clip.drum_audio_hits.get(drum.drum_index, ())
                        cont_el = _build_kit_drum_container_clip_element(
                            drum,
                            drum_hits,
                            bpm=plan.bpm,
                            clip_name=inst.clip.name or drum.name,
                            colour_hex=inst.clip.colour_hex,
                            time_beats=inst.start_beats,
                            duration_beats=inst.length_beats,
                            play_start_beats=inst.play_start_beats,
                            loop_start_beats=inst.loop_start_beats,
                            loop_end_beats=inst.loop_end_beats,
                            enable=inst_enabled,
                            bundle_audio=eff_bundle_audio,
                        )
                        if cont_el is not None:
                            drum_clips_el.append(cont_el)

                    for diff_pts_el in _build_drum_diff_points_elements(
                        trk, drum, drum_key, trk_insts, alloc
                    ):
                        drum_lane_el.append(diff_pts_el)

            if eff_kit_mode in ("both", "group-notes"):
                notes_key = f"{trk.track_id}_midi"
                notes_ref = alloc.resolve_target("track", notes_key, expected_kind="track")
                notes_lane_el = ET.SubElement(
                    arr_lanes_el,
                    "Lanes",
                    {
                        "track": notes_ref,
                        "timeUnit": "beats",
                    },
                )
                notes_clips_el = ET.SubElement(notes_lane_el, "Clips", {"timeUnit": "beats"})
                for inst in trk_insts:
                    if not isinstance(inst.clip, NoteClipPlan):
                        continue
                    inst_enabled = (not inst.is_muted_in_arrangement) and inst.clip.enable
                    notes_clips_el.append(
                        _build_note_clip_element(
                            inst.clip,
                            time_beats=inst.start_beats,
                            duration_beats=inst.length_beats,
                            play_start_beats=inst.play_start_beats,
                            loop_start_beats=inst.loop_start_beats,
                            loop_end_beats=inst.loop_end_beats,
                            enable=inst_enabled,
                            ids=alloc,
                            owner_key=trk.track_id,
                            include_param_envelopes=False,
                        )
                    )
            continue

        trk_ref = alloc.resolve_target("track", trk.track_id, expected_kind="track")
        trk_lane_el = ET.SubElement(
            arr_lanes_el,
            "Lanes",
            {
                "track": trk_ref,
                "timeUnit": "beats",
            },
        )
        clips_el = ET.SubElement(trk_lane_el, "Clips", {"timeUnit": "beats"})
        for inst in trk_insts:
            if inst.clip is None:
                continue
            inst_enabled = (not inst.is_muted_in_arrangement) and inst.clip.enable
            if isinstance(inst.clip, NoteClipPlan):
                clips_el.append(
                    _build_note_clip_element(
                        inst.clip,
                        time_beats=inst.start_beats,
                        duration_beats=inst.length_beats,
                        play_start_beats=inst.play_start_beats,
                        loop_start_beats=inst.loop_start_beats,
                        loop_end_beats=inst.loop_end_beats,
                        enable=inst_enabled,
                        ids=alloc,
                        owner_key=trk.track_id,
                        include_param_envelopes=False,
                    )
                )
            elif isinstance(inst.clip, AudioClipPlan):
                clips_el.append(
                    _build_audio_clip_element(
                        inst.clip,
                        time_beats=inst.start_beats,
                        duration_beats=inst.length_beats,
                        play_start_beats=inst.play_start_beats,
                        loop_start_beats=inst.loop_start_beats,
                        loop_end_beats=inst.loop_end_beats,
                        enable=inst_enabled,
                        bundle_audio=eff_bundle_audio,
                        ids=alloc,
                        owner_key=trk.track_id,
                        include_param_envelopes=False,
                    )
                )

        for trk_env_el in _build_clip_envelope_points_elements(
            trk.envelopes,
            ids=alloc,
            owner_key=trk.track_id,
        ):
            trk_lane_el.append(trk_env_el)

    if plan.markers:
        markers_el = ET.SubElement(arr_el, "Markers", {"timeUnit": "beats"})
        for marker in plan.markers:
            m_attrs: dict[str, str] = {
                "time": fmt_float(marker.time_beats),
                "name": marker.name,
            }
            if marker.colour_hex:
                m_attrs["color"] = marker.colour_hex
            if marker.kind:
                m_attrs["comment"] = marker.kind
            ET.SubElement(markers_el, "Marker", m_attrs)

    # 4. Scenes (Session View / Clip Launcher)
    scenes_el = ET.SubElement(project_el, "Scenes")
    for scene in plan.scenes:
        sc_id = alloc.scene_id(scene.scene_id)
        sc_attrs: dict[str, str] = {
            "id": sc_id,
            "name": scene.name,
        }
        if scene.colour_hex:
            sc_attrs["color"] = scene.colour_hex
        sc_el = ET.SubElement(scenes_el, "Scene", sc_attrs)
        sc_lanes_el = ET.SubElement(sc_el, "Lanes", {"timeUnit": "beats"})

        for slot in scene.slots:
            owner_trk = tracks_by_id.get(slot.track_id)
            if owner_trk is not None and owner_trk.track_type == "kit":
                if eff_kit_mode in ("both", "group-audio"):
                    hits_map = (
                        slot.clip.drum_audio_hits
                        if isinstance(slot.clip, NoteClipPlan)
                        else {}
                    )
                    for drum in owner_trk.kit_drums:
                        if drum.drum_type != "sample":
                            continue
                        drum_key = f"{owner_trk.track_id}_d{drum.drum_index}"
                        drum_ref = alloc.resolve_target("track", drum_key, expected_kind="track")
                        d_slot_el = _append_clip_slot_element(
                            sc_lanes_el,
                            track_ref=drum_ref,
                            has_stop=slot.has_stop,
                        )
                        if isinstance(slot.clip, NoteClipPlan):
                            drum_hits = hits_map.get(drum.drum_index, ())
                            cont_el = _build_kit_drum_container_clip_element(
                                drum,
                                drum_hits,
                                bpm=plan.bpm,
                                clip_name=slot.clip.name or drum.name,
                                colour_hex=slot.clip.colour_hex,
                                time_beats=0.0,
                                duration_beats=slot.clip.duration_beats,
                                play_start_beats=slot.clip.play_start_beats,
                                loop_start_beats=slot.clip.loop_start_beats,
                                loop_end_beats=slot.clip.loop_end_beats,
                                enable=slot.clip.enable,
                                bundle_audio=eff_bundle_audio,
                            )
                            if cont_el is not None:
                                d_slot_el.append(cont_el)

                if eff_kit_mode in ("both", "group-notes"):
                    notes_key = f"{owner_trk.track_id}_midi"
                    notes_ref = alloc.resolve_target("track", notes_key, expected_kind="track")
                    n_slot_el = _append_clip_slot_element(
                        sc_lanes_el,
                        track_ref=notes_ref,
                        has_stop=slot.has_stop,
                    )
                    if isinstance(slot.clip, NoteClipPlan):
                        n_slot_el.append(
                            _build_note_clip_element(
                                slot.clip,
                                time_beats=0.0,
                                duration_beats=slot.clip.duration_beats,
                                play_start_beats=slot.clip.play_start_beats,
                                loop_start_beats=slot.clip.loop_start_beats,
                                loop_end_beats=slot.clip.loop_end_beats,
                                enable=slot.clip.enable,
                                ids=alloc,
                                owner_key=owner_trk.track_id,
                                include_param_envelopes=False,
                            )
                        )
                continue

            trk_ref = alloc.resolve_target("track", slot.track_id, expected_kind="track")
            slot_el = _append_clip_slot_element(
                sc_lanes_el,
                track_ref=trk_ref,
                has_stop=slot.has_stop,
            )
            if slot.clip is not None:
                if isinstance(slot.clip, NoteClipPlan):
                    slot_el.append(
                        _build_note_clip_element(
                            slot.clip,
                            time_beats=0.0,
                            duration_beats=slot.clip.duration_beats,
                            play_start_beats=slot.clip.play_start_beats,
                            loop_start_beats=slot.clip.loop_start_beats,
                            loop_end_beats=slot.clip.loop_end_beats,
                            enable=slot.clip.enable,
                            ids=alloc,
                            owner_key=slot.track_id,
                        )
                    )
                elif isinstance(slot.clip, AudioClipPlan):
                    slot_el.append(
                        _build_audio_clip_element(
                            slot.clip,
                            time_beats=0.0,
                            duration_beats=slot.clip.duration_beats,
                            play_start_beats=slot.clip.play_start_beats,
                            loop_start_beats=slot.clip.loop_start_beats,
                            loop_end_beats=slot.clip.loop_end_beats,
                            enable=slot.clip.enable,
                            bundle_audio=eff_bundle_audio,
                            ids=alloc,
                            owner_key=slot.track_id,
                        )
                    )

    return project_el, alloc


def build_metadata_element(plan: SongPlan) -> ET.Element:
    """Build the `<MetaData>` XML element summarizing title, firmware, scale, swing, and conversion notices."""
    meta_el = ET.Element("MetaData")
    title_el = ET.SubElement(meta_el, "Title")
    title_el.text = plan.title or "Untitled"

    fw = plan.firmware_version or "unknown"
    scale_label = plan.scale_name or "custom"
    mode_str = ",".join(str(m) for m in plan.mode_notes)
    lines: list[str] = [
        f"Converted by {APPLICATION_NAME} {__version__} (firmware={fw}, bpm={fmt_float(plan.bpm)})",
        f"Scale: {scale_label} (root={plan.root_note}, mode=[{mode_str}])",
        f"Swing: amount={plan.swing_amount}, interval={plan.swing_interval}",
    ]
    if plan.notices:
        lines.append(f"Notices ({len(plan.notices)}):")
        for notice in plan.notices:
            lines.append(f"- [{notice.code}] {notice.message}")

    comment_el = ET.SubElement(meta_el, "Comment")
    comment_el.text = "\n".join(lines)
    return meta_el


def serialize_xml_element(element: ET.Element) -> str:
    """Serialize an ElementTree root element deterministically to a UTF-8 XML string."""
    tree_copy = ET.fromstring(ET.tostring(element, encoding="utf-8"))
    ET.indent(tree_copy, space="  ")
    body = ET.tostring(tree_copy, encoding="unicode")
    return f'<?xml version="1.0" encoding="UTF-8"?>\n{body}\n'


def build_project_xml(
    plan: SongPlan,
    *,
    kit_mode: str | None = None,
    bundle_audio: bool | None = None,
) -> str:
    """Build and serialize `project.xml` for `plan`."""
    project_el, _ = build_project_element(
        plan,
        kit_mode=kit_mode,
        bundle_audio=bundle_audio,
    )
    return serialize_xml_element(project_el)


def build_metadata_xml(plan: SongPlan) -> str:
    """Build and serialize `metadata.xml` for `plan`."""
    meta_el = build_metadata_element(plan)
    return serialize_xml_element(meta_el)
