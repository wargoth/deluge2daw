"""Target-neutral semantic Intermediate Representation (`SongPlan`) in beats."""

from __future__ import annotations

from dataclasses import dataclass, field

from deluge2daw.deluge.ir import (
    DEFAULT_ITERANCE,
    ArpSpec,
    FillMode,
    IteranceSpec,
    ParseNotice,
)


@dataclass(frozen=True)
class ConversionNotice:
    """Warning or informational notice emitted during parsing or semantic transformation."""

    code: str
    message: str
    level: str = "warning"
    context: str = ""

    @classmethod
    def from_parse_notice(cls, notice: ParseNotice) -> ConversionNotice:
        return cls(
            code=notice.code,
            message=notice.message,
            level=notice.level,
            context=notice.context,
        )


@dataclass(frozen=True)
class MpePointPlan:
    """Per-note MPE or expression automation point in beats (relative to note start; outgoing interpolation)."""

    time_beats: float
    value: float
    raw_value: int = 0
    bipolar_7bit: int = 0
    unipolar_7bit: int = 0
    is_interpolated: bool = False


@dataclass(frozen=True)
class EnvelopePointPlan:
    """Clip-level or track-level automation envelope node in beats (outgoing interpolation)."""

    time_beats: float
    value: float
    raw_value: int = 0
    is_interpolated: bool = False


@dataclass(frozen=True)
class EnvelopePlan:
    """Automation envelope or static per-clip override curve on a clip or track."""

    param_name: str
    target_kind: str = "param"
    unit: str = "normalized"
    points: tuple[EnvelopePointPlan, ...] = ()
    is_static_override: bool = False
    drum_index: int | None = None
    channel: int = 0
    controller: int | None = None


@dataclass(frozen=True)
class NotePlan:
    """Unrolled note event in beats with velocity, release velocity, probability, fill, and MPE."""

    pitch: int
    start_beats: float
    duration_beats: float
    velocity: int = 64
    lift: int = 64
    probability: float = 1.0
    prob_prev_linked: bool = False
    fill_mode: int = int(FillMode.OFF)
    is_fill: bool = False
    is_not_fill: bool = False
    is_enabled: bool = True
    iterance: IteranceSpec = DEFAULT_ITERANCE
    drum_index: int | None = None
    row_index: int = 0
    channel: int = 0
    pitch_bend_points: tuple[MpePointPlan, ...] = ()
    timbre_points: tuple[MpePointPlan, ...] = ()
    pressure_points: tuple[MpePointPlan, ...] = ()

    @property
    def vel_norm(self) -> float:
        return max(0.0, min(1.0, self.velocity / 127.0))

    @property
    def rel_norm(self) -> float:
        return max(0.0, min(1.0, self.lift / 127.0))


@dataclass(frozen=True)
class SampleAssetPlan:
    """Resolved audio sample metadata and relative archive paths."""

    deluge_path: str
    resolved_path: str | None = None
    archive_path: str = ""
    reversed_archive_path: str = ""
    exists: bool = False
    channels: int = 2
    sample_rate: int = 44100
    num_frames: int = 0
    duration_sec: float = 0.0
    bit_depth: int = 16
    format: str = "wav"
    reversed_variant_needed: bool = False
    forward_variant_needed: bool = True
    bundle_in_audio_dir: bool = True


@dataclass(frozen=True)
class NoteClipPlan:
    """Unrolled instrument/note clip plan in beats."""

    clip_id: str
    name: str
    track_id: str
    output_index: int
    source_clip_index: int
    is_arrangement_only: bool = False
    section_index: int = 255
    colour_hex: str = "#808080"
    colour_offset: int = 0
    base_length_beats: float = 4.0
    play_start_beats: float = 0.0
    loop_start_beats: float = 0.0
    loop_end_beats: float = 4.0
    loop_length_beats: float = 4.0
    duration_beats: float = 4.0
    has_first_prelude: bool = False
    had_last_iterance: bool = False
    was_capped: bool = False
    is_solo: bool = False
    is_playing: bool = False
    enable: bool = True
    is_fill_companion: bool = False
    launch_style: str = "default"
    notes: tuple[NotePlan, ...] = ()
    fill_notes: tuple[NotePlan, ...] = ()
    last_iterance_notes: tuple[NotePlan, ...] = ()
    envelopes: tuple[EnvelopePlan, ...] = ()
    bend_range: int = 2
    bend_range_mpe: int = 48
    arp_differs_from_track: bool = False
    param_diffs: dict[str, int] = field(default_factory=dict)
    drum_param_diffs: dict[int, dict[str, int]] = field(default_factory=dict)
    drum_audio_hits: dict[int, tuple[NotePlan, ...]] = field(default_factory=dict)
    drum_loop_length_beats: dict[int, float] = field(default_factory=dict)


@dataclass(frozen=True)
class AudioClipPlan:
    """Audio clip plan in beats with sample bounds and warp parameters."""

    clip_id: str
    name: str
    track_id: str
    output_index: int
    source_clip_index: int
    is_arrangement_only: bool = False
    section_index: int = 255
    colour_hex: str = "#808080"
    colour_offset: int = 0
    length_beats: float = 4.0
    play_start_beats: float = 0.0
    loop_start_beats: float = 0.0
    loop_end_beats: float = 4.0
    duration_beats: float = 4.0
    file_path: str = ""
    sample_asset: SampleAssetPlan | None = None
    start_sample_pos: int = 0
    end_sample_pos: int = 0
    zone_start_sec: float = 0.0
    zone_end_sec: float = 0.0
    pitch_speed_independent: bool = False
    warp_algorithm: str = "repitch"
    reversed: bool = False
    transpose: int = 0
    cents: int = 0
    attack_raw: int = -2147483648
    fade_in_sec: float = 0.0
    overdubs: bool = False
    is_solo: bool = False
    is_playing: bool = False
    enable: bool = True
    envelopes: tuple[EnvelopePlan, ...] = ()
    param_diffs: dict[str, int] = field(default_factory=dict)


@dataclass(frozen=True)
class ClipSlotPlan:
    """Single cell in a Session View / Clip Launcher scene row."""

    track_id: str
    scene_index: int
    clip: NoteClipPlan | AudioClipPlan | None = None
    companion_clip: NoteClipPlan | None = None
    has_stop: bool = True


@dataclass(frozen=True)
class ScenePlan:
    """Session View / Clip Launcher scene row mapped from a Deluge section."""

    scene_id: str
    scene_index: int
    section_id: int
    name: str
    base_name: str = ""
    sub_index: int = 0
    colour_hex: str = "#808080"
    num_repeats: int = 0
    repeat_annotation: str = ""
    is_fill_scene: bool = False
    is_spill_scene: bool = False
    slots: tuple[ClipSlotPlan, ...] = ()


@dataclass(frozen=True)
class ArrangerClipPlan:
    """Arrangement timeline clip placement."""

    instance_id: str
    track_id: str
    output_index: int
    start_beats: float
    length_beats: float
    end_beats: float
    is_arrangement_only: bool = False
    is_white_clip: bool = False
    source_clip_index: int | None = None
    is_looped: bool = False
    play_start_beats: float = 0.0
    loop_start_beats: float = 0.0
    loop_end_beats: float = 4.0
    is_muted_in_arrangement: bool = False
    clip: NoteClipPlan | AudioClipPlan | None = None


@dataclass(frozen=True)
class MarkerPlan:
    """Arrangement timeline locator / marker in beats."""

    marker_id: str
    time_beats: float
    name: str
    colour_hex: str = "#808080"
    kind: str = "section"


@dataclass(frozen=True)
class KitDrumPlan:
    """Single drum source inside a Kit track plan (`pad_note = 36 + drum_index`)."""

    drum_index: int
    pad_note: int
    name: str
    drum_type: str
    choke: bool = False
    muted: bool = False
    volume_linear: float = 1.0
    pan_norm: float = 0.0
    file_name: str = ""
    sample_asset: SampleAssetPlan | None = None
    loop_mode: str = "once"
    reversed: bool = False
    time_stretch_enable: bool = False
    transpose: int = 0
    cents: int = 0
    zone_start_sample: int = 0
    zone_end_sample: int = 0
    zone_start_sec: float = 0.0
    zone_end_sec: float = 0.0
    midi_channel: int = 0
    midi_note: int = 60
    gate_channel: int = 0
    active_params: dict[str, int] = field(default_factory=dict)
    synth_mode: str = "subtractive"
    osc1_type: str = "saw"
    osc1_transpose: int = 0
    osc1_cents: int = 0
    osc1_file_name: str = ""
    osc2_type: str = "none"
    osc2_transpose: int = 0
    osc2_cents: int = 0
    osc2_file_name: str = ""
    lpf_mode: str = "24dB"
    hpf_mode: str = "HPLadder"
    arpeggiator: ArpSpec | None = None


@dataclass(frozen=True)
class Vst3ParameterPlan:
    """Automatable VST3 plugin parameter declared under `<Vst3Plugin><Parameters>`."""

    param_key: str
    apvts_id: str
    vst3_param_id: int
    name: str
    value: float
    min_value: float = 0.0
    max_value: float = 1.0
    unit: str = "normalized"


@dataclass(frozen=True)
class DevicePlan:
    """Target-neutral instrument, note FX, or audio FX device specification."""

    device_id: str
    device_type: str
    device_name: str
    device_role: str = "audioFX"
    enabled: bool = True
    params: dict[str, float | int | str | bool] = field(default_factory=dict)
    vst3_parameters: tuple[Vst3ParameterPlan, ...] = ()


@dataclass(frozen=True)
class PluginStateAssetPlan:
    """Embedded VST3 plugin preset state payload bundled inside a `.dawproject` archive."""

    device_id: str
    track_id: str
    archive_path: str
    class_id: str
    state_xml: str
    preset_bytes: bytes
    embedded_assets: tuple[str, ...] = ()


@dataclass(frozen=True)
class TrackPlan:
    """Target-neutral track specification in `SongPlan`."""

    track_id: str
    output_index: int
    name: str
    track_type: str
    content_type: str
    colour_hex: str = "#808080"
    deluge_colour: int = 0
    is_muted: bool = False
    is_solo: bool = False
    volume_linear: float = 1.0
    pan_norm: float = 0.0
    reverb_send_linear: float = 0.0
    delay_send_linear: float = 0.0
    has_reverb_send: bool = False
    has_delay_send: bool = False
    midi_channel: int | None = None
    cv_channel: int | None = None
    preset_name: str = ""
    preset_folder: str = ""
    active_clip_index: int | None = None
    active_params: dict[str, int] = field(default_factory=dict)
    arpeggiator: ArpSpec | None = None
    kit_drums: tuple[KitDrumPlan, ...] = ()
    devices: tuple[DevicePlan, ...] = ()
    session_clips: tuple[NoteClipPlan | AudioClipPlan, ...] = ()
    arrangement_only_clips: tuple[NoteClipPlan | AudioClipPlan, ...] = ()
    arrangement_instances: tuple[ArrangerClipPlan, ...] = ()
    envelopes: tuple[EnvelopePlan, ...] = ()
    child_tracks: tuple[TrackPlan, ...] = ()
    synth_mode: str = "subtractive"
    polyphonic: str = "poly"
    transpose: int = 0
    cents: int = 0
    osc1_type: str = "saw"
    osc1_transpose: int = 0
    osc1_cents: int = 0
    osc1_file_name: str = ""
    osc2_type: str = "none"
    osc2_transpose: int = 0
    osc2_cents: int = 0
    osc2_file_name: str = ""
    lpf_mode: str = "24dB"
    hpf_mode: str = "HPLadder"


@dataclass(frozen=True)
class SongPlan:
    """Top-level target-neutral song plan consumed by DAWproject and Ableton writers."""

    title: str = "Untitled"
    firmware_version: str = ""
    bpm: float = 120.0
    ppq: int = 96
    time_sig_numerator: int = 4
    time_sig_denominator: int = 4
    swing_amount: int = 0
    swing_interval: int = 7
    session_layout: int = 0
    root_note: int = 0
    mode_notes: tuple[int, ...] = (0, 2, 4, 5, 7, 9, 11)
    scale_name: str = ""
    arranger_loop_active: bool = False
    arranger_loop_start_beats: float = 0.0
    arranger_loop_end_beats: float = 0.0
    kit_mode: str = "both"
    synth_plugin: str = "deluge-vst"
    fx_plugin: str = "deluge-fx"
    bundle_audio: bool = True
    tracks: tuple[TrackPlan, ...] = ()
    scenes: tuple[ScenePlan, ...] = ()
    arrangement_clips: tuple[ArrangerClipPlan, ...] = ()
    markers: tuple[MarkerPlan, ...] = ()
    samples: tuple[SampleAssetPlan, ...] = ()
    plugin_states: tuple[PluginStateAssetPlan, ...] = ()
    devices: tuple[DevicePlan, ...] = ()
    return_tracks: tuple[TrackPlan, ...] = ()
    notices: tuple[ConversionNotice, ...] = ()
