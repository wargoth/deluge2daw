"""Deluge Song Intermediate Representation (IR) frozen dataclasses and notice collection."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import IntEnum


class FillMode(IntEnum):
    """Deluge note fill condition modes (definitions_cxx.hpp:727-731)."""

    OFF = 0
    NOT_FILL = 1
    FILL = 2


@dataclass(frozen=True)
class ParseNotice:
    """Warning or informational notice recorded while parsing a Deluge song XML."""

    code: str
    message: str
    level: str = "warning"
    context: str = ""


class NoticeCollector:
    """Mutable collector used during parsing to accumulate warnings and notices."""

    def __init__(self) -> None:
        self._items: list[ParseNotice] = []

    def warn(self, code: str, message: str, context: str = "") -> None:
        self._items.append(ParseNotice(code=code, message=message, level="warning", context=context))

    def info(self, code: str, message: str, context: str = "") -> None:
        self._items.append(ParseNotice(code=code, message=message, level="notice", context=context))

    @property
    def warnings(self) -> tuple[ParseNotice, ...]:
        return tuple(n for n in self._items if n.level == "warning")

    @property
    def notices(self) -> tuple[ParseNotice, ...]:
        return tuple(self._items)


@dataclass(frozen=True)
class IteranceSpec:
    """Deluge note iterance condition (model/iterance/iterance.h:26-68).

    When divisor == 0:
      - step_bits == 0 -> OFF
      - step_bits == 1 -> FIRST
      - step_bits == 2 -> LAST
    When 1 <= divisor <= 8:
      - step_bits is an 8-bit mask where bit i is active on pass (repeat_count % divisor == i).
    """

    divisor: int = 0
    step_bits: int = 0

    @property
    def is_off(self) -> bool:
        return self.divisor == 0 and self.step_bits == 0

    @property
    def is_first(self) -> bool:
        return self.divisor == 0 and self.step_bits == 1

    @property
    def is_last(self) -> bool:
        return self.divisor == 0 and self.step_bits == 2

    def to_int(self) -> int:
        return ((self.divisor & 0xFF) << 8) | (self.step_bits & 0xFF)

    @classmethod
    def from_int(cls, value: int) -> IteranceSpec:
        divisor = (value >> 8) & 0xFF
        step = value & 0xFF
        if (divisor == 0 and step not in (1, 2)) or divisor > 8:
            return DEFAULT_ITERANCE
        return cls(divisor=divisor, step_bits=step)

    def passes_check(self, repeat_count: int, ending: bool = False) -> bool:
        if self.divisor == 0:
            if self.step_bits == 0:
                return True
            if self.step_bits == 1:
                return repeat_count == 0
            return ending
        step_idx = repeat_count % self.divisor
        return bool((self.step_bits >> step_idx) & 1)


DEFAULT_ITERANCE = IteranceSpec(0, 0)
FIRST_ITERANCE = IteranceSpec(0, 1)
LAST_ITERANCE = IteranceSpec(0, 2)
CUSTOM_1OF1_ITERANCE = IteranceSpec(1, 1)


@dataclass(frozen=True)
class NoteEvent:
    """Single note event inside a Deluge NoteRow (all positions and lengths in ticks)."""

    pos_ticks: int
    length_ticks: int
    velocity: int = 64
    lift: int = 64
    probability: int = 20
    prob_prev_linked: bool = False
    iterance: IteranceSpec = DEFAULT_ITERANCE
    fill: int = int(FillMode.OFF)


@dataclass(frozen=True)
class ParamPoint:
    """Single automation node on a Deluge AutoParam timeline."""

    pos_ticks: int
    value: int
    is_interpolated: bool = False


@dataclass(frozen=True)
class ParamCurve:
    """Deluge AutoParam value (signed 32-bit int) plus optional automation nodes."""

    name: str
    current_value: int
    points: tuple[ParamPoint, ...] = ()

    @property
    def is_automated(self) -> bool:
        return len(self.points) > 0


@dataclass(frozen=True)
class MpePoint:
    """Unpacked expression / MPE automation point with bipolar 7-bit (-64..63) and unipolar (0..127) values."""

    pos_ticks: int
    value: int
    bipolar_7bit: int
    unipolar_7bit: int
    is_interpolated: bool = False


@dataclass(frozen=True)
class ExpressionData:
    """Clip-level or NoteRow-level MPE / expression curves (pitchBend, yExpression, pressure)."""

    pitch_bend: ParamCurve | None = None
    y_expression: ParamCurve | None = None
    pressure: ParamCurve | None = None
    pitch_bend_points: tuple[MpePoint, ...] = ()
    y_expression_points: tuple[MpePoint, ...] = ()
    pressure_points: tuple[MpePoint, ...] = ()


@dataclass(frozen=True)
class PatchCable:
    """Modulation patch cable connecting a source to a parameter destination."""

    source: str
    destination: str
    amount: int
    amount_curve: ParamCurve | None = None
    polarity: str = ""
    range_adjustable: str = ""


@dataclass(frozen=True)
class ModKnob:
    """Deluge gold knob assignment (`<modKnob>`)."""

    controls_param: str
    patch_amount_from_source: str | None = None
    patch_amount_from_second_source: str | None = None
    cc: int | None = None
    channel: int | None = None


@dataclass(frozen=True)
class ArpSpec:
    """Deluge arpeggiator configuration (`<arpeggiator>`)."""

    mode: str = "off"
    sync_level: int = 7
    sync_type: int = 0
    num_octaves: int = 2
    arp_mode: str = "off"
    note_mode: str = "up"
    octave_mode: str = "up"
    chord_type: int = 0
    step_repeat: int = 1
    kit_arp: bool = False
    mpe_velocity: str = "off"
    raw_attrs: dict[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class SampleZone:
    """Sample playback zone bounds in sample frames (`<zone>`)."""

    start_sample_pos: int = 0
    end_sample_pos: int = 0
    start_loop_pos: int = 0
    end_loop_pos: int = 0


@dataclass(frozen=True)
class SampleRange:
    """Multisample keyzone entry (`<sampleRange>`)."""

    range_top_note: int | None = None
    file_name: str = ""
    transpose: int = 0
    cents: int = 0
    zone: SampleZone = field(default_factory=SampleZone)


@dataclass(frozen=True)
class OscSpec:
    """Synth or drum oscillator specification (`<osc1>`, `<osc2>`)."""

    index: int = 1
    osc_type: str = "saw"
    transpose: int = 0
    cents: int = 0
    retrig_phase: int = -1
    oscillator_sync: bool = False
    loop_mode: str = "cut"
    reversed: bool = False
    time_stretch_enable: bool = False
    time_stretch_amount: int = 0
    linear_interpolation: bool = False
    file_name: str = ""
    zone: SampleZone = field(default_factory=SampleZone)
    sample_ranges: tuple[SampleRange, ...] = ()


@dataclass(frozen=True)
class LfoSpec:
    """LFO configuration (`<lfo1>`..`<lfo4>`)."""

    index: int = 1
    lfo_type: str = "triangle"
    sync_level: int = 0
    sync_type: int = 0


@dataclass(frozen=True)
class UnisonSpec:
    """Unison configuration (`<unison>`)."""

    num: int = 1
    detune: int = 8
    spread: int = 0


@dataclass(frozen=True)
class DelaySpec:
    """Delay static attributes (`<delay>`)."""

    ping_pong: bool = True
    analog: bool = False
    sync_level: int = 7
    sync_type: int = 0


@dataclass(frozen=True)
class SidechainSpec:
    """Sidechain envelope static attributes (`<sidechain>` / legacy `<compressor>`)."""

    attack: int = 327244
    release: int = 936
    sync_level: int = 6
    sync_type: int = 0
    volume: int = 0
    shape: int = 0


@dataclass(frozen=True)
class CompressorSpec:
    """Audio compressor static attributes (`<audioCompressor>` / `<songCompressor>`)."""

    attack: int = 0
    release: int = 0
    thresh: int = 0
    ratio: int = 0
    comp_hpf: int = 0
    comp_blend: int = 2147483647


@dataclass(frozen=True)
class StutterSpec:
    """Stutter configuration attributes (`<stutter>`)."""

    quantized: bool = True
    reversed: bool = False
    ping_pong: bool = False


@dataclass(frozen=True)
class ReverbSpec:
    """Song-level reverb configuration (`<reverb>`)."""

    room_size: int = 1288489856
    dampening: int = 1546188288
    width: int = 2147483647
    hpf: int = 0
    lpf: int = 2147483647
    pan: int = 0
    model: int = 1
    sidechain: SidechainSpec | None = None


@dataclass(frozen=True)
class ScaleSpec:
    """Song root note and scale mode intervals (`rootNote` + `<modeNotes>`)."""

    root_note: int = 0
    mode_notes: tuple[int, ...] = (0, 2, 4, 5, 7, 9, 11)
    scale_name: str = ""


@dataclass(frozen=True)
class Section:
    """Deluge session section (`<section id="..." numRepeats="..." />`)."""

    id: int
    num_repeats: int = 0


@dataclass(frozen=True)
class ClipInstance:
    """Arrangement clip instance on an OutputTrack timeline."""

    pos_ticks: int
    length_ticks: int
    clip_index: int | None
    is_arrangement_only: bool = False
    raw_clip_code: int = 0
    output_index: int | None = None


@dataclass(frozen=True)
class DrumSource:
    """Base class for a drum entry inside `<kit><soundSources>`."""

    drum_index: int = 0
    name: str = ""
    drum_type: str = ""
    polyphonic: str = "poly"
    choke: bool = False
    default_params: dict[str, ParamCurve] = field(default_factory=dict)
    active_params: dict[str, ParamCurve] = field(default_factory=dict)
    arpeggiator: ArpSpec | None = None
    mod_knobs: tuple[ModKnob, ...] = ()
    patch_cables: tuple[PatchCable, ...] = ()


@dataclass(frozen=True)
class SampleDrum(DrumSource):
    """Sample-based SoundDrum inside a Kit."""

    drum_type: str = "sample"
    file_name: str = ""
    loop_mode: str = "once"
    reversed: bool = False
    time_stretch_enable: bool = False
    time_stretch_amount: int = 0
    linear_interpolation: bool = False
    transpose: int = 0
    cents: int = 0
    zone: SampleZone = field(default_factory=SampleZone)
    sample_ranges: tuple[SampleRange, ...] = ()
    osc1: OscSpec = field(default_factory=lambda: OscSpec(index=1, osc_type="sample"))
    osc2: OscSpec = field(default_factory=lambda: OscSpec(index=2, osc_type="none"))
    sidechain_send: int = 0
    mode: str = "subtractive"
    lpf_mode: str = "24dB"
    hpf_mode: str = "HPLadder"
    mod_fx_type: str = "none"
    filter_route: str = "H2L"
    clipping_amount: int = 0
    delay: DelaySpec | None = None
    sidechain: SidechainSpec | None = None
    audio_compressor: CompressorSpec | None = None
    stutter: StutterSpec | None = None


@dataclass(frozen=True)
class SynthDrum(DrumSource):
    """Synthesizer-based SoundDrum inside a Kit."""

    drum_type: str = "synth"
    mode: str = "subtractive"
    transpose: int = 0
    cents: int = 0
    sidechain_send: int = 0
    osc1: OscSpec = field(default_factory=lambda: OscSpec(index=1))
    osc2: OscSpec = field(default_factory=lambda: OscSpec(index=2, osc_type="none"))
    lfo1: LfoSpec | None = None
    lfo2: LfoSpec | None = None
    unison: UnisonSpec | None = None
    lpf_mode: str = "24dB"
    hpf_mode: str = "HPLadder"
    mod_fx_type: str = "none"
    filter_route: str = "H2L"
    clipping_amount: int = 0
    delay: DelaySpec | None = None
    sidechain: SidechainSpec | None = None
    audio_compressor: CompressorSpec | None = None
    stutter: StutterSpec | None = None


@dataclass(frozen=True)
class MidiDrum(DrumSource):
    """MIDI note output drum (`<midiOutput>`) inside a Kit."""

    drum_type: str = "midi"
    channel: int = 0
    note: int = 60


@dataclass(frozen=True)
class GateDrum(DrumSource):
    """CV gate output drum (`<gateOutput>`) inside a Kit."""

    drum_type: str = "gate"
    channel: int = 0


@dataclass(frozen=True)
class OutputTrack:
    """Base class for a Deluge song output track (`<instruments>` child)."""

    output_index: int = 0
    name: str = ""
    output_type: str = ""
    colour: int = 0
    is_muted_in_arrangement: bool = False
    is_soloing_in_arrangement: bool = False
    is_armed_for_recording: bool = False
    clip_instances: tuple[ClipInstance, ...] = ()
    active_clip_index: int | None = None
    active_clip_is_arrangement_only: bool = False
    default_params: dict[str, ParamCurve] = field(default_factory=dict)
    active_params: dict[str, ParamCurve] = field(default_factory=dict)
    arpeggiator: ArpSpec | None = None
    default_arpeggiator: ArpSpec | None = None
    mod_knobs: tuple[ModKnob, ...] = ()
    patch_cables: tuple[PatchCable, ...] = ()
    lpf_mode: str = "24dB"
    hpf_mode: str = "HPLadder"
    mod_fx_type: str = "none"
    filter_route: str = "H2L"
    clipping_amount: int = 0
    sidechain_send: int = 0
    delay: DelaySpec | None = None
    sidechain: SidechainSpec | None = None
    audio_compressor: CompressorSpec | None = None
    stutter: StutterSpec | None = None


@dataclass(frozen=True)
class SoundOutput(OutputTrack):
    """Synth output track (`<sound>`)."""

    output_type: str = "sound"
    preset_name: str = ""
    preset_folder: str = "SYNTHS"
    preset_slot: int | None = None
    preset_sub_slot: int = -1
    polyphonic: str = "poly"
    voice_priority: int = 1
    mode: str = "subtractive"
    transpose: int = 0
    cents: int = 0
    sidechain_send: int = 0
    max_voices: int = 8
    osc1: OscSpec = field(default_factory=lambda: OscSpec(index=1))
    osc2: OscSpec = field(default_factory=lambda: OscSpec(index=2, osc_type="none"))
    lfo1: LfoSpec | None = None
    lfo2: LfoSpec | None = None
    lfo3: LfoSpec | None = None
    lfo4: LfoSpec | None = None
    unison: UnisonSpec | None = None
    raw_sound_xml: str = field(default="", compare=False, repr=False)


@dataclass(frozen=True)
class KitOutput(OutputTrack):
    """Drum kit output track (`<kit>`)."""

    output_type: str = "kit"
    preset_name: str = ""
    preset_folder: str = "KITS"
    preset_slot: int | None = None
    preset_sub_slot: int = -1
    drums: tuple[DrumSource, ...] = ()
    selected_drum_index: int | None = None

    @property
    def sound_sources(self) -> tuple[DrumSource, ...]:
        return self.drums


@dataclass(frozen=True)
class AudioOutput(OutputTrack):
    """Audio track output (`<audioTrack>`)."""

    output_type: str = "audio"
    mode: str = "Sampler"
    input_channel: str = "left"
    output_recording_index: int = 0


@dataclass(frozen=True)
class MidiOutput(OutputTrack):
    """MIDI / MPE output (`<midi>`, `<midiChannel>`, `<mpeZone>`)."""

    output_type: str = "midi"
    channel: int = 0
    suffix: int = -1
    mpe_zone: str | None = None


@dataclass(frozen=True)
class CvOutput(OutputTrack):
    """CV channel output (`<cvChannel>`)."""

    output_type: str = "cv"
    channel: int = 0


@dataclass(frozen=True)
class NoteRow:
    """Single row of notes in an InstrumentClip (`<noteRow>`)."""

    row_index: int = 0
    y: int | None = None
    drum_index: int | None = None
    raw_drum_index: int | None = None
    muted: bool = False
    colour_offset: int = 0
    length_ticks: int | None = None
    sequence_direction: str = "obey_parent"
    encoding_used: str = "none"
    notes: tuple[NoteEvent, ...] = ()
    sound_params: dict[str, ParamCurve] = field(default_factory=dict)
    patch_cables: tuple[PatchCable, ...] = ()
    expression_data: ExpressionData | None = None
    bend_range: int | None = None

    @property
    def loop_length(self) -> int | None:
        return self.length_ticks


@dataclass(frozen=True)
class SessionClip:
    """Base class for a Deluge clip (`<instrumentClip>` or `<audioClip>`)."""

    clip_index: int = 0
    is_arrangement_only: bool = False
    clip_type: str = ""
    name: str = ""
    output_index: int | None = None
    output_name: str = ""
    length_ticks: int = 384
    section: int = 255
    is_playing: bool = False
    is_soloing: bool = False
    is_armed_for_recording: bool = False
    colour_offset: int = 0
    sequence_direction: str = "forward"
    launch_style: str = "default"
    params: dict[str, ParamCurve] = field(default_factory=dict)


@dataclass(frozen=True)
class InstrumentClip(SessionClip):
    """Instrument clip (`<instrumentClip>`) belonging to a Sound, Kit, MIDI, or CV output."""

    clip_type: str = "instrument"
    instrument_preset_name: str = ""
    instrument_preset_folder: str = ""
    instrument_preset_slot: int | None = None
    instrument_preset_sub_slot: int = -1
    target_output_type: str = "sound"
    midi_channel: int | None = None
    midi_channel_suffix: int = -1
    midi_bank: int | None = None
    midi_sub: int | None = None
    midi_pgm: int | None = None
    cv_channel: int | None = None
    in_key_mode: bool = True
    arpeggiator: ArpSpec | None = None
    sound_params: dict[str, ParamCurve] = field(default_factory=dict)
    kit_params: dict[str, ParamCurve] = field(default_factory=dict)
    patch_cables: tuple[PatchCable, ...] = ()
    expression_data: ExpressionData | None = None
    bend_range: int = 2
    bend_range_mpe: int = 48
    note_rows: tuple[NoteRow, ...] = ()
    raw_sound_params_xml: str = field(default="", compare=False, repr=False)
    raw_arpeggiator_xml: str = field(default="", compare=False, repr=False)


@dataclass(frozen=True)
class AudioClip(SessionClip):
    """Audio clip (`<audioClip>`) belonging to an AudioOutput."""

    clip_type: str = "audio"
    track_name: str = ""
    file_path: str = ""
    start_sample_pos: int = 0
    end_sample_pos: int = 0
    pitch_speed_independent: bool = False
    linear_interpolation: bool = False
    reversed: bool = False
    attack: int = -2147483648
    priority: int = 1
    transpose: int = 0
    cents: int = 0
    overdubs_should_clone_audio_track: bool = False
    overdubs: bool = False
    play_start_ticks: int = 0


@dataclass(frozen=True)
class DelugeSong:
    """Top-level parsed Deluge song IR (`<song>`)."""

    firmware_version: str = ""
    earliest_compatible_firmware: str = ""
    bpm: float = 120.0
    ppq: int = 96
    time_per_timer_tick: int = 229
    timer_tick_fraction: int = -1342177280
    input_tick_magnitude: int = 2
    song_params_tempo_bpm: float | None = None
    swing_amount: int = 0
    swing_interval: int = 7
    session_layout: int = 0
    arranger_loop_start_ticks: int = 0
    arranger_loop_end_ticks: int = 0
    arranger_loop_active: bool = False
    scale: ScaleSpec = field(default_factory=ScaleSpec)
    reverb: ReverbSpec | None = None
    delay: DelaySpec | None = None
    sidechain: SidechainSpec | None = None
    audio_compressor: CompressorSpec | None = None
    song_params: dict[str, ParamCurve] = field(default_factory=dict)
    sections: tuple[Section, ...] = ()
    outputs: tuple[OutputTrack, ...] = ()
    session_clips: tuple[SessionClip, ...] = ()
    arrangement_only_clips: tuple[SessionClip, ...] = ()
    warnings: tuple[ParseNotice, ...] = ()
    notices: tuple[ParseNotice, ...] = ()
    lpf_mode: str = "24dB"
    hpf_mode: str = "HPLadder"
    filter_route: str = "H2L"
    mod_fx_type: str = "none"
    clipping_amount: int = 0
    stutter: StutterSpec | None = None
