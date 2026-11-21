"""Hex string unpackers for Deluge notes, clipInstances, paramManager automation, and MPE expression."""

from __future__ import annotations

import xml.etree.ElementTree as ET

from deluge2daw.deluge.ir import (
    CUSTOM_1OF1_ITERANCE,
    DEFAULT_ITERANCE,
    FIRST_ITERANCE,
    LAST_ITERANCE,
    ClipInstance,
    ExpressionData,
    FillMode,
    IteranceSpec,
    MpePoint,
    NoteEvent,
    ParamCurve,
    ParamPoint,
)

MAX_SEQUENCE_LENGTH = 2147483647  # 0x7FFFFFFF (definitions_cxx.hpp:78)
NUM_PROBABILITY_VALUES = 20  # kNumProbabilityValues (definitions_cxx.hpp:709)
DEFAULT_LIFT_VALUE = 64  # kDefaultLiftValue (definitions_cxx.hpp:725)
OLD_FILL_PROBABILITY_VALUE = 0  # kOldFillProbabilityValue (definitions_cxx.hpp:722)
OLD_NOT_FILL_PROBABILITY_VALUE = 128  # kOldNotFillProbabilityValue (definitions_cxx.hpp:723)

# Strict per-<noteRow> encoding precedence (ALS plan §1.2 / WS1.1, note_row.cpp:3522-3537)
NOTE_ENCODING_PRECEDENCE: tuple[str, ...] = (
    "noteDataWithSplitProb",
    "noteDataWithIteranceAndFill",
    "noteDataWithLift",
    "noteData",
    "notes",
)

NOTE_HEX_LENGTHS: dict[str, int] = {
    "noteData": 20,
    "noteDataWithLift": 22,
    "noteDataWithIteranceAndFill": 26,
    "noteDataWithSplitProb": 28,
}

# Iterance presets table (util/lookuptables/lookuptables.cpp:506-516):
# Index 0 = FIRST (0, 1), Index 1 = LAST (0, 2), Indexes 2..36 = 1of2 through 8of8 (35 entries, total 37)
ITERANCE_PRESETS: tuple[IteranceSpec, ...] = (
    FIRST_ITERANCE,
    LAST_ITERANCE,
    *(
        IteranceSpec(divisor=divisor, step_bits=(1 << step))
        for divisor in range(2, 9)
        for step in range(divisor)
    ),
)
NUM_ITERANCE_PRESETS = len(ITERANCE_PRESETS)  # 37
CUSTOM_ITERANCE_PRESET = NUM_ITERANCE_PRESETS + 1  # 38


def hex_to_int32(hex_chars: str) -> int:
    """Decode an 8-character big-endian hex string into a signed 32-bit integer."""
    val = int(hex_chars, 16) & 0xFFFFFFFF
    if val >= 0x80000000:
        val -= 0x100000000
    return val


def iterance_from_legacy_probability_byte(probability_byte: int) -> IteranceSpec:
    """Port of iteranceFromLegacyProbabilityByte (model/iterance/iterance_migration.cpp:26-36).

    Old preset index (1-based) was encoded as `probability - kNumProbabilityValues`.
    Because FIRST and LAST were prepended to `iterancePresets[]`, old index N sits at `N + 1`.
    """
    idx = probability_byte - NUM_PROBABILITY_VALUES + 1
    if idx < 2 or idx >= NUM_ITERANCE_PRESETS:
        return DEFAULT_ITERANCE
    return ITERANCE_PRESETS[idx]


def iterance_from_legacy_preset_index(preset_index: int) -> IteranceSpec:
    """Port of iteranceFromLegacyPresetIndex (model/iterance/iterance_migration.cpp:38-51)."""
    if preset_index == 0:
        return DEFAULT_ITERANCE
    new_index = preset_index + 2
    if 1 <= new_index <= NUM_ITERANCE_PRESETS:
        return ITERANCE_PRESETS[new_index - 1]
    if new_index == CUSTOM_ITERANCE_PRESET:
        return CUSTOM_1OF1_ITERANCE
    return DEFAULT_ITERANCE


def _decode_legacy_probability_byte(raw_prob: int) -> tuple[int, IteranceSpec, int]:
    """Decode a legacy probability byte (20-hex and 22-hex formats, note_row.cpp:3426-3473).

    Returns (probability_byte, iterance, fill).
    """
    if raw_prob in (OLD_FILL_PROBABILITY_VALUE, OLD_NOT_FILL_PROBABILITY_VALUE):
        fill = int(FillMode.FILL) if raw_prob == OLD_FILL_PROBABILITY_VALUE else int(FillMode.NOT_FILL)
        return NUM_PROBABILITY_VALUES, DEFAULT_ITERANCE, fill
    if NUM_PROBABILITY_VALUES < raw_prob <= NUM_PROBABILITY_VALUES + NUM_ITERANCE_PRESETS:
        iterance = iterance_from_legacy_probability_byte(raw_prob)
        return NUM_PROBABILITY_VALUES, iterance, int(FillMode.OFF)
    return raw_prob, DEFAULT_ITERANCE, int(FillMode.OFF)


def unpack_hex_notes(hex_data: str, encoding: str = "noteDataWithSplitProb") -> tuple[NoteEvent, ...]:
    """Unpack a Deluge note hex string (20, 22, 26, or 28 hex chars per note).

    Ports `NoteRow::readFromFile` (model/note/note_row.cpp:3358-3537) including all firmware guards:
      - `length <= 0 -> 1`
      - `pos < min_pos` or `pos > MAX_SEQUENCE_LENGTH - length` -> skipped
      - `velocity == 0` or `velocity > 127` -> 64
      - `lift == 0` or `lift > 127` -> 64
      - invalid probability -> 20 (100%)
      - invalid fill -> 0 (OFF)
    """
    if encoding not in NOTE_HEX_LENGTHS:
        raise ValueError(f"Unsupported note hex encoding: {encoding!r}")
    note_hex_length = NOTE_HEX_LENGTHS[encoding]

    s = hex_data.strip()
    if len(s) < 2 or s[:2].lower() != "0x":
        return ()
    payload = s[2:]
    if len(payload) < note_hex_length:
        return ()

    events: list[NoteEvent] = []
    min_pos = 0
    num_records = len(payload) // note_hex_length

    for i in range(num_records):
        chunk = payload[i * note_hex_length : (i + 1) * note_hex_length]
        try:
            pos = hex_to_int32(chunk[0:8])
            length = hex_to_int32(chunk[8:16])
            velocity = int(chunk[16:18], 16)

            if note_hex_length == 28:
                lift = int(chunk[18:20], 16)
                if lift == 0 or lift > 127:
                    lift = DEFAULT_LIFT_VALUE
                raw_prob = int(chunk[20:22], 16)
                iterance = IteranceSpec.from_int(int(chunk[22:26], 16))
                fill = int(chunk[26:28], 16)
            elif note_hex_length == 26:
                lift = int(chunk[18:20], 16)
                if lift == 0 or lift > 127:
                    lift = DEFAULT_LIFT_VALUE
                raw_prob = int(chunk[20:22], 16)
                iterance = iterance_from_legacy_preset_index(int(chunk[22:24], 16))
                fill = int(chunk[24:26], 16)
            elif note_hex_length == 22:
                lift = int(chunk[18:20], 16)
                if lift == 0 or lift > 127:
                    lift = DEFAULT_LIFT_VALUE
                raw_prob_in = int(chunk[20:22], 16)
                raw_prob, iterance, fill = _decode_legacy_probability_byte(raw_prob_in)
            else:  # note_hex_length == 20
                raw_prob_in = int(chunk[18:20], 16)
                raw_prob, iterance, fill = _decode_legacy_probability_byte(raw_prob_in)
                lift = DEFAULT_LIFT_VALUE
        except ValueError:
            break

        # Firmware validation guards (note_row.cpp:3485-3501)
        if length <= 0:
            length = 1
        if pos < min_pos or pos > MAX_SEQUENCE_LENGTH - length:
            continue
        if velocity == 0 or velocity > 127:
            velocity = 64
        if (
            (raw_prob & 127) == 0
            or (raw_prob & 127) > NUM_PROBABILITY_VALUES
            or raw_prob >= (NUM_PROBABILITY_VALUES | 128)
        ):
            raw_prob = NUM_PROBABILITY_VALUES
        if fill < int(FillMode.OFF) or fill > int(FillMode.FILL):
            fill = int(FillMode.OFF)

        prob_val = raw_prob & 0x7F
        prob_prev_linked = bool(raw_prob & 0x80) and prob_val < NUM_PROBABILITY_VALUES

        min_pos = pos + length
        events.append(
            NoteEvent(
                pos_ticks=pos,
                length_ticks=length,
                velocity=velocity,
                lift=lift,
                probability=prob_val,
                prob_prev_linked=prob_prev_linked,
                iterance=iterance,
                fill=fill,
            )
        )

    return tuple(events)


def _read_elem_int(elem: ET.Element, key: str, default: int) -> int:
    val_str = elem.get(key)
    if val_str is None:
        child = elem.find(key)
        if child is not None and child.text is not None:
            val_str = child.text.strip()
    if val_str is None or val_str == "":
        return default
    try:
        return int(val_str, 0)
    except ValueError:
        return default


def unpack_legacy_xml_notes(notes_elem: ET.Element) -> tuple[NoteEvent, ...]:
    """Unpack legacy pre-V1.4 `<notes><note pos="..." length="..." velocity="..."/></notes>`."""
    events: list[NoteEvent] = []
    min_pos = 0
    for child in notes_elem:
        if child.tag != "note":
            continue
        pos = _read_elem_int(child, "pos", 0)
        length = _read_elem_int(child, "length", 1)
        velocity = _read_elem_int(child, "velocity", 64)

        if length <= 0:
            length = 1
        if pos < min_pos or pos > MAX_SEQUENCE_LENGTH - length:
            continue
        if velocity <= 0 or velocity > 127:
            velocity = 64

        min_pos = pos + length
        events.append(
            NoteEvent(
                pos_ticks=pos,
                length_ticks=length,
                velocity=velocity,
                lift=DEFAULT_LIFT_VALUE,
                probability=NUM_PROBABILITY_VALUES,
                prob_prev_linked=False,
                iterance=DEFAULT_ITERANCE,
                fill=int(FillMode.OFF),
            )
        )
    return tuple(events)


def unpack_note_row_element(note_row_elem: ET.Element) -> tuple[str, tuple[NoteEvent, ...]]:
    """Select and unpack the highest-precedence note encoding present on a `<noteRow>` element.

    Strict precedence (ALS plan §1.2 / WS1.1):
      `noteDataWithSplitProb` > `noteDataWithIteranceAndFill` > `noteDataWithLift` > `noteData` > `<notes>`
    Supports both attribute and child-element representations of the hex tags.
    """
    for encoding in (
        "noteDataWithSplitProb",
        "noteDataWithIteranceAndFill",
        "noteDataWithLift",
        "noteData",
    ):
        raw_val = note_row_elem.get(encoding)
        if raw_val is None:
            child = note_row_elem.find(encoding)
            if child is not None:
                raw_val = (child.text or "").strip()
        if raw_val is not None:
            return encoding, unpack_hex_notes(raw_val, encoding=encoding)

    notes_child = note_row_elem.find("notes")
    if notes_child is not None:
        return "notes", unpack_legacy_xml_notes(notes_child)

    return "none", ()


def unpack_clip_instances(
    hex_data: str,
    output_index: int | None = None,
) -> tuple[ClipInstance, ...]:
    """Unpack `clipInstances` / `trackInstances` (24 hex chars per tuple, model/output.cpp:352-415).

    Each 24-hex record is:
      - `pos_ticks` (8 hex chars, signed int32)
      - `length_ticks` (8 hex chars, signed int32)
      - `clip_code` (8 hex chars, uint32):
          `0xFFFFFFFF` -> `clip_index = None, is_arrangement_only = False`
          otherwise `is_arrangement_only = bool(clip_code & 0x80000000)`,
          `clip_index = clip_code & 0x7FFFFFFF`.
    """
    s = hex_data.strip()
    if len(s) < 2 or s[:2].lower() != "0x":
        return ()
    payload = s[2:]
    if len(payload) < 24:
        return ()

    instances: list[ClipInstance] = []
    min_pos = 0
    num_records = len(payload) // 24

    for i in range(num_records):
        chunk = payload[i * 24 : (i + 1) * 24]
        try:
            pos = hex_to_int32(chunk[0:8])
            length = hex_to_int32(chunk[8:16])
            clip_code = int(chunk[16:24], 16) & 0xFFFFFFFF
        except ValueError:
            break

        if pos < min_pos or length <= 0 or pos > MAX_SEQUENCE_LENGTH - length:
            continue
        min_pos = pos + length

        if clip_code == 0xFFFFFFFF:
            clip_index: int | None = None
            is_arr_only = False
        else:
            is_arr_only = bool(clip_code & 0x80000000)
            clip_index = int(clip_code & 0x7FFFFFFF)

        instances.append(
            ClipInstance(
                pos_ticks=pos,
                length_ticks=length,
                clip_index=clip_index,
                is_arrangement_only=is_arr_only,
                raw_clip_code=clip_code,
                output_index=output_index,
            )
        )

    return tuple(instances)


def unpack_param_curve(
    name: str,
    raw_value: str,
    max_pos_ticks: int = MAX_SEQUENCE_LENGTH,
) -> ParamCurve:
    """Unpack a `paramManager` AutoParam hex or decimal string (auto_param.cpp:2035-2135).

    Format when starting with `0x`:
      `"0x" + current_value(8 hex) + [node_value(8 hex) + (pos_ticks | (is_interpolated << 31))(8 hex)]*`
    Format without `0x`:
      Plain decimal integer (current_value only, no automation nodes).
    """
    s = raw_value.strip()
    if not s:
        return ParamCurve(name=name, current_value=0, points=())

    if len(s) < 2 or s[:2].lower() != "0x":
        try:
            val = int(s, 10)
        except ValueError:
            try:
                val = int(float(s))
            except ValueError:
                val = 0
        # Clamp/wrap to signed 32-bit int
        val &= 0xFFFFFFFF
        if val >= 0x80000000:
            val -= 0x100000000
        return ParamCurve(name=name, current_value=val, points=())

    payload = s[2:]
    if len(payload) < 8:
        return ParamCurve(name=name, current_value=0, points=())

    try:
        current_value = hex_to_int32(payload[0:8])
    except ValueError:
        return ParamCurve(name=name, current_value=0, points=())

    nodes_payload = payload[8:]
    num_nodes = len(nodes_payload) // 16
    points: list[ParamPoint] = []
    prev_pos = -1

    for i in range(num_nodes):
        chunk = nodes_payload[i * 16 : (i + 1) * 16]
        try:
            node_val = hex_to_int32(chunk[0:8])
            raw_pos = int(chunk[8:16], 16) & 0xFFFFFFFF
        except ValueError:
            break

        is_interpolated = bool(raw_pos & 0x80000000)
        pos = int(raw_pos & 0x7FFFFFFF)

        if pos <= prev_pos:
            continue

        if pos >= max_pos_ticks:
            # Firmware <= 3.1.5 boundary wrap (auto_param.cpp:2119-2130)
            if pos == max_pos_ticks and (not points or points[0].pos_ticks != 0):
                points.insert(0, ParamPoint(pos_ticks=0, value=node_val, is_interpolated=is_interpolated))
            break

        prev_pos = pos
        points.append(ParamPoint(pos_ticks=pos, value=node_val, is_interpolated=is_interpolated))

    return ParamCurve(name=name, current_value=current_value, points=tuple(points))


def int32_to_bipolar_7bit(value: int) -> int:
    """Convert a signed 32-bit Deluge expression value to a bipolar 7-bit integer in -64..63.

    In Deluge MPE expression (`melodic_instrument.cpp:370`), 7-bit CC values 0..127 are stored as
    `(cc_value - 64) << 25`, so `value >> 25` recovers the signed offset `-64..63` (`0` = center/64).
    """
    shifted = value >> 25
    return max(-64, min(63, shifted))


def int32_to_unipolar_7bit(value: int, monophonic: bool = False) -> int:
    """Convert a signed 32-bit Deluge expression value to a 7-bit MIDI value in 0..127.

    - When `monophonic=True` (monophonic CC1 `yExpression`, mono channel pressure, and MPE
      per-note/row-level `pressure` stored as `value << 24` per `melodic_instrument.cpp:431`,
      `midi_instrument.cpp:304,314`, `param_set.cpp:645`):
      uses unipolar `clamp(value >> 24, 0, 127)`.
    - When `monophonic=False` (MPE per-note bipolar `yExpression` CC74 stored as `(cc - 64) << 25`
      per `melodic_instrument.cpp:370`):
      uses `clamp((value >> 25) + 64, 0, 127)`.
    """
    if monophonic:
        return max(0, min(127, value >> 24))
    return max(0, min(127, (value >> 25) + 64))


def unpack_expression_curve(
    name: str,
    raw_value: str,
    monophonic: bool = False,
    max_pos_ticks: int = MAX_SEQUENCE_LENGTH,
) -> tuple[ParamCurve, tuple[MpePoint, ...]]:
    """Unpack an `expressionData` parameter (`pitchBend`, `yExpression`, `pressure`)."""
    curve = unpack_param_curve(name=name, raw_value=raw_value, max_pos_ticks=max_pos_ticks)
    is_unipolar = monophonic or name in ("pressure", "channelPressure")
    mpe_points = tuple(
        MpePoint(
            pos_ticks=pt.pos_ticks,
            value=pt.value,
            bipolar_7bit=int32_to_bipolar_7bit(pt.value),
            unipolar_7bit=int32_to_unipolar_7bit(pt.value, monophonic=is_unipolar),
            is_interpolated=pt.is_interpolated,
        )
        for pt in curve.points
    )
    return curve, mpe_points


def unpack_expression_data_element(
    expr_elem: ET.Element,
    monophonic: bool = False,
    max_pos_ticks: int = MAX_SEQUENCE_LENGTH,
) -> ExpressionData:
    """Parse an `<expressionData>` XML element (attributes or child tags) into `ExpressionData`."""
    raw_map: dict[str, str] = {}
    for k, v in expr_elem.attrib.items():
        raw_map[k] = v.strip()
    for child in expr_elem:
        if child.tag not in raw_map and child.text:
            raw_map[child.tag] = child.text.strip()

    pb_curve: ParamCurve | None = None
    pb_pts: tuple[MpePoint, ...] = ()
    if "pitchBend" in raw_map:
        pb_curve, pb_pts = unpack_expression_curve(
            "pitchBend", raw_map["pitchBend"], monophonic=False, max_pos_ticks=max_pos_ticks
        )

    y_curve: ParamCurve | None = None
    y_pts: tuple[MpePoint, ...] = ()
    if "yExpression" in raw_map:
        y_curve, y_pts = unpack_expression_curve(
            "yExpression", raw_map["yExpression"], monophonic=monophonic, max_pos_ticks=max_pos_ticks
        )

    pr_raw = raw_map.get("pressure") or raw_map.get("channelPressure")
    pr_curve: ParamCurve | None = None
    pr_pts: tuple[MpePoint, ...] = ()
    if pr_raw is not None:
        pr_curve, pr_pts = unpack_expression_curve(
            "pressure", pr_raw, monophonic=True, max_pos_ticks=max_pos_ticks
        )

    return ExpressionData(
        pitch_bend=pb_curve,
        y_expression=y_curve,
        pressure=pr_curve,
        pitch_bend_points=pb_pts,
        y_expression_points=y_pts,
        pressure_points=pr_pts,
    )
