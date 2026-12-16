"""WS6.2: Markdown conversion report generator (`conversion-report.md`)."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path

from deluge2daw.deluge.ir import (
    ArpSpec,
    DelugeSong,
    KitOutput,
    SoundOutput,
    SynthDrum,
)
from deluge2daw.semantics.ir_plan import (
    AudioClipPlan,
    ConversionNotice,
    DevicePlan,
    NoteClipPlan,
    SongPlan,
    TrackPlan,
)
from deluge2daw.semantics.unroll import (
    deluge_freq_to_hz,
    deluge_int32_to_knob_pos,
    deluge_resonance_to_q,
)

_PITCH_CLASS_NAMES: tuple[str, ...] = (
    "C",
    "C#",
    "D",
    "D#",
    "E",
    "F",
    "F#",
    "G",
    "G#",
    "A",
    "A#",
    "B",
)

_KNOWN_SCALE_MODES: dict[tuple[int, ...], str] = {
    (0, 2, 4, 5, 7, 9, 11): "Major (Ionian)",
    (0, 2, 3, 5, 7, 8, 10): "Minor (Aeolian)",
    (0, 2, 3, 5, 7, 9, 10): "Dorian",
    (0, 1, 3, 5, 7, 8, 10): "Phrygian",
    (0, 2, 4, 6, 7, 9, 11): "Lydian",
    (0, 2, 4, 5, 7, 9, 10): "Mixolydian",
    (0, 1, 3, 5, 6, 8, 10): "Locrian",
    (0, 2, 3, 5, 7, 8, 11): "Harmonic Minor",
    (0, 2, 3, 5, 7, 9, 11): "Melodic Minor",
    (0, 2, 4, 7, 9): "Major Pentatonic",
    (0, 3, 5, 7, 10): "Minor Pentatonic",
}

_NOTICE_CATEGORY_ORDER: tuple[str, ...] = (
    "Missing Samples & Audio",
    "Approximations & Instrument Mapping",
    "Unmapped Automation & Multi-Clip Params",
    "Probability, Fill & Iterance",
    "Parser & Validation Warnings",
)


def default_report_path(output_path: str | Path) -> Path:
    """Return the default `<out_stem>.conversion-report.md` path next to `output_path`."""
    out = Path(output_path)
    return out.with_name(f"{out.stem}.conversion-report.md")


def _md_cell(value: object) -> str:
    """Escape pipe characters and newlines for safe Markdown table cells."""
    text = str(value if value is not None else "").replace("\r\n", " ").replace("\n", " ")
    return text.replace("|", "\\|").strip()


def _knob_display_0_50(raw_value: int, *, is_pulse_width_or_thresh: bool = False) -> int:
    """Convert a Deluge signed 32-bit param integer to the hardware 0..50 display scale."""
    knob = deluge_int32_to_knob_pos(raw_value, is_pulse_width_or_thresh=is_pulse_width_or_thresh)
    return int(round(((knob + 64) / 128.0) * 50.0))


def _format_scale_summary(
    root_note: int,
    mode_notes: tuple[int, ...],
    scale_name: str,
) -> str:
    pitch_name = _PITCH_CLASS_NAMES[root_note % 12]
    norm_intervals = tuple(sorted({int(n) % 12 for n in mode_notes})) or (0, 2, 4, 5, 7, 9, 11)
    inferred_scale = scale_name or _KNOWN_SCALE_MODES.get(norm_intervals, "Custom")
    intervals_str = ", ".join(str(i) for i in mode_notes)
    return f"{pitch_name} {inferred_scale} (rootNote={root_note}, modeNotes=[{intervals_str}])"


def _format_ableton_structure(track: TrackPlan, kit_mode: str) -> str:
    if track.track_type == "sound":
        if any(
            d.device_type == "vst3" and d.device_role == "instrument"
            for d in track.devices
        ):
            return "MidiTrack (DelugeSynth VST3)"
        return "MidiTrack (MIDI notes)"
    if track.track_type == "kit":
        audio_children = sum(1 for c in track.child_tracks if c.content_type == "audio")
        notes_children = sum(1 for c in track.child_tracks if c.content_type == "notes")
        return (
            f"GroupTrack (kit_mode={kit_mode}: {audio_children} AudioTrack + "
            f"{notes_children} MidiTrack children)"
        )
    if track.track_type == "audio":
        return "AudioTrack"
    if track.track_type == "midi":
        ch_label = f"ch={track.midi_channel}" if track.midi_channel is not None else "ch=0"
        return f"MidiTrack (MIDI {ch_label})"
    if track.track_type == "cv":
        ch_label = f"ch={track.cv_channel}" if track.cv_channel is not None else "ch=0"
        return f"MidiTrack (muted, CV {ch_label})"
    return f"Track[{track.content_type}]"


def _format_dawproject_structure(track: TrackPlan, kit_mode: str) -> str:
    if track.track_type == "sound":
        if any(
            d.device_type == "vst3" and d.device_role == "instrument"
            for d in track.devices
        ):
            return "Track[contentType=notes] / Channel[role=regular] (DelugeSynth VST3)"
        return "Track[contentType=notes] / Channel[role=regular] (silent notes track)"
    if track.track_type == "kit":
        audio_children = sum(1 for c in track.child_tracks if c.content_type == "audio")
        notes_children = sum(1 for c in track.child_tracks if c.content_type == "notes")
        return (
            f"Track[contentType=tracks] / Channel[role=submix] "
            f"(kit_mode={kit_mode}: {audio_children} audio + {notes_children} notes children)"
        )
    if track.track_type == "audio":
        return "Track[contentType=audio] / Channel[role=regular]"
    if track.track_type == "midi":
        ch_label = f"ch={track.midi_channel}" if track.midi_channel is not None else "ch=0"
        return f"Track[contentType=notes] / Channel[role=regular] (MIDI {ch_label})"
    if track.track_type == "cv":
        ch_label = f"ch={track.cv_channel}" if track.cv_channel is not None else "ch=0"
        return f"Track[contentType=notes] / Channel[role=regular, muted] (CV {ch_label})"
    return f"Track[contentType={track.content_type}] / Channel[role=regular]"


def _format_device_list(devices: tuple[DevicePlan, ...]) -> str:
    if not devices:
        return "None"
    parts: list[str] = []
    for dev in devices:
        if dev.device_type == "equalizer":
            bands: list[str] = []
            if dev.params.get("low_shelf_enabled"):
                bands.append("LowShelf")
            if dev.params.get("high_shelf_enabled"):
                bands.append("HighShelf")
            if dev.params.get("lpf_enabled"):
                bands.append("LPF")
            if dev.params.get("hpf_enabled"):
                bands.append("HPF")
            band_suffix = f" ({'+'.join(bands)})" if bands else ""
            parts.append(f"Equalizer{band_suffix}")
        elif dev.device_type == "compressor":
            parts.append("Compressor")
        elif dev.device_type == "vst3":
            state_path = dev.params.get("state_path", "")
            param_suffix = (
                f", {len(dev.vst3_parameters)} automated params"
                if dev.vst3_parameters
                else ""
            )
            if state_path:
                parts.append(f"{dev.device_name or 'VST3'} (VST3, {state_path}{param_suffix})")
            else:
                parts.append(f"{dev.device_name or 'VST3'} (VST3{param_suffix})")
        elif dev.device_type == "arpeggiator":
            mode = dev.params.get("mode", "on")
            parts.append(f"Arpeggiator ({mode}, note-only ref)")
        else:
            parts.append(dev.device_name or dev.device_type)
    return ", ".join(parts)


def _format_track_devices(track: TrackPlan) -> str:
    return _format_device_list(track.devices)


def _format_track_sends(track: TrackPlan) -> str:
    sends: list[str] = []
    if track.has_reverb_send:
        sends.append(f"Reverb ({track.reverb_send_linear:.2f})")
    if track.has_delay_send:
        sends.append(f"Delay ({track.delay_send_linear:.2f})")
    return ", ".join(sends) if sends else "None"


def _track_sample_counts(track: TrackPlan) -> tuple[int, int]:
    """Return `(resolved_count, missing_count)` of distinct samples referenced by `track`."""
    seen: dict[str, bool] = {}
    if track.track_type == "kit":
        for drum in track.kit_drums:
            if drum.drum_type == "sample" and (drum.sample_asset is not None or drum.file_name):
                key = (
                    drum.sample_asset.deluge_path
                    if drum.sample_asset is not None
                    else drum.file_name
                )
                if key:
                    seen[key] = bool(drum.sample_asset and drum.sample_asset.exists)
    for clip in (*track.session_clips, *track.arrangement_only_clips):
        if isinstance(clip, AudioClipPlan) and (clip.sample_asset is not None or clip.file_path):
            key = clip.sample_asset.deluge_path if clip.sample_asset is not None else clip.file_path
            if key:
                seen[key] = bool(clip.sample_asset and clip.sample_asset.exists)
    resolved = sum(1 for ok in seen.values() if ok)
    missing = sum(1 for ok in seen.values() if not ok)
    return resolved, missing


def _format_osc_summary(
    osc1_type: str,
    osc1_transpose: int,
    osc1_cents: int,
    osc1_file: str,
    osc2_type: str,
    osc2_transpose: int,
    osc2_cents: int,
    osc2_file: str,
) -> str:
    def _one_osc(
        idx: int,
        otype: str,
        trans: int,
        cents: int,
        fname: str,
    ) -> str:
        norm_type = otype or "saw"
        pitch_str = f"{trans:+d}st" + (f" {cents:+d}ct" if cents else "")
        file_suffix = f" ({Path(fname).name})" if fname else ""
        return f"Osc{idx}: {norm_type}{file_suffix} [{pitch_str}]"

    parts = [_one_osc(1, osc1_type, osc1_transpose, osc1_cents, osc1_file)]
    if osc2_type and osc2_type.lower() != "none":
        parts.append(_one_osc(2, osc2_type, osc2_transpose, osc2_cents, osc2_file))
    else:
        parts.append("Osc2: off")
    return "; ".join(parts)


def _format_transpose(transpose: int, cents: int) -> str:
    if cents:
        return f"{transpose:+d} st, {cents:+d} ct"
    return f"{transpose:+d} st"


def _format_filter_summary(
    active_params: Mapping[str, int],
    lpf_mode: str,
    hpf_mode: str,
) -> str:
    lpf_freq_raw = active_params.get("lpfFrequency", 2147483647)
    lpf_res_raw = active_params.get("lpfResonance", -2147483648)
    hpf_freq_raw = active_params.get("hpfFrequency", -2147483648)
    hpf_res_raw = active_params.get("hpfResonance", -2147483648)

    lpf_hz = deluge_freq_to_hz(lpf_freq_raw)
    lpf_q = deluge_resonance_to_q(lpf_res_raw)
    lpf_f_disp = _knob_display_0_50(lpf_freq_raw)
    lpf_r_disp = _knob_display_0_50(lpf_res_raw)

    hpf_hz = deluge_freq_to_hz(hpf_freq_raw)
    hpf_q = deluge_resonance_to_q(hpf_res_raw)
    hpf_f_disp = _knob_display_0_50(hpf_freq_raw)
    hpf_r_disp = _knob_display_0_50(hpf_res_raw)

    lpf_str = f"LPF ({lpf_mode or '24dB'}): {lpf_hz:.0f} Hz (knob {lpf_f_disp}/50), Q={lpf_q:.2f} (knob {lpf_r_disp}/50)"
    hpf_str = f"HPF ({hpf_mode or 'HPLadder'}): {hpf_hz:.0f} Hz (knob {hpf_f_disp}/50), Q={hpf_q:.2f} (knob {hpf_r_disp}/50)"
    return f"{lpf_str}; {hpf_str}"


def _format_adsr_summary(active_params: Mapping[str, int]) -> str:
    def _env_str(prefix: str, label: str, default_sustain: int) -> str:
        a = _knob_display_0_50(active_params.get(f"{prefix}Attack", -2147483648))
        d = _knob_display_0_50(active_params.get(f"{prefix}Decay", 0))
        s = _knob_display_0_50(active_params.get(f"{prefix}Sustain", default_sustain))
        r = _knob_display_0_50(active_params.get(f"{prefix}Release", -2147483648))
        return f"{label} A={a}/50 D={d}/50 S={s}/50 R={r}/50"

    env1 = _env_str("env1", "Env1 (Amp)", 2147483647)
    has_env2 = any(
        k in active_params for k in ("env2Attack", "env2Decay", "env2Sustain", "env2Release")
    )
    if has_env2:
        env2 = _env_str("env2", "Env2 (Mod)", 0)
        return f"{env1}; {env2}"
    return env1


def _format_arp_summary(arp: ArpSpec | None) -> str:
    if arp is None or arp.mode == "off":
        return "Off"
    return (
        f"mode={arp.mode}, note={arp.note_mode}, oct={arp.num_octaves} "
        f"({arp.octave_mode}), sync={arp.sync_level}"
    )


def categorize_notice(notice: ConversionNotice) -> str:
    """Assign a `ConversionNotice` to one of the 5 report notice categories."""
    code = (notice.code or "").upper()
    if code in (
        "DELUGE_VST_SYNTH_MAPPED",
        "DELUGE_VST_SAMPLE_OSC_UNSUPPORTED",
        "DELUGE_VST_EMBEDDED_AUDIO",
        "DELUGE_VST_SAMPLE_STRETCH_APPROX",
        "DELUGE_FX_MAPPED",
        "ALS_EDITION_LIMIT_EXCEEDED",
        "ALS_ARPEGGIATOR_SKIPPED",
        "ALS_RETURN_DEVICE_SKIPPED",
    ):
        return "Approximations & Instrument Mapping"
    if code in ("DELUGE_VST_EMBEDDED_AUDIO_TOO_LARGE", "ALS_KIT_SESSION_AUDIO_SKIPPED"):
        return "Missing Samples & Audio"
    if "SAMPLE" in code or "AUDIO" in code:
        return "Missing Samples & Audio"
    if (
        "AUTOMATION" in code
        or "MULTI_CLIP" in code
        or "DIFF" in code
        or "UNMAPPED" in code
    ):
        return "Unmapped Automation & Multi-Clip Params"
    if (
        "PROBABILITY" in code
        or "FILL" in code
        or "ITERANCE" in code
        or "UNROLL" in code
        or "SPILL" in code
    ):
        return "Probability, Fill & Iterance"
    if (
        "SILENT_SYNTH" in code
        or "NON_SAMPLE_KIT_DRUM" in code
        or "CV_TRACK" in code
        or "RETURN_TRACK" in code
        or "SIDECHAIN" in code
        or "SWING" in code
        or "ARRANGER_LOOP" in code
    ):
        return "Approximations & Instrument Mapping"
    return "Parser & Validation Warnings"


def render_conversion_report(
    plan: SongPlan,
    *,
    source_path: str | Path | None = None,
    output_path: str | Path | None = None,
    song: DelugeSong | None = None,
    target_format: str = "dawproject",
) -> str:
    """Render a structured Markdown conversion report (`conversion-report.md`) for `plan`."""
    is_als = (target_format or "dawproject").strip().lower() in ("als", "ableton")
    target_label = "Ableton Live" if is_als else "DAWproject"
    lines: list[str] = []
    lines.append(f"# Deluge to {target_label} Conversion Report: {plan.title}")
    lines.append("")

    # ------------------------------------------------------------------
    # 1. Song Metadata
    # ------------------------------------------------------------------
    lines.append("## 1. Song Metadata")
    lines.append("")
    lines.append("| Field | Value |")
    lines.append("|---|---|")
    lines.append(f"| **Title** | {_md_cell(plan.title)} |")
    lines.append(
        f"| **Source XML Path** | `{_md_cell(source_path) if source_path is not None else 'N/A'}` |"
    )
    if output_path is not None:
        lines.append(f"| **Output Archive** | `{_md_cell(output_path)}` |")
    lines.append(f"| **Firmware Version** | `{_md_cell(plan.firmware_version or 'unknown')}` |")
    lines.append(f"| **Calculated BPM** | **{plan.bpm:.2f} BPM** (`PPQ={plan.ppq}`) |")
    lines.append(
        f"| **Time Signature** | `{plan.time_sig_numerator}/{plan.time_sig_denominator}` |"
    )
    lines.append(
        f"| **Scale / Root / Mode** | {_md_cell(_format_scale_summary(plan.root_note, plan.mode_notes, plan.scale_name))} |"
    )
    swing_status = (
        f"amount={plan.swing_amount} (neutral), interval={plan.swing_interval}"
        if plan.swing_amount == 0
        else f"amount={plan.swing_amount} (unbaked), interval={plan.swing_interval}"
    )
    lines.append(f"| **Swing** | `{_md_cell(swing_status)}` |")
    layout_name = "Rows (0)" if plan.session_layout == 0 else f"Grid ({plan.session_layout})"
    lines.append(f"| **Session Layout** | `{_md_cell(layout_name)}` |")
    loop_summary = (
        f"Active ({plan.arranger_loop_start_beats:.2f} .. {plan.arranger_loop_end_beats:.2f} beats)"
        if plan.arranger_loop_active
        else "Inactive"
    )
    lines.append(f"| **Arranger Loop** | `{_md_cell(loop_summary)}` |")
    lines.append(
        f"| **Kit Mode / Audio Bundling** | `kit_mode={plan.kit_mode}`, `bundle_audio={plan.bundle_audio}` |"
    )
    lines.append(f"| **Synth Plugin** | `synth_plugin={plan.synth_plugin}` |")
    lines.append(f"| **FX Plugin** | `fx_plugin={plan.fx_plugin}` |")
    lines.append("")

    # ------------------------------------------------------------------
    # 2. Track & Kit Inventory
    # ------------------------------------------------------------------
    lines.append("## 2. Track & Kit Inventory")
    lines.append("")
    total_samples = len(plan.samples)
    resolved_samples = sum(1 for s in plan.samples if s.exists)
    missing_samples = total_samples - resolved_samples
    lines.append(
        f"- **Tracks**: {len(plan.tracks)} primary track(s), {len(plan.return_tracks)} effect return track(s)"
    )
    lines.append(
        f"- **Sample Assets**: {total_samples} total ({resolved_samples} resolved, {missing_samples} missing)"
    )
    lines.append("")
    struct_col = (
        "Ableton Live Track / Group Structure"
        if is_als
        else "DAWproject Track / Channel Structure"
    )
    lines.append(
        f"| Track ID | Track Name | Deluge Output Type | {struct_col} | Devices Attached | Sends | Sample Assets (Resolved / Missing) |"
    )
    lines.append("|---|---|---|---|---|---|---|")
    for trk in plan.tracks:
        res_cnt, miss_cnt = _track_sample_counts(trk)
        if trk.track_type in ("kit", "audio") or (res_cnt + miss_cnt) > 0:
            sample_cell = f"{res_cnt} resolved / {miss_cnt} missing"
        else:
            sample_cell = "N/A (no samples)"
        preset_suffix = ""
        if trk.preset_name:
            folder_prefix = f"{trk.preset_folder}/" if trk.preset_folder else ""
            preset_suffix = f" (`{folder_prefix}{trk.preset_name}`)"
        struct_desc = (
            _format_ableton_structure(trk, plan.kit_mode)
            if is_als
            else _format_dawproject_structure(trk, plan.kit_mode)
        )
        lines.append(
            f"| `{_md_cell(trk.track_id)}` | {_md_cell(trk.name)}{preset_suffix} | "
            f"`{_md_cell(trk.track_type)}` | {_md_cell(struct_desc)} | "
            f"{_md_cell(_format_track_devices(trk))} | {_md_cell(_format_track_sends(trk))} | "
            f"{_md_cell(sample_cell)} |"
        )
    for ret_trk in plan.return_tracks:
        ret_struct = "ReturnTrack" if is_als else "Track[contentType=audio] / Channel[role=effect]"
        lines.append(
            f"| `{_md_cell(ret_trk.track_id)}` | {_md_cell(ret_trk.name)} | "
            f"`effect` | {ret_struct} | "
            f"{_md_cell(_format_track_devices(ret_trk))} | None | N/A (return bus) |"
        )
    if plan.devices:
        master_devs = _format_device_list(plan.devices)
        master_struct = "MainTrack / MasterTrack" if is_als else "Track / Channel[role=master]"
        lines.append(
            f"| `master` | Master | `master` | {master_struct} | {_md_cell(master_devs)} | None | N/A |"
        )
    lines.append("")

    kit_tracks = [t for t in plan.tracks if t.track_type == "kit" and t.kit_drums]
    if kit_tracks:
        lines.append("### Kit Drum Inventory")
        lines.append("")
        lines.append(
            "| Kit Track | Drum Index | Pad Note | Drum Name | Source Type | Choke | Volume / Pan | Sample / Routing Status |"
        )
        lines.append("|---|---:|---:|---|---|---|---|---|")
        for kt in kit_tracks:
            child_by_id = {c.track_id: c for c in kt.child_tracks}
            for d in kt.kit_drums:
                if d.drum_type == "sample":
                    if d.sample_asset is not None and d.sample_asset.exists:
                        status_str = f"Resolved (`{d.sample_asset.deluge_path}`)"
                    else:
                        status_str = f"Missing (`{d.file_name or 'unknown'}`)"
                    child_trk = child_by_id.get(f"{kt.track_id}_d{d.drum_index}")
                    if child_trk is not None and child_trk.devices:
                        status_str += f"; FX: {_format_device_list(child_trk.devices)}"
                elif d.drum_type == "synth":
                    status_str = f"SynthDrum (notes child key {d.pad_note})"
                elif d.drum_type == "midi":
                    status_str = f"MIDIDrum ch={d.midi_channel} note={d.midi_note} (key {d.pad_note})"
                elif d.drum_type == "gate":
                    status_str = f"GateDrum ch={d.gate_channel} (key {d.pad_note})"
                else:
                    status_str = d.drum_type
                lines.append(
                    f"| `{_md_cell(kt.track_id)}` ({_md_cell(kt.name)}) | {d.drum_index} | {d.pad_note} | "
                    f"{_md_cell(d.name)} | `{_md_cell(d.drum_type)}` | {'Yes' if d.choke else 'No'} | "
                    f"vol={d.volume_linear:.2f}, pan={d.pan_norm:+.2f} | {_md_cell(status_str)} |"
                )
        lines.append("")

    if plan.samples:
        lines.append("### Sample Asset Resolution")
        lines.append("")
        lines.append("| Deluge SD Path | Status | Archive Path | Format / Channels / Rate | Duration (s) |")
        lines.append("|---|---|---|---|---:|")
        for s in plan.samples:
            status_label = "Resolved" if s.exists else "**MISSING**"
            fmt_info = f"{s.format.upper()} / {s.channels}ch / {s.sample_rate} Hz ({s.bit_depth}-bit)"
            lines.append(
                f"| `{_md_cell(s.deluge_path)}` | {status_label} | `{_md_cell(s.archive_path)}` | "
                f"{_md_cell(fmt_info)} | {s.duration_sec:.3f} |"
            )
        lines.append("")

    # ------------------------------------------------------------------
    # 3. Session Scenes & Arrangement Summary
    # ------------------------------------------------------------------
    lines.append("## 3. Session Scenes & Arrangement Summary")
    lines.append("")
    all_clips: list[NoteClipPlan | AudioClipPlan] = []
    for t in plan.tracks:
        all_clips.extend(t.session_clips)
        all_clips.extend(t.arrangement_only_clips)
    note_clips = [c for c in all_clips if isinstance(c, NoteClipPlan)]
    unrolled_clips = [
        c
        for c in note_clips
        if abs(c.loop_length_beats - c.base_length_beats) > 1e-6
        or c.has_first_prelude
        or c.had_last_iterance
        or c.was_capped
    ]
    spill_scenes = [sc for sc in plan.scenes if sc.is_spill_scene]
    companion_scenes = [
        sc
        for sc in plan.scenes
        if any(
            isinstance(sl.clip, NoteClipPlan) and sl.clip.is_fill_companion
            for sl in sc.slots
        )
    ]
    fill_scenes = [
        sc for sc in plan.scenes if sc.is_fill_scene and sc not in companion_scenes
    ]
    companion_slots = sum(
        1
        for sc in companion_scenes
        for sl in sc.slots
        if isinstance(sl.clip, NoteClipPlan) and sl.clip.is_fill_companion
    )
    arr_white_clips = sum(
        1 for ac in plan.arrangement_clips if ac.is_arrangement_only or ac.is_white_clip
    )

    lines.append("| Metric | Count / Summary |")
    lines.append("|---|---|")
    lines.append(f"| **Session Scene Count** | {len(plan.scenes)} |")
    lines.append(f"| **Collision Spill Scenes** | {len(spill_scenes)} |")
    lines.append(
        f"| **Fill Scenes / Companion Fill Clips** | {len(fill_scenes)} fill scene(s), "
        f"{len(companion_scenes)} companion scene(s) ({companion_slots} companion clip(s)) |"
    )
    lines.append(
        f"| **Arrangement Clip Count** | {len(plan.arrangement_clips)} ({arr_white_clips} arrangement-only white clip instance(s)) |"
    )
    lines.append(
        f"| **Unrolled Clips** | {len(unrolled_clips)} of {len(note_clips)} note clip(s) expanded (iterance / poly-meter / FIRST prelude / cap) |"
    )
    lines.append(f"| **Timeline Markers** | {len(plan.markers)} |")
    lines.append("")

    if plan.scenes:
        lines.append("### Session Scene Grid")
        lines.append("")
        lines.append("| Scene ID | Scene Name | Section ID | Repeats | Spill / Fill | Populated Slots |")
        lines.append("|---|---|---:|---|---|---:|")
        for sc in plan.scenes:
            active_slots = sum(1 for sl in sc.slots if sl.clip is not None)
            flags: list[str] = []
            if sc.is_spill_scene:
                flags.append("Collision Spill")
            if sc in companion_scenes:
                flags.append("Fill Companion (enable=false)")
            elif sc.is_fill_scene:
                flags.append("Fill Scene")
            flag_str = ", ".join(flags) if flags else "Normal"
            rep_str = sc.repeat_annotation or str(sc.num_repeats)
            lines.append(
                f"| `{_md_cell(sc.scene_id)}` | {_md_cell(sc.name)} | {sc.section_id} | "
                f"`{_md_cell(rep_str)}` | {flag_str} | {active_slots} / {len(sc.slots)} |"
            )
        lines.append("")

    if unrolled_clips:
        lines.append("### Unrolled Clips Detail")
        lines.append("")
        lines.append(
            "| Clip ID | Track ID | Clip Name | Base Length (beats) | Unrolled Loop (beats) | FIRST Prelude | LAST Iterance | Capped |"
        )
        lines.append("|---|---|---|---:|---:|---|---|---|")
        for uc in unrolled_clips:
            lines.append(
                f"| `{_md_cell(uc.clip_id)}` | `{_md_cell(uc.track_id)}` | {_md_cell(uc.name)} | "
                f"{uc.base_length_beats:.2f} | {uc.loop_length_beats:.2f} | "
                f"{'Yes' if uc.has_first_prelude else 'No'} | "
                f"{'Yes' if uc.had_last_iterance else 'No'} | "
                f"{'Yes' if uc.was_capped else 'No'} |"
            )
        lines.append("")

    # ------------------------------------------------------------------
    # 4. Synth / Sound Patch Reference
    # ------------------------------------------------------------------
    lines.append("## 4. Synth / Sound Patch Reference")
    lines.append("")
    if is_als:
        if plan.synth_plugin == "deluge-vst":
            lines.append(
                "Ableton Live `.als` hosts `SoundOutput` tracks on `MidiTrack`s with `DelugeSynth` VST3 "
                "instrument `PluginDevice` instances (embedding resolved wavetables and samples inside "
                "`Vst3Preset/ProcessorState` `DVST` v2 hex bytes; `SynthDrum` rows remain on the Kit's "
                "`MidiTrack` child). Patch parameters are summarized below for reference:"
            )
        else:
            lines.append(
                "Ableton Live `.als` hosts `SoundOutput` tracks on `MidiTrack`s (`synth_plugin=none`, "
                "no VST3 instrument attached; `SynthDrum` rows remain on the Kit's `MidiTrack` child). "
                "Patch parameters are summarized below for reference:"
            )
    elif plan.synth_plugin == "deluge-vst":
        lines.append(
            "DAWproject 1.0 has no built-in synthesizer or sampler instrument schema; "
            "`SoundOutput` tracks map to `DelugeSynth` VST3 instrument instances (`plugins/*.vstpreset`) "
            'when `synth_plugin="deluge-vst"`, embedding resolved wavetables and samples directly inside '
            "`plugins/*.vstpreset`, while `SynthDrum` rows in kits remain `notes`-only tracks. "
            "Patch parameters are summarized below for reference:"
        )
    else:
        lines.append(
            "DAWproject 1.0 has no built-in synthesizer or sampler instrument schema. "
            "`SoundOutput` tracks and `SynthDrum` rows are emitted as `notes` tracks; "
            "use the patch parameters below when loading a native Bitwig/DAW synth or drum device:"
        )
    lines.append("")

    # Build optional lookup from DelugeSong if provided
    song_sound_by_out: dict[int, SoundOutput] = {}
    song_synth_drums_by_out: dict[tuple[int, int], SynthDrum] = {}
    if song is not None:
        for out in song.outputs:
            if isinstance(out, SoundOutput):
                song_sound_by_out[out.output_index] = out
            elif isinstance(out, KitOutput):
                for d in out.drums:
                    if isinstance(d, SynthDrum):
                        song_synth_drums_by_out[(out.output_index, d.drum_index)] = d

    patch_rows: list[tuple[str, str, str, str, str, str, str]] = []
    for trk in plan.tracks:
        if trk.track_type == "sound":
            s_out = song_sound_by_out.get(trk.output_index)
            synth_mode = s_out.mode if s_out is not None else trk.synth_mode
            poly_mode = s_out.polyphonic if s_out is not None else trk.polyphonic
            osc_summary = _format_osc_summary(
                s_out.osc1.osc_type if s_out is not None else trk.osc1_type,
                s_out.osc1.transpose if s_out is not None else trk.osc1_transpose,
                s_out.osc1.cents if s_out is not None else trk.osc1_cents,
                s_out.osc1.file_name if s_out is not None else trk.osc1_file_name,
                s_out.osc2.osc_type if s_out is not None else trk.osc2_type,
                s_out.osc2.transpose if s_out is not None else trk.osc2_transpose,
                s_out.osc2.cents if s_out is not None else trk.osc2_cents,
                s_out.osc2.file_name if s_out is not None else trk.osc2_file_name,
            )
            trans_summary = _format_transpose(
                s_out.transpose if s_out is not None else trk.transpose,
                s_out.cents if s_out is not None else trk.cents,
            )
            filt_summary = _format_filter_summary(
                trk.active_params,
                s_out.lpf_mode if s_out is not None else trk.lpf_mode,
                s_out.hpf_mode if s_out is not None else trk.hpf_mode,
            )
            adsr_summary = _format_adsr_summary(trk.active_params)
            arp_summary = _format_arp_summary(trk.arpeggiator)
            preset_label = (
                f"{trk.preset_folder}/{trk.preset_name}"
                if trk.preset_folder and trk.preset_name
                else (trk.preset_name or "Init")
            )
            patch_rows.append(
                (
                    f"`{trk.track_id}` {trk.name} (`SoundOutput`)",
                    f"`{preset_label}` ({synth_mode}, {poly_mode})",
                    osc_summary,
                    trans_summary,
                    filt_summary,
                    adsr_summary,
                    arp_summary,
                )
            )
        elif trk.track_type == "kit":
            for d in trk.kit_drums:
                if d.drum_type != "synth":
                    continue
                s_drum = song_synth_drums_by_out.get((trk.output_index, d.drum_index))
                synth_mode = s_drum.mode if s_drum is not None else d.synth_mode
                osc_summary = _format_osc_summary(
                    s_drum.osc1.osc_type if s_drum is not None else d.osc1_type,
                    s_drum.osc1.transpose if s_drum is not None else d.osc1_transpose,
                    s_drum.osc1.cents if s_drum is not None else d.osc1_cents,
                    s_drum.osc1.file_name if s_drum is not None else d.osc1_file_name,
                    s_drum.osc2.osc_type if s_drum is not None else d.osc2_type,
                    s_drum.osc2.transpose if s_drum is not None else d.osc2_transpose,
                    s_drum.osc2.cents if s_drum is not None else d.osc2_cents,
                    s_drum.osc2.file_name if s_drum is not None else d.osc2_file_name,
                )
                trans_summary = _format_transpose(d.transpose, d.cents)
                filt_summary = _format_filter_summary(
                    d.active_params,
                    s_drum.lpf_mode if s_drum is not None else d.lpf_mode,
                    s_drum.hpf_mode if s_drum is not None else d.hpf_mode,
                )
                adsr_summary = _format_adsr_summary(d.active_params)
                arp_summary = _format_arp_summary(
                    s_drum.arpeggiator if s_drum is not None else d.arpeggiator
                )
                choke_tag = "choke" if d.choke else "poly"
                patch_rows.append(
                    (
                        f"`{trk.track_id}` {trk.name} -> Drum {d.drum_index} `{d.name}` (key {d.pad_note}, `SynthDrum`)",
                        f"`{d.name}` ({synth_mode}, {choke_tag})",
                        osc_summary,
                        trans_summary,
                        filt_summary,
                        adsr_summary,
                        arp_summary,
                    )
                )

    if patch_rows:
        lines.append(
            "| Track / SynthDrum | Preset & Synthesis Mode | Oscillators (Type / Transpose) | Master Transpose | Filter (LPF / HPF Cutoff & Resonance) | ADSR Envelopes (0..50 Scale) | Arpeggiator |"
        )
        lines.append("|---|---|---|---|---|---|---|")
        for row in patch_rows:
            lines.append("| " + " | ".join(_md_cell(col) for col in row) + " |")
    else:
        lines.append("_No `SoundOutput` or `SynthDrum` patches present in this song._")
    lines.append("")

    # ------------------------------------------------------------------
    # 5. Categorized Conversion Notices
    # ------------------------------------------------------------------
    lines.append("## 5. Categorized Conversion Notices")
    lines.append("")
    if not plan.notices:
        lines.append("_No warnings or conversion notices emitted._")
        lines.append("")
    else:
        by_category: dict[str, list[ConversionNotice]] = {
            cat: [] for cat in _NOTICE_CATEGORY_ORDER
        }
        for notice in plan.notices:
            cat = categorize_notice(notice)
            by_category.setdefault(cat, []).append(notice)

        lines.append("### Notice Summary by Category")
        lines.append("")
        lines.append("| Category | Errors | Warnings | Notices | Total |")
        lines.append("|---|---:|---:|---:|---:|")
        for cat in _NOTICE_CATEGORY_ORDER:
            items = by_category.get(cat, [])
            err_cnt = sum(1 for n in items if n.level == "error")
            warn_cnt = sum(1 for n in items if n.level == "warning")
            info_cnt = sum(1 for n in items if n.level not in ("error", "warning"))
            lines.append(
                f"| {_md_cell(cat)} | {err_cnt} | {warn_cnt} | {info_cnt} | {len(items)} |"
            )
        lines.append("")

        lines.append("### Detailed Conversion Notices")
        lines.append("")
        lines.append("| Category | Level | Code | Context | Message |")
        lines.append("|---|---|---|---|---|")
        for cat in _NOTICE_CATEGORY_ORDER:
            for n in by_category.get(cat, []):
                lines.append(
                    f"| {_md_cell(cat)} | `{_md_cell(n.level)}` | `{_md_cell(n.code)}` | "
                    f"`{_md_cell(n.context or '-')}` | {_md_cell(n.message)} |"
                )
        lines.append("")

    return "\n".join(lines)


build_conversion_report = render_conversion_report
generate_conversion_report = render_conversion_report


def write_conversion_report(
    plan: SongPlan,
    report_path: str | Path,
    *,
    source_path: str | Path | None = None,
    output_path: str | Path | None = None,
    song: DelugeSong | None = None,
    target_format: str = "dawproject",
) -> Path:
    """Render and write `conversion-report.md` to `report_path`."""
    out = Path(report_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    markdown = render_conversion_report(
        plan,
        source_path=source_path,
        output_path=output_path,
        song=song,
        target_format=target_format,
    )
    out.write_text(markdown, encoding="utf-8")
    return out


__all__ = [
    "build_conversion_report",
    "categorize_notice",
    "default_report_path",
    "generate_conversion_report",
    "render_conversion_report",
    "write_conversion_report",
]
