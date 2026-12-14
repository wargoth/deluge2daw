"""Orchestration of semantic transformation: `DelugeSong` -> `SongPlan` (`build_song_plan`)."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import replace
import math
from pathlib import Path
from typing import TypeVar

from deluge2daw.vstpreset import (
    ASSET_KIND_AUTO,
    ASSET_KIND_SAMPLE,
    ASSET_KIND_WAVETABLE,
    DELUGE_FX_COMPONENT_CID,
    DELUGE_FX_NAME,
    DELUGE_FX_VENDOR,
    DELUGE_FX_VERSION,
    DELUGE_SYNTH_COMPONENT_CID,
    DELUGE_SYNTH_NAME,
    DELUGE_SYNTH_VENDOR,
    DELUGE_SYNTH_VERSION,
    MAX_EMBEDDED_ASSETS,
    MAX_EMBEDDED_ASSET_BYTES,
    MAX_EMBEDDED_KEY_BYTES,
    MAX_EMBEDDED_TOTAL_BYTES,
    EmbeddedAudioAsset,
    ascii_lower_key,
    build_deluge_synth_comp_state,
    build_vstpreset_bytes,
    canonicalize_embedded_asset_key,
)
from deluge2daw.deluge.fx_xml import (
    build_deluge_fx_preset_xml,
    build_drum_deluge_fx_preset_xml,
    drum_sidechain_duck_amount,
    has_active_deluge_fx,
    has_active_drum_deluge_fx,
    has_active_song_deluge_fx,
    merged_drum_params,
    merged_output_params,
)
from deluge2daw.deluge.ir import (
    ArpSpec,
    AudioClip,
    AudioOutput,
    CvOutput,
    DelugeSong,
    DrumSource,
    GateDrum,
    InstrumentClip,
    KitOutput,
    MidiDrum,
    MidiOutput,
    NoteRow,
    OutputTrack,
    ParamCurve,
    SampleDrum,
    SessionClip,
    SoundOutput,
    SynthDrum,
)
from deluge2daw.deluge.sound_xml import build_deluge_vst_state_xml
from deluge2daw.semantics.arrangement import WHITE_CLIP_COLOUR_HEX, build_arrangement
from deluge2daw.semantics.curves import (
    DEFAULT_AUTOMATION_SIMPLIFY_EPS,
    native_param_value_scale,
    shift_incoming_to_outgoing_flags,
    simplify_envelope_points,
    tile_clip_envelope_for_instance,
)
from deluge2daw.semantics.ir_plan import (
    ArrangerClipPlan,
    AudioClipPlan,
    ConversionNotice,
    DevicePlan,
    EnvelopePlan,
    EnvelopePointPlan,
    KitDrumPlan,
    NoteClipPlan,
    PluginStateAssetPlan,
    SampleAssetPlan,
    SongPlan,
    TrackPlan,
    Vst3ParameterPlan,
)
from deluge2daw.semantics.vst3_params import (
    Vst3ParamSpec,
    resolve_drum_vst3_param_baseline_norm,
    resolve_vst3_param_baseline_norm,
    resolve_vst3_param_spec,
    resolve_vst3_spec_by_apvts_id,
    scale_deluge_q31_to_vst3_norm,
)
from deluge2daw.semantics.policy import (
    VALID_FX_PLUGINS,
    VALID_KIT_MODES,
    VALID_SYNTH_PLUGINS,
    SemanticPolicy,
    apply_probability_to_clip,
    expand_kit_notes_and_audio_hits,
)
from deluge2daw.semantics.samples import (
    inspect_audio_metadata,
    normalize_deluge_sample_path,
    resolve_sd_path,
    sanitize_archive_sample_path,
)
from deluge2daw.semantics.session import (
    build_scenes,
    deluge_colour_to_hex,
    deluge_hue_to_hex,
)
from deluge2daw.semantics.unroll import (
    build_param_curve_envelopes,
    deluge_audio_clip_attack_to_sec,
    deluge_comp_attack_to_sec,
    deluge_comp_ratio,
    deluge_comp_release_to_sec,
    deluge_comp_threshold_to_db,
    deluge_eq_gain_to_db,
    deluge_freq_to_hz,
    deluge_int32_to_knob_pos,
    deluge_pan_to_norm,
    deluge_resonance_to_q,
    deluge_volume_to_linear,
    kit_drum_to_midi_key,
    scale_deluge_param_value,
    ticks_to_beats,
    unroll_instrument_clip,
)

_ORDERED_MAPPABLE_PARAMS: tuple[str, ...] = (
    "volume",
    "pan",
    "bass",
    "bassFrequency",
    "treble",
    "trebleFrequency",
    "lpfFrequency",
    "lpfResonance",
    "hpfFrequency",
    "hpfResonance",
    "reverbAmount",
    "delayFeedback",
    "compressorThreshold",
    "transpose",
)


def inspect_audio_file(file_path: str | Path) -> tuple[int, int, int, int, str]:
    """Read WAV (RIFF/RF64) or AIFF/AIFC headers and return `(channels, sample_rate, num_frames, bit_depth, fmt)`."""
    info = inspect_audio_metadata(file_path)
    return info.channels, info.sample_rate, info.num_frames, info.bit_depth, info.container_format


def _safe_normalize_sample_path(raw_path: str) -> str:
    try:
        return normalize_deluge_sample_path(raw_path)
    except ValueError:
        return ""


def _lookup_sample_asset(
    sample_registry: Mapping[str, SampleAssetPlan],
    norm_path: str,
) -> SampleAssetPlan | None:
    if not norm_path:
        return None
    direct = sample_registry.get(norm_path)
    if direct is not None:
        return direct
    lower_target = ascii_lower_key(norm_path)
    for key, plan in sample_registry.items():
        if ascii_lower_key(key) == lower_target:
            return plan
    return None


def _build_sample_registry(
    song: DelugeSong,
    sd_root: str | Path | None,
    notices: list[ConversionNotice],
    *,
    synth_plugin: str = "deluge-vst",
) -> dict[str, SampleAssetPlan]:
    """Collect, deduplicate, and resolve all sample paths referenced across a `DelugeSong`."""
    candidates: list[tuple[str, bool, str, bool]] = []

    for out in song.outputs:
        if isinstance(out, SoundOutput):
            sound_needs_audio_dir = synth_plugin != "deluge-vst"
            for osc in (out.osc1, out.osc2):
                if osc.file_name:
                    candidates.append(
                        (osc.file_name, osc.reversed, f"sound:{out.name}", sound_needs_audio_dir)
                    )
                for sr in osc.sample_ranges:
                    if sr.file_name:
                        candidates.append(
                            (sr.file_name, osc.reversed, f"sound:{out.name}", sound_needs_audio_dir)
                        )
        elif isinstance(out, KitOutput):
            for drum in out.drums:
                if isinstance(drum, SampleDrum):
                    if drum.file_name:
                        candidates.append(
                            (drum.file_name, drum.reversed, f"kit:{out.name}:{drum.name}", True)
                        )
                    for sr in drum.sample_ranges:
                        if sr.file_name:
                            candidates.append(
                                (sr.file_name, drum.reversed, f"kit:{out.name}:{drum.name}", True)
                            )

    for clip in (*song.session_clips, *song.arrangement_only_clips):
        if isinstance(clip, AudioClip) and clip.file_path:
            candidates.append((clip.file_path, clip.reversed, f"audioClip:{clip.name}", True))

    registry: dict[str, SampleAssetPlan] = {}
    seen_lower_to_key: dict[str, str] = {}
    for raw_path, is_rev, ctx, needs_audio_dir in candidates:
        norm = _safe_normalize_sample_path(raw_path)
        if not norm:
            continue
        lower_norm = ascii_lower_key(norm)
        existing_key = seen_lower_to_key.get(lower_norm)
        if existing_key is not None:
            existing = registry[existing_key]
            new_rev = existing.reversed_variant_needed or is_rev
            new_fwd = existing.forward_variant_needed or (not is_rev)
            new_bundle = existing.bundle_in_audio_dir or needs_audio_dir
            if (
                new_rev != existing.reversed_variant_needed
                or new_fwd != existing.forward_variant_needed
                or new_bundle != existing.bundle_in_audio_dir
            ):
                registry[existing_key] = replace(
                    existing,
                    reversed_variant_needed=new_rev,
                    forward_variant_needed=new_fwd,
                    bundle_in_audio_dir=new_bundle,
                )
            continue
        seen_lower_to_key[lower_norm] = norm

        resolved = resolve_sd_path(norm, sd_root)
        archive_path = sanitize_archive_sample_path(norm, reversed=False)
        rev_archive_path = sanitize_archive_sample_path(norm, reversed=True)
        if resolved is not None and resolved.exists():
            info = inspect_audio_metadata(resolved)
            registry[norm] = SampleAssetPlan(
                deluge_path=norm,
                resolved_path=str(resolved),
                archive_path=archive_path,
                reversed_archive_path=rev_archive_path,
                exists=True,
                channels=info.channels,
                sample_rate=info.sample_rate,
                num_frames=info.num_frames,
                duration_sec=info.duration_sec,
                bit_depth=info.bit_depth,
                format=info.container_format,
                reversed_variant_needed=is_rev,
                forward_variant_needed=not is_rev,
                bundle_in_audio_dir=needs_audio_dir,
            )
        else:
            ext = Path(norm).suffix.lower()
            fmt = "aiff" if ext in (".aif", ".aiff") else "wav"
            registry[norm] = SampleAssetPlan(
                deluge_path=norm,
                resolved_path=None,
                archive_path=archive_path,
                reversed_archive_path=rev_archive_path,
                exists=False,
                channels=2,
                sample_rate=44100,
                num_frames=0,
                duration_sec=0.0,
                bit_depth=16,
                format=fmt,
                reversed_variant_needed=is_rev,
                forward_variant_needed=not is_rev,
                bundle_in_audio_dir=needs_audio_dir,
            )
            notices.append(
                ConversionNotice(
                    code="MISSING_SAMPLE",
                    message=f"Sample file {norm!r} not found under sd_root ({ctx})",
                    level="warning",
                    context=ctx,
                )
            )

    return registry


def _collect_deluge_synth_embedded_assets(
    out: SoundOutput,
    *,
    track_id: str,
    sample_registry: Mapping[str, SampleAssetPlan],
    notices: list[ConversionNotice],
) -> tuple[tuple[EmbeddedAudioAsset, ...], tuple[str, ...], bool]:
    """Collect, deduplicate, and budget-check wavetable/sample assets for a `DelugeSynth` preset.

    Returns `(assets, unresolved_or_skipped_paths, has_sample_or_wavetable_osc)`.
    """
    if out.mode.lower() == "fm":
        return (), (), False

    registry_lower = {ascii_lower_key(k): v for k, v in sample_registry.items()}
    embedded: list[EmbeddedAudioAsset] = []
    embedded_index_by_lower: dict[str, int] = {}
    seen_lower: set[str] = set()
    unresolved_paths: list[str] = []
    over_budget_paths: list[str] = []
    total_bytes = 0
    has_sample_or_wt_osc = False
    empty_osc_spec = False

    for osc in (out.osc1, out.osc2):
        osc_type_lower = (osc.osc_type or "").lower()
        if osc_type_lower not in ("sample", "wavetable"):
            continue
        has_sample_or_wt_osc = True
        asset_kind = ASSET_KIND_WAVETABLE if osc_type_lower == "wavetable" else ASSET_KIND_SAMPLE

        if osc.sample_ranges:
            raw_paths = [sr.file_name for sr in osc.sample_ranges if sr.file_name]
            if not raw_paths and osc.file_name:
                raw_paths = [osc.file_name]
        else:
            raw_paths = [osc.file_name] if osc.file_name else []

        if not raw_paths:
            empty_osc_spec = True
            continue

        for raw_path in raw_paths:
            try:
                norm = canonicalize_embedded_asset_key(raw_path)
            except ValueError:
                empty_osc_spec = True
                continue
            if not norm:
                empty_osc_spec = True
                continue
            lower_key = ascii_lower_key(norm)
            if len(norm.encode("utf-8")) > MAX_EMBEDDED_KEY_BYTES:
                if lower_key not in seen_lower:
                    seen_lower.add(lower_key)
                    unresolved_paths.append(norm[:64] + "...")
                continue
            if lower_key in seen_lower:
                existing_idx = embedded_index_by_lower.get(lower_key)
                if existing_idx is not None and embedded[existing_idx].kind != asset_kind:
                    embedded[existing_idx] = replace(
                        embedded[existing_idx],
                        kind=ASSET_KIND_AUTO,
                    )
                continue

            sample_plan = sample_registry.get(norm) or registry_lower.get(lower_key)
            if sample_plan is None or not sample_plan.exists or not sample_plan.resolved_path:
                seen_lower.add(lower_key)
                unresolved_paths.append(norm)
                continue

            resolved_file = Path(sample_plan.resolved_path)
            try:
                file_size = resolved_file.stat().st_size
            except OSError:
                seen_lower.add(lower_key)
                unresolved_paths.append(norm)
                continue

            if file_size <= 0:
                seen_lower.add(lower_key)
                unresolved_paths.append(norm)
                continue

            if len(embedded) >= MAX_EMBEDDED_ASSETS:
                seen_lower.add(lower_key)
                over_budget_paths.append(f"{norm} (exceeds max {MAX_EMBEDDED_ASSETS} assets)")
                unresolved_paths.append(norm)
                continue

            if file_size > MAX_EMBEDDED_ASSET_BYTES:
                seen_lower.add(lower_key)
                over_budget_paths.append(
                    f"{norm} ({file_size} bytes > {MAX_EMBEDDED_ASSET_BYTES})"
                )
                unresolved_paths.append(norm)
                continue

            if total_bytes + file_size > MAX_EMBEDDED_TOTAL_BYTES:
                seen_lower.add(lower_key)
                over_budget_paths.append(
                    f"{norm} (total > {MAX_EMBEDDED_TOTAL_BYTES} bytes)"
                )
                unresolved_paths.append(norm)
                continue

            try:
                raw_bytes = resolved_file.read_bytes()
            except OSError:
                seen_lower.add(lower_key)
                unresolved_paths.append(norm)
                continue

            if not raw_bytes:
                seen_lower.add(lower_key)
                unresolved_paths.append(norm)
                continue

            if len(raw_bytes) > MAX_EMBEDDED_ASSET_BYTES:
                seen_lower.add(lower_key)
                over_budget_paths.append(
                    f"{norm} ({len(raw_bytes)} bytes > {MAX_EMBEDDED_ASSET_BYTES})"
                )
                unresolved_paths.append(norm)
                continue

            if total_bytes + len(raw_bytes) > MAX_EMBEDDED_TOTAL_BYTES:
                seen_lower.add(lower_key)
                over_budget_paths.append(
                    f"{norm} (total > {MAX_EMBEDDED_TOTAL_BYTES} bytes)"
                )
                unresolved_paths.append(norm)
                continue

            seen_lower.add(lower_key)
            total_bytes += len(raw_bytes)
            embedded_index_by_lower[lower_key] = len(embedded)
            embedded.append(
                EmbeddedAudioAsset(
                    key=norm,
                    kind=asset_kind,
                    data=raw_bytes,
                )
            )

    if over_budget_paths:
        notices.append(
            ConversionNotice(
                code="DELUGE_VST_EMBEDDED_AUDIO_TOO_LARGE",
                message=(
                    f"Synth output {out.name!r} skipped embedding oversized/excess assets: "
                    f"{', '.join(over_budget_paths)}"
                ),
                level="warning",
                context=track_id,
            )
        )

    if empty_osc_spec:
        unresolved_paths.append("<unspecified>")

    return tuple(embedded), tuple(unresolved_paths), has_sample_or_wt_osc


def _arp_configs_differ(a: ArpSpec | None, b: ArpSpec | None) -> bool:
    if a is None or b is None:
        return False
    return (
        a.mode != b.mode
        or a.arp_mode != b.arp_mode
        or a.num_octaves != b.num_octaves
        or a.sync_level != b.sync_level
        or a.sync_type != b.sync_type
        or a.note_mode != b.note_mode
        or a.octave_mode != b.octave_mode
    )


def _compute_param_diffs(
    clip_params: Mapping[str, ParamCurve],
    baseline_params: Mapping[str, ParamCurve],
) -> dict[str, int]:
    diffs: dict[str, int] = {}
    for pname, curve in clip_params.items():
        base_curve = baseline_params.get(pname)
        if base_curve is not None and curve.current_value != base_curve.current_value:
            diffs[pname] = curve.current_value
    return diffs


def _compute_drum_param_diffs(
    row_params: Mapping[str, ParamCurve],
    baseline_params: Mapping[str, ParamCurve],
    drum: DrumSource,
) -> dict[str, int]:
    """Compute per-drum static param diffs vs `baseline_params`, including absent DelugeFX params."""
    diffs = _compute_param_diffs(row_params, baseline_params)
    if isinstance(drum, SampleDrum):
        for pname, curve in row_params.items():
            if pname in baseline_params:
                continue
            spec = resolve_vst3_param_spec("deluge-fx", pname)
            if spec is None:
                continue
            new_norm = scale_deluge_q31_to_vst3_norm(curve.current_value, spec.scaling)
            base_norm = resolve_drum_vst3_param_baseline_norm(spec, drum)
            if abs(new_norm - base_norm) > 1e-6:
                diffs[pname] = curve.current_value
    return diffs


def _build_static_diff_envelopes(
    param_diffs: Mapping[str, int],
    *,
    plugin_kind: str | None = None,
) -> list[EnvelopePlan]:
    """Build `is_static_override=True` `EnvelopePlan`s for static per-clip parameter differences."""
    envs: list[EnvelopePlan] = []
    seen_vst3_keys: set[str] = set()
    for pname, pval in sorted(param_diffs.items()):
        if plugin_kind == "deluge-fx" and pname in ("volume", "volumePostFX", "volumePostReverbSend", "pan"):
            mapped_diff = scale_deluge_param_value(pname, pval)
            diff_unit = mapped_diff[2] if mapped_diff is not None else "normalized"
            diff_val = (
                mapped_diff[3]
                if mapped_diff is not None
                else (pval / float(1 << 31) + 1.0) * 0.5
            )
            envs.append(
                EnvelopePlan(
                    param_name=mapped_diff[0] if mapped_diff is not None else pname,
                    target_kind="static_diff",
                    unit=diff_unit,
                    points=(
                        EnvelopePointPlan(
                            time_beats=0.0,
                            value=diff_val,
                            raw_value=pval,
                            is_interpolated=False,
                        ),
                    ),
                    is_static_override=True,
                )
            )
            continue

        if plugin_kind in ("deluge-synth", "deluge-fx"):
            spec = resolve_vst3_param_spec(plugin_kind, pname)
            if spec is not None:
                vkey = f"vst3:{spec.apvts_id}"
                if vkey in seen_vst3_keys:
                    continue
                seen_vst3_keys.add(vkey)
                envs.append(
                    EnvelopePlan(
                        param_name=vkey,
                        target_kind="vst3_param",
                        unit="normalized",
                        points=(
                            EnvelopePointPlan(
                                time_beats=0.0,
                                value=scale_deluge_q31_to_vst3_norm(pval, spec.scaling),
                                raw_value=pval,
                                is_interpolated=False,
                            ),
                        ),
                        is_static_override=True,
                    )
                )
            elif pname in ("pitch", "transpose"):
                mapped_diff = scale_deluge_param_value(pname, pval)
                if mapped_diff is not None:
                    envs.append(
                        EnvelopePlan(
                            param_name=mapped_diff[0],
                            target_kind="static_diff",
                            unit=mapped_diff[2],
                            points=(
                                EnvelopePointPlan(
                                    time_beats=0.0,
                                    value=mapped_diff[3],
                                    raw_value=pval,
                                    is_interpolated=False,
                                ),
                            ),
                            is_static_override=True,
                        )
                    )
            else:
                envs.append(
                    EnvelopePlan(
                        param_name=pname,
                        target_kind="unmapped_param",
                        unit="normalized",
                        points=(
                            EnvelopePointPlan(
                                time_beats=0.0,
                                value=(pval / float(1 << 31) + 1.0) * 0.5,
                                raw_value=pval,
                                is_interpolated=False,
                            ),
                        ),
                        is_static_override=True,
                    )
                )
            continue

        mapped_diff = scale_deluge_param_value(pname, pval)
        diff_unit = mapped_diff[2] if mapped_diff is not None else "normalized"
        diff_val = (
            mapped_diff[3]
            if mapped_diff is not None
            else (pval / float(1 << 31) + 1.0) * 0.5
        )
        envs.append(
            EnvelopePlan(
                param_name=mapped_diff[0] if mapped_diff is not None else pname,
                target_kind="static_diff",
                unit=diff_unit,
                points=(
                    EnvelopePointPlan(
                        time_beats=0.0,
                        value=diff_val,
                        raw_value=pval,
                        is_interpolated=False,
                    ),
                ),
                is_static_override=True,
            )
        )
    return envs


def _append_unmapped_automation_notices(
    clip_name: str,
    track_id: str,
    envelopes: Sequence[EnvelopePlan],
    notices: list[ConversionNotice],
) -> None:
    """Append `UNMAPPED_AUTOMATION_PARAM` notices for automated clip params without a DAWproject target."""
    for env in envelopes:
        if env.target_kind == "unmapped_param" and env.points:
            notices.append(
                ConversionNotice(
                    code="UNMAPPED_AUTOMATION_PARAM",
                    message=(
                        f"Clip {clip_name!r} on track {track_id} has automated parameter "
                        f"{env.param_name!r} ({len(env.points)} points) with no portable DAWproject target"
                    ),
                    level="notice",
                    context=f"{track_id}:{clip_name}:{env.param_name}",
                )
            )


def _build_vst_clip_param_envelopes(
    param_source: Mapping[str, ParamCurve],
    ppq: int,
    *,
    plugin_kind: str,
    simplify_eps: float = DEFAULT_AUTOMATION_SIMPLIFY_EPS,
) -> list[EnvelopePlan]:
    """Build clip-level parameter `EnvelopePlan`s directly from raw `ParamCurve`s for VST3 tracks."""
    envelopes: list[EnvelopePlan] = []
    seen_targets: set[str] = set()
    is_fx = plugin_kind == "deluge-fx"

    for pname, curve in param_source.items():
        if not curve.is_automated:
            continue
        out_flags = shift_incoming_to_outgoing_flags([pt.is_interpolated for pt in curve.points])
        if is_fx and pname in ("volume", "volumePostFX", "volumePostReverbSend", "pan"):
            mapped = scale_deluge_param_value(pname, curve.current_value)
            if mapped is None:
                continue
            canon_name, target_kind, unit, _ = mapped
            if canon_name in seen_targets:
                continue
            seen_targets.add(canon_name)
            raw_pts = tuple(
                EnvelopePointPlan(
                    time_beats=ticks_to_beats(pt.pos_ticks, ppq),
                    value=pt_mapped[3]
                    if (pt_mapped := scale_deluge_param_value(pname, pt.value)) is not None
                    else 0.0,
                    raw_value=pt.value,
                    is_interpolated=out_interp,
                )
                for pt, out_interp in zip(curve.points, out_flags)
            )
            pts = simplify_envelope_points(
                raw_pts,
                unit=unit,
                value_scale=native_param_value_scale(canon_name, unit),
                eps=simplify_eps,
            )
            envelopes.append(
                EnvelopePlan(
                    param_name=canon_name,
                    target_kind=target_kind,
                    unit=unit,
                    points=pts,
                )
            )
            continue

        if pname in ("pitch", "transpose"):
            mapped = scale_deluge_param_value(pname, curve.current_value)
            if mapped is None or "transpose" in seen_targets:
                continue
            seen_targets.add("transpose")
            raw_pts = tuple(
                EnvelopePointPlan(
                    time_beats=ticks_to_beats(pt.pos_ticks, ppq),
                    value=pt_mapped[3]
                    if (pt_mapped := scale_deluge_param_value(pname, pt.value)) is not None
                    else 0.0,
                    raw_value=pt.value,
                    is_interpolated=out_interp,
                )
                for pt, out_interp in zip(curve.points, out_flags)
            )
            pts = simplify_envelope_points(
                raw_pts,
                unit="semitones",
                eps=simplify_eps,
            )
            envelopes.append(
                EnvelopePlan(
                    param_name="transpose",
                    target_kind="transpose",
                    unit="semitones",
                    points=pts,
                )
            )
            continue

        spec = resolve_vst3_param_spec(plugin_kind, pname)
        if spec is not None:
            vkey = f"vst3:{spec.apvts_id}"
            if vkey in seen_targets:
                continue
            seen_targets.add(vkey)
            raw_pts = tuple(
                EnvelopePointPlan(
                    time_beats=ticks_to_beats(pt.pos_ticks, ppq),
                    value=scale_deluge_q31_to_vst3_norm(pt.value, spec.scaling),
                    raw_value=pt.value,
                    is_interpolated=out_interp,
                )
                for pt, out_interp in zip(curve.points, out_flags)
            )
            pts = simplify_envelope_points(
                raw_pts,
                unit="normalized",
                eps=simplify_eps,
            )
            envelopes.append(
                EnvelopePlan(
                    param_name=vkey,
                    target_kind="vst3_param",
                    unit="normalized",
                    points=pts,
                )
            )
        else:
            pts = tuple(
                EnvelopePointPlan(
                    time_beats=ticks_to_beats(pt.pos_ticks, ppq),
                    value=(pt.value / float(1 << 31) + 1.0) * 0.5,
                    raw_value=pt.value,
                    is_interpolated=out_interp,
                )
                for pt, out_interp in zip(curve.points, out_flags)
            )
            envelopes.append(
                EnvelopePlan(
                    param_name=pname,
                    target_kind="unmapped_param",
                    unit="normalized",
                    points=pts,
                )
            )

    return envelopes


def _build_audio_clip_plan(
    clip: AudioClip,
    ppq: int,
    track_id: str,
    sample_registry: dict[str, SampleAssetPlan],
    baseline_params: dict[str, ParamCurve],
    is_active_clip: bool,
    notices: list[ConversionNotice],
    *,
    plugin_kind: str | None = None,
    simplify_eps: float = DEFAULT_AUTOMATION_SIMPLIFY_EPS,
) -> AudioClipPlan:
    clip_id = (
        f"arr_aclip_{clip.clip_index}"
        if clip.is_arrangement_only
        else f"aclip_{clip.clip_index}"
    )
    len_beats = ticks_to_beats(max(1, clip.length_ticks), ppq)
    colour_hex = (
        WHITE_CLIP_COLOUR_HEX
        if (clip.is_arrangement_only and clip.colour_offset == 0)
        else deluge_colour_to_hex(
            clip.colour_offset,
            section_id=clip.section if 0 <= clip.section < 255 else 0,
        )
    )
    norm_path = _safe_normalize_sample_path(clip.file_path)
    asset = _lookup_sample_asset(sample_registry, norm_path)
    sr = asset.sample_rate if (asset is not None and asset.sample_rate > 0) else 44100

    raw_start = max(0, clip.start_sample_pos)
    raw_end = max(raw_start, clip.end_sample_pos)
    if raw_end == 0 and asset is not None and asset.num_frames > 0:
        raw_end = asset.num_frames

    # When reversed == 1, mirror the sample zone [total_frames - endSamplePos, total_frames - startSamplePos]
    if clip.reversed and asset is not None and asset.num_frames > 0:
        total_frames = asset.num_frames
        clamped_end = min(total_frames, raw_end) if raw_end > 0 else total_frames
        clamped_start = min(clamped_end, raw_start)
        start_pos = max(0, total_frames - clamped_end)
        end_pos = max(start_pos, total_frames - clamped_start)
    else:
        start_pos = raw_start
        end_pos = raw_end

    zone_start_sec = start_pos / float(sr)
    zone_end_sec = end_pos / float(sr)
    warp_algo = "stretch" if clip.pitch_speed_independent else "repitch"

    play_start_beats = (
        ticks_to_beats(clip.play_start_ticks, ppq) if clip.play_start_ticks > 0 else 0.0
    )
    if len_beats > 0.0 and play_start_beats >= len_beats:
        play_start_beats = math.fmod(play_start_beats, len_beats)
    has_overdubs = bool(clip.overdubs or clip.overdubs_should_clone_audio_track)

    # Fade-in from Deluge's exponential AudioClip envelope attack curve
    fade_in_sec = deluge_audio_clip_attack_to_sec(clip.attack)

    if plugin_kind in ("deluge-synth", "deluge-fx"):
        envelopes: list[EnvelopePlan] = _build_vst_clip_param_envelopes(
            clip.params, ppq, plugin_kind=plugin_kind, simplify_eps=simplify_eps
        )
    else:
        envelopes = list(build_param_curve_envelopes(clip.params, ppq, simplify_eps=simplify_eps))

    param_diffs: dict[str, int] = {}
    if not is_active_clip and baseline_params:
        param_diffs = _compute_param_diffs(clip.params, baseline_params)
        envelopes.extend(_build_static_diff_envelopes(param_diffs, plugin_kind=plugin_kind))
        if param_diffs:
            notices.append(
                ConversionNotice(
                    code="MULTI_CLIP_PARAM_DIFF",
                    message=(
                        f"AudioClip {clip.name!r} has static params differing from active clip: "
                        f"{sorted(param_diffs.keys())}"
                    ),
                    level="notice",
                    context=f"{track_id}:{clip.name}",
                )
            )

    return AudioClipPlan(
        clip_id=clip_id,
        name=clip.name or clip.track_name or f"Audio {clip.clip_index}",
        track_id=track_id,
        output_index=clip.output_index if clip.output_index is not None else 0,
        source_clip_index=clip.clip_index,
        is_arrangement_only=clip.is_arrangement_only,
        section_index=clip.section,
        colour_hex=colour_hex,
        colour_offset=clip.colour_offset,
        length_beats=len_beats,
        play_start_beats=play_start_beats,
        loop_start_beats=0.0,
        loop_end_beats=len_beats,
        duration_beats=len_beats,
        file_path=norm_path,
        sample_asset=asset,
        start_sample_pos=start_pos,
        end_sample_pos=end_pos,
        zone_start_sec=zone_start_sec,
        zone_end_sec=zone_end_sec,
        pitch_speed_independent=clip.pitch_speed_independent,
        warp_algorithm=warp_algo,
        reversed=clip.reversed,
        transpose=clip.transpose,
        cents=clip.cents,
        attack_raw=clip.attack,
        fade_in_sec=fade_in_sec,
        overdubs=has_overdubs,
        is_solo=clip.is_soloing,
        is_playing=clip.is_playing,
        enable=True,
        envelopes=tuple(envelopes),
        param_diffs=param_diffs,
    )


def _drum_param_sort_key(name: str) -> tuple[int, str]:
    if name == "volume":
        return (0, name)
    if name in ("volumePostFX", "volumePostReverbSend"):
        return (1, name)
    return (2, name)


def _enrich_note_clip_multi_clip_diffs(
    clip_plan: NoteClipPlan,
    ir_clip: InstrumentClip,
    output: OutputTrack,
    is_active_clip: bool,
    notices: list[ConversionNotice],
    *,
    plugin_kind: str | None = None,
    drum_has_deluge_fx: Mapping[tuple[int, int], bool] | None = None,
) -> NoteClipPlan:
    """Detect static parameter, arpeggiator, and per-drum parameter differences vs the output's active clip."""
    if is_active_clip:
        return clip_plan

    envelopes = list(clip_plan.envelopes)
    clip_params = ir_clip.sound_params or ir_clip.kit_params or ir_clip.params
    param_diffs = _compute_param_diffs(clip_params, merged_output_params(output))
    envelopes.extend(_build_static_diff_envelopes(param_diffs, plugin_kind=plugin_kind))
    if param_diffs:
        notices.append(
            ConversionNotice(
                code="MULTI_CLIP_PARAM_DIFF",
                message=(
                    f"Clip {clip_plan.name!r} on output {output.name!r} has static params "
                    f"differing from active clip: {sorted(param_diffs.keys())}"
                ),
                level="notice",
                context=f"{output.name}:{clip_plan.name}",
            )
        )

    arp_differs = _arp_configs_differ(ir_clip.arpeggiator, output.arpeggiator)
    if arp_differs and ir_clip.arpeggiator is not None and output.arpeggiator is not None:
        notices.append(
            ConversionNotice(
                code="MULTI_CLIP_ARP_DIFF",
                message=(
                    f"Clip {clip_plan.name!r} on output {output.name!r} has arpeggiator settings "
                    f"(mode={ir_clip.arpeggiator.mode!r}, octaves={ir_clip.arpeggiator.num_octaves}) "
                    f"differing from active clip (mode={output.arpeggiator.mode!r}, "
                    f"octaves={output.arpeggiator.num_octaves})"
                ),
                level="notice",
                context=f"{output.name}:{clip_plan.name}",
            )
        )

    drum_param_diffs: dict[int, dict[str, int]] = {}
    if isinstance(output, KitOutput):
        drums_by_idx = {d.drum_index: d for d in output.drums}
        for row in ir_clip.note_rows:
            if row.drum_index is None or row.drum_index not in drums_by_idx:
                continue
            drum_src = drums_by_idx[row.drum_index]
            d_diffs = _compute_drum_param_diffs(
                row.sound_params, merged_drum_params(drum_src), drum_src
            )
            if d_diffs:
                drum_param_diffs[row.drum_index] = d_diffs
                has_fx = bool(
                    drum_has_deluge_fx is not None
                    and drum_has_deluge_fx.get((output.output_index, row.drum_index), False)
                )
                seen_drum_param_keys: set[str] = set()
                seen_drum_vst3_keys: set[str] = set()

                for pname, pval in sorted(d_diffs.items(), key=lambda item: _drum_param_sort_key(item[0])):
                    if isinstance(drum_src, SampleDrum) and pname in (
                        "volume",
                        "volumePostFX",
                        "volumePostReverbSend",
                        "pan",
                    ):
                        mapped_diff = scale_deluge_param_value(pname, pval)
                        if mapped_diff is None:
                            continue
                        canon_name, _, diff_unit, diff_val = mapped_diff
                        if canon_name in seen_drum_param_keys:
                            continue
                        seen_drum_param_keys.add(canon_name)
                        envelopes.append(
                            EnvelopePlan(
                                param_name=canon_name,
                                target_kind="drum_param",
                                unit=diff_unit,
                                points=(
                                    EnvelopePointPlan(
                                        time_beats=0.0,
                                        value=diff_val,
                                        raw_value=pval,
                                        is_interpolated=False,
                                    ),
                                ),
                                is_static_override=True,
                                drum_index=row.drum_index,
                            )
                        )
                    elif isinstance(drum_src, SampleDrum) and has_fx:
                        spec = resolve_vst3_param_spec("deluge-fx", pname)
                        if spec is not None:
                            vkey = f"vst3:{spec.apvts_id}"
                            if vkey in seen_drum_vst3_keys:
                                continue
                            seen_drum_vst3_keys.add(vkey)
                            envelopes.append(
                                EnvelopePlan(
                                    param_name=vkey,
                                    target_kind="drum_vst3_param",
                                    unit="normalized",
                                    points=(
                                        EnvelopePointPlan(
                                            time_beats=0.0,
                                            value=scale_deluge_q31_to_vst3_norm(pval, spec.scaling),
                                            raw_value=pval,
                                            is_interpolated=False,
                                        ),
                                    ),
                                    is_static_override=True,
                                    drum_index=row.drum_index,
                                )
                            )
                        else:
                            envelopes.append(
                                EnvelopePlan(
                                    param_name=pname,
                                    target_kind="drum_unmapped_param",
                                    unit="normalized",
                                    points=(
                                        EnvelopePointPlan(
                                            time_beats=0.0,
                                            value=(pval / float(1 << 31) + 1.0) * 0.5,
                                            raw_value=pval,
                                            is_interpolated=False,
                                        ),
                                    ),
                                    is_static_override=True,
                                    drum_index=row.drum_index,
                                )
                            )
                    else:
                        envelopes.append(
                            EnvelopePlan(
                                param_name=pname,
                                target_kind="drum_param",
                                unit="normalized",
                                points=(
                                    EnvelopePointPlan(
                                        time_beats=0.0,
                                        value=(pval / float(1 << 31) + 1.0) * 0.5,
                                        raw_value=pval,
                                        is_interpolated=False,
                                    ),
                                ),
                                is_static_override=True,
                                drum_index=row.drum_index,
                            )
                        )
                notices.append(
                    ConversionNotice(
                        code="MULTI_CLIP_DRUM_PARAM_DIFF",
                        message=(
                            f"Kit {output.name!r} clip {clip_plan.name!r} drum[{row.drum_index}] "
                            f"({drum_src.name!r}) has static params differing from active clip: "
                            f"{sorted(d_diffs.keys())}"
                        ),
                        level="notice",
                        context=f"{output.name}:{clip_plan.name}:drum[{row.drum_index}]",
                    )
                )

    return replace(
        clip_plan,
        envelopes=tuple(envelopes),
        arp_differs_from_track=arp_differs,
        param_diffs=param_diffs,
        drum_param_diffs=drum_param_diffs,
    )


def _build_kit_drum_plans(
    kit: KitOutput,
    active_clip: InstrumentClip | None,
    sample_registry: dict[str, SampleAssetPlan],
    notices: list[ConversionNotice],
) -> tuple[KitDrumPlan, ...]:
    row_by_drum: dict[int, NoteRow] = {}
    if active_clip is not None:
        for r in active_clip.note_rows:
            if r.drum_index is not None and r.drum_index not in row_by_drum:
                row_by_drum[r.drum_index] = r

    drum_plans: list[KitDrumPlan] = []
    for drum in kit.drums:
        pad_note = kit_drum_to_midi_key(drum.drum_index)
        if pad_note is None:
            notices.append(
                ConversionNotice(
                    code="KIT_DRUM_INDEX_OUT_OF_RANGE",
                    message=(
                        f"Kit {kit.name!r} drum {drum.name!r} index {drum.drum_index} "
                        f"exceeds MIDI key range (0..91); skipped"
                    ),
                    level="warning",
                    context=f"kit:{kit.name}:drum:{drum.drum_index}",
                )
            )
            continue
        active_row = row_by_drum.get(drum.drum_index)
        muted = active_row.muted if active_row is not None else False
        merged_drum = merged_drum_params(drum)
        row_params = (
            {**merged_drum, **active_row.sound_params}
            if (active_row is not None and active_row.sound_params)
            else merged_drum
        )
        vol_curve = _find_active_param_curve(row_params, "volume")
        pan_curve = row_params.get("pan")
        vol_lin = deluge_volume_to_linear(vol_curve.current_value) if vol_curve is not None else 0.8
        pan_norm = deluge_pan_to_norm(pan_curve.current_value) if pan_curve is not None else 0.0
        raw_active = {k: v.current_value for k, v in row_params.items()}

        if isinstance(drum, SampleDrum):
            norm_path = _safe_normalize_sample_path(drum.file_name)
            asset = _lookup_sample_asset(sample_registry, norm_path)
            sr = asset.sample_rate if (asset is not None and asset.sample_rate > 0) else 44100
            raw_z_start = max(0, drum.zone.start_sample_pos)
            raw_z_end = max(raw_z_start, drum.zone.end_sample_pos)
            if raw_z_end == 0 and asset is not None and asset.num_frames > 0:
                raw_z_end = asset.num_frames

            if drum.reversed and asset is not None and asset.num_frames > 0:
                total_frames = asset.num_frames
                clamped_end = min(total_frames, raw_z_end) if raw_z_end > 0 else total_frames
                clamped_start = min(clamped_end, raw_z_start)
                z_start = max(0, total_frames - clamped_end)
                z_end = max(z_start, total_frames - clamped_start)
            else:
                z_start = raw_z_start
                z_end = raw_z_end
            drum_plans.append(
                KitDrumPlan(
                    drum_index=drum.drum_index,
                    pad_note=pad_note,
                    name=drum.name or f"Drum {drum.drum_index}",
                    drum_type="sample",
                    choke=drum.choke or (drum.polyphonic == "choke"),
                    muted=muted,
                    volume_linear=vol_lin,
                    pan_norm=pan_norm,
                    file_name=norm_path,
                    sample_asset=asset,
                    loop_mode=drum.loop_mode,
                    reversed=drum.reversed,
                    time_stretch_enable=drum.time_stretch_enable,
                    transpose=drum.transpose,
                    cents=drum.cents,
                    zone_start_sample=z_start,
                    zone_end_sample=z_end,
                    zone_start_sec=z_start / float(sr),
                    zone_end_sec=z_end / float(sr),
                    active_params=raw_active,
                )
            )
        elif isinstance(drum, SynthDrum):
            notices.append(
                ConversionNotice(
                    code="NON_SAMPLE_KIT_DRUM",
                    message=(
                        f"Kit {kit.name!r} drum[{drum.drum_index}] ({drum.name!r}) is a SynthDrum; "
                        f"mapped to notes child at key {pad_note}"
                    ),
                    level="notice",
                    context=f"{kit.name}:{drum.name}",
                )
            )
            drum_plans.append(
                KitDrumPlan(
                    drum_index=drum.drum_index,
                    pad_note=pad_note,
                    name=drum.name or f"SynthDrum {drum.drum_index}",
                    drum_type="synth",
                    choke=drum.choke or (drum.polyphonic == "choke"),
                    muted=muted,
                    volume_linear=vol_lin,
                    pan_norm=pan_norm,
                    transpose=drum.transpose,
                    cents=drum.cents,
                    active_params=raw_active,
                    synth_mode=drum.mode,
                    osc1_type=drum.osc1.osc_type,
                    osc1_transpose=drum.osc1.transpose,
                    osc1_cents=drum.osc1.cents,
                    osc1_file_name=drum.osc1.file_name,
                    osc2_type=drum.osc2.osc_type,
                    osc2_transpose=drum.osc2.transpose,
                    osc2_cents=drum.osc2.cents,
                    osc2_file_name=drum.osc2.file_name,
                    lpf_mode=drum.lpf_mode,
                    hpf_mode=drum.hpf_mode,
                    arpeggiator=drum.arpeggiator,
                )
            )
        elif isinstance(drum, MidiDrum):
            notices.append(
                ConversionNotice(
                    code="NON_SAMPLE_KIT_DRUM",
                    message=(
                        f"Kit {kit.name!r} drum[{drum.drum_index}] is a MidiDrum "
                        f"(ch={drum.channel}, note={drum.note}); mapped to notes child at key {pad_note}"
                    ),
                    level="notice",
                    context=f"{kit.name}:midi_{drum.drum_index}",
                )
            )
            drum_plans.append(
                KitDrumPlan(
                    drum_index=drum.drum_index,
                    pad_note=pad_note,
                    name=drum.name or f"MIDI {drum.note}",
                    drum_type="midi",
                    muted=muted,
                    midi_channel=drum.channel,
                    midi_note=drum.note,
                    active_params=raw_active,
                )
            )
        elif isinstance(drum, GateDrum):
            notices.append(
                ConversionNotice(
                    code="NON_SAMPLE_KIT_DRUM",
                    message=(
                        f"Kit {kit.name!r} drum[{drum.drum_index}] is a GateDrum "
                        f"(ch={drum.channel}); mapped to notes child at key {pad_note}"
                    ),
                    level="notice",
                    context=f"{kit.name}:gate_{drum.drum_index}",
                )
            )
            drum_plans.append(
                KitDrumPlan(
                    drum_index=drum.drum_index,
                    pad_note=pad_note,
                    name=drum.name or f"Gate {drum.channel}",
                    drum_type="gate",
                    muted=muted,
                    gate_channel=drum.channel,
                    active_params=raw_active,
                )
            )

    return tuple(drum_plans)


def _find_active_instrument_clip(
    output: SoundOutput,
    all_ir_clips: Sequence[SessionClip],
) -> InstrumentClip | None:
    if output.active_clip_index is not None:
        for c in all_ir_clips:
            if (
                c.output_index == output.output_index
                and isinstance(c, InstrumentClip)
                and c.clip_index == output.active_clip_index
                and c.is_arrangement_only == output.active_clip_is_arrangement_only
            ):
                return c
    for c in all_ir_clips:
        if c.output_index == output.output_index and isinstance(c, InstrumentClip):
            return c
    return None


def _track_clips_use_mpe(clips: Sequence[NoteClipPlan | AudioClipPlan]) -> bool:
    for clip in clips:
        if not isinstance(clip, NoteClipPlan):
            continue
        for note in (*clip.notes, *clip.fill_notes, *clip.last_iterance_notes):
            if note.pitch_bend_points or note.timbre_points or note.pressure_points:
                return True
    return False


def _collect_raw_drum_auto_or_diff_params(
    kit: KitOutput,
    all_ir_clips: Sequence[SessionClip],
) -> dict[int, set[str]]:
    """Collect automated or multi-clip diffed raw param names per `SampleDrum` index in `kit`."""
    raw_by_drum: dict[int, set[str]] = {}
    sample_drums_by_idx: dict[int, SampleDrum] = {
        d.drum_index: d for d in kit.drums if isinstance(d, SampleDrum)
    }
    baselines: dict[int, dict[str, ParamCurve]] = {}
    for didx, drum in sample_drums_by_idx.items():
        merged = merged_drum_params(drum)
        baselines[didx] = merged
        raw_by_drum[didx] = {pname for pname, curve in merged.items() if curve.is_automated}

    for ir_clip in all_ir_clips:
        if ir_clip.output_index != kit.output_index or not isinstance(ir_clip, InstrumentClip):
            continue
        for row in ir_clip.note_rows:
            if row.drum_index is None or row.drum_index not in sample_drums_by_idx:
                continue
            drum = sample_drums_by_idx[row.drum_index]
            names = raw_by_drum[row.drum_index]
            for pname, curve in row.sound_params.items():
                if curve.is_automated:
                    names.add(pname)
            diffs = _compute_drum_param_diffs(row.sound_params, baselines[row.drum_index], drum)
            names.update(diffs.keys())
    return raw_by_drum


def _build_kit_drum_clip_envelopes(
    ir_clip: InstrumentClip,
    kit: KitOutput,
    ppq: int,
    *,
    drum_has_deluge_fx: Mapping[tuple[int, int], bool],
    simplify_eps: float = DEFAULT_AUTOMATION_SIMPLIFY_EPS,
) -> tuple[list[EnvelopePlan], dict[int, float]]:
    """Build clip-level per-drum envelopes (`drum_param`, `drum_vst3_param`, `drum_unmapped_param`) and row loop lengths."""
    drum_envs: list[EnvelopePlan] = []
    drum_loop_lens: dict[int, float] = {}
    sample_drums = {d.drum_index for d in kit.drums if isinstance(d, SampleDrum)}

    for row in ir_clip.note_rows:
        if row.drum_index is None or row.drum_index not in sample_drums:
            continue
        if row.length_ticks is not None:
            drum_loop_lens[row.drum_index] = ticks_to_beats(row.length_ticks, ppq)
        if not row.sound_params:
            continue

        has_fx = drum_has_deluge_fx.get((kit.output_index, row.drum_index), False)
        seen_targets: set[str] = set()
        for pname, curve in sorted(row.sound_params.items(), key=lambda item: _drum_param_sort_key(item[0])):
            if not curve.is_automated:
                continue
            out_flags = shift_incoming_to_outgoing_flags(
                [pt.is_interpolated for pt in curve.points]
            )
            if pname in ("volume", "volumePostFX", "volumePostReverbSend", "pan"):
                mapped = scale_deluge_param_value(pname, curve.current_value)
                if mapped is None:
                    continue
                canon_name, _, unit, _ = mapped
                if canon_name in seen_targets:
                    continue
                seen_targets.add(canon_name)
                raw_pts = tuple(
                    EnvelopePointPlan(
                        time_beats=ticks_to_beats(pt.pos_ticks, ppq),
                        value=pt_mapped[3]
                        if (pt_mapped := scale_deluge_param_value(pname, pt.value)) is not None
                        else 0.0,
                        raw_value=pt.value,
                        is_interpolated=out_interp,
                    )
                    for pt, out_interp in zip(curve.points, out_flags)
                )
                pts = simplify_envelope_points(
                    raw_pts,
                    unit=unit,
                    value_scale=native_param_value_scale(canon_name, unit),
                    eps=simplify_eps,
                )
                drum_envs.append(
                    EnvelopePlan(
                        param_name=canon_name,
                        target_kind="drum_param",
                        unit=unit,
                        points=pts,
                        drum_index=row.drum_index,
                    )
                )
                continue

            if not has_fx:
                continue

            spec = resolve_vst3_param_spec("deluge-fx", pname)
            if spec is not None:
                vkey = f"vst3:{spec.apvts_id}"
                if vkey in seen_targets:
                    continue
                seen_targets.add(vkey)
                raw_pts = tuple(
                    EnvelopePointPlan(
                        time_beats=ticks_to_beats(pt.pos_ticks, ppq),
                        value=scale_deluge_q31_to_vst3_norm(pt.value, spec.scaling),
                        raw_value=pt.value,
                        is_interpolated=out_interp,
                    )
                    for pt, out_interp in zip(curve.points, out_flags)
                )
                pts = simplify_envelope_points(
                    raw_pts,
                    unit="normalized",
                    eps=simplify_eps,
                )
                drum_envs.append(
                    EnvelopePlan(
                        param_name=vkey,
                        target_kind="drum_vst3_param",
                        unit="normalized",
                        points=pts,
                        drum_index=row.drum_index,
                    )
                )
            else:
                pts = tuple(
                    EnvelopePointPlan(
                        time_beats=ticks_to_beats(pt.pos_ticks, ppq),
                        value=(pt.value / float(1 << 31) + 1.0) * 0.5,
                        raw_value=pt.value,
                        is_interpolated=out_interp,
                    )
                    for pt, out_interp in zip(curve.points, out_flags)
                )
                drum_envs.append(
                    EnvelopePlan(
                        param_name=pname,
                        target_kind="drum_unmapped_param",
                        unit="normalized",
                        points=pts,
                        drum_index=row.drum_index,
                    )
                )
    return drum_envs, drum_loop_lens


def _strip_kit_drum_unmapped_envelopes(
    clip_plan: NoteClipPlan,
    parent_track_id: str,
    notices: list[ConversionNotice],
    reported_keys: set[tuple[str, str]],
) -> NoteClipPlan:
    """Strip `drum_unmapped_param` envelopes from `clip_plan` and emit deduplicated `DELUGE_FX_AUTOMATION_UNMAPPED`."""
    kept: list[EnvelopePlan] = []
    changed = False
    for env in clip_plan.envelopes:
        if env.target_kind == "drum_unmapped_param":
            changed = True
            drum_key = f"{parent_track_id}_d{env.drum_index}"
            key = (drum_key, env.param_name)
            if env.points and key not in reported_keys:
                reported_keys.add(key)
                notices.append(
                    ConversionNotice(
                        code="DELUGE_FX_AUTOMATION_UNMAPPED",
                        message=(
                            f"Clip {clip_plan.name!r} on {DELUGE_FX_NAME} track {drum_key} has "
                            f"{'static diff' if env.is_static_override else 'automated'} parameter "
                            f"{env.param_name!r} ({len(env.points)} points) not bound to VST3 automation"
                        ),
                        level="notice",
                        context=f"{drum_key}:{clip_plan.name}:{env.param_name}",
                    )
                )
            continue
        kept.append(env)
    return replace(clip_plan, envelopes=tuple(kept)) if changed else clip_plan


_ClipPlanT = TypeVar("_ClipPlanT", NoteClipPlan, AudioClipPlan)


def _strip_vst_unbound_clip_envelopes(
    clip_plan: _ClipPlanT,
    track_id: str,
    plugin_kind: str,
    notices: list[ConversionNotice],
    reported_keys: set[tuple[str, str]],
) -> _ClipPlanT:
    """Strip unmappable parameter envelopes from a DelugeSynth or DelugeFX clip and emit notice once."""
    is_fx = plugin_kind == "deluge-fx"
    notice_code = "DELUGE_FX_AUTOMATION_UNMAPPED" if is_fx else "DELUGE_VST_AUTOMATION_UNMAPPED"
    plugin_label = DELUGE_FX_NAME if is_fx else DELUGE_SYNTH_NAME

    kept: list[EnvelopePlan] = []
    changed = False
    for env in clip_plan.envelopes:
        if env.target_kind == "unmapped_param":
            changed = True
            key = (track_id, env.param_name)
            if env.points and key not in reported_keys:
                reported_keys.add(key)
                notices.append(
                    ConversionNotice(
                        code=notice_code,
                        message=(
                            f"Clip {clip_plan.name!r} on {plugin_label} track {track_id} has "
                            f"{'static diff' if env.is_static_override else 'automated'} parameter "
                            f"{env.param_name!r} ({len(env.points)} points) not bound to VST3 automation"
                        ),
                        level="notice",
                        context=f"{track_id}:{clip_plan.name}:{env.param_name}",
                    )
                )
            continue
        kept.append(env)
    return replace(clip_plan, envelopes=tuple(kept)) if changed else clip_plan


def _collect_raw_auto_or_diff_params(
    output: OutputTrack,
    all_ir_clips: Sequence[SessionClip],
) -> set[str]:
    """Collect raw Deluge param names that are automated or multi-clip diffed for `output`."""
    raw_names: set[str] = set()
    baseline = merged_output_params(output)
    for pname, curve in baseline.items():
        if curve.is_automated:
            raw_names.add(pname)
    for ir_clip in all_ir_clips:
        if ir_clip.output_index != output.output_index:
            continue
        if isinstance(ir_clip, AudioClip):
            clip_params = ir_clip.params
        elif isinstance(ir_clip, InstrumentClip):
            clip_params = ir_clip.sound_params or ir_clip.kit_params or ir_clip.params
        else:
            continue
        for pname, curve in clip_params.items():
            if curve.is_automated:
                raw_names.add(pname)
            base_curve = baseline.get(pname)
            if base_curve is not None and curve.current_value != base_curve.current_value:
                raw_names.add(pname)
    return raw_names


def _has_sidechain_routing(output: OutputTrack) -> bool:
    ap = merged_output_params(output)
    drum_sidechain = isinstance(output, KitOutput) and any(
        getattr(d, "sidechain_send", 0) not in (0, -2147483648) for d in output.drums
    )
    return (
        output.sidechain_send not in (0, -2147483648)
        or drum_sidechain
        or (output.sidechain is not None and output.sidechain.volume > 0)
        or (
            "sidechainCompressorVolume" in ap
            and ap["sidechainCompressorVolume"].current_value > -2147483648
        )
    )


def _build_arp_device(output: OutputTrack, track_id: str) -> DevicePlan | None:
    if output.arpeggiator is None or output.arpeggiator.mode == "off":
        return None
    return DevicePlan(
        device_id=f"{track_id}_arp",
        device_type="arpeggiator",
        device_name="Arpeggiator",
        device_role="noteFX",
        enabled=True,
        params={
            "mode": output.arpeggiator.mode,
            "num_octaves": output.arpeggiator.num_octaves,
            "sync_level": output.arpeggiator.sync_level,
            "note_mode": output.arpeggiator.note_mode,
            "octave_mode": output.arpeggiator.octave_mode,
        },
    )


def _build_track_devices(
    output: OutputTrack,
    track_id: str,
    automated_or_diff_params: set[str] | None = None,
    notices: list[ConversionNotice] | None = None,
) -> tuple[DevicePlan, ...]:
    """Construct target-neutral `DevicePlan`s for non-neutral arpeggiator, Equalizer, and Compressor."""
    devices: list[DevicePlan] = []
    auto_params = automated_or_diff_params if automated_or_diff_params is not None else set()

    arp_dev = _build_arp_device(output, track_id)
    if arp_dev is not None:
        devices.append(arp_dev)

    # WS5.1: <Equalizer> when EQ or LPF/HPF filter is non-neutral or targeted by automation/diffs
    ap = merged_output_params(output)
    bass_raw = ap["bass"].current_value if "bass" in ap else 0
    treble_raw = ap["treble"].current_value if "treble" in ap else 0
    bass_freq_curve = ap.get("bassFrequency") or ap.get("bassFreq")
    treble_freq_curve = ap.get("trebleFrequency") or ap.get("trebleFreq")
    bass_freq_raw = bass_freq_curve.current_value if bass_freq_curve is not None else 0
    treble_freq_raw = treble_freq_curve.current_value if treble_freq_curve is not None else 0
    lpf_freq_raw = ap["lpfFrequency"].current_value if "lpfFrequency" in ap else 2147483647
    lpf_res_raw = ap["lpfResonance"].current_value if "lpfResonance" in ap else -2147483648
    hpf_freq_raw = ap["hpfFrequency"].current_value if "hpfFrequency" in ap else -2147483648
    hpf_res_raw = ap["hpfResonance"].current_value if "hpfResonance" in ap else -2147483648

    low_shelf_active = (
        bass_raw != 0
        or bass_freq_raw not in (0, -2147483648)
        or "bass" in auto_params
        or "bassFrequency" in auto_params
        or "bassFreq" in auto_params
    )
    high_shelf_active = (
        treble_raw != 0
        or treble_freq_raw not in (0, -2147483648)
        or "treble" in auto_params
        or "trebleFrequency" in auto_params
        or "trebleFreq" in auto_params
    )
    lpf_active = (
        deluge_int32_to_knob_pos(lpf_freq_raw) < 64
        or deluge_int32_to_knob_pos(lpf_res_raw) > -64
        or "lpfFrequency" in auto_params
        or "lpfResonance" in auto_params
    )
    hpf_active = (
        deluge_int32_to_knob_pos(hpf_freq_raw) > -64
        or deluge_int32_to_knob_pos(hpf_res_raw) > -64
        or "hpfFrequency" in auto_params
        or "hpfResonance" in auto_params
    )

    if low_shelf_active or high_shelf_active or lpf_active or hpf_active:
        low_freq_hz = (
            deluge_freq_to_hz(bass_freq_raw)
            if bass_freq_raw not in (0, -2147483648)
            else 100.0
        )
        high_freq_hz = (
            deluge_freq_to_hz(treble_freq_raw)
            if treble_freq_raw not in (0, -2147483648)
            else 4000.0
        )
        lpf_freq_hz = deluge_freq_to_hz(lpf_freq_raw)
        lpf_q = deluge_resonance_to_q(lpf_res_raw)
        hpf_freq_hz = deluge_freq_to_hz(hpf_freq_raw)
        hpf_q = deluge_resonance_to_q(hpf_res_raw)
        lpf_order = 2 if output.lpf_mode.lower().startswith("12") else 4
        hpf_order = 2 if output.hpf_mode.lower().startswith("12") else 4

        devices.append(
            DevicePlan(
                device_id=f"{track_id}_eq",
                device_type="equalizer",
                device_name="Equalizer",
                device_role="audioFX",
                enabled=True,
                params={
                    "low_shelf_freq_hz": low_freq_hz,
                    "low_shelf_gain_db": deluge_eq_gain_to_db(bass_raw),
                    "low_shelf_q": 0.707,
                    "low_shelf_order": 2,
                    "low_shelf_enabled": low_shelf_active,
                    "high_shelf_freq_hz": high_freq_hz,
                    "high_shelf_gain_db": deluge_eq_gain_to_db(treble_raw),
                    "high_shelf_q": 0.707,
                    "high_shelf_order": 2,
                    "high_shelf_enabled": high_shelf_active,
                    "lpf_freq_hz": lpf_freq_hz,
                    "lpf_gain_db": 0.0,
                    "lpf_q": lpf_q,
                    "lpf_order": lpf_order,
                    "lpf_enabled": lpf_active,
                    "hpf_freq_hz": hpf_freq_hz,
                    "hpf_gain_db": 0.0,
                    "hpf_q": hpf_q,
                    "hpf_order": hpf_order,
                    "hpf_enabled": hpf_active,
                    "input_gain_db": 0.0,
                    "output_gain_db": 0.0,
                },
            )
        )

    # WS5.2: <Compressor> when audio_compressor or sidechainSend/ducking is non-neutral or automated
    comp = output.audio_compressor
    comp_non_neutral = comp is not None and (
        comp.thresh != 0 or comp.ratio > 0 or comp.attack > 0 or comp.release > 0
    )
    sc_send_active = _has_sidechain_routing(output)
    thresh_param_active = (
        (
            "compressorThreshold" in ap
            and ap["compressorThreshold"].current_value > -2147483648
        )
        or "compressorThreshold" in auto_params
        or "sidechainCompressorVolume" in auto_params
    )

    if comp_non_neutral or sc_send_active or thresh_param_active:
        if sc_send_active and notices is not None:
            notices.append(
                ConversionNotice(
                    code="SIDECHAIN_ROUTING_UNSUPPORTED",
                    message=(
                        f"Track {output.name!r} uses Deluge sidechain/ducking; attached <Compressor> "
                        f"(DAWproject 1.0 has no sidechain routing target)"
                    ),
                    level="notice",
                    context=track_id,
                )
            )
        raw_attack = comp.attack if comp is not None else 0
        raw_release = comp.release if comp is not None else 0
        raw_ratio = comp.ratio if comp is not None else 0
        raw_thresh = (
            comp.thresh
            if (comp is not None and comp.thresh != 0)
            else (
                ap["compressorThreshold"].current_value
                if (
                    "compressorThreshold" in ap
                    and ap["compressorThreshold"].current_value > -2147483648
                )
                else 0
            )
        )
        devices.append(
            DevicePlan(
                device_id=f"{track_id}_comp",
                device_type="compressor",
                device_name="Compressor",
                device_role="audioFX",
                enabled=True,
                params={
                    "attack_sec": deluge_comp_attack_to_sec(raw_attack),
                    "auto_makeup": False,
                    "input_gain_db": 0.0,
                    "output_gain_db": 0.0,
                    "ratio": deluge_comp_ratio(raw_ratio),
                    "release_sec": deluge_comp_release_to_sec(raw_release),
                    "threshold_db": deluge_comp_threshold_to_db(raw_thresh),
                    "attack": raw_attack,
                    "release": raw_release,
                    "thresh": raw_thresh,
                    "ratio_raw": raw_ratio,
                },
            )
        )
    return tuple(devices)


_CANON_PARAM_ALIASES: dict[str, tuple[str, ...]] = {
    "volume": ("volume", "volumePostFX", "volumePostReverbSend"),
    "delayFeedback": ("delayFeedback", "delayRate"),
    "compressorThreshold": ("compressorThreshold", "sidechainCompressorVolume"),
    "transpose": ("transpose", "pitch"),
}


def _find_active_param_curve(
    active_params: Mapping[str, ParamCurve],
    canon_name: str,
) -> ParamCurve | None:
    for key in _CANON_PARAM_ALIASES.get(canon_name, (canon_name,)):
        curve = active_params.get(key)
        if curve is not None:
            return curve
    return None


def _stitch_arrangement_envelope_points(
    *,
    param_name: str,
    target_kinds: tuple[str, ...],
    diff_target_kind: str,
    unit: str,
    value_scale: float | None,
    all_clips: Sequence[NoteClipPlan | AudioClipPlan],
    arrangement_instances: Sequence[ArrangerClipPlan],
    baseline_val: float,
    baseline_raw: int,
    out_points_fn: Callable[[], Sequence[EnvelopePointPlan] | None] | None,
    simplify_eps: float,
    drum_index: int | None = None,
) -> list[EnvelopePointPlan]:
    """Stitch track-level arrangement envelope points across instances, or fall back when no arrangement exists."""

    def _clip_auto_envs(clip: NoteClipPlan | AudioClipPlan) -> list[EnvelopePlan]:
        return [
            e
            for e in clip.envelopes
            if not e.is_static_override
            and e.drum_index == drum_index
            and e.param_name == param_name
            and e.target_kind in target_kinds
            and len(e.points) > 0
        ]

    def _clip_diff_envs(clip: NoteClipPlan | AudioClipPlan) -> list[EnvelopePlan]:
        return [
            e
            for e in clip.envelopes
            if e.is_static_override
            and e.drum_index == drum_index
            and e.target_kind == diff_target_kind
            and e.param_name == param_name
            and e.points
        ]

    pts: list[EnvelopePointPlan] = []
    if arrangement_instances:
        has_arr_auto = any(
            inst.clip is not None and bool(_clip_auto_envs(inst.clip))
            for inst in arrangement_instances
        )
        has_arr_diff = any(
            inst.clip is not None and bool(_clip_diff_envs(inst.clip))
            for inst in arrangement_instances
        )
        if has_arr_auto or has_arr_diff:
            for inst in sorted(arrangement_instances, key=lambda i: i.start_beats):
                if inst.clip is None:
                    continue
                clip_auto_envs = _clip_auto_envs(inst.clip)
                if clip_auto_envs:
                    if isinstance(inst.clip, NoteClipPlan):
                        clip_loop_len = (
                            inst.clip.drum_loop_length_beats.get(
                                drum_index, inst.clip.base_length_beats
                            )
                            if drum_index is not None
                            else inst.clip.base_length_beats
                        )
                    else:
                        clip_loop_len = inst.clip.length_beats
                    pts.extend(
                        tile_clip_envelope_for_instance(
                            clip_auto_envs[0].points,
                            inst_start_beats=inst.start_beats,
                            inst_end_beats=inst.end_beats,
                            clip_loop_length_beats=clip_loop_len,
                            play_start_beats=inst.play_start_beats,
                        )
                    )
                else:
                    diff_envs = _clip_diff_envs(inst.clip)
                    if diff_envs:
                        d_pt = diff_envs[0].points[0]
                        pts.append(
                            EnvelopePointPlan(
                                time_beats=inst.start_beats,
                                value=d_pt.value,
                                raw_value=d_pt.raw_value,
                                is_interpolated=False,
                            )
                        )
                    else:
                        pts.append(
                            EnvelopePointPlan(
                                time_beats=inst.start_beats,
                                value=baseline_val,
                                raw_value=baseline_raw,
                                is_interpolated=False,
                            )
                        )
            return list(simplify_envelope_points(pts, unit=unit, value_scale=value_scale, eps=0.0))

        # No arrangement clip owns this param: allow output-level `out_points` fallback
        # (without leaking unrelated Session-only clip automation onto the Arrangement).
        out_points = out_points_fn() if out_points_fn is not None else None
        if out_points:
            return list(
                simplify_envelope_points(
                    out_points,
                    unit=unit,
                    value_scale=value_scale,
                    eps=simplify_eps,
                )
            )
        return []

    # Session-only or zero-clip fallback (when arrangement_instances is empty)
    for c in all_clips:
        clip_auto_envs = _clip_auto_envs(c)
        if clip_auto_envs:
            pts.extend(clip_auto_envs[0].points)
            break

    if not pts:
        for c in all_clips:
            diff_envs = _clip_diff_envs(c)
            if diff_envs:
                pts.append(diff_envs[0].points[0])
                break

    if not pts and out_points_fn is not None:
        out_points = out_points_fn()
        if out_points:
            pts.extend(
                simplify_envelope_points(
                    out_points,
                    unit=unit,
                    value_scale=value_scale,
                    eps=simplify_eps,
                )
            )

    if not pts:
        return []
    return list(simplify_envelope_points(pts, unit=unit, value_scale=value_scale, eps=0.0))


def _build_track_arrangement_envelopes(
    track: TrackPlan,
    output: OutputTrack,
    arrangement_instances: tuple[ArrangerClipPlan, ...],
    ppq: int,
    *,
    plugin_kind: str | None = None,
    notices: list[ConversionNotice] | None = None,
    reported_unmapped_keys: set[tuple[str, str]] | None = None,
    simplify_eps: float = DEFAULT_AUTOMATION_SIMPLIFY_EPS,
) -> tuple[EnvelopePlan, ...]:
    """Build arrangement/track-level `EnvelopePlan`s from clip automation curves and multi-clip parameter diffs."""
    all_clips = (*track.session_clips, *track.arrangement_only_clips)
    track_envelopes: list[EnvelopePlan] = []
    merged_out = merged_output_params(output)

    for canon_name in _ORDERED_MAPPABLE_PARAMS:
        mapped_info = scale_deluge_param_value(canon_name, 0)
        if mapped_info is None:
            continue
        _, target_kind, unit, _ = mapped_info
        skip_native_for_vst = (
            plugin_kind == "deluge-synth" and target_kind == "param"
        ) or (
            plugin_kind == "deluge-fx"
            and target_kind == "param"
            and canon_name not in ("volume", "pan")
        )
        if skip_native_for_vst:
            continue

        out_curve = _find_active_param_curve(merged_out, canon_name)
        has_out_auto = out_curve is not None and out_curve.is_automated
        baseline_raw = out_curve.current_value if out_curve is not None else 0
        baseline_scaled = scale_deluge_param_value(canon_name, baseline_raw)
        default_val = baseline_scaled[3] if baseline_scaled is not None else 0.0

        def _build_native_out_pts(
            _canon_name: str = canon_name,
            _out_curve: ParamCurve | None = out_curve,
            _has_out_auto: bool = has_out_auto,
        ) -> list[EnvelopePointPlan] | None:
            if not _has_out_auto or _out_curve is None:
                return None
            out_flags = shift_incoming_to_outgoing_flags(
                [pt.is_interpolated for pt in _out_curve.points]
            )
            pts_list: list[EnvelopePointPlan] = []
            for pt, out_interp in zip(_out_curve.points, out_flags):
                scaled_pt = scale_deluge_param_value(_canon_name, pt.value)
                if scaled_pt is not None:
                    pts_list.append(
                        EnvelopePointPlan(
                            time_beats=ticks_to_beats(pt.pos_ticks, ppq),
                            value=scaled_pt[3],
                            raw_value=pt.value,
                            is_interpolated=out_interp,
                        )
                    )
            return pts_list

        pts = _stitch_arrangement_envelope_points(
            param_name=canon_name,
            target_kinds=("param", "transpose"),
            diff_target_kind="static_diff",
            unit=unit,
            value_scale=native_param_value_scale(canon_name, unit),
            all_clips=all_clips,
            arrangement_instances=arrangement_instances,
            baseline_val=default_val,
            baseline_raw=baseline_raw,
            out_points_fn=_build_native_out_pts if has_out_auto else None,
            simplify_eps=simplify_eps,
        )

        if pts:
            track_envelopes.append(
                EnvelopePlan(
                    param_name=canon_name,
                    target_kind=target_kind,
                    unit=unit,
                    points=tuple(pts),
                )
            )

    if plugin_kind in ("deluge-synth", "deluge-fx"):
        vst_keys: set[str] = set()
        for c in all_clips:
            for e in c.envelopes:
                if e.target_kind == "vst3_param" and e.points:
                    vst_keys.add(e.param_name)
        for inst in arrangement_instances:
            if inst.clip is not None:
                for e in inst.clip.envelopes:
                    if e.target_kind == "vst3_param" and e.points:
                        vst_keys.add(e.param_name)

        out_curves_by_vkey: dict[str, tuple[str, ParamCurve]] = {}
        for pname, curve in merged_out.items():
            if not curve.is_automated:
                continue
            if plugin_kind == "deluge-fx" and pname in ("volume", "volumePostFX", "volumePostReverbSend", "pan"):
                continue
            if pname in ("pitch", "transpose"):
                continue
            spec = resolve_vst3_param_spec(plugin_kind, pname)
            if spec is not None:
                vkey = f"vst3:{spec.apvts_id}"
                vst_keys.add(vkey)
                out_curves_by_vkey.setdefault(vkey, (pname, curve))
            elif notices is not None:
                key = (track.track_id, pname)
                if reported_unmapped_keys is None or key not in reported_unmapped_keys:
                    if reported_unmapped_keys is not None:
                        reported_unmapped_keys.add(key)
                    notice_code = (
                        "DELUGE_FX_AUTOMATION_UNMAPPED"
                        if plugin_kind == "deluge-fx"
                        else "DELUGE_VST_AUTOMATION_UNMAPPED"
                    )
                    notices.append(
                        ConversionNotice(
                            code=notice_code,
                            message=(
                                f"Track {output.name!r} ({track.track_id}) has automated parameter "
                                f"{pname!r} ({len(curve.points)} points) not bound to VST3 automation"
                            ),
                            level="notice",
                            context=f"{track.track_id}:{pname}",
                        )
                    )

        for vkey in sorted(vst_keys):
            apvts_id = vkey.removeprefix("vst3:")
            spec = resolve_vst3_spec_by_apvts_id(plugin_kind, apvts_id)
            if spec is None:
                continue

            out_entry = out_curves_by_vkey.get(vkey)
            baseline_val = resolve_vst3_param_baseline_norm(plugin_kind, spec, output)
            baseline_raw = 0
            for alias in spec.deluge_aliases:
                bc = merged_out.get(alias)
                if bc is not None:
                    baseline_raw = bc.current_value
                    break

            def _build_vst_out_pts(
                _out_entry: tuple[str, ParamCurve] | None = out_entry,
                _spec: Vst3ParamSpec = spec,
            ) -> list[EnvelopePointPlan] | None:
                if _out_entry is None:
                    return None
                _, _out_curve = _out_entry
                out_flags = shift_incoming_to_outgoing_flags(
                    [pt.is_interpolated for pt in _out_curve.points]
                )
                return [
                    EnvelopePointPlan(
                        time_beats=ticks_to_beats(pt.pos_ticks, ppq),
                        value=scale_deluge_q31_to_vst3_norm(pt.value, _spec.scaling),
                        raw_value=pt.value,
                        is_interpolated=out_interp,
                    )
                    for pt, out_interp in zip(_out_curve.points, out_flags)
                ]

            pts = _stitch_arrangement_envelope_points(
                param_name=vkey,
                target_kinds=("vst3_param",),
                diff_target_kind="vst3_param",
                unit="normalized",
                value_scale=1.0,
                all_clips=all_clips,
                arrangement_instances=arrangement_instances,
                baseline_val=baseline_val,
                baseline_raw=baseline_raw,
                out_points_fn=_build_vst_out_pts if out_entry is not None else None,
                simplify_eps=simplify_eps,
            )

            if pts:
                track_envelopes.append(
                    EnvelopePlan(
                        param_name=vkey,
                        target_kind="vst3_param",
                        unit="normalized",
                        points=tuple(pts),
                    )
                )

    return tuple(track_envelopes)


def _build_kit_drum_child_envelopes(
    track: TrackPlan,
    drum_ir: SampleDrum,
    drum_plan: KitDrumPlan,
    drum_track_id: str,
    arrangement_instances: tuple[ArrangerClipPlan, ...],
    ppq: int,
    *,
    has_fx: bool,
    notices: list[ConversionNotice] | None = None,
    reported_unmapped_keys: set[tuple[str, str]] | None = None,
    simplify_eps: float = DEFAULT_AUTOMATION_SIMPLIFY_EPS,
) -> tuple[EnvelopePlan, ...]:
    """Build arrangement/track-level `EnvelopePlan`s for a `SampleDrum` child track (`t{i}_d{k}`)."""
    all_clips = (*track.session_clips, *track.arrangement_only_clips)
    child_envelopes: list[EnvelopePlan] = []
    merged_drum = merged_drum_params(drum_ir)
    drum_idx = drum_ir.drum_index

    # 1. Channel mixer volume & pan
    for canon_name, unit, baseline_val in (
        ("volume", "linear", drum_plan.volume_linear),
        (
            "pan",
            "normalized",
            max(0.0, min(1.0, (drum_plan.pan_norm + 1.0) * 0.5)),
        ),
    ):
        out_curve = _find_active_param_curve(merged_drum, canon_name)
        has_out_auto = out_curve is not None and out_curve.is_automated
        baseline_raw = out_curve.current_value if out_curve is not None else 0

        def _build_drum_native_out_pts(
            _canon_name: str = canon_name,
            _out_curve: ParamCurve | None = out_curve,
            _has_out_auto: bool = has_out_auto,
        ) -> list[EnvelopePointPlan] | None:
            if not _has_out_auto or _out_curve is None:
                return None
            out_flags = shift_incoming_to_outgoing_flags(
                [pt.is_interpolated for pt in _out_curve.points]
            )
            pts_list: list[EnvelopePointPlan] = []
            for pt, out_interp in zip(_out_curve.points, out_flags):
                scaled_pt = scale_deluge_param_value(_canon_name, pt.value)
                if scaled_pt is not None:
                    pts_list.append(
                        EnvelopePointPlan(
                            time_beats=ticks_to_beats(pt.pos_ticks, ppq),
                            value=scaled_pt[3],
                            raw_value=pt.value,
                            is_interpolated=out_interp,
                        )
                    )
            return pts_list

        pts = _stitch_arrangement_envelope_points(
            param_name=canon_name,
            target_kinds=("drum_param",),
            diff_target_kind="drum_param",
            unit=unit,
            value_scale=native_param_value_scale(canon_name, unit),
            all_clips=all_clips,
            arrangement_instances=arrangement_instances,
            baseline_val=baseline_val,
            baseline_raw=baseline_raw,
            out_points_fn=_build_drum_native_out_pts if (has_out_auto and not all_clips) else None,
            simplify_eps=simplify_eps,
            drum_index=drum_idx,
        )
        if pts:
            child_envelopes.append(
                EnvelopePlan(
                    param_name=canon_name,
                    target_kind="param",
                    unit=unit,
                    points=tuple(pts),
                )
            )

    # 2. Row DelugeFX VST3 parameter envelopes
    if has_fx:
        vst_keys: set[str] = set()
        for c in all_clips:
            for e in c.envelopes:
                if (
                    e.drum_index == drum_idx
                    and e.target_kind == "drum_vst3_param"
                    and e.points
                ):
                    vst_keys.add(e.param_name)
        for inst in arrangement_instances:
            if inst.clip is not None:
                for e in inst.clip.envelopes:
                    if (
                        e.drum_index == drum_idx
                        and e.target_kind == "drum_vst3_param"
                        and e.points
                    ):
                        vst_keys.add(e.param_name)

        out_curves_by_vkey: dict[str, tuple[str, ParamCurve]] = {}
        for pname, curve in merged_drum.items():
            if not curve.is_automated:
                continue
            if pname in ("volume", "volumePostFX", "volumePostReverbSend", "pan"):
                continue
            spec = resolve_vst3_param_spec("deluge-fx", pname)
            if spec is not None:
                vkey = f"vst3:{spec.apvts_id}"
                vst_keys.add(vkey)
                out_curves_by_vkey.setdefault(vkey, (pname, curve))
            elif notices is not None and not all_clips:
                key = (drum_track_id, pname)
                if reported_unmapped_keys is None or key not in reported_unmapped_keys:
                    if reported_unmapped_keys is not None:
                        reported_unmapped_keys.add(key)
                    notices.append(
                        ConversionNotice(
                            code="DELUGE_FX_AUTOMATION_UNMAPPED",
                            message=(
                                f"Drum {drum_ir.name!r} ({drum_track_id}) has automated parameter "
                                f"{pname!r} ({len(curve.points)} points) not bound to VST3 automation"
                            ),
                            level="notice",
                            context=f"{drum_track_id}:{pname}",
                        )
                    )

        for vkey in sorted(vst_keys):
            apvts_id = vkey.removeprefix("vst3:")
            spec = resolve_vst3_spec_by_apvts_id("deluge-fx", apvts_id)
            if spec is None:
                continue

            out_entry = out_curves_by_vkey.get(vkey)
            baseline_val = resolve_drum_vst3_param_baseline_norm(spec, drum_ir)
            baseline_raw = 0
            for alias in spec.deluge_aliases:
                bc = merged_drum.get(alias)
                if bc is not None:
                    baseline_raw = bc.current_value
                    break

            def _build_drum_vst_out_pts(
                _out_entry: tuple[str, ParamCurve] | None = out_entry,
                _spec: Vst3ParamSpec = spec,
            ) -> list[EnvelopePointPlan] | None:
                if _out_entry is None:
                    return None
                _, _out_curve = _out_entry
                out_flags = shift_incoming_to_outgoing_flags(
                    [pt.is_interpolated for pt in _out_curve.points]
                )
                return [
                    EnvelopePointPlan(
                        time_beats=ticks_to_beats(pt.pos_ticks, ppq),
                        value=scale_deluge_q31_to_vst3_norm(pt.value, _spec.scaling),
                        raw_value=pt.value,
                        is_interpolated=out_interp,
                    )
                    for pt, out_interp in zip(_out_curve.points, out_flags)
                ]

            pts = _stitch_arrangement_envelope_points(
                param_name=vkey,
                target_kinds=("drum_vst3_param",),
                diff_target_kind="drum_vst3_param",
                unit="normalized",
                value_scale=1.0,
                all_clips=all_clips,
                arrangement_instances=arrangement_instances,
                baseline_val=baseline_val,
                baseline_raw=baseline_raw,
                out_points_fn=_build_drum_vst_out_pts
                if (out_entry is not None and not all_clips)
                else None,
                simplify_eps=simplify_eps,
                drum_index=drum_idx,
            )
            if pts:
                child_envelopes.append(
                    EnvelopePlan(
                        param_name=vkey,
                        target_kind="vst3_param",
                        unit="normalized",
                        points=tuple(pts),
                    )
                )

    return tuple(child_envelopes)


def _build_kit_child_track_plans(
    parent_track_id: str,
    parent_name: str,
    output_index: int,
    colour_hex: str,
    deluge_colour: int,
    parent_is_muted: bool,
    kit_drums: tuple[KitDrumPlan, ...],
    kit_mode: str,
    session_clips: tuple[NoteClipPlan | AudioClipPlan, ...],
    arrangement_only_clips: tuple[NoteClipPlan | AudioClipPlan, ...],
    arrangement_instances: tuple[ArrangerClipPlan, ...],
    *,
    child_devices_by_id: Mapping[str, tuple[DevicePlan, ...]] | None = None,
    child_envelopes_by_id: Mapping[str, tuple[EnvelopePlan, ...]] | None = None,
) -> tuple[TrackPlan, ...]:
    """Build hybrid child `TrackPlan`s (`group-audio` sample drum tracks + `group-notes` MIDI track) for a Kit."""
    norm_mode = (kit_mode or "both").strip().lower()
    children: list[TrackPlan] = []

    if norm_mode in ("both", "group-audio"):
        for drum in kit_drums:
            if drum.drum_type != "sample":
                continue
            child_id = f"{parent_track_id}_d{drum.drum_index}"
            children.append(
                TrackPlan(
                    track_id=child_id,
                    output_index=output_index,
                    name=drum.name or f"Drum {drum.drum_index}",
                    track_type="kit_drum_audio",
                    content_type="audio",
                    colour_hex=colour_hex,
                    deluge_colour=deluge_colour,
                    is_muted=drum.muted,
                    is_solo=False,
                    volume_linear=drum.volume_linear,
                    pan_norm=drum.pan_norm,
                    kit_drums=(drum,),
                    devices=(
                        child_devices_by_id.get(child_id, ())
                        if child_devices_by_id is not None
                        else ()
                    ),
                    envelopes=(
                        child_envelopes_by_id.get(child_id, ())
                        if child_envelopes_by_id is not None
                        else ()
                    ),
                )
            )

    if norm_mode in ("both", "group-notes"):
        children.append(
            TrackPlan(
                track_id=f"{parent_track_id}_midi",
                output_index=output_index,
                name=f"{parent_name} (MIDI)",
                track_type="kit_notes",
                content_type="notes",
                colour_hex=colour_hex,
                deluge_colour=deluge_colour,
                is_muted=True if norm_mode == "both" else parent_is_muted,
                is_solo=False,
                volume_linear=1.0,
                pan_norm=0.0,
                session_clips=session_clips,
                arrangement_only_clips=arrangement_only_clips,
                arrangement_instances=arrangement_instances,
            )
        )

    return tuple(children)


def build_song_plan(
    song: DelugeSong,
    policy: SemanticPolicy | None = None,
    sd_root: str | Path | None = None,
    title: str = "Untitled",
    *,
    kit_mode: str | None = None,
    bundle_audio: bool | None = None,
    synth_plugin: str | None = None,
    fx_plugin: str | None = None,
) -> SongPlan:
    """Transform a parsed `DelugeSong` IR into a target-neutral `SongPlan` in beats.

    Orchestrates:
      1. Case-insensitive sample resolution against `sd_root` and WAV/AIFF header inspection.
      2. Clip unrolling (`unroll_instrument_clip` + audio clip plans) with row lengths, directions,
         iterance, `FIRST` pre-loop prelude, and `max_unroll_bars` cap.
      3. Kit choke truncation (`choke_truncate`) and probability policy (`keep` | `seed`).
      4. Multi-clip static parameter, arpeggiator, and per-drum parameter diff detection.
      5. Session View -> `ScenePlan`s (`S{k}`, repeat annotations, collision spill `S{k}.1`, layout order, fill mode).
      6. Arranger View -> `ArrangerClipPlan`s (session refs vs white clips, `LAST` iterance resolution, loop markers).
    """
    active_policy = policy if policy is not None else SemanticPolicy()
    eff_kit_mode = (kit_mode if kit_mode is not None else active_policy.kit_mode).strip().lower()
    if eff_kit_mode not in VALID_KIT_MODES:
        raise ValueError(
            f"Unsupported kit_mode {eff_kit_mode!r}; expected one of {VALID_KIT_MODES}"
        )
    eff_synth_plugin = (
        synth_plugin if synth_plugin is not None else active_policy.synth_plugin
    ).strip().lower()
    if eff_synth_plugin not in VALID_SYNTH_PLUGINS:
        raise ValueError(
            f"Unsupported synth_plugin {eff_synth_plugin!r}; expected one of {VALID_SYNTH_PLUGINS}"
        )
    eff_fx_plugin = (
        fx_plugin if fx_plugin is not None else active_policy.fx_plugin
    ).strip().lower()
    if eff_fx_plugin not in VALID_FX_PLUGINS:
        raise ValueError(
            f"Unsupported fx_plugin {eff_fx_plugin!r}; expected one of {VALID_FX_PLUGINS}"
        )
    eff_bundle_audio = (
        bool(bundle_audio) if bundle_audio is not None else bool(active_policy.bundle_audio)
    )

    notices: list[ConversionNotice] = [
        ConversionNotice.from_parse_notice(pn) for pn in song.notices
    ]

    if song.swing_amount != 0:
        notices.append(
            ConversionNotice(
                code="SWING_NOT_BAKED",
                message=(
                    f"Song has non-zero swingAmount={song.swing_amount} "
                    f"(swingInterval={song.swing_interval}); left unbaked"
                ),
                level="notice",
                context="song",
            )
        )

    sample_registry = _build_sample_registry(
        song, sd_root=sd_root, notices=notices, synth_plugin=eff_synth_plugin
    )
    outputs_by_idx: dict[int, OutputTrack] = {o.output_index: o for o in song.outputs}
    all_ir_clips = (*song.session_clips, *song.arrangement_only_clips)

    # Pre-build KitDrumPlans so per-drum sample zones/transpose are available during clip unrolling
    kit_drums_by_out: dict[int, tuple[KitDrumPlan, ...]] = {}
    for out in song.outputs:
        if isinstance(out, KitOutput):
            active_kit_clip: InstrumentClip | None = None
            for c in all_ir_clips:
                if (
                    c.output_index == out.output_index
                    and isinstance(c, InstrumentClip)
                    and c.clip_index == out.active_clip_index
                    and c.is_arrangement_only == out.active_clip_is_arrangement_only
                ):
                    active_kit_clip = c
                    break
            if active_kit_clip is None:
                for c in all_ir_clips:
                    if c.output_index == out.output_index and isinstance(c, InstrumentClip):
                        active_kit_clip = c
                        break
            kit_drums_by_out[out.output_index] = _build_kit_drum_plans(
                kit=out,
                active_clip=active_kit_clip,
                sample_registry=sample_registry,
                notices=notices,
            )

    # Two-phase pre-pass BEFORE _process_clip_pool: resolve raw auto/diff params & plugin_kind per output
    raw_auto_or_diff_by_out: dict[int, set[str]] = {}
    track_plugin_kind: dict[int, str | None] = {}
    raw_drum_auto_or_diff: dict[tuple[int, int], set[str]] = {}
    drum_has_deluge_fx: dict[tuple[int, int], bool] = {}
    for out in song.outputs:
        raw_params = _collect_raw_auto_or_diff_params(out, all_ir_clips)
        raw_auto_or_diff_by_out[out.output_index] = raw_params
        if eff_synth_plugin == "deluge-vst" and isinstance(out, SoundOutput):
            track_plugin_kind[out.output_index] = "deluge-synth"
        elif (
            eff_fx_plugin == "deluge-fx"
            and isinstance(out, (AudioOutput, KitOutput, SoundOutput))
            and has_active_deluge_fx(out, raw_params)
        ):
            track_plugin_kind[out.output_index] = "deluge-fx"
        else:
            track_plugin_kind[out.output_index] = None

        if isinstance(out, KitOutput):
            per_drum_raw = _collect_raw_drum_auto_or_diff_params(out, all_ir_clips)
            for drum in out.drums:
                if isinstance(drum, SampleDrum):
                    d_raw = per_drum_raw.get(drum.drum_index, set())
                    d_key = (out.output_index, drum.drum_index)
                    raw_drum_auto_or_diff[d_key] = d_raw
                    drum_has_deluge_fx[d_key] = (
                        eff_fx_plugin == "deluge-fx"
                        and eff_kit_mode in ("both", "group-audio")
                        and has_active_drum_deluge_fx(drum, d_raw)
                    )

    # Unroll and enrich all session clips and arrangement-only clips
    session_clips_by_idx: dict[int, NoteClipPlan | AudioClipPlan] = {}
    arr_only_clips_by_idx: dict[int, NoteClipPlan | AudioClipPlan] = {}
    session_clips_by_out: dict[int, list[NoteClipPlan | AudioClipPlan]] = {}
    arr_only_clips_by_out: dict[int, list[NoteClipPlan | AudioClipPlan]] = {}
    reported_vst_unmapped: set[tuple[str, str]] = set()

    def _process_clip_pool(
        pool: tuple[SessionClip, ...],
        target_by_idx: dict[int, NoteClipPlan | AudioClipPlan],
        target_by_out: dict[int, list[NoteClipPlan | AudioClipPlan]],
    ) -> None:
        for ir_clip in pool:
            if ir_clip.output_index is None or ir_clip.output_index not in outputs_by_idx:
                continue
            out = outputs_by_idx[ir_clip.output_index]
            track_id = f"t{out.output_index}"
            plugin_kind = track_plugin_kind.get(out.output_index)
            is_active = (
                out.active_clip_index == ir_clip.clip_index
                and out.active_clip_is_arrangement_only == ir_clip.is_arrangement_only
            )

            if isinstance(ir_clip, AudioClip):
                aclip_plan = _build_audio_clip_plan(
                    clip=ir_clip,
                    ppq=song.ppq,
                    track_id=track_id,
                    sample_registry=sample_registry,
                    baseline_params=merged_output_params(out),
                    is_active_clip=is_active,
                    notices=notices,
                    plugin_kind=plugin_kind,
                    simplify_eps=active_policy.automation_simplify_eps,
                )
                if plugin_kind in ("deluge-synth", "deluge-fx"):
                    aclip_plan = _strip_vst_unbound_clip_envelopes(
                        aclip_plan,
                        track_id,
                        plugin_kind,
                        notices,
                        reported_vst_unmapped,
                    )
                else:
                    _append_unmapped_automation_notices(
                        aclip_plan.name, track_id, aclip_plan.envelopes, notices
                    )
                target_by_idx[ir_clip.clip_index] = aclip_plan
                target_by_out.setdefault(out.output_index, []).append(aclip_plan)
                continue

            if not isinstance(ir_clip, InstrumentClip):
                continue

            is_kit = isinstance(out, KitOutput)
            clip_colour = (
                WHITE_CLIP_COLOUR_HEX
                if (ir_clip.is_arrangement_only and ir_clip.colour_offset == 0)
                else deluge_colour_to_hex(
                    ir_clip.colour_offset,
                    section_id=ir_clip.section if 0 <= ir_clip.section < 255 else None,
                )
            )
            clip_id = (
                f"arr_clip_{ir_clip.clip_index}"
                if ir_clip.is_arrangement_only
                else f"clip_{ir_clip.clip_index}"
            )
            nclip_plan, clip_notices = unroll_instrument_clip(
                clip=ir_clip,
                ppq=song.ppq,
                track_id=track_id,
                clip_id=clip_id,
                colour_hex=clip_colour,
                is_kit=is_kit,
                max_unroll_bars=active_policy.max_unroll_bars,
                arrangement_length_ticks=None,
                simplify_eps=active_policy.automation_simplify_eps,
            )
            for cn in clip_notices:
                if cn.code == "UNASSIGNED_DRUM_INDEX" and any(
                    existing.code == "UNASSIGNED_DRUM_INDEX"
                    and f"row[{cn.context.split('row[')[-1]}" in existing.context
                    for existing in notices
                ):
                    continue
                notices.append(cn)

            # Apply probability policy (keep | seed) first so drum audio hits match kept notes
            nclip_plan, prob_notices = apply_probability_to_clip(nclip_plan, active_policy)
            notices.extend(prob_notices)

            # Compute per-drum audio hits (using sample region duration in beats + choke truncation)
            if is_kit and isinstance(out, KitOutput):
                k_drums = kit_drums_by_out.get(out.output_index, ())
                truncated_notes, drum_hits = expand_kit_notes_and_audio_hits(
                    nclip_plan.notes,
                    k_drums,
                    song.bpm,
                    loop_length_beats=nclip_plan.loop_end_beats,
                    choke_enabled=active_policy.choke_truncate_enabled,
                )
                nclip_plan = replace(
                    nclip_plan,
                    notes=truncated_notes,
                    drum_audio_hits=drum_hits,
                )

            # Re-bind parameter envelopes directly from raw clip params on VST3 tracks
            if plugin_kind in ("deluge-synth", "deluge-fx"):
                raw_clip_params = ir_clip.sound_params or ir_clip.kit_params or ir_clip.params
                expr_envs = [
                    e
                    for e in nclip_plan.envelopes
                    if e.target_kind in ("cc1", "pitch_bend", "channel_pressure")
                ]
                vst_param_envs = _build_vst_clip_param_envelopes(
                    raw_clip_params,
                    song.ppq,
                    plugin_kind=plugin_kind,
                    simplify_eps=active_policy.automation_simplify_eps,
                )
                nclip_plan = replace(
                    nclip_plan,
                    envelopes=tuple([*expr_envs, *vst_param_envs]),
                )

            # Build per-drum row envelopes AFTER parent VST3 re-bind so parent re-bind never wipes row curves
            if is_kit and isinstance(out, KitOutput):
                drum_envs, drum_loop_lens = _build_kit_drum_clip_envelopes(
                    ir_clip,
                    out,
                    song.ppq,
                    drum_has_deluge_fx=drum_has_deluge_fx,
                    simplify_eps=active_policy.automation_simplify_eps,
                )
                if drum_envs or drum_loop_lens:
                    merged_loop_lens = dict(nclip_plan.drum_loop_length_beats)
                    merged_loop_lens.update(drum_loop_lens)
                    nclip_plan = replace(
                        nclip_plan,
                        envelopes=tuple([*nclip_plan.envelopes, *drum_envs]),
                        drum_loop_length_beats=merged_loop_lens,
                    )

            # Detect multi-clip static param, arp, and per-drum param differences
            nclip_plan = _enrich_note_clip_multi_clip_diffs(
                clip_plan=nclip_plan,
                ir_clip=ir_clip,
                output=out,
                is_active_clip=is_active,
                notices=notices,
                plugin_kind=plugin_kind,
                drum_has_deluge_fx=drum_has_deluge_fx,
            )
            if plugin_kind in ("deluge-synth", "deluge-fx"):
                nclip_plan = _strip_vst_unbound_clip_envelopes(
                    nclip_plan,
                    track_id,
                    plugin_kind,
                    notices,
                    reported_vst_unmapped,
                )
            else:
                _append_unmapped_automation_notices(
                    nclip_plan.name,
                    track_id,
                    nclip_plan.envelopes,
                    notices,
                )
            if is_kit:
                nclip_plan = _strip_kit_drum_unmapped_envelopes(
                    nclip_plan,
                    track_id,
                    notices,
                    reported_vst_unmapped,
                )

            target_by_idx[ir_clip.clip_index] = nclip_plan
            target_by_out.setdefault(out.output_index, []).append(nclip_plan)

    _process_clip_pool(song.session_clips, session_clips_by_idx, session_clips_by_out)
    _process_clip_pool(song.arrangement_only_clips, arr_only_clips_by_idx, arr_only_clips_by_out)

    # Build initial TrackPlans
    initial_tracks: list[TrackPlan] = []
    plugin_states: list[PluginStateAssetPlan] = []

    for out in song.outputs:
        track_id = f"t{out.output_index}"
        plugin_kind = track_plugin_kind.get(out.output_index)
        is_deluge_vst_track = plugin_kind == "deluge-synth"
        is_deluge_fx_track = plugin_kind == "deluge-fx"
        out_session_clips = tuple(session_clips_by_out.get(out.output_index, ()))
        out_arr_only_clips = tuple(arr_only_clips_by_out.get(out.output_index, ()))
        all_out_clips = (*out_session_clips, *out_arr_only_clips)

        merged_params = merged_output_params(out)
        if not all_out_clips:
            for pname, curve in merged_params.items():
                if not curve.is_automated:
                    continue
                if pname in ("pitch", "transpose"):
                    continue
                if is_deluge_fx_track and pname in ("volume", "volumePostFX", "volumePostReverbSend", "pan"):
                    continue
                if plugin_kind in ("deluge-synth", "deluge-fx"):
                    # Handled in _build_track_arrangement_envelopes (bound vs DELUGE_*_AUTOMATION_UNMAPPED)
                    continue
                if scale_deluge_param_value(pname, curve.current_value) is None:
                    notices.append(
                        ConversionNotice(
                            code="UNMAPPED_AUTOMATION_PARAM",
                            message=(
                                f"Track {out.name!r} ({track_id}) has automated parameter "
                                f"{pname!r} ({len(curve.points)} points) with no portable DAWproject target"
                            ),
                            level="notice",
                            context=f"{track_id}:{pname}",
                        )
                    )

        automated_or_diff_params: set[str] = set()
        for c in all_out_clips:
            for env in c.envelopes:
                if env.target_kind in ("param", "transpose", "static_diff") and env.points:
                    automated_or_diff_params.add(env.param_name)
            for pname in c.param_diffs:
                mapped_p = scale_deluge_param_value(pname, 0)
                automated_or_diff_params.add(mapped_p[0] if mapped_p is not None else pname)
        for pname, curve in merged_params.items():
            if curve.is_automated:
                mapped_p = scale_deluge_param_value(pname, 0)
                automated_or_diff_params.add(mapped_p[0] if mapped_p is not None else pname)

        vol_curve = merged_params.get("volume")
        pan_curve = merged_params.get("pan")
        rev_curve = merged_params.get("reverbAmount")
        delay_fb_curve = merged_params.get("delayFeedback")
        delay_rate_curve = merged_params.get("delayRate")

        if is_deluge_vst_track and isinstance(out, SoundOutput):
            # Double-FX avoidance: DelugeSynth renders internal volume/pan/EQ/filter/comp/delay/reverb.
            vol_lin = 1.0
            pan_norm = 0.0
            rev_lin = 0.0
            delay_lin = 0.0
            has_reverb_send = False
            has_delay_send = False

            if _has_sidechain_routing(out):
                notices.append(
                    ConversionNotice(
                        code="SIDECHAIN_ROUTING_UNSUPPORTED",
                        message=(
                            f"Track {out.name!r} uses Deluge sidechain/ducking; "
                            f"DAWproject 1.0 has no sidechain routing target for {DELUGE_SYNTH_NAME}"
                        ),
                        level="notice",
                        context=track_id,
                    )
                )

            active_clip = _find_active_instrument_clip(out, all_ir_clips)
            mpe_enabled = _track_clips_use_mpe(all_out_clips)
            track_name = out.name or f"Track {out.output_index + 1}"
            state_xml = build_deluge_vst_state_xml(
                out,
                song=song,
                active_clip=active_clip,
                patch_name=track_name,
                mpe_enabled=mpe_enabled,
            )
            embedded_assets, unresolved_assets, has_sample_or_wt_osc = (
                _collect_deluge_synth_embedded_assets(
                    out,
                    track_id=track_id,
                    sample_registry=sample_registry,
                    notices=notices,
                )
            )
            comp_state = build_deluge_synth_comp_state(state_xml, embedded_assets)
            preset_bytes = build_vstpreset_bytes(
                DELUGE_SYNTH_COMPONENT_CID,
                comp_state,
            )
            device_id = f"{track_id}_synth"
            archive_path = f"plugins/{device_id}.vstpreset"
            plugin_states.append(
                PluginStateAssetPlan(
                    device_id=device_id,
                    track_id=track_id,
                    archive_path=archive_path,
                    class_id=DELUGE_SYNTH_COMPONENT_CID,
                    state_xml=state_xml,
                    preset_bytes=preset_bytes,
                    embedded_assets=tuple(asset.key for asset in embedded_assets),
                )
            )
            track_devices: tuple[DevicePlan, ...] = (
                DevicePlan(
                    device_id=device_id,
                    device_type="vst3",
                    device_name=DELUGE_SYNTH_NAME,
                    device_role="instrument",
                    enabled=True,
                    params={
                        "device_id": DELUGE_SYNTH_COMPONENT_CID,
                        "device_vendor": DELUGE_SYNTH_VENDOR,
                        "plugin_version": DELUGE_SYNTH_VERSION,
                        "state_path": archive_path,
                        "display_name": track_name,
                    },
                ),
            )
            notices.append(
                ConversionNotice(
                    code="DELUGE_VST_SYNTH_MAPPED",
                    message=(
                        f"Synth output {out.name!r} ({out.preset_folder}/{out.preset_name}) "
                        f"mapped to {DELUGE_SYNTH_NAME} VST3 ({archive_path})"
                    ),
                    level="notice",
                    context=track_id,
                )
            )
            if out.mode.lower() != "fm" and has_sample_or_wt_osc:
                if embedded_assets:
                    total_kib = sum(len(a.data) for a in embedded_assets) / 1024.0
                    notices.append(
                        ConversionNotice(
                            code="DELUGE_VST_EMBEDDED_AUDIO",
                            message=(
                                f"Embedded {len(embedded_assets)} wavetable/sample asset(s) "
                                f"({total_kib:.1f} KiB) into {archive_path}"
                            ),
                            level="notice",
                            context=track_id,
                        )
                    )
                if unresolved_assets:
                    notices.append(
                        ConversionNotice(
                            code="DELUGE_VST_SAMPLE_OSC_UNSUPPORTED",
                            message=(
                                f"Synth output {out.name!r} uses sample/wavetable oscillator "
                                f"(osc1={out.osc1.osc_type}, osc2={out.osc2.osc_type}) with "
                                f"missing/unembedded asset(s): {', '.join(unresolved_assets)}; "
                                f"{DELUGE_SYNTH_NAME} renders silence for unembedded assets"
                            ),
                            level="notice",
                            context=track_id,
                        )
                    )
                if any(
                    (osc.osc_type or "").lower() == "sample"
                    and (
                        (osc.loop_mode or "").lower() == "stretch"
                        or osc.time_stretch_enable
                        or osc.time_stretch_amount != 0
                    )
                    for osc in (out.osc1, out.osc2)
                ):
                    notices.append(
                        ConversionNotice(
                            code="DELUGE_VST_SAMPLE_STRETCH_APPROX",
                            message=(
                                f"Synth output {out.name!r} uses time-stretching/STRETCH loop mode; "
                                f"{DELUGE_SYNTH_NAME} falls back to pitched sample playback without granular time-stretching"
                            ),
                            level="notice",
                            context=track_id,
                        )
                    )
        elif is_deluge_fx_track:
            # Double-FX avoidance: DelugeFX renders internal FX; Channel keeps mixer volume & pan (Q-FX4).
            vol_lin = deluge_volume_to_linear(vol_curve.current_value) if vol_curve is not None else 0.8
            pan_norm = deluge_pan_to_norm(pan_curve.current_value) if pan_curve is not None else 0.0
            rev_lin = 0.0
            delay_lin = 0.0
            has_reverb_send = False
            has_delay_send = False

            if _has_sidechain_routing(out):
                notices.append(
                    ConversionNotice(
                        code="SIDECHAIN_ROUTING_UNSUPPORTED",
                        message=(
                            f"Track {out.name!r} uses Deluge sidechain/ducking; "
                            f"DAWproject 1.0 has no sidechain routing target for {DELUGE_FX_NAME}"
                        ),
                        level="notice",
                        context=track_id,
                    )
                )

            if isinstance(out, SoundOutput):
                notices.append(
                    ConversionNotice(
                        code="SILENT_SYNTH_TRACK",
                        message=(
                            f"Synth output {out.name!r} ({out.preset_folder}/{out.preset_name}) "
                            f"has no portable DAWproject instrument; requires DAW synth or ALS Drift"
                        ),
                        level="notice",
                        context=track_id,
                    )
                )

            track_name = out.name or f"Track {out.output_index + 1}"
            fx_state_xml = build_deluge_fx_preset_xml(
                out,
                song,
                is_master=False,
                automated_params=raw_auto_or_diff_by_out.get(out.output_index, set()),
            )
            fx_preset_bytes = build_vstpreset_bytes(
                DELUGE_FX_COMPONENT_CID,
                fx_state_xml.encode("utf-8"),
            )
            fx_device_id = f"{track_id}_fx"
            fx_archive_path = f"plugins/{fx_device_id}.vstpreset"
            plugin_states.append(
                PluginStateAssetPlan(
                    device_id=fx_device_id,
                    track_id=track_id,
                    archive_path=fx_archive_path,
                    class_id=DELUGE_FX_COMPONENT_CID,
                    state_xml=fx_state_xml,
                    preset_bytes=fx_preset_bytes,
                )
            )
            fx_devs: list[DevicePlan] = []
            arp_dev = _build_arp_device(out, track_id)
            if arp_dev is not None:
                fx_devs.append(arp_dev)
            fx_devs.append(
                DevicePlan(
                    device_id=fx_device_id,
                    device_type="vst3",
                    device_name=DELUGE_FX_NAME,
                    device_role="audioFX",
                    enabled=True,
                    params={
                        "device_id": DELUGE_FX_COMPONENT_CID,
                        "device_vendor": DELUGE_FX_VENDOR,
                        "plugin_version": DELUGE_FX_VERSION,
                        "state_path": fx_archive_path,
                        "display_name": f"{track_name} FX",
                    },
                )
            )
            track_devices = tuple(fx_devs)
            notices.append(
                ConversionNotice(
                    code="DELUGE_FX_MAPPED",
                    message=f"Output {out.name!r} ({out.output_type}) FX mapped to {DELUGE_FX_NAME} VST3 ({fx_archive_path})",
                    level="notice",
                    context=track_id,
                )
            )
        elif eff_fx_plugin == "deluge-fx":
            # Neutral AudioOutput / KitOutput / SoundOutput (--synth-plugin none), or MidiOutput / CvOutput
            vol_lin = deluge_volume_to_linear(vol_curve.current_value) if vol_curve is not None else 0.8
            pan_norm = deluge_pan_to_norm(pan_curve.current_value) if pan_curve is not None else 0.0
            rev_lin = 0.0
            delay_lin = 0.0
            has_reverb_send = False
            has_delay_send = False

            if _has_sidechain_routing(out):
                notices.append(
                    ConversionNotice(
                        code="SIDECHAIN_ROUTING_UNSUPPORTED",
                        message=(
                            f"Track {out.name!r} uses Deluge sidechain/ducking; "
                            f"DAWproject 1.0 has no sidechain routing target"
                        ),
                        level="notice",
                        context=track_id,
                    )
                )
            if isinstance(out, SoundOutput):
                notices.append(
                    ConversionNotice(
                        code="SILENT_SYNTH_TRACK",
                        message=(
                            f"Synth output {out.name!r} ({out.preset_folder}/{out.preset_name}) "
                            f"has no portable DAWproject instrument; requires DAW synth or ALS Drift"
                        ),
                        level="notice",
                        context=track_id,
                    )
                )
            arp_dev = _build_arp_device(out, track_id)
            track_devices = (arp_dev,) if arp_dev is not None else ()
        else:
            vol_lin = deluge_volume_to_linear(vol_curve.current_value) if vol_curve is not None else 0.8
            pan_norm = deluge_pan_to_norm(pan_curve.current_value) if pan_curve is not None else 0.0
            rev_lin = (
                deluge_volume_to_linear(rev_curve.current_value)
                if (rev_curve is not None and rev_curve.current_value > -2147483648)
                else 0.0
            )
            has_reverb_send = (rev_lin > 0.0) or ("reverbAmount" in automated_or_diff_params)

            delay_fb_active = delay_fb_curve is not None and delay_fb_curve.current_value > -2147483648
            delay_rate_active = (
                delay_rate_curve is not None and delay_rate_curve.current_value not in (0, -2147483648)
            )
            if delay_fb_active and delay_fb_curve is not None:
                delay_lin = deluge_volume_to_linear(delay_fb_curve.current_value)
            elif delay_rate_active and delay_rate_curve is not None:
                delay_lin = deluge_volume_to_linear(delay_rate_curve.current_value)
            else:
                delay_lin = 0.0
            has_delay_send = (
                delay_lin > 0.0
                or "delayFeedback" in automated_or_diff_params
                or "delayRate" in automated_or_diff_params
            )

            if isinstance(out, SoundOutput):
                notices.append(
                    ConversionNotice(
                        code="SILENT_SYNTH_TRACK",
                        message=(
                            f"Synth output {out.name!r} ({out.preset_folder}/{out.preset_name}) "
                            f"has no portable DAWproject instrument; requires DAW synth or ALS Drift"
                        ),
                        level="notice",
                        context=track_id,
                    )
                )
            track_devices = _build_track_devices(
                out,
                track_id,
                automated_or_diff_params=automated_or_diff_params,
                notices=notices,
            )

        is_cv = isinstance(out, CvOutput)
        if is_cv:
            notices.append(
                ConversionNotice(
                    code="CV_TRACK_MUTED",
                    message=f"CV output {out.name!r} mapped to muted notes track {track_id}",
                    level="notice",
                    context=track_id,
                )
            )

        if isinstance(out, AudioOutput):
            content_type = "audio"
        elif isinstance(out, KitOutput):
            content_type = "tracks"
        else:
            content_type = "notes"

        kit_drums = kit_drums_by_out.get(out.output_index, ()) if isinstance(out, KitOutput) else ()
        preset_name = getattr(out, "preset_name", "") or ""
        preset_folder = getattr(out, "preset_folder", "") or ""
        midi_ch = out.channel if isinstance(out, MidiOutput) else None
        cv_ch = out.channel if isinstance(out, CvOutput) else None

        initial_tracks.append(
            TrackPlan(
                track_id=track_id,
                output_index=out.output_index,
                name=out.name or f"Track {out.output_index + 1}",
                track_type=out.output_type,
                content_type=content_type,
                colour_hex=deluge_hue_to_hex(out.colour),
                deluge_colour=out.colour,
                is_muted=out.is_muted_in_arrangement or is_cv,
                is_solo=out.is_soloing_in_arrangement,
                volume_linear=vol_lin,
                pan_norm=pan_norm,
                reverb_send_linear=rev_lin,
                delay_send_linear=delay_lin,
                has_reverb_send=has_reverb_send,
                has_delay_send=has_delay_send,
                midi_channel=midi_ch,
                cv_channel=cv_ch,
                preset_name=preset_name,
                preset_folder=preset_folder,
                active_clip_index=out.active_clip_index,
                active_params={k: v.current_value for k, v in out.active_params.items()},
                arpeggiator=out.arpeggiator,
                kit_drums=kit_drums,
                devices=track_devices,
                session_clips=out_session_clips,
                arrangement_only_clips=out_arr_only_clips,
                synth_mode=out.mode if isinstance(out, SoundOutput) else "subtractive",
                polyphonic=out.polyphonic if isinstance(out, SoundOutput) else "poly",
                transpose=out.transpose if isinstance(out, SoundOutput) else 0,
                cents=out.cents if isinstance(out, SoundOutput) else 0,
                osc1_type=out.osc1.osc_type if isinstance(out, SoundOutput) else "saw",
                osc1_transpose=out.osc1.transpose if isinstance(out, SoundOutput) else 0,
                osc1_cents=out.osc1.cents if isinstance(out, SoundOutput) else 0,
                osc1_file_name=out.osc1.file_name if isinstance(out, SoundOutput) else "",
                osc2_type=out.osc2.osc_type if isinstance(out, SoundOutput) else "none",
                osc2_transpose=out.osc2.transpose if isinstance(out, SoundOutput) else 0,
                osc2_cents=out.osc2.cents if isinstance(out, SoundOutput) else 0,
                osc2_file_name=out.osc2.file_name if isinstance(out, SoundOutput) else "",
                lpf_mode=out.lpf_mode,
                hpf_mode=out.hpf_mode,
            )
        )

    # Build Session View scenes
    ordered_session_plans = [
        session_clips_by_idx[c.clip_index]
        for c in song.session_clips
        if c.clip_index in session_clips_by_idx
    ]
    scenes, scene_notices = build_scenes(
        tracks=initial_tracks,
        session_clips=ordered_session_plans,
        sections=song.sections,
        session_layout=song.session_layout,
        fill_mode=active_policy.fill_mode,
        bpm=song.bpm,
        choke_enabled=active_policy.choke_truncate_enabled,
    )
    notices.extend(scene_notices)

    # Build Arrangement View instances and markers
    arr_instances, markers, arr_notices = build_arrangement(
        song=song,
        tracks=initial_tracks,
        session_clips_by_idx=session_clips_by_idx,
        arrangement_only_clips_by_idx=arr_only_clips_by_idx,
        max_unroll_bars=active_policy.max_unroll_bars,
        choke_enabled=active_policy.choke_truncate_enabled,
        simplify_eps=active_policy.automation_simplify_eps,
    )
    notices.extend(arr_notices)

    # Attach arrangement instances and kit child tracks per track
    inst_by_track: dict[str, list[ArrangerClipPlan]] = {}
    for inst in arr_instances:
        inst_by_track.setdefault(inst.track_id, []).append(inst)

    final_tracks: list[TrackPlan] = []
    for t in initial_tracks:
        t_insts = tuple(inst_by_track.get(t.track_id, ()))
        out = outputs_by_idx[t.output_index]
        pkind = track_plugin_kind.get(out.output_index)
        trk_envelopes = _build_track_arrangement_envelopes(
            track=t,
            output=out,
            arrangement_instances=t_insts,
            ppq=song.ppq,
            plugin_kind=pkind,
            notices=notices,
            reported_unmapped_keys=reported_vst_unmapped,
            simplify_eps=active_policy.automation_simplify_eps,
        )
        t_devices = t.devices
        if pkind in ("deluge-synth", "deluge-fx"):
            used_vkeys: set[str] = {
                e.param_name
                for e in trk_envelopes
                if e.target_kind == "vst3_param" and e.points
            }
            for c in (*t.session_clips, *t.arrangement_only_clips):
                for e in c.envelopes:
                    if e.target_kind == "vst3_param" and e.points and not e.is_static_override:
                        used_vkeys.add(e.param_name)
            for inst in t_insts:
                if inst.clip is not None:
                    for e in inst.clip.envelopes:
                        if e.target_kind == "vst3_param" and e.points and not e.is_static_override:
                            used_vkeys.add(e.param_name)
            if used_vkeys:
                vst_params: list[Vst3ParameterPlan] = []
                for vkey in sorted(used_vkeys):
                    apvts_id = vkey.removeprefix("vst3:")
                    spec = resolve_vst3_spec_by_apvts_id(pkind, apvts_id)
                    if spec is None:
                        continue
                    vst_params.append(
                        Vst3ParameterPlan(
                            param_key=vkey,
                            apvts_id=spec.apvts_id,
                            vst3_param_id=spec.vst3_param_id,
                            name=spec.display_name,
                            value=resolve_vst3_param_baseline_norm(pkind, spec, out),
                        )
                    )
                if vst_params:
                    vst_param_tuple = tuple(vst_params)
                    target_role = "instrument" if pkind == "deluge-synth" else "audioFX"
                    t_devices = tuple(
                        replace(d, vst3_parameters=vst_param_tuple)
                        if d.device_type == "vst3" and d.device_role == target_role
                        else d
                        for d in t_devices
                    )

        if t.track_type == "kit":
            child_devices_by_id: dict[str, tuple[DevicePlan, ...]] = {}
            child_envelopes_by_id: dict[str, tuple[EnvelopePlan, ...]] = {}
            if isinstance(out, KitOutput) and eff_kit_mode in ("both", "group-audio"):
                drum_ir_by_idx = {d.drum_index: d for d in out.drums}
                for drum_plan in t.kit_drums:
                    if drum_plan.drum_type != "sample":
                        continue
                    drum_ir = drum_ir_by_idx.get(drum_plan.drum_index)
                    if not isinstance(drum_ir, SampleDrum):
                        continue
                    drum_track_id = f"{t.track_id}_d{drum_plan.drum_index}"
                    d_key = (out.output_index, drum_plan.drum_index)
                    has_fx = drum_has_deluge_fx.get(d_key, False)
                    child_envs = _build_kit_drum_child_envelopes(
                        track=t,
                        drum_ir=drum_ir,
                        drum_plan=drum_plan,
                        drum_track_id=drum_track_id,
                        arrangement_instances=t_insts,
                        ppq=song.ppq,
                        has_fx=has_fx,
                        notices=notices,
                        reported_unmapped_keys=reported_vst_unmapped,
                        simplify_eps=active_policy.automation_simplify_eps,
                    )
                    if child_envs:
                        child_envelopes_by_id[drum_track_id] = child_envs

                    if has_fx:
                        if drum_sidechain_duck_amount(drum_ir) > 0.0:
                            notices.append(
                                ConversionNotice(
                                    code="SIDECHAIN_ROUTING_UNSUPPORTED",
                                    message=(
                                        f"Kit {out.name!r} drum[{drum_ir.drum_index}] ({drum_ir.name!r}) "
                                        f"uses Deluge sidechain/ducking; DAWproject 1.0 has no sidechain "
                                        f"routing target for {DELUGE_FX_NAME}"
                                    ),
                                    level="notice",
                                    context=drum_track_id,
                                )
                            )
                        d_raw_auto = raw_drum_auto_or_diff.get(d_key, set())
                        d_fx_xml = build_drum_deluge_fx_preset_xml(
                            drum_ir,
                            song,
                            automated_params=d_raw_auto,
                        )
                        d_fx_bytes = build_vstpreset_bytes(
                            DELUGE_FX_COMPONENT_CID,
                            d_fx_xml.encode("utf-8"),
                        )
                        d_fx_device_id = f"{drum_track_id}_fx"
                        d_fx_archive_path = f"plugins/{d_fx_device_id}.vstpreset"
                        plugin_states.append(
                            PluginStateAssetPlan(
                                device_id=d_fx_device_id,
                                track_id=drum_track_id,
                                archive_path=d_fx_archive_path,
                                class_id=DELUGE_FX_COMPONENT_CID,
                                state_xml=d_fx_xml,
                                preset_bytes=d_fx_bytes,
                            )
                        )
                        d_used_vkeys = sorted(
                            {
                                e.param_name
                                for e in child_envs
                                if e.target_kind == "vst3_param" and e.points
                            }
                        )
                        d_vst_params: list[Vst3ParameterPlan] = []
                        for vkey in d_used_vkeys:
                            apvts_id = vkey.removeprefix("vst3:")
                            spec = resolve_vst3_spec_by_apvts_id("deluge-fx", apvts_id)
                            if spec is None:
                                continue
                            d_vst_params.append(
                                Vst3ParameterPlan(
                                    param_key=vkey,
                                    apvts_id=spec.apvts_id,
                                    vst3_param_id=spec.vst3_param_id,
                                    name=spec.display_name,
                                    value=resolve_drum_vst3_param_baseline_norm(spec, drum_ir),
                                )
                            )
                        d_display = drum_plan.name or f"Drum {drum_plan.drum_index}"
                        child_devices_by_id[drum_track_id] = (
                            DevicePlan(
                                device_id=d_fx_device_id,
                                device_type="vst3",
                                device_name=DELUGE_FX_NAME,
                                device_role="audioFX",
                                enabled=True,
                                params={
                                    "device_id": DELUGE_FX_COMPONENT_CID,
                                    "device_vendor": DELUGE_FX_VENDOR,
                                    "plugin_version": DELUGE_FX_VERSION,
                                    "state_path": d_fx_archive_path,
                                    "display_name": f"{d_display} FX",
                                },
                                vst3_parameters=tuple(d_vst_params),
                            ),
                        )
                        notices.append(
                            ConversionNotice(
                                code="DELUGE_FX_MAPPED",
                                message=(
                                    f"Kit {out.name!r} drum[{drum_ir.drum_index}] ({d_display!r}) "
                                    f"FX mapped to {DELUGE_FX_NAME} VST3 ({d_fx_archive_path})"
                                ),
                                level="notice",
                                context=drum_track_id,
                            )
                        )

            children = _build_kit_child_track_plans(
                parent_track_id=t.track_id,
                parent_name=t.name,
                output_index=t.output_index,
                colour_hex=t.colour_hex,
                deluge_colour=t.deluge_colour,
                parent_is_muted=t.is_muted,
                kit_drums=t.kit_drums,
                kit_mode=eff_kit_mode,
                session_clips=t.session_clips,
                arrangement_only_clips=t.arrangement_only_clips,
                arrangement_instances=t_insts,
                child_devices_by_id=child_devices_by_id,
                child_envelopes_by_id=child_envelopes_by_id,
            )
        else:
            children = ()
        final_tracks.append(
            replace(
                t,
                devices=t_devices,
                arrangement_instances=t_insts,
                envelopes=trk_envelopes,
                child_tracks=children,
            )
        )

    # Effect Return Tracks (Reverb Return & Delay Return) when any track feeds them
    return_tracks: list[TrackPlan] = []
    if any(t.has_reverb_send for t in final_tracks):
        return_tracks.append(
            TrackPlan(
                track_id="reverb_return",
                output_index=len(final_tracks) + len(return_tracks),
                name="Reverb Return",
                track_type="effect",
                content_type="audio",
                colour_hex="#4A90E2",
                volume_linear=1.0,
                pan_norm=0.0,
            )
        )
        notices.append(
            ConversionNotice(
                code="REVERB_RETURN_TRACK",
                message=(
                    "Emitted 'Reverb Return' effect track for non-neutral reverb sends; "
                    "drop a native reverb plugin onto the return track"
                ),
                level="notice",
                context="reverb_return",
            )
        )

    if any(t.has_delay_send for t in final_tracks):
        return_tracks.append(
            TrackPlan(
                track_id="delay_return",
                output_index=len(final_tracks) + len(return_tracks),
                name="Delay Return",
                track_type="effect",
                content_type="audio",
                colour_hex="#50E3C2",
                volume_linear=1.0,
                pan_norm=0.0,
            )
        )
        notices.append(
            ConversionNotice(
                code="DELAY_RETURN_TRACK",
                message=(
                    "Emitted 'Delay Return' effect track for non-neutral delay sends; "
                    "drop a native delay plugin onto the return track"
                ),
                level="notice",
                context="delay_return",
            )
        )

    # Song-level devices (master DelugeFX or native master compressor)
    song_devices: list[DevicePlan] = []
    if eff_fx_plugin == "deluge-fx":
        for pname, curve in song.song_params.items():
            if curve.is_automated:
                notices.append(
                    ConversionNotice(
                        code="DELUGE_FX_AUTOMATION_UNMAPPED",
                        message=(
                            f"Master song parameter {pname!r} ({len(curve.points)} points) "
                            f"is not bound to VST3 automation"
                        ),
                        level="notice",
                        context=f"master:{pname}",
                    )
                )
        if has_active_song_deluge_fx(song):
            master_fx_xml = build_deluge_fx_preset_xml(
                None,
                song,
                is_master=True,
            )
            master_fx_bytes = build_vstpreset_bytes(
                DELUGE_FX_COMPONENT_CID,
                master_fx_xml.encode("utf-8"),
            )
            master_fx_path = "plugins/song_fx.vstpreset"
            plugin_states.append(
                PluginStateAssetPlan(
                    device_id="song_fx",
                    track_id="master",
                    archive_path=master_fx_path,
                    class_id=DELUGE_FX_COMPONENT_CID,
                    state_xml=master_fx_xml,
                    preset_bytes=master_fx_bytes,
                )
            )
            song_devices.append(
                DevicePlan(
                    device_id="song_fx",
                    device_type="vst3",
                    device_name=DELUGE_FX_NAME,
                    device_role="audioFX",
                    enabled=True,
                    params={
                        "device_id": DELUGE_FX_COMPONENT_CID,
                        "device_vendor": DELUGE_FX_VENDOR,
                        "plugin_version": DELUGE_FX_VERSION,
                        "state_path": master_fx_path,
                        "display_name": "Master FX",
                    },
                )
            )
            notices.append(
                ConversionNotice(
                    code="DELUGE_FX_MAPPED",
                    message=f"Master song FX mapped to {DELUGE_FX_NAME} VST3 ({master_fx_path})",
                    level="notice",
                    context="master",
                )
            )
    else:
        song_comp = song.audio_compressor
        song_comp_active = song_comp is not None and (
            song_comp.thresh != 0
            or song_comp.ratio > 0
            or song_comp.attack > 0
            or song_comp.release > 0
        )
        if song_comp_active and song_comp is not None:
            song_devices.append(
                DevicePlan(
                    device_id="song_comp",
                    device_type="compressor",
                    device_name="Compressor",
                    device_role="audioFX",
                    enabled=True,
                    params={
                        "attack_sec": deluge_comp_attack_to_sec(song_comp.attack),
                        "auto_makeup": False,
                        "input_gain_db": 0.0,
                        "output_gain_db": 0.0,
                        "ratio": deluge_comp_ratio(song_comp.ratio),
                        "release_sec": deluge_comp_release_to_sec(song_comp.release),
                        "threshold_db": deluge_comp_threshold_to_db(song_comp.thresh),
                        "attack": song_comp.attack,
                        "release": song_comp.release,
                        "thresh": song_comp.thresh,
                        "ratio_raw": song_comp.ratio,
                    },
                )
            )

    return SongPlan(
        title=title,
        firmware_version=song.firmware_version,
        bpm=song.bpm,
        ppq=song.ppq,
        time_sig_numerator=4,
        time_sig_denominator=4,
        swing_amount=song.swing_amount,
        swing_interval=song.swing_interval,
        session_layout=song.session_layout,
        root_note=song.scale.root_note,
        mode_notes=song.scale.mode_notes,
        scale_name=song.scale.scale_name,
        arranger_loop_active=song.arranger_loop_active,
        arranger_loop_start_beats=ticks_to_beats(song.arranger_loop_start_ticks, song.ppq),
        arranger_loop_end_beats=ticks_to_beats(song.arranger_loop_end_ticks, song.ppq),
        kit_mode=eff_kit_mode,
        synth_plugin=eff_synth_plugin,
        fx_plugin=eff_fx_plugin,
        bundle_audio=eff_bundle_audio,
        tracks=tuple(final_tracks),
        scenes=scenes,
        arrangement_clips=arr_instances,
        markers=markers,
        samples=tuple(sample_registry.values()),
        plugin_states=tuple(plugin_states),
        devices=tuple(song_devices),
        return_tracks=tuple(return_tracks),
        notices=tuple(notices),
    )
