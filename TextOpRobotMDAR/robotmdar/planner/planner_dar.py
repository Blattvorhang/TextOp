"""Headless fixed-period DAR planner for SONIC controller."""

from __future__ import annotations

import csv
import math
import sys
import time
import traceback
from collections import deque
from collections.abc import Mapping
from pathlib import Path

import numpy as np
import torch
from robotmdar.utils.goal_time import clamp_goal_time
from hydra.utils import instantiate, to_absolute_path
from loguru import logger
from omegaconf import DictConfig, OmegaConf, open_dict

from robotmdar.dtype import logger as dtype_logger
from robotmdar.dtype import seed
from robotmdar.dtype.abc import Dataset, Denoiser, Diffusion, SSampler, VAE
import robotmdar.dtype.motion as motion_dtype
from robotmdar.eval.generate_dar import (
    denoiser_supports_text_guidance,
    encode_motion_lib_initial_noise,
    generate_next_motion,
)
from robotmdar.model.clip import encode_text, load_and_freeze_clip
from robotmdar.utils.dof_contract import (
    configure_dof_contract,
    validate_training_contract,
)
from robotmdar.utils.goal import (
    GoalClamp,
    GoalEncoding,
    GoalType,
    LEGACY45_SPLIT_GOAL_DIM,
    LEGACY45_SPLIT_GOAL_SCHEMA,
    SPLIT_END_EFFECTOR_NO_LOG_GOAL_SCHEMA,
    SPLIT_GOAL_NO_LOG_DIM,
    SPLIT_GOAL_NO_LOG_SCHEMA,
    SPLIT_END_EFFECTOR_NO_LOG_GOAL_DIM,
    ROT_MAT_JOINT_STATE_GOAL_DIM,
    validate_goal_config,
    validate_goal_stats,
)
from robotmdar.utils.planner_convert import (
    align_reference_history_pose,
    g1_joint_limits_from_mjcf,
    match_reference_history_phase,
    motion_dict_to_g1data,
    reference_motion_to_history_repr,
    reanchor_reference_motion,
    state_goal_from_reference,
    state_to_ego_goal,
    state_to_model_input,
)
from robotmdar.train.manager import DARManager


def _load_models(
        cfg: DictConfig,
        checkpoint_cfg: DictConfig | None = None):
    # This is a checkpoint architecture capability, not a per-state
    # condition.  Derive it from the checkpoint before instantiation so the
    # deployment config cannot accidentally request a mismatched model.
    if checkpoint_cfg is not None:
        with open_dict(cfg):
            cfg.denoiser.text_condition_enabled = (
                _checkpoint_text_condition_enabled(
                    checkpoint_cfg.get("denoiser")))
    val_data: Dataset = instantiate(cfg.data.val)
    vae: VAE = instantiate(cfg.vae)
    denoiser: Denoiser = instantiate(cfg.denoiser)
    schedule_sampler: SSampler = instantiate(cfg.diffusion.schedule_sampler)
    diffusion: Diffusion = schedule_sampler.diffusion

    vae.eval()
    denoiser.eval()
    manager: DARManager = instantiate(cfg.train.manager)
    manager.hold_model(vae, denoiser, None, val_data)
    return vae, denoiser, diffusion, val_data


def _parse_reference_history_alignment_mode(value) -> str:
    """Normalize the reference-history alignment mode."""
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "spatial" if value else "null"
    mode = str(value).strip().lower()
    if mode in ("", "null", "none", "false"):
        return "null"
    if mode == "true":
        return "spatial"
    if mode not in ("spatial", "history_reanchor"):
        raise ValueError(
            "reference_history.align_to_g1 must be one of "
            "null, spatial, history_reanchor, got "
            f"{value!r}")
    return mode


def _encode_text_embedding(clip_model, text, device: str):
    if text is None or str(text).strip() == "":
        return None
    with torch.no_grad():
        text_embedding = encode_text(
            clip_model, [str(text).strip()])
    return text_embedding.to(device=device)


def _cuda_synchronize(device: str) -> None:
    if torch.cuda.is_available() and str(device).startswith("cuda"):
        torch.cuda.synchronize(device)


def _save_latency_diagnostics(samples: deque[dict[str, float]],
                              output_path: str | Path) -> None:
    """Save publication-ready latency plots and component statistics."""
    if not samples:
        logger.info("No planner latency samples to save")
        return

    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plan_index = np.arange(1, len(samples) + 1)
    actual = np.asarray([sample["actual_ms"] for sample in samples])
    predicted = np.asarray([sample["predicted_ms"] for sample in samples])
    preprocess = np.asarray([sample["preprocess_ms"] for sample in samples])
    infer = np.asarray([sample["infer_ms"] for sample in samples])
    postprocess = np.asarray([sample["postprocess_ms"] for sample in samples])
    bias = np.asarray([sample["bias_ms"] for sample in samples])
    valid_prediction = np.isfinite(predicted) & np.isfinite(bias)
    prediction_error = bias[valid_prediction]

    figure = Figure(figsize=(10, 3.7), layout="constrained")
    FigureCanvasAgg(figure)
    outer_grid = figure.add_gridspec(1, 2)
    latency_grid = outer_grid[0].subgridspec(
        2, 1, height_ratios=(1, 4), hspace=0.05)
    budget_axis = figure.add_subplot(latency_grid[0])
    latency_axis = figure.add_subplot(latency_grid[1], sharex=budget_axis)
    error_axis = figure.add_subplot(outer_grid[1])

    budget_axis.axhline(
        500.0, color="#666666", linestyle="--", linewidth=1.2)
    budget_axis.text(
        0.98, 0.67, "2 Hz budget", ha="right", va="center",
        transform=budget_axis.transAxes, fontsize=8, color="#555555")
    budget_axis.set_ylim(475.0, 525.0)
    budget_axis.set_yticks([500.0])
    budget_axis.tick_params(axis="x", which="both", bottom=False,
                            labelbottom=False)
    budget_axis.spines["bottom"].set_visible(False)
    budget_axis.grid(False)
    budget_axis.set_title("(a) Actual vs. predicted latency")

    latency_axis.plot(
        plan_index, actual, color="#0072B2", label="Actual", lw=1.5)
    latency_axis.plot(
        plan_index, predicted, color="#D55E00", label="Pre-plan EMA", lw=1.5)
    latency_axis.spines["top"].set_visible(False)
    latency_axis.set_xlabel("Planning step")
    latency_axis.set_ylabel("Latency (ms)")
    latency_axis.grid(True, alpha=0.25)
    latency_axis.legend(frameon=False)

    break_mark_size = 0.012
    break_mark_style = {
        "color": "black", "clip_on": False, "linewidth": 0.8,
    }
    budget_axis.plot(
        (-break_mark_size, +break_mark_size),
        (-break_mark_size, +break_mark_size),
        transform=budget_axis.transAxes, **break_mark_style)
    budget_axis.plot(
        (1 - break_mark_size, 1 + break_mark_size),
        (-break_mark_size, +break_mark_size),
        transform=budget_axis.transAxes, **break_mark_style)
    latency_axis.plot(
        (-break_mark_size, +break_mark_size),
        (1 - break_mark_size, 1 + break_mark_size),
        transform=latency_axis.transAxes, **break_mark_style)
    latency_axis.plot(
        (1 - break_mark_size, 1 + break_mark_size),
        (1 - break_mark_size, 1 + break_mark_size),
        transform=latency_axis.transAxes, **break_mark_style)

    error_axis.axvline(0.0, color="black", lw=0.8, alpha=0.6)
    if prediction_error.size:
        bin_count = max(8, min(20, int(np.ceil(np.sqrt(
            prediction_error.size)))))
        error_axis.hist(
            prediction_error, bins=bin_count, color="#009E73",
            edgecolor="white", linewidth=0.6, alpha=0.85)
        absolute_error = np.abs(prediction_error)
        mae = float(np.mean(absolute_error))
        rmse = float(np.sqrt(np.mean(np.square(prediction_error))))
        p95_absolute_error = float(np.percentile(absolute_error, 95))
        error_axis.text(
            0.97, 0.95,
            f"MAE = {mae:.1f} ms\nRMSE = {rmse:.1f} ms\n"
            f"P95 |error| = {p95_absolute_error:.1f} ms",
            ha="right", va="top", transform=error_axis.transAxes, fontsize=8,
            bbox={"facecolor": "white", "edgecolor": "0.8", "alpha": 0.9,
                  "boxstyle": "square,pad=0.3"})
    else:
        error_axis.text(
            0.5, 0.5, "No EMA predictions available", ha="center", va="center",
            transform=error_axis.transAxes)
    error_axis.set_title("(b) Prediction error distribution")
    error_axis.set_xlabel("Actual - predicted latency (ms)")
    error_axis.set_ylabel("Count")
    error_axis.grid(True, axis="y", alpha=0.25)

    if output_path.suffix.lower() == ".svg":
        png_path = output_path.with_suffix(".png")
        svg_path = output_path
    else:
        png_path = output_path
        svg_path = output_path.with_suffix(".svg")
    figure.savefig(png_path, dpi=200)
    figure.savefig(svg_path)

    statistics_path = png_path.with_name(
        f"{png_path.stem}_statistics.csv")
    error_statistics_path = png_path.with_name(
        f"{png_path.stem}_prediction_error_statistics.csv")
    components = (
        ("Preprocessing", preprocess),
        ("Model inference", infer),
        ("Postprocessing", postprocess),
        ("End-to-end", actual),
    )
    with statistics_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["component", "mean_ms", "std_ms", "p95_ms"])
        for name, values in components:
            writer.writerow([
                name,
                f"{np.mean(values):.3f}",
                f"{np.std(values):.3f}",
                f"{np.percentile(values, 95):.3f}",
            ])
    with error_statistics_path.open(
            "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["metric", "value_ms", "sample_count"])
        if prediction_error.size:
            absolute_error = np.abs(prediction_error)
            writer.writerows([
                ["MAE", f"{np.mean(absolute_error):.3f}",
                 prediction_error.size],
                ["RMSE", f"{np.sqrt(np.mean(np.square(prediction_error))):.3f}",
                 prediction_error.size],
                ["P95 absolute error",
                 f"{np.percentile(absolute_error, 95):.3f}",
                 prediction_error.size],
            ])
    logger.info(
        "Saved {} planner latency samples to {}, {}, {}, and {}",
        len(samples), png_path, svg_path, statistics_path,
        error_statistics_path)


def _load_text_clip_model(
        device: str,
        clip_version: str = "ViT-B/32",
        clip_model_path: str | None = None):
    logger.info("Loading CLIP text encoder for controller text conditions")
    clip_model = load_and_freeze_clip(
        clip_version, device=device, clip_model_path=clip_model_path)
    warmup_embedding = _encode_text_embedding(
        clip_model, "text condition warmup", device)
    del warmup_embedding
    _cuda_synchronize(device)
    logger.info("CLIP text encoder ready")
    return clip_model


def _time_to_arrival_from_state(
    state_msg,
    motion_fps: float,
    device: str | torch.device,
    reference_time_offset_s: float = 0.0,
    goal_clamp: GoalClamp | None = None,
) -> tuple[float, torch.Tensor]:
    goal_timestamp_ns = state_msg.condition.goal.timestamp_ns
    timestamps_ns = state_msg.history_meta.timestamps_ns
    if goal_timestamp_ns is None:
        raise ValueError("Goal requires goal_timestamp_ns for arrival PE")
    if timestamps_ns is None or len(timestamps_ns) == 0:
        raise ValueError("Goal requires controller timestamps_ns for arrival PE")
    time_to_arrival_s = max(
        0.0,
        (int(goal_timestamp_ns) - int(timestamps_ns[-1])) / 1e9
        - float(reference_time_offset_s),
    )
    duration = torch.tensor([time_to_arrival_s], dtype=torch.float32, device=device)
    if goal_clamp is not None:
        duration = clamp_goal_time(duration, motion_fps, goal_clamp.time_min, goal_clamp.time_max)
        logger.debug("Goal time: remaining={:.3f}s transition={:.3f}s",
                     time_to_arrival_s, float(duration.item()))
        time_to_arrival_s = float(duration.item())
    time_to_arrival_frame = torch.round(duration * float(motion_fps)).to(torch.long)
    return time_to_arrival_s, time_to_arrival_frame


def _state_bool_field(state_msg, name: str, default: bool = True) -> bool:
    validity = state_msg.condition.valid
    goal_validity = validity.goal
    validity_fields = {
        "scene_valid": validity.scene,
        "text_valid": validity.text,
        "goal_position_hor_valid": goal_validity.position_hor,
        "goal_position_vert_valid": goal_validity.position_vert,
        "goal_yaw_valid": goal_validity.yaw,
        "goal_body_valid": goal_validity.body,
        "goal_orientation_valid": goal_validity.orientation,
        "goal_joint_valid": goal_validity.joint,
        "goal_velocity_valid": goal_validity.velocity,
        "goal_time_valid": goal_validity.time,
        "goal_end_effector_valid": goal_validity.end_effector.valid,
        "goal_end_effector_left_hand_valid": (
            goal_validity.end_effector.left_hand),
        "goal_end_effector_right_hand_valid": (
            goal_validity.end_effector.right_hand),
        "goal_end_effector_left_foot_valid": (
            goal_validity.end_effector.left_foot),
        "goal_end_effector_right_foot_valid": (
            goal_validity.end_effector.right_foot),
    }
    if name not in validity_fields:
        raise KeyError(f"Unknown controller validity field: {name}")
    return bool(validity_fields[name])


def _controller_goal_validity(state_msg) -> dict[str, object]:
    """Collect controller validity as data for the denoiser."""
    return {
        "position_hor": _state_bool_field(
            state_msg, "goal_position_hor_valid", True),
        "position_vert": _state_bool_field(
            state_msg, "goal_position_vert_valid", True),
        "yaw": _state_bool_field(state_msg, "goal_yaw_valid", True),
        "body": _state_bool_field(state_msg, "goal_body_valid", True),
        "orientation": _state_bool_field(
            state_msg, "goal_orientation_valid", True),
        "joint": _state_bool_field(state_msg, "goal_joint_valid", True),
        "velocity": _state_bool_field(
            state_msg, "goal_velocity_valid", True),
        "time": _state_bool_field(state_msg, "goal_time_valid", True),
        "end_effector": _state_bool_field(
            state_msg, "goal_end_effector_valid", True),
        "end_effector_left_hand": _state_bool_field(
            state_msg, "goal_end_effector_left_hand_valid", True),
        "end_effector_right_hand": _state_bool_field(
            state_msg, "goal_end_effector_right_hand_valid", True),
        "end_effector_left_foot": _state_bool_field(
            state_msg, "goal_end_effector_left_foot_valid", True),
        "end_effector_right_foot": _state_bool_field(
            state_msg, "goal_end_effector_right_foot_valid", True),
    }


def _goal_log_components(ego_goal_raw: torch.Tensor,
                         goal_type: GoalType) -> tuple[float, ...]:
    if (goal_type is GoalType.JOINT_STATE
            and motion_dtype.FeatureVersion == 6
            and ego_goal_raw.shape[-1] == ROT_MAT_JOINT_STATE_GOAL_DIM):
        return (
            float(ego_goal_raw[0, 1]),
            float(ego_goal_raw[0, 2]),
            float(ego_goal_raw[0, 0]),
            float('nan'),
            float(ego_goal_raw[0, 42]),
            float(ego_goal_raw[0, 43]),
            float(ego_goal_raw[0, 45]),
        )
    if (goal_type is GoalType.JOINT_STATE
            and motion_dtype.FeatureVersion == 3
            and ego_goal_raw.shape[-1] == LEGACY45_SPLIT_GOAL_DIM):
        # 0827-era 45-D split goal: trans(8) | rot(5) | pose(29) | vel(3);
        # rot ends with raw yaw (radians) at index 12, vel at 42:45.
        return (
            float(ego_goal_raw[0, 0]),
            float(ego_goal_raw[0, 1]),
            float(ego_goal_raw[0, 2]),
            math.degrees(float(ego_goal_raw[0, 12])),
            float(ego_goal_raw[0, 42]),
            float(ego_goal_raw[0, 43]),
            float(ego_goal_raw[0, 44]),
        )
    if goal_type in (GoalType.ROOT, GoalType.BODY_EXT):
        yaw_deg = math.degrees(math.atan2(
            float(ego_goal_raw[0, 4]), float(ego_goal_raw[0, 3])))
    elif goal_type is GoalType.JOINT_STATE:
        yaw_deg = math.degrees(float(ego_goal_raw[0, 7]))
    else:
        yaw_deg = float('nan')
    if goal_type is GoalType.BODY_EXT:
        vel = (
            float(ego_goal_raw[0, 5]),
            float(ego_goal_raw[0, 6]),
            float(ego_goal_raw[0, 7]),
        )
    elif goal_type is GoalType.JOINT_STATE:
        vel = (
            float(ego_goal_raw[0, 37]),
            float(ego_goal_raw[0, 38]),
            float(ego_goal_raw[0, 39]),
        )
    else:
        vel = (float('nan'), float('nan'), float('nan'))
    return (
        float(ego_goal_raw[0, 0]),
        float(ego_goal_raw[0, 1]),
        float(ego_goal_raw[0, 2]),
        yaw_deg,
        *vel,
    )


def _config_has(section, key: str) -> bool:
    if section is None:
        return False
    try:
        return key in section
    except TypeError:
        return False


def _config_get(section, key: str, default=None):
    if section is None:
        return default
    if isinstance(section, Mapping):
        return section.get(key, default)
    try:
        return section.get(key, default)
    except AttributeError:
        return default


def _nested_config_get(section, path: tuple[str, ...], default=None):
    value = section
    for key in path:
        value = _config_get(value, key, None)
        if value is None:
            return default
    return value


def _plain_config_value(value):
    if OmegaConf.is_config(value):
        return OmegaConf.to_container(value, resolve=True)
    return value


def _first_config_value(*values):
    for value in values:
        if value is not None:
            return value
    return None


def _checkpoint_text_condition_enabled(denoiser_cfg) -> bool:
    """Infer the text module for both current and legacy DAR configs."""
    if _config_has(denoiser_cfg, "text_condition_enabled"):
        return bool(_config_get(
            denoiser_cfg, "text_condition_enabled", False))

    # Older cfg.yaml files predate the explicit architecture flag.  Their
    # legacy text dropout key is also the record that the text projection was
    # part of the model, even when the dropout probability is 1.0.
    if _config_has(denoiser_cfg, "cond_text_mask_prob"):
        return _config_get(denoiser_cfg, "cond_text_mask_prob") is not None
    nested = _config_get(denoiser_cfg, "cond_mask_prob")
    if _nested_config_get(nested, ("text",), None) is not None:
        return True
    if _config_has(denoiser_cfg, "cond_mask_prob"):
        return _config_get(denoiser_cfg, "cond_mask_prob") is not None
    return False


def _checkpoint_condition_mask_prob(denoiser_cfg, condition: str):
    """Read a condition dropout probability from nested or legacy config."""
    nested_paths = {
        "text": ("text",),
        "scene": ("scene",),
        "root": ("goal", "position"),
        "yaw": ("goal", "yaw"),
        "time": ("goal", "time"),
        "body": ("goal", "body"),
        "orientation": ("goal", "orientation"),
        "joint": ("goal", "joint"),
        "velocity": ("goal", "velocity"),
    }
    legacy_keys = {
        "text": ("cond_text_mask_prob",),
        "scene": ("cond_scene_mask_prob",),
        "root": ("cond_goal_root_mask_prob", "cond_goal_mask_prob"),
        "yaw": ("cond_goal_yaw_mask_prob",),
        "time": ("cond_goal_time_mask_prob",),
        "body": ("cond_goal_body_mask_prob",),
        "orientation": ("cond_goal_orientation_mask_prob",),
        "joint": ("cond_goal_joint_mask_prob",),
        "velocity": ("cond_goal_velocity_mask_prob",),
    }
    nested = _config_get(denoiser_cfg, "cond_mask_prob")
    if isinstance(nested, Mapping) and (
            _config_get(nested, "locomotion", None) is not None
            or _config_get(nested, "getup", None) is not None):
        nested = _config_get(nested, "locomotion", None)
    value = _nested_config_get(
        nested, nested_paths[condition], None)
    if isinstance(value, Mapping):
        fallback_key = {
            "root": "hor",
            "orientation": "rot6d",
        }.get(condition)
        value = _config_get(value, fallback_key, None)
    if value is None:
        for key in legacy_keys[condition]:
            value = _config_get(denoiser_cfg, key, None)
            if value is not None:
                break
    if value is None and condition == "text":
        # A scalar legacy cond_mask_prob targeted text in the old model.
        scalar = _config_get(denoiser_cfg, "cond_mask_prob", None)
        if scalar is not None and not isinstance(scalar, Mapping):
            value = scalar
    return None if value is None else float(value)


def _checkpoint_end_effector_mask_probs(denoiser_cfg) -> tuple:
    """Read per-end-effector masks from current or legacy config."""
    names = ("left_hand", "right_hand", "left_foot", "right_foot")
    mask_config = _config_get(denoiser_cfg, "cond_mask_prob", None)
    if isinstance(mask_config, Mapping) and (
            _config_get(mask_config, "locomotion", None) is not None
            or _config_get(mask_config, "getup", None) is not None):
        mask_config = _config_get(mask_config, "locomotion", None)
    nested = _nested_config_get(
        mask_config,
        ("goal", "end_effector"),
        None,
    )
    if nested is not None and not isinstance(nested, Mapping):
        return tuple(float(nested) for _ in names)
    legacy_parent = _config_get(
        denoiser_cfg, "cond_goal_end_effector_mask_prob", None)
    values = []
    for name in names:
        value = _config_get(nested, name, None)
        if value is None:
            value = legacy_parent
        values.append(None if value is None else float(value))
    return tuple(values)


def _checkpoint_contract(model_cfg: DictConfig) -> dict[str, object]:
    """Extract the model/data contract recorded in a checkpoint cfg.yaml."""
    data_cfg = _config_get(model_cfg, "data", {})
    denoiser_cfg = _config_get(model_cfg, "denoiser", {})

    feature_version_raw = _first_config_value(
        _config_get(data_cfg, "feature_version", None),
        _config_get(model_cfg, "feature_version", None),
    )
    nfeats_value = _first_config_value(
        _config_get(data_cfg, "nfeats", None),
        _config_get(model_cfg, "nfeats", None),
    )
    if nfeats_value is None:
        raise ValueError("Checkpoint cfg.yaml does not define nfeats")
    nfeats = int(nfeats_value)

    dof_value = _first_config_value(
        _config_get(data_cfg, "dof_dim", None),
        _config_get(model_cfg, "dof_dim", None),
    )
    if feature_version_raw is not None:
        feature_version = int(feature_version_raw)
        dof_dim = (
            int(dof_value)
            if dof_value is not None
            else motion_dtype.infer_feature_dof_dim(
                nfeats, feature_version=feature_version)
        )
    else:
        # 0827-era cfg.yaml predates data.feature_version.  Infer it from
        # the recorded nfeats instead of the deployment module default, so
        # old checkpoints resolve deterministically.
        if dof_value is not None:
            candidates = [
                v for v in (3, 6)
                if motion_dtype.motion_feature_dim_for_dof(
                    int(dof_value), feature_version=v) == nfeats
            ]
        else:
            candidates = [
                v for v in (3, 6)
                if nfeats == motion_dtype.motion_feature_dim_for_dof(
                    motion_dtype.infer_feature_dof_dim(
                        nfeats, feature_version=v),
                    feature_version=v)
            ]
        if len(candidates) != 1:
            raise ValueError(
                "Cannot infer FeatureVersion from checkpoint nfeats="
                f"{nfeats} (candidates: {candidates}); add data."
                "feature_version to the checkpoint cfg.yaml")
        feature_version = candidates[0]
        dof_dim = (
            int(dof_value)
            if dof_value is not None
            else motion_dtype.infer_feature_dof_dim(
                nfeats, feature_version=feature_version)
        )

    goal_type_value = _first_config_value(
        _config_get(data_cfg, "goal_type", None),
        _config_get(model_cfg, "goal_type", None),
    )
    if goal_type_value is None:
        raise ValueError("Checkpoint cfg.yaml does not define data.goal_type")
    goal_type = GoalType.parse(goal_type_value)

    goal_dim_value = _first_config_value(
        _config_get(denoiser_cfg, "goal_dim", None),
        _config_get(data_cfg, "goal_dim", None),
    )
    goal_encoding_value = _first_config_value(
        _config_get(data_cfg, "goal_encoding", None),
        _config_get(denoiser_cfg, "goal_encoding", None),
    )
    if goal_encoding_value is None:
        if goal_dim_value is None:
            goal_encoding = (
                GoalEncoding.LEGACY40
                if goal_type is not GoalType.JOINT_STATE
                else None
            )
        else:
            goal_encoding = {
                40: GoalEncoding.LEGACY40,
                LEGACY45_SPLIT_GOAL_DIM: GoalEncoding.SPLIT,
                SPLIT_GOAL_NO_LOG_DIM: GoalEncoding.SPLIT,
                55: GoalEncoding.SPLIT,
                SPLIT_END_EFFECTOR_NO_LOG_GOAL_DIM: GoalEncoding.SPLIT_END_EFFECTOR,
                67: GoalEncoding.SPLIT_END_EFFECTOR,
            }.get(int(goal_dim_value))
            if goal_encoding is None:
                raise ValueError(
                    "Cannot infer goal_encoding from checkpoint goal_dim="
                    f"{goal_dim_value}")
    else:
        goal_encoding = GoalEncoding.parse(goal_encoding_value)
    if goal_encoding is None:
        raise ValueError("Checkpoint cfg.yaml does not define goal_encoding")

    goal_dim = int(
        goal_dim_value if goal_dim_value is not None
        else goal_encoding.dimension)
    history_shape = _config_get(denoiser_cfg, "history_shape", None)
    history_len_value = _first_config_value(
        _config_get(data_cfg, "history_len", None),
        history_shape[0] if history_shape is not None else None,
    )
    if history_len_value is None:
        raise ValueError("Checkpoint cfg.yaml does not define history_len")
    future_len_value = _config_get(data_cfg, "future_len", None)
    if future_len_value is None:
        raise ValueError("Checkpoint cfg.yaml does not define future_len")

    goal_timestep_mode = str(_first_config_value(
        _config_get(data_cfg, "goal_timestep_mode", None),
        _config_get(data_cfg, "time_to_arrival_mode", None),
        "relative",
    ))
    goal_offset_range = _config_get(data_cfg, "goal_offset_range", None)
    goal_per_primitive = bool(_config_get(
        data_cfg, "goal_per_primitive", True))
    goal_include_log_d_hor = bool(_config_get(
        data_cfg, "goal_include_log_d_hor", True))
    legacy_split_goal_layout = (
        goal_encoding is GoalEncoding.SPLIT
        and goal_dim == 55
        and not _config_has(data_cfg, "goal_include_log_d_hor")
    )
    legacy_split_goal45_layout = (
        goal_encoding is GoalEncoding.SPLIT
        and goal_dim == LEGACY45_SPLIT_GOAL_DIM
    )
    no_log_split_layout = goal_dim in (
        SPLIT_GOAL_NO_LOG_DIM, SPLIT_END_EFFECTOR_NO_LOG_GOAL_DIM)
    if no_log_split_layout:
        # These layouts physically omit the log-distance slot, including
        # checkpoints whose cfg.yaml predates the ablation flag.
        goal_include_log_d_hor = False
    goal_schema = (
        LEGACY45_SPLIT_GOAL_SCHEMA if legacy_split_goal45_layout
        else "rotmat_v7" if legacy_split_goal_layout
        else (
            SPLIT_END_EFFECTOR_NO_LOG_GOAL_SCHEMA
            if goal_dim == SPLIT_END_EFFECTOR_NO_LOG_GOAL_DIM
            else SPLIT_GOAL_NO_LOG_SCHEMA
            if goal_dim == SPLIT_GOAL_NO_LOG_DIM
            else (
                "rotmat_v10_hor_vert_joint_ee"
                if goal_encoding is GoalEncoding.SPLIT_END_EFFECTOR
                else "rotmat_v7_hor_vert"
            )
        )
    )

    data_goal_encoding = _config_get(data_cfg, "goal_encoding", None)
    denoiser_goal_encoding = _config_get(
        denoiser_cfg, "goal_encoding", None)
    if (data_goal_encoding is not None
            and denoiser_goal_encoding is not None
            and GoalEncoding.parse(data_goal_encoding)
            is not GoalEncoding.parse(denoiser_goal_encoding)):
        raise ValueError(
            "Checkpoint data.goal_encoding and denoiser.goal_encoding "
            "disagree")

    return {
        "feature_version": feature_version,
        "nfeats": nfeats,
        "dof_dim": dof_dim,
        "goal_type": goal_type,
        "goal_dim": goal_dim,
        "goal_encoding": goal_encoding,
        "history_len": int(history_len_value),
        "future_len": int(future_len_value),
        "goal_timestep_mode": goal_timestep_mode,
        "goal_offset_range": goal_offset_range,
        "goal_per_primitive": goal_per_primitive,
        "goal_include_log_d_hor": goal_include_log_d_hor,
        "legacy_split_goal_layout": legacy_split_goal_layout,
        "legacy_split_goal45_layout": legacy_split_goal45_layout,
        "no_log_split_layout": no_log_split_layout,
        "goal_schema": goal_schema,
    }


def _validate_checkpoint_contract(
        model_cfg: DictConfig,
        model_cfg_path: Path) -> dict[str, object]:
    """Validate internal consistency without comparing to deployment cfg."""
    contract = _checkpoint_contract(model_cfg)
    feature_version = int(contract["feature_version"])
    if feature_version not in (3, 6):
        raise ValueError(
            f"DAR checkpoint {model_cfg_path} uses unsupported "
            f"FeatureVersion {feature_version}; planner_dar requires 3 or 6")

    expected_nfeats = motion_dtype.motion_feature_dim_for_dof(
        int(contract["dof_dim"]), feature_version=feature_version)
    if int(contract["nfeats"]) != expected_nfeats:
        raise ValueError(
            f"Incompatible DAR checkpoint config {model_cfg_path}: "
            f"dof_dim={contract['dof_dim']} and FeatureVersion="
            f"{feature_version} require nfeats={expected_nfeats}, got "
            f"{contract['nfeats']}")

    denoiser_cfg = _config_get(model_cfg, "denoiser", {})
    history_shape = _config_get(denoiser_cfg, "history_shape", None)
    if history_shape is not None:
        expected_history_shape = (
            int(contract["history_len"]), int(contract["nfeats"]))
        actual_history_shape = tuple(int(dim) for dim in history_shape)
        if actual_history_shape != expected_history_shape:
            raise ValueError(
                f"Incompatible DAR checkpoint config {model_cfg_path}: "
                f"denoiser.history_shape={actual_history_shape}, expected "
                f"{expected_history_shape}")

    vae_cfg = _config_get(model_cfg, "vae", {})
    vae_nfeats = _config_get(vae_cfg, "nfeats", None)
    if vae_nfeats is not None and int(vae_nfeats) != int(contract["nfeats"]):
        raise ValueError(
            f"Incompatible DAR checkpoint config {model_cfg_path}: "
            f"vae.nfeats={vae_nfeats}, data.nfeats={contract['nfeats']}")

    data_cfg = _config_get(model_cfg, "data", {})
    data_skeleton = _config_get(data_cfg, "skeleton", None)
    skeleton_cfg = _first_config_value(
        data_skeleton, _config_get(model_cfg, "skeleton", None))
    humanoid_type = _config_get(skeleton_cfg, "humanoid_type", None)
    expected_humanoid_type = {
        23: "g1_23dof_lock_wrist",
        29: "g1_29dof",
    }.get(int(contract["dof_dim"]))
    if (humanoid_type is not None and expected_humanoid_type is not None
            and str(humanoid_type) != expected_humanoid_type):
        raise ValueError(
            f"Incompatible DAR checkpoint config {model_cfg_path}: "
            f"humanoid_type={humanoid_type}, expected "
            f"{expected_humanoid_type} for {contract['dof_dim']} DoFs")

    validate_goal_config(
        contract["goal_type"],
        int(contract["goal_dim"]),
        contract["goal_encoding"],
        dof_dim=int(contract["dof_dim"]),
        goal_offset_range=contract["goal_offset_range"],
        goal_timestep_mode=contract["goal_timestep_mode"],
        goal_include_log_d_hor=contract["goal_include_log_d_hor"],
        goal_schema=contract["goal_schema"],
    )
    return contract


def _apply_checkpoint_config(
        cfg: DictConfig,
        model_cfg: DictConfig,
        contract: dict[str, object]) -> None:
    """Apply model-owned settings while retaining deployment-owned paths."""
    data_cfg = _config_get(model_cfg, "data", {})
    denoiser_cfg = _config_get(model_cfg, "denoiser", None)
    if denoiser_cfg is None:
        raise ValueError("Checkpoint cfg.yaml does not define denoiser")

    checkpoint_data_fields = (
        "feature_version",
        "dof_dim",
        "nfeats",
        "normalization_path",
        "std_floor",
        "history_len",
        "future_len",
        "num_primitive",
        "weighted_sample",
        "frame_weight",
        "use_weighted_meanstd",
        "clip_version",
        "clip_dim",
        "goal_offset",
        "goal_offset_range",
        "goal_type",
        "goal_encoding",
        "goal_per_primitive",
        "goal_include_log_d_hor",
        "occupancy_unit",
        "use_scene_surface",
        "augmentation_enabled",
        "augmentation_start_step",
        "augmentation_prob",
        "scene_start_step",
    )
    with open_dict(cfg):
        cfg.feature_version = int(contract["feature_version"])
        cfg.nfeats = int(contract["nfeats"])
        for key in checkpoint_data_fields:
            if _config_has(data_cfg, key):
                cfg.data[key] = _plain_config_value(
                    _config_get(data_cfg, key))

        # Dataset statistics are part of the model's input contract: the
        # checkpoint's datadir ships the matching meanstd (e.g. the 0827-era
        # FeatureVersion 3 statistics live in BONES-SEED, not the
        # deployment's HIPHI datadir).  For checkpoints trained on the same
        # dataset as the deployment this is a no-op.
        if _config_has(data_cfg, "datadir"):
            cfg.data["datadir"] = _plain_config_value(
                _config_get(data_cfg, "datadir"))
        model_val_cfg = _config_get(data_cfg, "val", None)
        if model_val_cfg is not None:
            with open_dict(cfg.data):
                for key in ("datadir", "action_statistics_path"):
                    if _config_has(model_val_cfg, key):
                        cfg.data.val[key] = _plain_config_value(
                            _config_get(model_val_cfg, key))

        # These values are required by the planner even when an older
        # cfg.yaml omitted one of the newer aliases.
        cfg.data.feature_version = int(contract["feature_version"])
        cfg.data.dof_dim = int(contract["dof_dim"])
        cfg.data.nfeats = int(contract["nfeats"])
        cfg.data.history_len = int(contract["history_len"])
        cfg.data.future_len = int(contract["future_len"])
        cfg.data.goal_type = contract["goal_type"].value
        cfg.data.goal_encoding = contract["goal_encoding"].value
        cfg.data.goal_dim = int(contract["goal_dim"])
        cfg.data.goal_per_primitive = bool(contract["goal_per_primitive"])
        cfg.data.goal_timestep_mode = contract["goal_timestep_mode"]
        cfg.data.goal_include_log_d_hor = bool(
            contract["goal_include_log_d_hor"])

        denoiser_plain = _plain_config_value(denoiser_cfg)
        denoiser_plain.setdefault(
            "goal_encoding", contract["goal_encoding"].value)
        denoiser_plain.setdefault("goal_dim", int(contract["goal_dim"]))
        denoiser_plain.setdefault(
            "history_shape",
            [int(contract["history_len"]), int(contract["nfeats"])])
        denoiser_plain["text_condition_enabled"] = (
            _checkpoint_text_condition_enabled(denoiser_cfg))
        denoiser_plain["legacy_split_goal_layout"] = bool(
            contract["legacy_split_goal_layout"])
        denoiser_plain["legacy_split_goal45_layout"] = bool(
            contract["legacy_split_goal45_layout"])
        cfg.denoiser = OmegaConf.create(denoiser_plain)

        vae_cfg = _config_get(model_cfg, "vae", None)
        if vae_cfg is not None:
            cfg.vae = OmegaConf.create(_plain_config_value(vae_cfg))
        diffusion_cfg = _config_get(model_cfg, "diffusion", None)
        if diffusion_cfg is not None:
            cfg.diffusion = OmegaConf.create(
                _plain_config_value(diffusion_cfg))


def _checkpoint_compatibility(model_cfg: DictConfig) -> dict[str, object]:
    """Describe inputs that the checkpoint can actually consume."""
    contract = _checkpoint_contract(model_cfg)
    data_cfg = _config_get(model_cfg, "data", {})
    denoiser_cfg = _config_get(model_cfg, "denoiser", {})

    text_module = _checkpoint_text_condition_enabled(denoiser_cfg)
    text_mask_prob = _checkpoint_condition_mask_prob(
        denoiser_cfg, "text")
    text_input = text_module and (
        text_mask_prob is None or text_mask_prob < 1.0)

    scene_module = _config_get(denoiser_cfg, "grid_size", None) is not None
    scene_mask_prob = _checkpoint_condition_mask_prob(
        denoiser_cfg, "scene")
    scene_data_enabled = _config_get(data_cfg, "load_scene", True) is not False
    scene_input = (
        scene_module
        and scene_data_enabled
        and (scene_mask_prob is None or scene_mask_prob < 1.0)
    )

    goal_encoding = contract["goal_encoding"]
    ee_mask_probs = _checkpoint_end_effector_mask_probs(denoiser_cfg)
    ee_input = (
        goal_encoding.uses_end_effectors
        and any(value is None or float(value) < 1.0
                for value in ee_mask_probs)
    )

    ignored_inputs: list[str] = []
    if not text_module:
        ignored_inputs.append(
            "text (`text`/`text_valid`; text module is absent)")
    elif not text_input:
        ignored_inputs.append(
            "text (`text`/`text_valid`; "
            f"cond_text_mask_prob={text_mask_prob:.3g}; always masked)")
    if not scene_module:
        ignored_inputs.append(
            "scene occupancy (`ego_occ`/`scene_valid`; "
            "scene module is absent)")
    elif not scene_input:
        reasons = []
        if not scene_data_enabled:
            reasons.append("data.load_scene=false")
        if scene_mask_prob is not None and scene_mask_prob >= 1.0:
            reasons.append(
                f"cond_scene_mask_prob={scene_mask_prob:.3g}; always masked")
        ignored_inputs.append(
            "scene occupancy (`ego_occ`/`scene_valid`; "
            + ", ".join(reasons) + ")")
    if not goal_encoding.uses_end_effectors:
        ignored_inputs.append(
            "goal end-effector tokens (`goal_end_effectors_world`; "
            "left_hand, right_hand, left_foot, right_foot)")
    elif not ee_input:
        ignored_inputs.append(
            "goal end-effector tokens (`goal_end_effectors_world`; "
            "all end-effector tokens are masked)")

    active_goal_conditions = {
        GoalType.ROOT: ("root", "yaw"),
        GoalType.BODY: ("root", "yaw", "body"),
        GoalType.BODY_EXT: ("root", "yaw", "body", "velocity", "time"),
        GoalType.JOINT_STATE: (
            "root", "orientation", "joint", "velocity", "time"),
    }[contract["goal_type"]]
    for condition in active_goal_conditions:
        mask_prob = _checkpoint_condition_mask_prob(
            denoiser_cfg, condition)
        if mask_prob is not None and mask_prob >= 1.0:
            ignored_inputs.append(
                f"goal.{condition} "
                f"(mask probability={mask_prob:.3g}; always masked)")

    return {
        **contract,
        "text_module": text_module,
        "text_input": text_input,
        "text_mask_prob": text_mask_prob,
        "scene_module": scene_module,
        "scene_input": scene_input,
        "scene_mask_prob": scene_mask_prob,
        "goal_end_effector_input": ee_input,
        "legacy_split_goal_layout": contract["legacy_split_goal_layout"],
        "ignored_inputs": tuple(ignored_inputs),
    }


def _warn_checkpoint_compatibility(
        model_cfg_path: Path,
        compatibility: dict[str, object]) -> None:
    logger.info(
        "DAR checkpoint contract from {}: FeatureVersion={}, {}-DoF/{}-D, "
        "goal_type={}, goal_encoding={}, goal_dim={}, history={}, future={}",
        model_cfg_path,
        compatibility["feature_version"],
        compatibility["dof_dim"],
        compatibility["nfeats"],
        compatibility["goal_type"].value,
        compatibility["goal_encoding"].value,
        compatibility["goal_dim"],
        compatibility["history_len"],
        compatibility["future_len"],
    )
    ignored_inputs = compatibility["ignored_inputs"]
    if ignored_inputs:
        logger.warning(
            "DAR checkpoint {} ignores controller input(s): {}. "
            "The controller may still send these values; they will be "
            "accepted and ignored.",
            model_cfg_path,
            "; ".join(str(value) for value in ignored_inputs),
        )


def _checkpoint_config(cfg: DictConfig) -> tuple[Path, DictConfig]:
    """Load and validate the config associated with the DAR checkpoint."""
    model_cfg_path = cfg.ckpt.get("load_cfg")
    if model_cfg_path is None:
        ckpt_dar = cfg.ckpt.get("dar")
        if ckpt_dar is None:
            raise ValueError(
                "ckpt.dar must be set so the model config (cfg.yaml) can be located")
        model_cfg_path = Path(str(ckpt_dar)).parent / "cfg.yaml"
    model_cfg_path = Path(to_absolute_path(str(model_cfg_path)))
    if not model_cfg_path.is_file():
        raise FileNotFoundError(
            f"Cannot find DAR checkpoint config: {model_cfg_path}")
    model_cfg = OmegaConf.load(model_cfg_path)
    _validate_checkpoint_contract(model_cfg, model_cfg_path)
    return model_cfg_path, model_cfg


def _checkpoint_goal_stats_path(
        cfg: DictConfig,
        model_cfg_path: Path | None = None) -> Path:
    if model_cfg_path is not None:
        return model_cfg_path.with_name("goal_stats.pkl")
    ckpt_dar = cfg.ckpt.get("dar")
    if ckpt_dar is None:
        raise ValueError("ckpt.dar must be set to load frozen goal stats")
    return Path(to_absolute_path(str(ckpt_dar))).with_name("goal_stats.pkl")


def _goal_log_slices(goal_encoding: GoalEncoding) -> dict[str, object]:
    if goal_encoding is GoalEncoding.LEGACY40:
        return {
            "yaw": 7,
            "velocity": slice(37, 40),
        }
    return {
        "yaw": 12,
        "velocity": slice(42, 45),
    }


def main(cfg: DictConfig) -> None:
    """Run the TextOp planner until interrupted."""
    from sonicmsg import PlannerNode
    from sonicmsg.messages import unpack_occ

    # The checkpoint cfg is the source of truth for model-facing settings.
    # Keep controller paths and runtime knobs from the deployment config.
    _model_cfg_path, _model_cfg = _checkpoint_config(cfg)
    _apply_checkpoint_config(
        cfg, _model_cfg, _checkpoint_contract(_model_cfg))
    checkpoint_compatibility = _checkpoint_compatibility(_model_cfg)

    configure_dof_contract(cfg)
    dtype_logger.set(cfg)
    seed.set(cfg.seed)
    goal_encoding = GoalEncoding.parse(
        cfg.data.get("goal_encoding", GoalEncoding.LEGACY40)
    )
    denoiser_goal_encoding = GoalEncoding.parse(
        cfg.denoiser.get("goal_encoding", goal_encoding)
    )
    if denoiser_goal_encoding is not goal_encoding:
        raise ValueError(
            f"data.goal_encoding={goal_encoding.value!r} must match "
            f"denoiser.goal_encoding={denoiser_goal_encoding.value!r}"
        )
    goal_type = GoalType.parse(cfg.data.goal_type)
    goal_reference_path = cfg.get("goal_reference_path")
    if goal_reference_path is not None:
        goal_reference_path = to_absolute_path(str(goal_reference_path))
    if goal_type.uses_keypoints and goal_reference_path is None:
        logger.info(
            "{} planner expects goal_keypoints_world from the controller; "
            "no reference pose is configured", goal_type.value)

    if motion_dtype.FeatureVersion not in (3, 6):
        raise ValueError(
            "planner_dar requires FeatureVersion 3 or 6, got "
            f"{motion_dtype.FeatureVersion}")

    _warn_checkpoint_compatibility(
        _model_cfg_path, checkpoint_compatibility)
    logger.info(
        "Loading {}-DoF/{}-D DAR model and dataset statistics",
        cfg.data.dof_dim, cfg.data.nfeats)
    vae, denoiser, diffusion, val_data = _load_models(cfg, _model_cfg)
    text_condition_supported = (
        bool(checkpoint_compatibility["text_input"])
        and denoiser_supports_text_guidance(denoiser)
    )
    if (bool(checkpoint_compatibility["text_input"])
            and not denoiser_supports_text_guidance(denoiser)):
        logger.warning(
            "DAR checkpoint {} has no usable text-condition weights; "
            "controller text will be ignored",
            _model_cfg_path)
    text_clip_model = None
    text_embedding_cache: dict[str, torch.Tensor] = {}
    if text_condition_supported:
        text_clip_model = _load_text_clip_model(
            str(cfg.device),
            clip_version=str(cfg.data.get("clip_version", "ViT-B/32")),
            clip_model_path=cfg.data.get("clip_model_path"),
        )
        logger.info(
            "Controller text conditions enabled; text_valid=false "
            "will be passed as the text condition validity mask")
    else:
        logger.info(
            "Loaded DAR checkpoint does not support text conditioning; "
            "controller text will be ignored")
    goal_include_log_d_hor = bool(
        cfg.data.get('goal_include_log_d_hor', True))
    goal_stats = None
    if goal_encoding is not GoalEncoding.LEGACY40:
        goal_stats_path = _checkpoint_goal_stats_path(
            cfg, model_cfg_path=_model_cfg_path)
        if not goal_stats_path.exists():
            raise FileNotFoundError(
                f"Missing frozen goal stats at {goal_stats_path}")
        goal_stats = torch.load(goal_stats_path, map_location="cpu")
        goal_stats = validate_goal_stats(
            goal_stats,
            goal_encoding=goal_encoding,
            goal_offset_range=cfg.data.goal_offset_range,
            goal_per_primitive=cfg.data.goal_per_primitive,
            future_len=cfg.data.future_len,
            fps=float(val_data.fps),
            goal_timestep_mode=cfg.data.goal_timestep_mode,
            datadir=str(val_data.datadir),
            goal_include_log_d_hor=goal_include_log_d_hor,
            goal_schema=checkpoint_compatibility["goal_schema"],
        )
    goal_type = validate_goal_config(
        cfg.data.goal_type,
        cfg.denoiser.goal_dim,
        goal_encoding,
        dof_dim=cfg.data.dof_dim,
        goal_offset_range=cfg.data.goal_offset_range,
        goal_timestep_mode=cfg.data.goal_timestep_mode,
        goal_stats=goal_stats,
        goal_include_log_d_hor=goal_include_log_d_hor,
        goal_schema=checkpoint_compatibility["goal_schema"],
    )
    validate_training_contract(
        cfg, [("planner", val_data)], vae, denoiser)
    history_len = int(cfg.data.history_len)
    future_len = int(cfg.data.future_len)
    controller_history_states = history_len + 1
    motion_fps = float(cfg.motion_fps)
    if abs(float(val_data.fps) - motion_fps) > 1e-6:
        raise ValueError(
            f"Dataset fps ({val_data.fps}) must match motion_fps ({motion_fps})")

    # The clamp uses manual height/speed settings, independently of goal stats.
    # The checkpoint horizon remains the upper time budget for model encoding.
    goal_clamp = None
    _goal_clamp_cfg = cfg.get("goal_clamp")
    if _goal_clamp_cfg is not None and bool(cfg.get("goal_clamp_enabled", False)):
        if bool(checkpoint_compatibility["legacy_split_goal45_layout"]):
            logger.info("Goal clamp disabled: the legacy 45-D checkpoint is unsupported")
        else:
            goal_clamp = GoalClamp(
                **dict(_goal_clamp_cfg), fps=motion_fps, time_max=future_len / motion_fps)
            logger.info(
                "Goal clamp (manual average speed): heights=[{}, {}] m "
                "speeds=[{}, {}] m/s time=[{:.3f}, {:.3f}] s",
                goal_clamp.height_low, goal_clamp.height_full,
                goal_clamp.speed_low, goal_clamp.speed_full,
                goal_clamp.time_min, goal_clamp.time_max)
    elif _goal_clamp_cfg is not None:
        logger.info("Goal clamp disabled (goal_clamp_enabled=false)")

    state_timeout_ms = int(cfg.state_timeout_ms)
    log_every = max(1, int(cfg.log_every))
    comm_config = to_absolute_path(str(cfg.comm_config))
    comm_cfg = OmegaConf.load(comm_config)
    comm_mode = str(comm_cfg.get("comm_mode", "pubsub")).lower()
    if comm_mode == "pubsub":
        # Async cadence belongs to the communication contract so the
        # controller and planner have one source of truth.  The value is in
        # seconds; the planner uses it only to gate inference, while the
        # controller continues publishing the latest state.
        period = float(comm_cfg.get("replan_period", 0.0))
        if period <= 0:
            raise ValueError(
                "communication replan_period must be positive in pubsub "
                f"mode, got {period} from {comm_config}")
    else:
        # In synchronous REQ/REP mode each received request is one planning
        # event.  No planner-side cadence is needed.
        period = 0.0
    node = PlannerNode(comm_config)
    synchronous_comm = bool(getattr(node, "is_synchronous", False))

    scene_condition_supported = bool(
        checkpoint_compatibility["scene_input"])
    grid_size = int(getattr(
        denoiser, "grid_size", cfg.denoiser.get("grid_size", 25)))
    n_voxels = grid_size**3
    latest_state = None
    last_inferred_seq = None
    next_infer_time = time.perf_counter()
    inference_count = 0
    reference_history_cfg = cfg.get("reference_history", {})
    use_reference_history = bool(reference_history_cfg.get("enabled", False))
    reference_history_align_mode = _parse_reference_history_alignment_mode(
        reference_history_cfg.get("align_to_g1", False))
    align_reference_history = reference_history_align_mode != "null"
    latency_compensation = (
        bool(reference_history_cfg.get("latency_compensation", False))
        and not synchronous_comm
    )
    latency_compensation_ema_alpha = float(reference_history_cfg.get(
        "latency_compensation_ema_alpha", 0.5))
    if (not math.isfinite(latency_compensation_ema_alpha)
            or not 0.0 < latency_compensation_ema_alpha <= 1.0):
        raise ValueError(
            "reference_history.latency_compensation_ema_alpha must be in "
            f"(0, 1], got {latency_compensation_ema_alpha}")
    latency_bias_ema_alpha = float(reference_history_cfg.get(
        "latency_bias_ema_alpha", 0.2))
    if (not math.isfinite(latency_bias_ema_alpha)
            or not 0.0 < latency_bias_ema_alpha <= 1.0):
        raise ValueError(
            "reference_history.latency_bias_ema_alpha must be in (0, 1], "
            f"got {latency_bias_ema_alpha}")
    latency_plot_path = Path(to_absolute_path(str(reference_history_cfg.get(
        "latency_plot_path",
        Path(str(cfg.experiment_dir)) / "latency_compensation.png"))))
    phase_matching_cfg = reference_history_cfg.get("phase_matching", {})
    phase_matching_enabled = bool(phase_matching_cfg.get("enabled", False))
    phase_match_block_size = int(phase_matching_cfg.get("block_size", 1))
    if phase_match_block_size <= 0:
        raise ValueError(
            "reference_history.phase_match_block_size must be positive, got "
            f"{phase_match_block_size}")
    anchor_state = str(reference_history_cfg.get("anchor_state", "real")).strip().lower()
    if anchor_state not in ("real", "gate"):
        raise ValueError(
            "reference_history.anchor_state must be one of real or gate, "
            f"got {anchor_state!r}")
    history_reanchor_mode = str(reference_history_cfg.get(
        "reanchor_mode", "se3_left")).strip().lower()
    if history_reanchor_mode not in ("se3_left", "decoupled_world"):
        raise ValueError(
            "reference_history.reanchor_mode must be one of se3_left or "
            f"decoupled_world, got {history_reanchor_mode!r}")
    if "gravity_weighting" in reference_history_cfg:
        raise ValueError(
            "reference_history.gravity_weighting was replaced by reanchor_components "
            "and gravity_angle_source")
    reanchor_components = reference_history_cfg.get("reanchor_components", {
        "hor_pos": "full", "vert_pos": "full",
        "orientation": "gravity_weighted", "joint": "gravity_weighted",
    })
    if not isinstance(reanchor_components, Mapping):
        raise ValueError("reference_history.reanchor_components must be a mapping")
    required_components = ("hor_pos", "vert_pos", "orientation", "joint")
    missing = [key for key in required_components if key not in reanchor_components]
    if missing:
        raise ValueError("reference_history.reanchor_components is missing components: "
                         + ", ".join(missing))
    invalid = [key for key in required_components
               if reanchor_components[key] not in ("open_loop", "full", "gravity_weighted")]
    if invalid:
        raise ValueError(
            "reference_history.reanchor_components entries must be open_loop, full, "
            "or gravity_weighted: " + ", ".join(invalid))
    reanchor_components = {key: reanchor_components[key] for key in required_components}
    gravity_angle_source = reference_history_cfg.get("gravity_angle_source", "reference")
    if gravity_angle_source not in ("reference", "world"):
        raise ValueError(
            "reference_history.gravity_angle_source must be reference or world, "
            f"got {gravity_angle_source!r}")
    anchor_gate_cfg = reference_history_cfg.get("anchor_gate", {})
    anchor_gate_window = int(anchor_gate_cfg.get("window", 4))
    anchor_gate_low = float(anchor_gate_cfg.get("low_threshold", 0.75))
    anchor_gate_high = float(anchor_gate_cfg.get("high_threshold", 1.5))
    if anchor_gate_window < 0 or not math.isfinite(anchor_gate_low) \
            or not math.isfinite(anchor_gate_high) \
            or anchor_gate_low < 0.0 \
            or anchor_gate_high <= anchor_gate_low:
        raise ValueError(
            "reference_history.anchor_gate requires window >= 0 and "
            "finite 0 <= low_threshold < high_threshold")
    joint_smoothing_cfg = cfg.get("history_joint_smoothing")
    joint_smoothing_enabled = (
        joint_smoothing_cfg is not None
        and bool(joint_smoothing_cfg.get("enabled", False))
    )
    joint_smoothing_max_velocity = None
    joint_smoothing_ema_alpha = 1.0
    if joint_smoothing_enabled:
        joint_smoothing_max_velocity = joint_smoothing_cfg.get(
            "max_velocity_rad_s")
        joint_smoothing_ema_alpha = float(
            joint_smoothing_cfg.get("ema_alpha", 1.0))
        if (not math.isfinite(joint_smoothing_ema_alpha)
                or not 0.0 < joint_smoothing_ema_alpha <= 1.0):
            raise ValueError(
                "history_joint_smoothing.ema_alpha must be in (0, 1], "
                f"got {joint_smoothing_ema_alpha}")
        if (joint_smoothing_max_velocity is None
                and joint_smoothing_ema_alpha >= 1.0):
            raise ValueError(
                "history_joint_smoothing.enabled=true requires "
                "max_velocity_rad_s or ema_alpha < 1.0")
        max_velocity_log = joint_smoothing_max_velocity
        if OmegaConf.is_config(max_velocity_log):
            max_velocity_log = OmegaConf.to_container(
                max_velocity_log, resolve=True)
        logger.info(
            "Controller joint-history smoothing enabled: "
            "max_velocity={} rad/s, ema_alpha={:.3f}",
            max_velocity_log, joint_smoothing_ema_alpha)
    reanchor_joint_limits = None
    next_ack_log_time = 0.0
    planning_latency_ema_ms = None
    latency_bias_ema_ms = None
    latency_samples: deque[dict[str, float]] = deque(maxlen=100)
    fixed_sampling_noise = None
    if not bool(cfg.get("resample_noise_each_plan", False)):
        fixed_sampling_noise = torch.randn(
            (1, *denoiser.noise_shape), device=cfg.device)

    motion_path = cfg.get("motion_path")
    if motion_path is not None:
        motion_path = to_absolute_path(str(motion_path))
        fixed_sampling_noise = encode_motion_lib_initial_noise(
            vae=vae,
            val_data=val_data,
            motion_path=str(motion_path),
            start_frame=int(cfg.get("motion_start_frame", 0)),
            history_len=history_len,
            future_len=future_len,
            device=str(cfg.device),
            clip_name=cfg.get("motion_clip"),
        )
        logger.info("Seeded diffusion latent from {} shape={}",
                    motion_path, tuple(fixed_sampling_noise.shape))

    def _reset_episode_state(sampling_seed: int | None = None) -> None:
        """Restore the same planner-side state as a fresh first request."""
        nonlocal latest_state, last_inferred_seq, next_infer_time
        nonlocal inference_count, next_ack_log_time
        nonlocal planning_latency_ema_ms, latency_bias_ema_ms
        nonlocal fixed_sampling_noise
        if sampling_seed is not None:
            if motion_path is not None:
                raise ValueError("A motion_path noise seed cannot be varied by sampling_seed")
            seed.set(sampling_seed)
            if not bool(cfg.get("resample_noise_each_plan", False)):
                fixed_sampling_noise = torch.randn(
                    (1, *denoiser.noise_shape), device=cfg.device)
        latest_state = None
        last_inferred_seq = None
        next_infer_time = time.perf_counter()
        inference_count = 0
        next_ack_log_time = 0.0
        planning_latency_ema_ms = None
        latency_bias_ema_ms = None
        logger.info("Planner episode reset: sampling_seed={}", sampling_seed)

    node.set_reset_handler(_reset_episode_state)

    logger.info(
        "TextOp planner ready: replan={:.1f} Hz, motion={:.1f} Hz, "
        "history={} features/{} states, future={} frames, history_source={}, "
        "align_mode={}, "
        "latency_compensation={} (ema_alpha={:.2f})",
        (1.0 / period if period > 0.0 else float("inf")), motion_fps,
        history_len, controller_history_states,
        future_len,
        (f"reference+{reference_history_align_mode}"
         if align_reference_history else "reference")
        if use_reference_history else "controller",
        reference_history_align_mode,
        latency_compensation, latency_compensation_ema_alpha)

    try:
        while True:
            while True:
                message = node.recv_state(timeout_ms=state_timeout_ms)
                if message is None:
                    break
                latest_state = message

            now = time.perf_counter()
            if (latest_state is None
                    or (not synchronous_comm and now < next_infer_time)):
                time.sleep(0.001)
                continue

            state_seq = int(latest_state.history_meta.seq)
            if state_seq == last_inferred_seq:
                time.sleep(0.001)
                continue
            reference_motion = None
            if use_reference_history:
                reference_motion = latest_state.controller_reference_motion
                if reference_motion is None:
                    if now >= next_ack_log_time:
                        logger.info("Waiting for controller reference motion")
                        next_ack_log_time = now + 1.0
                    time.sleep(0.001)
                    continue
                # Presence of the controller reference enables the reference
                # window path; the window is materialized after cursor and
                # latency compensation are resolved below.
            last_inferred_seq = state_seq
            scheduled_next = next_infer_time + period

            try:
                planning_start = time.perf_counter()
                # Freeze the prediction before doing any work for this plan.
                # It must not include the current plan's observed latency.
                predicted_latency_ms = planning_latency_ema_ms
                state_goal_type = GoalType.parse(
                    latest_state.condition.goal.goal_type)
                if state_goal_type is not goal_type:
                    raise ValueError(
                        f"Planner is configured for goal_type={goal_type.value!r}, "
                        f"but controller sent {state_goal_type.value!r}")
                goal_valid = _controller_goal_validity(latest_state)
                scene_valid = (
                    _state_bool_field(latest_state, "scene_valid", True)
                    if scene_condition_supported else False
                )
                _goal_yaw_valid = bool(goal_valid["yaw"])
                _goal_orientation_valid = bool(goal_valid["orientation"])
                _goal_time_valid = bool(goal_valid["time"])
                # planner_convert binds measured height and the explicit time
                # validity flag. Masked time uses the horizon; expired valid
                # time gets the minimum transition duration, matching urgency.
                runtime_goal_clamp = goal_clamp
                controller_text_valid = _state_bool_field(
                    latest_state, "text_valid", False)
                text_valid = controller_text_valid and text_condition_supported
                text = latest_state.condition.text
                text_embedding = None
                if text_valid:
                    if text is None or not str(text).strip():
                        raise ValueError(
                            "State marks text_valid=true but has no "
                            "text")
                    text = str(text).strip()
                    if text_condition_supported:
                        if text_clip_model is None:
                            raise RuntimeError(
                                "Text conditioning is supported but the CLIP "
                                "text encoder was not initialized")
                        text_embedding = text_embedding_cache.get(
                            text)
                        if text_embedding is None:
                            text_embedding = _encode_text_embedding(
                                text_clip_model, text, str(cfg.device))
                            text_embedding_cache[text] = text_embedding
                            logger.info(
                                "Controller text enabled: {!r}",
                                text)
                using_reference_history = (
                    use_reference_history and reference_motion is not None)
                alignment_mode = "none"
                phase_offset_frames = None
                latency_compensation_ms = 0.0
                latency_compensation_frames = 0
                controller_playback_frame = None
                lookahead_offset_frames = 0
                seam_state = None
                if using_reference_history:
                    controller_playback_frame = int(
                        reference_motion.cursor_frame)
                    lookahead_offset_frames = int(
                        getattr(reference_motion,
                                "lookahead_offset_frame", 0))
                    if (latency_compensation
                            and predicted_latency_ms is not None):
                        # Advance the controller cursor by the planner's
                        # locally measured processing duration. Absolute
                        # clocks are intentionally not used for alignment.
                        latency_compensation_ms = predicted_latency_ms
                        latency_compensation_frames = round(
                            latency_compensation_ms * motion_fps / 1000.0)
                    history_terminal_frame = (
                        controller_playback_frame
                        + lookahead_offset_frames
                        + int(round(latency_compensation_ms * motion_fps / 1000.0)))
                    history_terminal_frame = max(0, min(
                        history_terminal_frame, reference_motion.num_frames
                        - (2 if motion_dtype.FeatureVersion == 3 else 1)))
                    ref_hist_repr = reference_motion_to_history_repr(
                        reference_motion, history_terminal_frame, history_len,
                        val_data, cfg.device)
                    history_motion_repr = ref_hist_repr["history_repr"]
                    reference_abs_pose = ref_hist_repr["input_abs_pose"]
                    reference_pose_pos = ref_hist_repr["root_pos"][:, -1]
                    reference_pose_rot = ref_hist_repr["root_rot"][:, -1]
                    matched_phase_index = None
                    matched_public_frame = controller_playback_frame
                    phase_offset_frames = 0
                    if (phase_matching_enabled
                            and reference_history_align_mode != "null"):
                        matched_phase_index, _ = match_reference_history_phase(
                            ref_hist_repr["dof"],
                            latest_state,
                            cfg.device,
                            min_phase_index=0,
                            max_phase_index=ref_hist_repr["dof"].shape[1] - 1,
                            phase_match_block_size=phase_match_block_size)
                        matched_public_frame = (
                            ref_hist_repr["window_start"]
                            + int(matched_phase_index[0]))
                        phase_offset_frames = (
                            matched_public_frame - controller_playback_frame)
                    if reference_history_align_mode == "spatial":
                        if matched_phase_index is None:
                            reference_pose_pos = ref_hist_repr["tracking_state"][
                                "root_trans_offset"]
                            reference_pose_rot = ref_hist_repr["tracking_state"][
                                "root_rot"]
                        else:
                            reference_pose_pos = ref_hist_repr["root_pos"][
                                :, matched_phase_index[0]]
                            reference_pose_rot = ref_hist_repr["root_rot"][
                                :, matched_phase_index[0]]
                    if reference_history_align_mode == "history_reanchor":
                        if reanchor_joint_limits is None:
                            reanchor_joint_limits = g1_joint_limits_from_mjcf(
                                val_data, cfg.device)
                        reanchored = reanchor_reference_motion(
                            ref_hist_repr,
                            latest_state,
                            val_data,
                            cfg.device,
                            joint_limits=reanchor_joint_limits,
                            anchor_state_index=matched_phase_index,
                            reanchor_mode=history_reanchor_mode,
                            reanchor_components=reanchor_components,
                            gravity_angle_source=gravity_angle_source,
                        )
                        history_motion_repr = reanchored["history_repr"]
                        abs_pose = reanchored["abs_pose"]
                        seam_state = reanchored["seam_state"]
                        reference_pose_pos = (
                            reanchored["hybrid_motion"]["root_trans_offset"][:, -1])
                        reference_pose_rot = (
                            reanchored["hybrid_motion"]["root_rot"][:, -1])
                        reanchor_correction = reanchored["correction"]
                        reanchor_phase_error = torch.zeros(
                            1, device=cfg.device)
                        history_translation = None
                        alignment_mode = "history_reanchor"
                        logger.info(
                            "History re-anchor frame={} phase_matching={} "
                            "offset={} frames error={:.5f}",
                            matched_public_frame,
                            "on" if phase_matching_enabled else "off",
                            (f"{phase_offset_frames:+d}"
                             if phase_offset_frames is not None else "n/a"),
                            float(reanchor_phase_error[0]))
                        if "feedback_weight" in reanchor_correction:
                            logger.info(
                                "History gravity angle={:.2f} deg lambda={:.3f} "
                                "tracking_anchor={} window_end={}",
                                math.degrees(float(reanchor_correction[
                                    "gravity_angle_rad"][0])),
                                float(reanchor_correction["feedback_weight"][0]),
                                reanchored["anchor_frame"],
                                ref_hist_repr["window_end"])
                        goal_builder = state_goal_from_reference
                        goal_builder_prefix = (
                            latest_state, reference_pose_pos,
                            reference_pose_rot, cfg.device)
                        goal_builder_extra = {
                            "reference_time_offset_s": 0.0
                        }
                    elif reference_history_align_mode == "spatial":
                        (
                            abs_pose, _, _, history_translation,
                            history_motion_repr,
                        ) = align_reference_history_pose(
                            reference_abs_pose,
                            reference_pose_pos,
                            reference_pose_rot,
                            latest_state,
                            cfg.device,
                            history_repr=history_motion_repr,
                            val_data=val_data)
                        alignment_mode = "spatial"
                        goal_builder = state_to_ego_goal
                        goal_builder_prefix = (latest_state, cfg.device)
                        goal_builder_extra = {}
                    else:
                        abs_pose = {
                            key: value.to(cfg.device)
                            for key, value in reference_abs_pose.items()
                        }
                        # Keep the raw reference-history path on the same
                        # physical seam as history_reanchor with every
                        # component set to open_loop.  The generated future
                        # is future-only; without an explicit seam it would
                        # be reconstructed from the first history pose and
                        # then cropped with skip_history, which is a
                        # different (and discontinuous) publish path.
                        raw_history = ref_hist_repr["raw_motion"]
                        seam_state = {
                            "root_trans_offset": raw_history[
                                "root_trans_offset"][:, -1].detach().clone(),
                            "root_rot": raw_history[
                                "root_rot"][:, -1].detach().clone(),
                            "dof": raw_history["dof"][:, -1].detach().clone(),
                            "contact_mask": raw_history[
                                "contact_mask"][:, -1].detach().clone(),
                        }
                        history_translation = None
                        goal_builder = state_goal_from_reference
                        goal_builder_prefix = (
                            latest_state, reference_pose_pos,
                            reference_pose_rot, cfg.device)
                        goal_builder_extra = {
                            "reference_time_offset_s": 0.0
                        }

                    ego_goal_raw = goal_builder(
                        *goal_builder_prefix,
                        goal_type=goal_type,
                        goal_reference_path=goal_reference_path,
                        goal_encoding=GoalEncoding.LEGACY40,
                        goal_clamp=runtime_goal_clamp, fps=motion_fps,
                        val_data=val_data,
                        **goal_builder_extra)
                    ego_goal = (
                        ego_goal_raw
                        if goal_encoding is GoalEncoding.LEGACY40
                        else goal_builder(
                            *goal_builder_prefix,
                            goal_type=goal_type,
                            goal_reference_path=goal_reference_path,
                            goal_encoding=goal_encoding,
                            goal_stats=goal_stats,
                            goal_clamp=runtime_goal_clamp, fps=motion_fps,
                            val_data=val_data,
                            goal_include_log_d_hor=(
                                goal_include_log_d_hor),
                            **goal_builder_extra)
                    )
                else:
                    history_terminal_frame = None
                    if (latest_state.history_meta.n_states
                            < controller_history_states):
                        raise ValueError(
                            f"State {state_seq} has "
                            f"{latest_state.history_meta.n_states} "
                            "entries; need at least "
                            f"{controller_history_states}")
                    history_motion_repr, abs_pose = state_to_model_input(
                        latest_state, history_len, val_data, cfg.device,
                        fps=motion_fps,
                        joint_smoothing_max_velocity_rad_s=(
                            joint_smoothing_max_velocity),
                        joint_smoothing_ema_alpha=joint_smoothing_ema_alpha)
                    ego_goal_raw = state_to_ego_goal(
                        latest_state, cfg.device, goal_type=goal_type,
                        goal_reference_path=goal_reference_path,
                        goal_encoding=GoalEncoding.LEGACY40,
                        goal_clamp=runtime_goal_clamp, fps=motion_fps,
                        val_data=val_data)
                    ego_goal = (
                        ego_goal_raw if goal_encoding is GoalEncoding.LEGACY40
                        else state_to_ego_goal(
                            latest_state, cfg.device, goal_type=goal_type,
                            goal_reference_path=goal_reference_path,
                            goal_encoding=goal_encoding,
                            goal_stats=goal_stats,
                            goal_clamp=runtime_goal_clamp, fps=motion_fps,
                            val_data=val_data,
                            goal_include_log_d_hor=goal_include_log_d_hor)
                    )
                    history_translation = None
                    alignment_mode = "none"

                if (using_reference_history and latency_compensation
                        and reference_history_align_mode == "spatial"):
                    # Latency compensation changes the semantic "current" state
                    # to the anticipated plan-switch endpoint. Always derive
                    # the goal from the final history actually sent to the
                    # model, independent of the optional spatial/reanchor mode.
                    final_history_motion = val_data.reconstruct_motion(
                        history_motion_repr,
                        abs_pose={
                            key: value.to(cfg.device)
                            for key, value in abs_pose.items()
                        },
                        ret_fk=False,
                    )
                    reference_pose_pos = final_history_motion[
                        "root_trans_offset"][:, -1]
                    reference_pose_rot = final_history_motion[
                        "root_rot"][:, -1]
                    ego_goal_raw = state_goal_from_reference(
                        latest_state, reference_pose_pos,
                        reference_pose_rot, cfg.device,
                        goal_type=goal_type,
                        goal_reference_path=goal_reference_path,
                        goal_encoding=GoalEncoding.LEGACY40,
                        goal_clamp=runtime_goal_clamp, fps=motion_fps,
                        val_data=val_data,
                        reference_time_offset_s=0.0)
                    ego_goal = (
                        ego_goal_raw
                        if goal_encoding is GoalEncoding.LEGACY40
                        else state_goal_from_reference(
                            latest_state, reference_pose_pos,
                            reference_pose_rot, cfg.device,
                            goal_type=goal_type,
                            goal_reference_path=goal_reference_path,
                            goal_encoding=goal_encoding,
                            goal_stats=goal_stats,
                            goal_clamp=runtime_goal_clamp, fps=motion_fps,
                            val_data=val_data,
                            reference_time_offset_s=0.0,
                            goal_include_log_d_hor=(
                                goal_include_log_d_hor))
                    )

                # DEBUG: overwrite the ego_goal
                # ego_goal[0, 0] = 0.1
                # ego_goal[0, 1] = 0.0
                # ego_goal[0, 2] = 0.0

                (_goal_ego_x, _goal_ego_y, _goal_delta_z,
                 _goal_ego_yaw_raw_deg,
                 _ego_vel_x, _ego_vel_y, _ego_vel_z) = _goal_log_components(
                    ego_goal_raw, goal_type)

                _world_goal = latest_state.condition.goal.root_pos_world
                if _world_goal is not None:
                    _world_goal = np.asarray(_world_goal, dtype=np.float64).reshape(-1)
                    _goal_world_x = float(_world_goal[0])
                    _goal_world_y = float(_world_goal[1])
                    _goal_world_z = float(_world_goal[2])
                else:
                    _goal_world_x = _goal_world_y = _goal_world_z = float('nan')

                # Radius before/after the goal clamp (world frame: controller
                # goal vs measured root; ego frame: as fed to the model).
                _meas_root = np.asarray(
                    latest_state.states.g1_pos[-1], dtype=np.float64)
                _goal_r_world = math.hypot(
                    _goal_world_x - float(_meas_root[0]),
                    _goal_world_y - float(_meas_root[1]))
                _goal_r_ego = math.hypot(_goal_ego_x, _goal_ego_y)

                _world_vel = (
                    latest_state.condition.goal.root_velocity_world)
                if _world_vel is not None:
                    _world_vel = np.asarray(_world_vel, dtype=np.float64).reshape(-1)
                    _vel_world_x = float(_world_vel[0])
                    _vel_world_y = float(_world_vel[1])
                    _vel_world_z = float(_world_vel[2])
                else:
                    _vel_world_x = _vel_world_y = _vel_world_z = float('nan')

                # ── world (from controller) ──
                _world_yaw = latest_state.condition.goal.yaw_world
                if _world_yaw is not None:
                    _goal_yaw_world_deg = math.degrees(
                        float(np.asarray(_world_yaw, dtype=np.float64).reshape(-1)[0]))
                else:
                    _goal_yaw_world_deg = float('nan')

                # ── ego (as seen by planner, after validity flags) ──
                if goal_type in (GoalType.ROOT, GoalType.BODY_EXT):
                    if not _goal_yaw_valid:
                        _goal_ego_yaw_deg = 0.0
                    else:
                        _goal_ego_yaw_deg = _goal_ego_yaw_raw_deg
                elif goal_type is GoalType.JOINT_STATE:
                    if not _goal_orientation_valid:
                        _goal_ego_yaw_deg = 0.0
                    else:
                        _goal_ego_yaw_deg = _goal_ego_yaw_raw_deg
                else:
                    _goal_ego_yaw_deg = float('nan')

                time_to_arrival_frame = None
                time_to_arrival_s = float('nan')
                if goal_type.uses_arrival_time:
                    if _goal_time_valid:
                        time_to_arrival_s, time_to_arrival_frame = (
                            _time_to_arrival_from_state(
                                latest_state, motion_fps, cfg.device,
                                reference_time_offset_s=0.0, goal_clamp=goal_clamp))
                    else:
                        time_to_arrival_s = 0.0
                        time_to_arrival_frame = torch.zeros(
                            1, dtype=torch.long, device=cfg.device)
                input_abs_pose = {
                    key: value.detach().clone()
                    for key, value in abs_pose.items()
                }
                state_ego_occ = latest_state.condition.ego_occ
                if not scene_condition_supported:
                    ego_occ = np.zeros(n_voxels, dtype=np.float32)
                elif state_ego_occ is None:
                    if scene_valid:
                        raise ValueError(
                            f"State {state_seq} does not contain ego occupancy")
                    ego_occ = np.zeros(n_voxels, dtype=np.float32)
                else:
                    ego_occ = unpack_occ(state_ego_occ, n_voxels)
                    if ego_occ.size != n_voxels:
                        raise ValueError(
                            f"State {state_seq} occupancy has {ego_occ.size} "
                            f"voxels; expected {n_voxels} for grid_size={grid_size}")
                voxel = torch.as_tensor(
                    ego_occ, dtype=torch.float32, device=cfg.device
                ).unsqueeze(0)
                _cuda_synchronize(str(cfg.device))
                infer_start = time.perf_counter()
                future_motion, motion_dict, _new_abs_pose = generate_next_motion(
                    vae=vae,
                    denoiser=denoiser,
                    diffusion=diffusion,
                    val_data=val_data,
                    goal=ego_goal,
                    voxel=voxel,
                    history_motion=history_motion_repr,
                    abs_pose=abs_pose,
                    future_len=future_len,
                    use_full_sample=bool(cfg.use_full_sample),
                    guidance_scale=cfg.guidance_scale,
                    goal_guidance=cfg.get('goal_guidance'),
                    text_embedding=text_embedding,
                    text_valid=text_valid,
                    goal_valid=goal_valid,
                    scene_valid=scene_valid,
                    is_recovery=bool(cfg.get('is_recovery', False)),
                    initial_noise=fixed_sampling_noise,
                    ret_fk=False,
                    time_to_arrival_frame=time_to_arrival_frame,
                    seam_state=seam_state,
                )
                _cuda_synchronize(str(cfg.device))
                infer_ms = (time.perf_counter() - infer_start) * 1000.0
                latency_ema_log_ms = (
                    planning_latency_ema_ms
                    if planning_latency_ema_ms is not None else 0.0)
                occ_count = int(voxel.sum().item())
                if goal_type is GoalType.ROOT:
                    logger.info(
                        "goal[root]: world(pos=({:.3f},{:.3f},{:.3f}) "
                        "yaw={:.1f} deg) "
                        "ego(pos=({:.3f},{:.3f},{:.3f}) "
                        "yaw={:.1f} deg) | "
                        "occ={} | infer={:.1f} ms (latency_ema={:.1f} ms)",
                        _goal_world_x, _goal_world_y, _goal_world_z,
                        _goal_yaw_world_deg,
                        _goal_ego_x, _goal_ego_y, _goal_delta_z,
                        _goal_ego_yaw_deg,
                        occ_count, infer_ms, latency_ema_log_ms)
                elif goal_type is GoalType.BODY:
                    logger.info(
                        "goal[body]: world(pos=({:.3f},{:.3f},{:.3f}) "
                        "yaw={:.1f} deg) "
                        "ego(pos=({:.3f},{:.3f},{:.3f}) "
                        "yaw={:.1f} deg) | "
                        "occ={} | infer={:.1f} ms (latency_ema={:.1f} ms)",
                        _goal_world_x, _goal_world_y, _goal_world_z,
                        _goal_yaw_world_deg,
                        _goal_ego_x, _goal_ego_y, _goal_delta_z,
                        _goal_ego_yaw_deg,
                        occ_count, infer_ms, latency_ema_log_ms)
                elif goal_type is GoalType.BODY_EXT:
                    logger.info(
                        "goal[body_ext]: world(pos=({:.3f},{:.3f},{:.3f}) "
                        "yaw={:.1f} deg vel=({:.3f},{:.3f},{:.3f})) "
                        "ego(pos=({:.3f},{:.3f},{:.3f}) "
                        "yaw={:.1f} deg "
                        "vel=({:.3f},{:.3f},{:.3f}) dt={:.3f}s) | "
                        "occ={} | infer={:.1f} ms (latency_ema={:.1f} ms)",
                        _goal_world_x, _goal_world_y, _goal_world_z,
                        _goal_yaw_world_deg,
                        _vel_world_x, _vel_world_y, _vel_world_z,
                        _goal_ego_x, _goal_ego_y, _goal_delta_z,
                        _goal_ego_yaw_deg,
                        _ego_vel_x, _ego_vel_y, _ego_vel_z,
                        0.0 if not _goal_time_valid else time_to_arrival_s,
                        occ_count, infer_ms, latency_ema_log_ms)
                else:
                    logger.info(
                        "goal[joint_state]: world(pos=({:.3f},{:.3f},{:.3f}) "
                        "vel=({:.3f},{:.3f},{:.3f})) "
                        "ego(pos=({:.3f},{:.3f},{:.3f}) "
                        "yaw={:.1f} deg "
                        "vel=({:.3f},{:.3f},{:.3f}) dt={:.3f}s) | "
                        "occ={} | infer={:.1f} ms (latency_ema={:.1f} ms)",
                        _goal_world_x, _goal_world_y, _goal_world_z,
                        _vel_world_x, _vel_world_y, _vel_world_z,
                        _goal_ego_x, _goal_ego_y, _goal_delta_z,
                        _goal_ego_yaw_deg,
                        _ego_vel_x, _ego_vel_y, _ego_vel_z,
                        0.0 if not _goal_time_valid else time_to_arrival_s,
                        occ_count, infer_ms, latency_ema_log_ms)

                # SonicRunner resets each newly received G1 plan to frame 0.
                # Keep the hybrid history endpoint as the seam, followed by
                # future states; it can be ahead of the measured cursor.
                skip_history = (
                    0 if seam_state is not None else
                    (0 if bool(cfg.pub_all_frames) else history_len - 1))
                new_to_old_ref_offset = int(
                    ref_hist_repr["window_end"]
                    if using_reference_history and seam_state is not None else
                    (controller_playback_frame or 0)
                    + (lookahead_offset_frames if using_reference_history else 0)
                    + latency_compensation_frames)
                motion = motion_dict_to_g1data(
                    motion_dict, skip_history=skip_history, fps=motion_fps,
                    new_to_old_ref_offset=new_to_old_ref_offset,
                    locked_joint_pos=np.asarray(
                        latest_state.states.g1_joint_pos[-1],
                        dtype=np.float32))
                measured_pos = np.asarray(
                    latest_state.states.g1_pos[-1], dtype=np.float32)
                measured_rot_wxyz = np.asarray(
                    latest_state.states.g1_root_rot[-1], dtype=np.float32)
                if getattr(motion, "root_ori", None) is not None:
                    published_rot_wxyz = motion.root_ori[0]
                else:
                    published_rot_wxyz = motion.body_ori[0, 0]
                quat_dot = float(np.clip(np.abs(np.dot(
                    measured_rot_wxyz, published_rot_wxyz)), 0.0, 1.0))
                published_root_pos = (
                    motion.root_pos[0]
                    if getattr(motion, "root_pos", None) is not None
                    else motion.body_pos[0, 0])
                seam_root_error = float(np.linalg.norm(
                    published_root_pos - measured_pos))
                seam_root_angle_deg = math.degrees(2.0 * math.acos(quat_dot))
                seam_joint_error = float(np.max(np.abs(
                    motion.joint_pos[0]
                    - np.asarray(latest_state.states.g1_joint_pos[-1],
                                 dtype=np.float32))))
                chain_seam_root_error = float("nan")
                chain_seam_angle_deg = float("nan")
                chain_seam_joint_error = float("nan")
                if using_reference_history:
                    cached_root_pos = ref_hist_repr["root_pos"][0, -1]
                    cached_root_rot = ref_hist_repr["root_rot"][0, -1]
                    cached_dof = ref_hist_repr["dof"][0, -1]
                    new_root_pos = motion_dict["root_trans_offset"][
                        0, skip_history]
                    new_root_rot = motion_dict["root_rot"][0, skip_history]
                    new_dof = motion_dict["dof"][0, skip_history]
                    chain_seam_root_error = float(torch.linalg.vector_norm(
                        new_root_pos - cached_root_pos).item())
                    chain_quat_dot = float(torch.clamp(torch.abs(torch.dot(
                        new_root_rot, cached_root_rot)), 0.0, 1.0).item())
                    chain_seam_angle_deg = math.degrees(
                        2.0 * math.acos(chain_quat_dot))
                    chain_seam_joint_error = float(torch.max(torch.abs(
                        new_dof - cached_dof)).item())
                published_seq = node.publish_motion(motion)
                planning_latency_ms = (
                    time.perf_counter() - planning_start) * 1000.0
                preprocess_ms = max(
                    0.0, (infer_start - planning_start) * 1000.0)
                postprocess_ms = max(
                    0.0, planning_latency_ms - preprocess_ms - infer_ms)
                planner_processing_latency_ms = planning_latency_ms
                latency_bias_ms = None
                if predicted_latency_ms is not None:
                    latency_bias_ms = (
                        planner_processing_latency_ms - predicted_latency_ms)
                    if latency_bias_ema_ms is None:
                        latency_bias_ema_ms = latency_bias_ms
                    else:
                        latency_bias_ema_ms = (
                            latency_bias_ema_alpha * latency_bias_ms
                            + (1.0 - latency_bias_ema_alpha)
                            * latency_bias_ema_ms
                        )
                latency_samples.append({
                    "actual_ms": planner_processing_latency_ms,
                    "predicted_ms": (
                        float(predicted_latency_ms)
                        if predicted_latency_ms is not None else float("nan")),
                    "preprocess_ms": preprocess_ms,
                    "infer_ms": infer_ms,
                    "postprocess_ms": postprocess_ms,
                    "bias_ms": (
                        float(latency_bias_ms)
                        if latency_bias_ms is not None else float("nan")),
                    "bias_ema_ms": (
                        float(latency_bias_ema_ms)
                        if latency_bias_ema_ms is not None else float("nan")),
                })
                if latency_compensation:
                    if planning_latency_ema_ms is None:
                        planning_latency_ema_ms = planner_processing_latency_ms
                    else:
                        planning_latency_ema_ms = (
                            latency_compensation_ema_alpha
                            * planner_processing_latency_ms
                            + (1.0 - latency_compensation_ema_alpha)
                            * planning_latency_ema_ms
                        )

                inference_count += 1
                if inference_count == 1 or inference_count % log_every == 0:
                    logger.info(
                        "plan={} state={} motion={} frames infer={:.1f} ms "
                        "(latency_ema={:.1f} ms) "
                        "history={} ref_hist_repr={} frame={} shift={:.3f} m "
                        "align={} phase_offset={} frames "
                        "latency_compensation={:.1f} ms/{:+d} frames "
                        "bias={} ms (ema={} ms) "
                        "(planner={:.1f} ms, pre={:.1f} ms, post={:.1f} ms) "
                        "chain_seam=({:.6f} m, {:.4f} deg, {:.6f} rad) "
                        "seam=({:.4f} m, {:.2f} deg, {:.4f} rad) "
                        "goal_r=({:.3f}->{:.3f}) m",
                        published_seq, state_seq, motion.num_frames, infer_ms,
                        latency_ema_log_ms,
                        "reference" if using_reference_history else "controller",
                        (latest_state.tracking.seq
                         if using_reference_history else -1),
                        history_terminal_frame
                        if history_terminal_frame is not None else -1,
                        (float(torch.linalg.vector_norm(history_translation))
                         if history_translation is not None else 0.0),
                        alignment_mode,
                        (f"{phase_offset_frames:+d}"
                         if phase_offset_frames is not None else "n/a"),
                        latency_compensation_ms, latency_compensation_frames,
                        (f"{latency_bias_ms:+.1f}"
                         if latency_bias_ms is not None else "n/a"),
                        (f"{latency_bias_ema_ms:+.1f}"
                         if latency_bias_ema_ms is not None else "n/a"),
                        planner_processing_latency_ms,
                        preprocess_ms, postprocess_ms,
                        chain_seam_root_error, chain_seam_angle_deg,
                        chain_seam_joint_error,
                        seam_root_error, seam_root_angle_deg, seam_joint_error,
                        _goal_r_world, _goal_r_ego)
            except Exception as exc:
                logger.exception("Failed to process controller state {}", state_seq)
                node.publish_error(str(exc), traceback.format_exc())

            finished = time.perf_counter()
            if period > 0.0:
                next_infer_time = (
                    finished + period if finished > scheduled_next
                    else scheduled_next)
    except KeyboardInterrupt:
        logger.info("Planner interrupted")
    finally:
        try:
            _save_latency_diagnostics(latency_samples, latency_plot_path)
        except Exception:
            logger.exception(
                "Failed to save planner latency diagnostics to {}",
                latency_plot_path)
        node.close()
