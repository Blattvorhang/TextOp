#!/usr/bin/env python3
"""Pack HiPhi mviz NPZ motions directly into RobotMDAR training data."""

import argparse
import fnmatch
from functools import cache
import hashlib
import importlib.util
import json
import os
import random
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import joblib
import numpy as np
import yaml
from tqdm import tqdm

DEFAULT_DATASET_DIR = "/ALG/hanyi/dataset/hiphi"
DEFAULT_WORKERS = min(16, os.cpu_count() or 4)
DEFAULT_MJCF_DIR = "TextOpRobotMDAR/description/robots/g1"
DEFAULT_BONES_MIX_RATIO = 0.15
MVIZ_TO_G1 = np.asarray([
    0, 3, 6, 9, 13, 17,
    1, 4, 7, 10, 14, 18,
    2, 5, 8,
    11, 15, 19, 21, 23, 25, 27,
    12, 16, 20, 22, 24, 26, 28,
], dtype=np.intp)
G1_DOF_NAMES = (
    "left_hip_pitch_joint", "left_hip_roll_joint", "left_hip_yaw_joint",
    "left_knee_joint", "left_ankle_pitch_joint", "left_ankle_roll_joint",
    "right_hip_pitch_joint", "right_hip_roll_joint", "right_hip_yaw_joint",
    "right_knee_joint", "right_ankle_pitch_joint", "right_ankle_roll_joint",
    "waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint",
    "left_shoulder_pitch_joint", "left_shoulder_roll_joint",
    "left_shoulder_yaw_joint", "left_elbow_joint",
    "left_wrist_roll_joint", "left_wrist_pitch_joint",
    "left_wrist_yaw_joint", "right_shoulder_pitch_joint",
    "right_shoulder_roll_joint", "right_shoulder_yaw_joint",
    "right_elbow_joint", "right_wrist_roll_joint",
    "right_wrist_pitch_joint", "right_wrist_yaw_joint",
)


def contact_and_sliding_from_foot_positions(foot_pos, fps, pelvis_z):
    """Apply the BONES-SEED foot contact rule to world foot positions."""
    if foot_pos.ndim != 3 or foot_pos.shape[1:] != (2, 3):
        raise ValueError(f"Expected foot_pos shape (T, 2, 3), got {foot_pos.shape}")
    speed = np.zeros((foot_pos.shape[0], 2), dtype=np.float64)
    if foot_pos.shape[0] > 1:
        speed[1:] = np.linalg.norm(np.diff(foot_pos, axis=0), axis=-1) * fps
    low = foot_pos[:, :, 2] < 0.05
    crawl = np.asarray(pelvis_z, dtype=np.float64)[:, None] < 0.35
    contact = (low & (speed < 0.15)).astype(np.float32)
    sliding = (low & (speed >= 0.15) & ~crawl).astype(np.float32)
    return contact, sliding


def compute_contact_with_fk(root_trans, root_rot, dof, fps, mjcf_dir):
    """Fallback to the shared BONES-SEED MuJoCo FK implementation."""
    from convert_soma_csv_to_motion_lib import compute_contact_and_mob
    xml_path = Path(mjcf_dir) / "g1_29dof_with_collision.xml"
    if not xml_path.is_file():
        raise FileNotFoundError(f"Missing G1 MJCF for contact FK: {xml_path}")
    return compute_contact_and_mob(
        root_trans, root_rot, dof, fps, str(xml_path), mob=False,
        fk_backend="torch", torch_device="cpu",
    )


def load_patterns(path):
    if path is None:
        return []
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Blacklist does not exist: {path}")
    with path.open("r", encoding="utf-8") as fh:
        return [line.strip() for line in fh
                if line.strip() and not line.lstrip().startswith("#")]


def load_preprocess_plan(path):
    """Load an offline-generated T-pose/self-collision slicing plan."""
    if path is None:
        return None, {}, None
    path = Path(path)
    payload_bytes = path.read_bytes()
    payload = json.loads(payload_bytes)
    if payload.get("schema_version") != 1:
        raise ValueError(
            f"Unsupported preprocessing plan schema: {payload.get('schema_version')!r}"
        )
    records = payload.get("motions")
    if not isinstance(records, list):
        raise ValueError("Preprocessing plan must contain a motions list")
    lookup = {}
    for record in records:
        source = record.get("source") if isinstance(record, dict) else None
        if not isinstance(source, str) or not source:
            raise ValueError("Every preprocessing plan record needs a source")
        if source in lookup:
            raise ValueError(f"Duplicate source in preprocessing plan: {source}")
        _validate_plan_segments(record, source)
        lookup[source] = record
    return payload, lookup, hashlib.sha256(payload_bytes).hexdigest()


def _validate_plan_segments(record, source):
    frames = record.get("frames")
    fps = record.get("fps")
    segments = record.get("output_segments")
    if not isinstance(frames, int) or frames < 0:
        raise ValueError(f"Invalid frame count in preprocessing plan: {source}")
    if not isinstance(fps, (int, float)) or not np.isfinite(fps) or fps <= 0:
        raise ValueError(f"Invalid fps in preprocessing plan: {source}")
    if not isinstance(segments, list):
        raise ValueError(f"Missing output_segments in preprocessing plan: {source}")
    previous_end = 0
    for expected_index, segment in enumerate(segments):
        if segment.get("segment_index") != expected_index:
            raise ValueError(f"Non-contiguous segment indices in preprocessing plan: {source}")
        start = segment.get("start_frame")
        end = segment.get("end_frame")
        if (not isinstance(start, int) or not isinstance(end, int)
                or start < previous_end or start < 0 or end <= start or end > frames
                or segment.get("frames") != end - start):
            raise ValueError(f"Invalid output segment in preprocessing plan: {source}")
        previous_end = end


def indexed_motions(dataset_dir, patterns):
    dataset_dir = Path(dataset_dir)
    index_path = dataset_dir / "filenames.txt"
    if not index_path.is_file():
        raise FileNotFoundError(f"Missing HiPhi filename index: {index_path}")

    records = []
    filtered = []
    with index_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            relative = line.strip()
            if not relative or not relative.endswith(".npz"):
                continue
            parts = Path(relative).parts
            if len(parts) < 3:
                raise ValueError(f"Expected category/action/clip path, got {relative!r}")
            semantic_path = f"{parts[0]}/{parts[1]}"
            if any(fnmatch.fnmatch(semantic_path, pattern) or
                   fnmatch.fnmatch(relative, pattern) for pattern in patterns):
                filtered.append(relative)
            else:
                records.append(relative)
    return records, filtered


def canonical_motion_key(relative_path):
    parts = list(Path(relative_path).parts)
    if len(parts) < 3:
        return str(relative_path)
    parts[2] = parts[2].removesuffix("__mirror")
    return "/".join(parts[:3])


def slice_motion(motion, start, end):
    """Create an independent TextOp motion from a half-open source interval."""
    frames = int(motion["motion_len"])
    if not 0 <= start < end <= frames:
        raise ValueError(f"Invalid motion slice [{start}, {end}) for {frames} frames")
    sliced = {}
    for key, value in motion.items():
        if isinstance(value, np.ndarray) and value.ndim > 0 and value.shape[0] == frames:
            sliced[key] = np.ascontiguousarray(value[start:end])
        else:
            sliced[key] = value
    sliced["motion_len"] = end - start
    return sliced


def bones_motion_label(name):
    """Derive a readable fallback label when BONES metadata is unavailable."""
    label = Path(str(name)).stem
    label = re.sub(r"_aug_\d+$", "", label, flags=re.IGNORECASE)
    label = re.sub(r"_M$", "", label, flags=re.IGNORECASE)
    label = re.sub(r"__A\d+$", "", label, flags=re.IGNORECASE)
    label = re.sub(r"_(?:[A-Z]+_)?\d+$", "", label)
    label = re.sub(r"[_\s]+", " ", label).strip().lower()
    return label or "motion"


def split_manifest(manifest, val_ratio, seed):
    groups = {}
    for record in manifest:
        groups.setdefault(canonical_motion_key(record["_source"]), []).append(record)

    items = list(groups.items())
    random.Random(seed).shuffle(items)
    target_val = int(round(len(manifest) * val_ratio))
    target_val = min(max(target_val, 0), max(len(manifest) - 1, 0))
    train, val = [], []
    train_keys, val_keys = set(), set()
    for key, records in items:
        if len(val) < target_val and len(items) > 1:
            val.extend(records)
            val_keys.add(key)
        else:
            train.extend(records)
            train_keys.add(key)
    if train_keys & val_keys:
        raise RuntimeError("Canonical motion group leaked across train and val")
    return train, val, {
        "unit": "hiphi_canonical_motion_group",
        "groups": len(items),
        "train_groups": len(train_keys),
        "val_groups": len(val_keys),
        "target_val_count": target_val,
        "leakage_groups": 0,
    }


def load_hiphi_npz(path, mjcf_dir=DEFAULT_MJCF_DIR):
    """Load and validate one mviz NPZ, returning a RobotMDAR motion dict."""
    with np.load(path, allow_pickle=True) as data:
        keys = set(data.files)
        required = {
            "fps", "joint_pos", "joint_vel", "body_pos_w", "body_quat_w",
            "body_lin_vel_w", "body_ang_vel_w",
        }
        missing = sorted(required - keys)
        if missing:
            raise ValueError(f"{path}: missing required fields: {missing}")
        fps_value = np.asarray(data["fps"])
        if fps_value.size != 1 or fps_value.dtype.kind not in "biuf":
            raise ValueError(f"{path}: fps must be one numeric scalar, got {fps_value.shape} {fps_value.dtype}")
        fps = float(fps_value.item())
        joint_pos = np.asarray(data["joint_pos"], dtype=np.float32)
        joint_vel = np.asarray(data["joint_vel"], dtype=np.float32)
        body_pos = np.asarray(data["body_pos_w"], dtype=np.float32)
        body_quat = np.asarray(data["body_quat_w"], dtype=np.float32)
        body_lin_vel = np.asarray(data["body_lin_vel_w"], dtype=np.float32)
        body_ang_vel = np.asarray(data["body_ang_vel_w"], dtype=np.float32)

    if not np.isfinite(fps) or fps <= 0:
        raise ValueError(f"{path}: fps must be finite and positive, got {fps}")
    if joint_pos.ndim != 2 or joint_pos.shape[1] != 29:
        raise ValueError(f"{path}: joint_pos must be (T, 29), got {joint_pos.shape}")
    if joint_vel.shape != joint_pos.shape:
        raise ValueError(f"{path}: joint_vel shape {joint_vel.shape} != {joint_pos.shape}")
    frames = joint_pos.shape[0]
    if body_pos.ndim != 3 or body_pos.shape[0] != frames or body_pos.shape[2] != 3:
        raise ValueError(f"{path}: body_pos_w must be (T, N, 3), got {body_pos.shape}")
    if body_quat.shape != (frames, body_pos.shape[1], 4):
        raise ValueError(f"{path}: invalid body_quat_w shape {body_quat.shape}")
    if body_lin_vel.shape != body_pos.shape or body_ang_vel.shape != body_pos.shape:
        raise ValueError(f"{path}: body velocity arrays must match {body_pos.shape}")
    arrays = (joint_pos, joint_vel, body_pos, body_quat,
              body_lin_vel, body_ang_vel)
    if not all(np.isfinite(array).all() for array in arrays):
        raise ValueError(f"{path}: motion contains NaN or Inf")

    # mviz order -> G1/URDF order, which is RobotMDAR's MuJoCo source order.
    dof = np.ascontiguousarray(joint_pos[:, MVIZ_TO_G1], dtype=np.float32)
    root_trans = np.ascontiguousarray(body_pos[:, 0, :], dtype=np.float32)
    root_rot = np.ascontiguousarray(body_quat[:, 0, [1, 2, 3, 0]], dtype=np.float32)
    # Complete HiPhi files contain 30 links. Reuse ankle positions to avoid FK.
    if body_pos.shape[1] >= 30:
        foot_pos = body_pos[:, [18, 19], :].astype(np.float64, copy=False)
        contact_mask, sliding_mask = contact_and_sliding_from_foot_positions(
            foot_pos, fps, body_pos[:, 0, 2]
        )
    else:
        fk = compute_contact_with_fk(root_trans, root_rot, dof, fps, mjcf_dir)
        contact_mask = np.asarray(fk["contact_mask"], dtype=np.float32)
        sliding_mask = np.asarray(fk["sliding_mask"], dtype=np.float32)
    return {
        "root_trans_offset": root_trans,
        "root_rot": root_rot,
        "dof": dof,
        "dof_order": "mujoco",
        "dof_names": list(G1_DOF_NAMES),
        "contact_mask": contact_mask,
        "sliding_mask": sliding_mask,
        "fps": fps,
        "motion_len": frames,
    }


def pack_one(task):
    (index, relative, dataset_dir, output_dir, min_frames, compression,
     mjcf_dir, plan_record) = task
    source_path = Path(dataset_dir) / "motions" / relative
    motion = load_hiphi_npz(source_path, mjcf_dir=mjcf_dir)
    frames = int(motion["motion_len"])
    fps = float(motion["fps"])
    if plan_record is None:
        segments = [{
            "segment_index": 0,
            "start_frame": 0,
            "end_frame": frames,
            "frames": frames,
        }]
    else:
        if plan_record["frames"] != frames:
            raise ValueError(
                f"{relative}: plan has {plan_record['frames']} frames, source has {frames}"
            )
        if not np.isclose(float(plan_record["fps"]), fps, rtol=0.0, atol=1e-9):
            raise ValueError(
                f"{relative}: plan fps {plan_record['fps']} differs from source fps {fps}"
            )
        segments = plan_record["output_segments"]

    parts = Path(relative).parts
    category, text = parts[0], parts[1]
    records = []
    audit_segments = []
    emitted_segments = [segment for segment in segments
                        if not min_frames or segment["frames"] >= min_frames]
    for segment in emitted_segments:
        start = segment["start_frame"]
        end = segment["end_frame"]
        segment_frames = end - start
        segment_motion = slice_motion(motion, start, end)
        duration = segment_frames / fps
        frame_ann = [(0.0, duration, [text], [category])]
        if len(segments) == 1:
            filename = f"{index:08d}.pkl"
        else:
            filename = f"{index:08d}_{segment['segment_index']:03d}.pkl"
        sample_relpath = Path("samples") / filename
        item = {
            "length": segment_frames,
            "motion": segment_motion,
            "scene": {},
            "frame_ann": frame_ann,
            "_source": relative,
            "_source_dataset": "hiphi",
            "_source_interval_frames": [start, end],
            "_recovery_boost": False,
            "getup": False,
        }
        joblib.dump(item, Path(output_dir) / sample_relpath, compress=compression)
        record = {
            "length": segment_frames,
            "frame_ann": frame_ann,
            "_source": relative,
            "_source_dataset": "hiphi",
            "_source_interval_frames": [start, end],
            "_segment_index": segment["segment_index"],
            "_segment_count": len(segments),
            "_data_path": sample_relpath.as_posix(),
            "_fps": fps,
            "_recovery_boost": False,
            "getup": False,
        }
        records.append(record)
        audit_segments.append({
            "segment_index": segment["segment_index"],
            "source_interval_frames": [start, end],
            "frames": segment_frames,
            "data_path": sample_relpath.as_posix(),
        })
    skipped_segments = [
        {
            "segment_index": segment["segment_index"],
            "source_interval_frames": [segment["start_frame"], segment["end_frame"]],
            "frames": segment["frames"],
            "reason": f"shorter than min_frames={min_frames}",
        }
        for segment in segments
        if min_frames and segment["frames"] < min_frames
    ]
    return records, {
        "source": relative,
        "source_frames": frames,
        "fps": fps,
        "tpose_keep_intervals_frames": (
            plan_record.get("tpose_keep_intervals_frames")
            if plan_record is not None else [[0, frames]]
        ),
        "removed_collision_intervals_frames": (
            plan_record.get("removed_collision_intervals_frames", [])
            if plan_record is not None else []
        ),
        "planned_segments": len(segments),
        "emitted_segments": audit_segments,
        "skipped_segments": skipped_segments,
    }


def reuse_hiphi_samples(relative_paths, plan_lookup, output_dir, min_frames):
    """Rebuild manifests after a later-stage failure without repacking HiPhi."""
    if not plan_lookup:
        raise ValueError("--reuse-existing-hiphi requires --preprocess-plan")
    records = []
    audits = []
    missing = []
    for index, relative in enumerate(relative_paths):
        plan_record = plan_lookup[relative]
        fps = float(plan_record["fps"])
        segments = plan_record["output_segments"]
        parts = Path(relative).parts
        category, label = parts[0], parts[1]
        emitted = []
        skipped = []
        for segment in segments:
            start = segment["start_frame"]
            end = segment["end_frame"]
            segment_frames = end - start
            if min_frames and segment_frames < min_frames:
                skipped.append({
                    "segment_index": segment["segment_index"],
                    "source_interval_frames": [start, end],
                    "frames": segment_frames,
                    "reason": f"shorter than min_frames={min_frames}",
                })
                continue
            filename = (
                f"{index:08d}.pkl" if len(segments) == 1
                else f"{index:08d}_{segment['segment_index']:03d}.pkl"
            )
            sample_relpath = Path("samples") / filename
            if not (Path(output_dir) / sample_relpath).is_file():
                missing.append(sample_relpath.as_posix())
                continue
            frame_ann = [(0.0, segment_frames / fps, [label], [category])]
            records.append({
                "length": segment_frames,
                "frame_ann": frame_ann,
                "_source": relative,
                "_source_dataset": "hiphi",
                "_source_interval_frames": [start, end],
                "_segment_index": segment["segment_index"],
                "_segment_count": len(segments),
                "_data_path": sample_relpath.as_posix(),
                "_fps": fps,
                "_recovery_boost": False,
                "getup": False,
            })
            emitted.append({
                "segment_index": segment["segment_index"],
                "source_interval_frames": [start, end],
                "frames": segment_frames,
                "data_path": sample_relpath.as_posix(),
            })
        audits.append({
            "source": relative,
            "source_frames": plan_record["frames"],
            "fps": fps,
            "tpose_keep_intervals_frames": plan_record.get(
                "tpose_keep_intervals_frames"
            ),
            "removed_collision_intervals_frames": plan_record.get(
                "removed_collision_intervals_frames", []
            ),
            "planned_segments": len(segments),
            "emitted_segments": emitted,
            "skipped_segments": skipped,
        })
    if missing:
        raise FileNotFoundError(
            f"Cannot reuse HiPhi samples: {len(missing)} expected files are missing; "
            f"examples: {missing[:5]}"
        )
    return records, audits


def manifest_hours(records):
    return sum(record["length"] / record["_fps"] for record in records) / 3600.0


def bones_random_target_count(base_train_count, ratio, available_count):
    """Target a final manifest-record share for random non-augmented BONES."""
    target = int(round(ratio / (1.0 - ratio) * base_train_count))
    return min(max(target, 0), available_count)


@cache
def bones_entry_converter():
    """Load the sibling BONES converter in both script and module contexts."""
    module_path = Path(__file__).with_name("pack_motion_lib_to_textop.py")
    spec = importlib.util.spec_from_file_location(
        "_textop_pack_motion_lib_to_textop", module_path
    )
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load BONES packer helper: {module_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.motion_lib_entry_to_textop


def pack_bones_one(task):
    (index, source_path, root, output_dir, subset, min_frames,
     compression) = task
    motion_lib_entry_to_textop = bones_entry_converter()

    try:
        data = joblib.load(source_path)
    except Exception as exc:
        return [], {"source": str(source_path), "error": str(exc), "skipped": 0}
    if not isinstance(data, dict):
        return [], {
            "source": str(source_path),
            "error": "source PKL does not contain a dict",
            "skipped": 0,
        }

    relative = source_path.relative_to(root).as_posix()
    records = []
    skipped = 0
    for entry_index, (raw_name, entry) in enumerate(data.items()):
        parent = Path(relative).parent.as_posix()
        source_name = f"bones-seed/{parent}/{raw_name}"
        is_augmented_recovery = subset == "aug_fall_recovery"
        label = "get up from lying" if is_augmented_recovery else bones_motion_label(raw_name)
        try:
            item = motion_lib_entry_to_textop(
                source_name,
                entry,
                metadata_row={"content_type_of_movement": label},
            )
        except (TypeError, ValueError) as exc:
            return [], {"source": relative, "error": str(exc), "skipped": len(data)}
        if item is None or (min_frames and item["length"] < min_frames):
            skipped += 1
            continue

        getup = bool(is_augmented_recovery or item.get("_recovery_boost", False))
        item.update({
            "_source": source_name,
            "_source_dataset": "bones-seed",
            "_bones_subset": subset,
            "_recovery_boost": getup,
            "getup": getup,
        })
        prefix = "bsr" if is_augmented_recovery else "bsn"
        sample_relpath = (
            Path("samples") / f"{prefix}_{index:08d}_{entry_index:04d}.pkl"
        )
        joblib.dump(item, Path(output_dir) / sample_relpath, compress=compression)
        records.append({
            "length": item["length"],
            "frame_ann": item["frame_ann"],
            "_source": source_name,
            "_source_dataset": "bones-seed",
            "_bones_subset": subset,
            "_data_path": sample_relpath.as_posix(),
            "_fps": float(item["motion"]["fps"]),
            "_recovery_boost": getup,
            "getup": getup,
        })
    return records, {
        "source": relative,
        "error": None,
        "skipped": skipped,
        "packed": len(records),
    }


def pack_bones_files(
    source_paths, root, output_dir, subset, min_frames, compression, workers
):
    bones_entry_converter()  # Prime the shared helper before worker threads.
    tasks = [
        (index, path, root, output_dir, subset, min_frames, compression)
        for index, path in enumerate(source_paths)
    ]
    records = []
    audits = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        results = pool.map(pack_bones_one, tasks)
        for packed, audit in tqdm(
                results, total=len(tasks), desc=f"Packing BONES {subset}"):
            records.extend(packed)
            audits.append(audit)
    errors = [audit for audit in audits if audit.get("error")]
    if errors:
        examples = "; ".join(
            f"{item['source']}: {item['error']}" for item in errors[:5]
        )
        raise RuntimeError(
            f"Failed to pack {len(errors)} BONES source files; examples: {examples}"
        )
    return records, audits


def source_stats(records):
    recovery = [record for record in records if record.get("getup")]
    return {
        "records": len(records),
        "frames": sum(int(record["length"]) for record in records),
        "hours": round(manifest_hours(records), 6),
        "getup_records": len(recovery),
        "getup_hours": round(manifest_hours(recovery), 6),
    }


def main():
    parser = argparse.ArgumentParser(
        description="Pack HiPhi mviz NPZ directly into RobotMDAR data")
    parser.add_argument("--dataset-dir", default=DEFAULT_DATASET_DIR)
    parser.add_argument("--output", required=True)
    parser.add_argument("--blacklist", default=None,
                        help="Optional blacklist glob file; omitted means no filtering")
    parser.add_argument("--preprocess-plan", default=None,
                        help="Offline T-pose/self-collision preprocessing plan JSON")
    parser.add_argument("--reuse-existing-hiphi", action="store_true",
                        help="Reuse complete HiPhi samples after a later-stage failure")
    parser.add_argument("--bones-mix-dir", default=None,
                        help="Optional motion_lib_filtered directory to mix into train")
    parser.add_argument("--bones-mix-ratio", type=float,
                        default=DEFAULT_BONES_MIX_RATIO,
                        help="Target final train-record share for randomly sampled non-augmented BONES")
    parser.add_argument("--bones-mix-seed", type=int, default=42)
    parser.add_argument("--val-ratio", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--workers", type=int, default=DEFAULT_WORKERS)
    parser.add_argument("--min-frames", type=int, default=0)
    parser.add_argument("--mjcf-dir", default=DEFAULT_MJCF_DIR,
                        help="G1 MJCF directory, used for files without 30-link positions")
    parser.add_argument("--sample-compress", type=int, default=3,
                        choices=range(10), metavar="0-9")
    args = parser.parse_args()
    if not 0.0 <= args.val_ratio < 1.0:
        parser.error("--val-ratio must be in [0, 1)")
    if args.workers < 1:
        parser.error("--workers must be at least 1")
    if args.min_frames < 0:
        parser.error("--min-frames must be non-negative")
    if not 0.0 < args.bones_mix_ratio < 1.0:
        parser.error("--bones-mix-ratio must be in (0, 1)")

    dataset_dir = Path(args.dataset_dir)
    blacklist = Path(args.blacklist) if args.blacklist else None
    patterns = load_patterns(blacklist)
    relative_paths, filtered = indexed_motions(dataset_dir, patterns)
    plan_path = Path(args.preprocess_plan) if args.preprocess_plan else None
    plan, plan_lookup, plan_sha256 = load_preprocess_plan(plan_path)
    if plan is not None:
        indexed_sources = set(relative_paths) | set(filtered)
        missing = sorted(indexed_sources - plan_lookup.keys())
        extra = sorted(plan_lookup.keys() - indexed_sources)
        if missing or extra:
            raise ValueError(
                "Preprocessing plan does not match filenames.txt: "
                f"{len(missing)} missing and {len(extra)} extra sources"
            )
    print(f"Indexed: {len(relative_paths) + len(filtered):,}")
    print(f"Blacklist: {blacklist if blacklist else 'disabled'}")
    print(f"Blacklisted: {len(filtered):,} ({len(patterns)} patterns)")
    print(f"Preprocessing plan: {plan_path if plan_path else 'disabled'}")
    print(f"Packing: {len(relative_paths):,}")

    output_dir = Path(args.output)
    (output_dir / "samples").mkdir(parents=True, exist_ok=True)
    if args.reuse_existing_hiphi:
        manifest, preprocess_records = reuse_hiphi_samples(
            relative_paths, plan_lookup, output_dir, args.min_frames
        )
        print(f"Reused HiPhi samples: {len(manifest):,}")
    else:
        tasks = [(index, relative, dataset_dir, output_dir,
                  args.min_frames, args.sample_compress, args.mjcf_dir,
                  plan_lookup.get(relative))
                 for index, relative in enumerate(relative_paths)]
        manifest = []
        preprocess_records = []
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            results = pool.map(pack_one, tasks)
            for records, audit in tqdm(
                    results, total=len(tasks), desc="Packing HiPhi"):
                manifest.extend(records)
                preprocess_records.append(audit)

    if not manifest:
        raise RuntimeError("No valid motions were packed")
    fps_values = sorted({record["_fps"] for record in manifest})
    if len(fps_values) != 1:
        raise ValueError(f"Mixed frame rates are unsupported: {fps_values}")

    train, val, split_stats = split_manifest(
        manifest, args.val_ratio, args.seed)
    hiphi_train = list(train)
    bones_recovery = []
    bones_random = []
    bones_mix_manifest = None
    if args.bones_mix_dir:
        bones_root = Path(args.bones_mix_dir)
        recovery_dir = bones_root / "aug_fall_recovery"
        if not recovery_dir.is_dir():
            raise FileNotFoundError(
                f"Missing BONES recovery directory: {recovery_dir}"
            )
        recovery_paths = sorted(recovery_dir.rglob("*.pkl"))
        normal_paths = sorted(
            path for path in bones_root.rglob("*.pkl")
            if recovery_dir not in path.parents
        )
        bones_recovery, recovery_audit = pack_bones_files(
            recovery_paths, bones_root, output_dir, "aug_fall_recovery",
            args.min_frames, args.sample_compress, args.workers,
        )
        target_normal_count = bones_random_target_count(
            len(hiphi_train) + len(bones_recovery),
            args.bones_mix_ratio,
            len(normal_paths),
        )
        rng = random.Random(args.bones_mix_seed)
        rng.shuffle(normal_paths)
        selected_normal_paths = normal_paths[:target_normal_count]
        bones_random, normal_audit = pack_bones_files(
            selected_normal_paths, bones_root, output_dir, "random_base",
            args.min_frames, args.sample_compress, args.workers,
        )
        train.extend(bones_recovery)
        train.extend(bones_random)
        rng.shuffle(train)
        bones_mix_manifest = {
            "schema_version": 1,
            "bones_root": str(bones_root.resolve()),
            "ratio_unit": "final train manifest records from random_base BONES",
            "target_ratio": args.bones_mix_ratio,
            "seed": args.bones_mix_seed,
            "available_recovery_files": len(recovery_paths),
            "available_normal_files": len(normal_paths),
            "selected_normal_files": [
                path.relative_to(bones_root).as_posix()
                for path in selected_normal_paths
            ],
            "recovery_audit": recovery_audit,
            "normal_audit": normal_audit,
        }
        with (output_dir / "bones_mix_manifest.json").open(
                "w", encoding="utf-8") as fh:
            json.dump(bones_mix_manifest, fh, indent=2, ensure_ascii=False)
            fh.write("\n")

    mixed_fps_values = sorted({record["_fps"] for record in train + val})
    if len(mixed_fps_values) != 1:
        raise ValueError(f"Mixed frame rates are unsupported: {mixed_fps_values}")
    joblib.dump(train, output_dir / "train.pkl")
    joblib.dump(val, output_dir / "val.pkl")
    preprocess_manifest = {
        "schema_version": 1,
        "preprocess_plan": str(plan_path.resolve()) if plan_path else None,
        "preprocess_plan_sha256": plan_sha256,
        "selection": plan.get("selection") if plan is not None else None,
        "plan_summary": plan.get("summary") if plan is not None else None,
        "min_frames": args.min_frames,
        "blacklisted_sources": filtered,
        "sources": preprocess_records,
    }
    with (output_dir / "preprocess_manifest.json").open(
            "w", encoding="utf-8") as fh:
        json.dump(preprocess_manifest, fh, indent=2, ensure_ascii=False)
        fh.write("\n")

    mix_statistics = {
        "ratio_unit": "manifest records",
        "hiphi_preprocessing": plan.get("summary") if plan is not None else None,
        "before_mix": {
            "hiphi_train": source_stats(hiphi_train),
            "hiphi_val": source_stats(val),
        },
        "added": {
            "bones_aug_fall_recovery": source_stats(bones_recovery),
            "bones_random_base": source_stats(bones_random),
        },
        "after_mix": {
            "train": source_stats(train),
            "val": source_stats(val),
        },
    }
    final_records = max(len(train), 1)
    final_hours = max(manifest_hours(train), 1.0e-12)
    getup_records = [record for record in train if record.get("getup")]
    mix_statistics["after_mix"].update({
        "hiphi_record_fraction": len(hiphi_train) / final_records,
        "bones_record_fraction": (
            len(bones_recovery) + len(bones_random)
        ) / final_records,
        "bones_random_base_record_fraction": len(bones_random) / final_records,
        "aug_fall_recovery_record_fraction": len(bones_recovery) / final_records,
        "aug_fall_recovery_hour_fraction": (
            manifest_hours(bones_recovery) / final_hours
        ),
        "getup_record_fraction": len(getup_records) / final_records,
        "getup_hour_fraction": manifest_hours(getup_records) / final_hours,
    })
    with (output_dir / "mix_statistics.json").open(
            "w", encoding="utf-8") as fh:
        json.dump(mix_statistics, fh, indent=2, ensure_ascii=False)
        fh.write("\n")

    # Match run_full_pipeline.sh --neutral so weighted_sample remains usable.
    category_seconds = {}
    for record in train:
        for start_time, end_time, _texts, categories in record["frame_ann"]:
            for category in categories:
                category_seconds[category] = (
                    category_seconds.get(category, 0.0)
                    + float(end_time) - float(start_time)
                )
    action_statistics = {
        category: {"total_len": round(seconds, 3), "weight": 1.0}
        for category, seconds in sorted(category_seconds.items())
    }
    with (output_dir / "action_statistics.json").open(
            "w", encoding="utf-8") as fh:
        json.dump(action_statistics, fh, indent=4)

    stats = {
        "dataset name": "HiPhi + optional BONES-SEED -> TextOp (G1 29-DOF)",
        "fps": fps_values[0],
        "dof_dim": 29,
        "feature_version": 6,
        "nfeats": 44,
        "dof_order": "mujoco",
        "dof_names": list(G1_DOF_NAMES),
        "storage": "lazy-sample-manifest-v1",
        "indexed count": len(relative_paths) + len(filtered),
        "blacklist": str(blacklist) if blacklist else "disabled",
        "blacklisted count": len(filtered),
        "preprocess plan": str(plan_path) if plan_path else "disabled",
        "preprocess plan sha256": plan_sha256,
        "source motions packed": len(preprocess_records),
        "hiphi packed count": len(manifest),
        "bones recovery count": len(bones_recovery),
        "bones random count": len(bones_random),
        "packed count": len(train) + len(val),
        "train count": len(train),
        "val count": len(val),
        "train hours": round(manifest_hours(train), 3),
        "val hours": round(manifest_hours(val), 3),
        "mix statistics": mix_statistics,
        "split": split_stats,
        "contact": "mviz contact[:, :2] >= 0.5",
        "sliding_mask": "all zeros (not provided by HiPhi)",
        "scene": "empty for HiPhi; preserved from BONES-SEED",
    }
    with (output_dir / "statistics.yaml").open("w", encoding="utf-8") as fh:
        yaml.safe_dump(stats, fh, sort_keys=False)
    print(f"Train: {len(train):,} motions, {manifest_hours(train):.2f} h")
    print(f"Val: {len(val):,} motions, {manifest_hours(val):.2f} h")
    if args.bones_mix_dir:
        print(
            f"BONES: {len(bones_recovery):,} augmented recovery + "
            f"{len(bones_random):,} random base motions"
        )
        print(
            "BONES train share: "
            f"{mix_statistics['after_mix']['bones_record_fraction']:.2%} records, "
            f"{(manifest_hours(bones_recovery) + manifest_hours(bones_random)) / manifest_hours(train):.2%} hours"
        )
    print(f"Action categories: {len(action_statistics):,}")
    print(f"Output: {output_dir.resolve()}")


if __name__ == "__main__":
    main()
