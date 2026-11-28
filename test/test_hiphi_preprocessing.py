"""HiPhi offline cleaning-plan and packing checks."""

import json
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

import joblib
import numpy as np


ROOT = Path(__file__).resolve().parents[1]


def _load_script(name: str, path: Path):
    spec = spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


estimate = _load_script(
    "estimate_self_collision_removal",
    ROOT / "dataset/data_analyze/self_collision/estimate_self_collision_removal.py",
)
packer = _load_script(
    "pack_hiphi_to_textop",
    ROOT / "dataset/data_process/pack_hiphi_to_textop.py",
)


def _scan_fixture():
    motions = [
        {
            "source": "Action/move/Action-move_0001/motion_actor.npz",
            "source_stat": {"size_bytes": 1, "mtime_ns": 1},
            "fps": 10.0,
            "frames": 100,
            "kept_frames": 80,
            "keep_intervals_frames": [[10, 90]],
            "severe_intervals": [{
                "start_frame": 40,
                "end_frame": 50,
                "max_penetration_m": 0.06,
            }],
        },
        {
            "source": "Action/idle/Action-idle_0001/motion_actor.npz",
            "source_stat": {"size_bytes": 1, "mtime_ns": 1},
            "fps": 10.0,
            "frames": 100,
            "kept_frames": 90,
            "keep_intervals_frames": [[5, 95]],
            "severe_intervals": [{
                "start_frame": 60,
                "end_frame": 62,
                "max_penetration_m": 0.04,
            }],
        },
    ]
    return {
        "config": {
            "stride": 1,
            "severe_depth_m": 0.03,
            "mirror_policy": "independent",
            "tpose_json_sha256": "test",
        },
        "summary": {
            "valid_files": 2,
            "frames": 200,
            "removed_tpose_frames": 30,
            "kept_frames": 170,
            "duration_seconds": 20.0,
            "kept_seconds": 17.0,
        },
        "motions": motions,
    }


def test_preprocess_plan_combines_tpose_trim_and_severe_collision_splits():
    scan = _scan_fixture()
    timeline = {"motions": scan["motions"]}
    # severe_intervals.json only contains motions that had severe evidence;
    # the separate T-pose timeline supplies complete dataset coverage.
    scan["motions"] = scan["motions"][:1]
    removal = estimate.estimate(scan, peak_depth_m=0.05, min_duration_seconds=0.5)
    plan = estimate.build_preprocess_plan(scan, removal, timeline=timeline)

    first, second = plan["motions"]
    assert first["tpose_keep_intervals_frames"] == [[10, 90]]
    assert first["qualifying_collision_intervals_frames"] == [[40, 50]]
    assert [
        [segment["start_frame"], segment["end_frame"]]
        for segment in first["output_segments"]
    ] == [[10, 40], [50, 90]]
    assert [
        [segment["start_frame"], segment["end_frame"]]
        for segment in second["output_segments"]
    ] == [[5, 95]]
    assert plan["summary"]["self_collision_removed_frames"] == 10
    assert plan["summary"]["output_frames"] == 160


def test_hiphi_packer_emits_independent_samples_from_plan(tmp_path):
    relative = "Action/move/Action-move_0001/motion_actor.npz"
    source = tmp_path / "dataset/motions" / relative
    source.parent.mkdir(parents=True)
    frames = 100
    joint_pos = np.repeat(
        np.arange(frames, dtype=np.float32)[:, None], 29, axis=1
    )
    body_pos = np.zeros((frames, 30, 3), dtype=np.float32)
    body_pos[:, 0, 2] = 0.8
    body_pos[:, 18:20, 2] = 0.02
    body_quat = np.zeros((frames, 30, 4), dtype=np.float32)
    body_quat[..., 0] = 1.0
    np.savez(
        source,
        fps=np.asarray(10.0),
        joint_pos=joint_pos,
        joint_vel=np.zeros_like(joint_pos),
        body_pos_w=body_pos,
        body_quat_w=body_quat,
        body_lin_vel_w=np.zeros_like(body_pos),
        body_ang_vel_w=np.zeros_like(body_pos),
    )
    output = tmp_path / "packed"
    (output / "samples").mkdir(parents=True)
    plan_record = {
        "source": relative,
        "fps": 10.0,
        "frames": frames,
        "tpose_keep_intervals_frames": [[10, 90]],
        "removed_collision_intervals_frames": [[40, 50]],
        "output_segments": [
            {"segment_index": 0, "start_frame": 10, "end_frame": 40, "frames": 30},
            {"segment_index": 1, "start_frame": 50, "end_frame": 90, "frames": 40},
        ],
    }

    records, audit = packer.pack_one((
        7, relative, tmp_path / "dataset", output, 0, 0,
        "unused", plan_record,
    ))

    assert [record["length"] for record in records] == [30, 40]
    assert [record["_source_interval_frames"] for record in records] == [
        [10, 40], [50, 90],
    ]
    assert [record["_data_path"] for record in records] == [
        "samples/00000007_000.pkl", "samples/00000007_001.pkl",
    ]
    first = joblib.load(output / records[0]["_data_path"])
    second = joblib.load(output / records[1]["_data_path"])
    assert first["motion"]["motion_len"] == 30
    assert second["motion"]["motion_len"] == 40
    np.testing.assert_array_equal(first["motion"]["dof"][:, 0], np.arange(10, 40))
    np.testing.assert_array_equal(second["motion"]["dof"][:, 0], np.arange(50, 90))
    assert audit["planned_segments"] == 2
    assert audit["tpose_keep_intervals_frames"] == [[10, 90]]
    assert audit["removed_collision_intervals_frames"] == [[40, 50]]
    assert not audit["skipped_segments"]


def test_plan_loader_rejects_overlapping_output_segments(tmp_path):
    path = tmp_path / "bad_plan.json"
    path.write_text(json.dumps({
        "schema_version": 1,
        "motions": [{
            "source": "bad.npz",
            "frames": 20,
            "fps": 50.0,
            "output_segments": [
                {"segment_index": 0, "start_frame": 0, "end_frame": 10, "frames": 10},
                {"segment_index": 1, "start_frame": 9, "end_frame": 20, "frames": 11},
            ],
        }],
    }))

    try:
        packer.load_preprocess_plan(path)
    except ValueError as exc:
        assert "Invalid output segment" in str(exc)
    else:
        raise AssertionError("overlapping segments must be rejected")


def test_bones_target_is_final_train_record_fraction():
    target = packer.bones_random_target_count(
        base_train_count=1000, ratio=0.15, available_count=10000
    )
    assert target == 176
    assert abs(target / (1000 + target) - 0.15) < 0.001
    assert packer.bones_motion_label(
        "Neutral_walk_forward_002__A057_M"
    ) == "neutral walk forward"


def test_augmented_bones_recovery_keeps_getup_metadata(tmp_path):
    root = tmp_path / "motion_lib_filtered"
    source = root / "aug_fall_recovery/recovery.pkl"
    source.parent.mkdir(parents=True)
    frames = 80
    entry = {
        "root_trans_offset": np.zeros((frames, 3), dtype=np.float32),
        "root_rot": np.tile([0, 0, 0, 1], (frames, 1)).astype(np.float32),
        "dof": np.zeros((frames, 29), dtype=np.float32),
        "dof_order": "mujoco",
        "dof_names": list(packer.G1_DOF_NAMES),
        "contact_mask": np.ones((frames, 2), dtype=np.float32),
        "sliding_mask": np.zeros((frames, 2), dtype=np.float32),
        "fps": 50,
        "scene": {},
    }
    joblib.dump({"stand_up_lying_R_001__A001_aug_001": entry}, source)
    output = tmp_path / "packed"
    (output / "samples").mkdir(parents=True)

    records, audit = packer.pack_bones_one((
        0, source, root, output, "aug_fall_recovery", 0, 0,
    ))

    assert audit["packed"] == 1
    assert records[0]["getup"] is True
    assert records[0]["_recovery_boost"] is True
    assert records[0]["_source_dataset"] == "bones-seed"
    stored = joblib.load(output / records[0]["_data_path"])
    assert stored["getup"] is True
    assert stored["frame_ann"] == [
        (0.0, frames / 50, ["get up from lying"], ["fall"])
    ]


def test_reuse_existing_hiphi_rebuilds_manifest(tmp_path):
    relative = "Action/move/Action-move_0001/motion_actor.npz"
    plan = {
        relative: {
            "source": relative,
            "fps": 50.0,
            "frames": 100,
            "tpose_keep_intervals_frames": [[10, 90]],
            "removed_collision_intervals_frames": [[40, 50]],
            "output_segments": [
                {"segment_index": 0, "start_frame": 10, "end_frame": 40, "frames": 30},
                {"segment_index": 1, "start_frame": 50, "end_frame": 90, "frames": 40},
            ],
        }
    }
    samples = tmp_path / "samples"
    samples.mkdir()
    for name in ("00000000_000.pkl", "00000000_001.pkl"):
        (samples / name).touch()

    records, audits = packer.reuse_hiphi_samples(
        [relative], plan, tmp_path, min_frames=0
    )

    assert [record["length"] for record in records] == [30, 40]
    assert [record["_source_interval_frames"] for record in records] == [
        [10, 40], [50, 90],
    ]
    assert audits[0]["planned_segments"] == 2
