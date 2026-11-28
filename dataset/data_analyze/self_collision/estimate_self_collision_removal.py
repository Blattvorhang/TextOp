#!/usr/bin/env python3
"""Estimate removals and build a packing plan from a completed collision scan."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path


DEFAULT_INPUT = (
    Path(__file__).resolve().parents[1]
    / "analysis_output/hiphi_self_collision_after_tpose/severe_intervals.json"
)


def estimate(scan: dict, peak_depth_m: float, min_duration_seconds: float) -> dict:
    config = scan["config"]
    if config["stride"] != 1:
        raise ValueError("Removal estimates require a stride-1, every-frame scan")
    if peak_depth_m < config["severe_depth_m"]:
        raise ValueError("Peak threshold cannot be below the scan's per-frame depth threshold")

    candidates = []
    for motion in scan["motions"]:
        fps = motion["fps"]
        intervals = [
            interval for interval in motion["severe_intervals"]
            if interval["max_penetration_m"] >= peak_depth_m
            and (interval["end_frame"] - interval["start_frame"]) / fps >= min_duration_seconds
        ]
        if not intervals:
            continue
        intervals.sort(key=lambda item: (-item["max_penetration_m"], item["start_frame"]))
        candidates.append({
            "source": motion["source"],
            "source_stat": motion["source_stat"],
            "collision_method": motion.get("collision_method", "independent"),
            "evidence_source": motion.get("evidence_source", motion["source"]),
            "is_mirror": "__mirror" in Path(motion["source"]).parent.name,
            "fps": fps,
            "frames": motion["frames"],
            "kept_frames": motion.get("kept_frames", motion["frames"]),
            "keep_intervals_frames": motion.get("keep_intervals_frames", [[0, motion["frames"]]]),
            "duration_seconds": motion.get("kept_frames", motion["frames"]) / fps,
            "qualifying_interval_frames": sum(
                item["end_frame"] - item["start_frame"] for item in intervals
            ),
            "peak_penetration_m": intervals[0]["max_penetration_m"],
            "qualifying_intervals": intervals,
        })
    candidates.sort(key=lambda item: (
        -item["peak_penetration_m"], -item["qualifying_interval_frames"], item["source"]
    ))

    total = scan["summary"]
    removed_frames = sum(item["kept_frames"] for item in candidates)
    removed_seconds = sum(item["duration_seconds"] for item in candidates)
    return {
        "schema_version": 1,
        "selection": {
            "per_frame_penetration_m": config["severe_depth_m"],
            "scan_mirror_policy": config.get("mirror_policy", "independent"),
            "tpose_json_sha256": config.get("tpose_json_sha256"),
            "minimum_interval_peak_penetration_m": peak_depth_m,
            "minimum_interval_duration_seconds": min_duration_seconds,
            "removal_unit": "entire motion if any interval qualifies",
            "actual_source_data_removed": False,
        },
        "summary": {
            "total_motions": total["valid_files"],
            "candidate_motions": len(candidates),
            "candidate_motion_fraction": len(candidates) / total["valid_files"],
            "remaining_motions": total["valid_files"] - len(candidates),
            "candidate_original_motions": sum(not item["is_mirror"] for item in candidates),
            "candidate_mirror_motions": sum(item["is_mirror"] for item in candidates),
            "candidate_motions_with_inherited_collision": sum(
                item["collision_method"] == "mirror_inherited" for item in candidates
            ),
            "qualifying_intervals": sum(len(item["qualifying_intervals"]) for item in candidates),
            "qualifying_interval_frames": sum(item["qualifying_interval_frames"] for item in candidates),
            "total_frames": total["frames"],
            "tpose_removed_frames": total.get("removed_tpose_frames", 0),
            "post_tpose_frames": total.get("kept_frames", total["frames"]),
            "candidate_full_motion_frames": removed_frames,
            "candidate_frame_fraction": removed_frames / total.get("kept_frames", total["frames"]),
            "remaining_frames": total.get("kept_frames", total["frames"]) - removed_frames,
            "total_duration_hours": total["duration_seconds"] / 3600,
            "post_tpose_duration_hours": total.get("kept_seconds", total["duration_seconds"]) / 3600,
            "candidate_full_motion_hours": removed_seconds / 3600,
            "candidate_duration_fraction": removed_seconds / total.get("kept_seconds", total["duration_seconds"]),
            "remaining_duration_hours": (total.get("kept_seconds", total["duration_seconds"]) - removed_seconds) / 3600,
            "candidate_source_bytes": sum(item["source_stat"]["size_bytes"] for item in candidates),
        },
        "candidates": candidates,
    }


def _merge_intervals(intervals: list[list[int]], frames: int) -> list[list[int]]:
    normalized = sorted(
        [max(0, int(start)), min(frames, int(end))]
        for start, end in intervals
        if int(end) > int(start)
    )
    merged: list[list[int]] = []
    for start, end in normalized:
        if start >= end:
            continue
        if merged and start <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], end)
        else:
            merged.append([start, end])
    return merged


def _subtract_intervals(
    keep_intervals: list[list[int]],
    remove_intervals: list[list[int]],
) -> list[list[int]]:
    result: list[list[int]] = []
    for keep_start, keep_end in keep_intervals:
        cursor = keep_start
        for remove_start, remove_end in remove_intervals:
            if remove_end <= cursor:
                continue
            if remove_start >= keep_end:
                break
            if remove_start > cursor:
                result.append([cursor, min(remove_start, keep_end)])
            cursor = max(cursor, remove_end)
            if cursor >= keep_end:
                break
        if cursor < keep_end:
            result.append([cursor, keep_end])
    return result


def build_preprocess_plan(
    scan: dict,
    removal: dict,
    collision_padding_seconds: float = 0.0,
    timeline: dict | None = None,
) -> dict:
    """Build a detection-free packing plan from completed scan results."""
    candidates = {item["source"]: item for item in removal["candidates"]}
    timeline_motions = (timeline or scan)["motions"]
    timeline_sources = [item["source"] for item in timeline_motions]
    if len(timeline_sources) != len(set(timeline_sources)):
        raise ValueError("T-pose timeline contains duplicate sources")
    missing_candidates = sorted(candidates.keys() - set(timeline_sources))
    if missing_candidates:
        raise ValueError(
            f"T-pose timeline is missing {len(missing_candidates)} collision candidates"
        )
    records = []
    tpose_kept_frames = 0
    output_frames = 0
    collision_removed_frames = 0
    split_motions = 0
    fully_removed_motions = 0

    for motion in timeline_motions:
        source = motion["source"]
        frames = int(motion["frames"])
        fps = float(motion["fps"])
        keep = _merge_intervals(
            motion.get("keep_intervals_frames", [[0, frames]]), frames
        )
        candidate = candidates.get(source)
        if candidate is not None and (
            int(candidate["frames"]) != frames
            or not math.isclose(float(candidate["fps"]), fps, rel_tol=0.0, abs_tol=1e-9)
        ):
            raise ValueError(f"Collision and T-pose timelines differ for {source}")
        qualifying = [] if candidate is None else [
            [int(item["start_frame"]), int(item["end_frame"])]
            for item in candidate["qualifying_intervals"]
        ]
        padding_frames = int(math.ceil(collision_padding_seconds * fps))
        collision_remove = _merge_intervals([
            [start - padding_frames, end + padding_frames]
            for start, end in qualifying
        ], frames)
        output_intervals = _subtract_intervals(keep, collision_remove)
        segments = [
            {
                "segment_index": index,
                "start_frame": start,
                "end_frame": end,
                "frames": end - start,
            }
            for index, (start, end) in enumerate(output_intervals)
        ]
        kept = sum(end - start for start, end in keep)
        emitted = sum(item["frames"] for item in segments)
        tpose_kept_frames += kept
        output_frames += emitted
        collision_removed_frames += kept - emitted
        split_motions += bool(qualifying)
        fully_removed_motions += not segments
        records.append({
            "source": source,
            "source_stat": motion.get("source_stat"),
            "fps": fps,
            "frames": frames,
            "tpose_keep_intervals_frames": keep,
            "qualifying_collision_intervals_frames": qualifying,
            "removed_collision_intervals_frames": collision_remove,
            "output_segments": segments,
        })

    return {
        "schema_version": 1,
        "interval_semantics": "zero-based half-open [start_frame, end_frame)",
        "selection": {
            **removal["selection"],
            "removal_unit": "qualifying severe intervals",
            "packing_policy": "split at qualifying severe self-collision intervals",
            "collision_padding_seconds": collision_padding_seconds,
            "output_unit": "each output segment is an independent motion",
        },
        "summary": {
            "source_motions": len(records),
            "motions_split_for_self_collision": split_motions,
            "fully_removed_motions": fully_removed_motions,
            "output_segments": sum(len(item["output_segments"]) for item in records),
            "source_frames": sum(item["frames"] for item in records),
            "tpose_kept_frames": tpose_kept_frames,
            "self_collision_removed_frames": collision_removed_frames,
            "output_frames": output_frames,
        },
        "motions": records,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--plan-output", type=Path,
                        help="Output preprocessing plan (default: preprocess_plan.json beside input)")
    parser.add_argument("--tpose-json", type=Path,
                        help="Full T-pose timeline JSON (default: path recorded by collision scan)")
    parser.add_argument("--no-plan", action="store_true",
                        help="Do not generate the preprocessing plan")
    parser.add_argument("--peak-depth-m", type=float, default=0.05)
    parser.add_argument("--min-duration-s", type=float, default=0.5)
    parser.add_argument("--collision-padding-s", type=float, default=0.0,
                        help="Padding applied around qualifying intervals in the generated plan")
    args = parser.parse_args()
    if not (math.isfinite(args.peak_depth_m) and args.peak_depth_m > 0
            and math.isfinite(args.min_duration_s) and args.min_duration_s > 0
            and math.isfinite(args.collision_padding_s) and args.collision_padding_s >= 0):
        parser.error("Thresholds must be positive and padding must be non-negative")
    input_bytes = args.input.read_bytes()
    scan = json.loads(input_bytes)
    result = estimate(scan, args.peak_depth_m, args.min_duration_s)
    result["source_scan"] = str(args.input.resolve())
    output = args.output or args.input.with_name("removal_estimate.json")
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as stream:
        json.dump(result, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")
    temporary.replace(output)
    if not args.no_plan:
        tpose_path = args.tpose_json
        if tpose_path is None and scan.get("config", {}).get("tpose_json"):
            tpose_path = Path(scan["config"]["tpose_json"])
        if tpose_path is None or not tpose_path.is_file():
            raise FileNotFoundError(
                "A full T-pose removal_intervals.json is required to generate "
                "a complete plan; pass --tpose-json"
            )
        tpose_bytes = tpose_path.read_bytes()
        expected_tpose_hash = scan.get("config", {}).get("tpose_json_sha256")
        actual_tpose_hash = hashlib.sha256(tpose_bytes).hexdigest()
        if expected_tpose_hash and actual_tpose_hash != expected_tpose_hash:
            raise ValueError(
                "T-pose JSON differs from the file used by the collision scan"
            )
        timeline = json.loads(tpose_bytes)
        plan = build_preprocess_plan(
            scan, result, args.collision_padding_s, timeline=timeline
        )
        plan["source_scan"] = str(args.input.resolve())
        plan["source_scan_sha256"] = hashlib.sha256(input_bytes).hexdigest()
        plan["source_tpose_json"] = str(tpose_path.resolve())
        plan["source_tpose_json_sha256"] = actual_tpose_hash
        plan["source_removal_estimate"] = str(output.resolve())
        plan_output = args.plan_output or args.input.with_name("preprocess_plan.json")
        plan_output.parent.mkdir(parents=True, exist_ok=True)
        plan_temporary = plan_output.with_suffix(plan_output.suffix + ".tmp")
        with plan_temporary.open("w", encoding="utf-8") as stream:
            json.dump(plan, stream, ensure_ascii=False, indent=2, allow_nan=False)
            stream.write("\n")
        plan_temporary.replace(plan_output)
        print(f"Preprocessing plan: {plan_output}")
    print(json.dumps(result["summary"], ensure_ascii=False, indent=2))
    print(f"Candidate list: {output}")


if __name__ == "__main__":
    main()
