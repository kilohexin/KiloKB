"""Portable reader for the Town01 runner's immutable attempt artifacts."""

import hashlib
import json
import math
import os
from pathlib import Path
import re
from statistics import median
import tempfile

import numpy as np
import pyarrow.parquet as pq


# Metric and alignment rules are extracted from the CARLA MVP's metrics.py,
# verify_run.py and compare_repeats.py (runner commit eaa78fd).
METRICS = ("collision_count", "minimum_center_distance_m", "longitudinal_jerk_abs_p95_m_s3")
INPUTS = ("simulator", "scenario_runner", "map", "scenario", "clock", "seed",
          "random_sources", "weather_sha256", "metrics_revision", "scenario_timeout_seconds")
COLLISIONS = {"COLLISION_STATIC", "COLLISION_VEHICLE", "COLLISION_PEDESTRIAN"}
REQUIRED = {"frames.parquet", "events.jsonl", "criteria.json", "metrics.json", "replay.json", "recording.log"}
KNOWLEDGE_VERSION = "carla-0.9.15+sr-0.9.15+metrics-mvp-1"


def input_digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def checksum(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def read_json(path):
    return json.loads(path.read_bytes())


def write_atomic(path, data):
    staging = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as temporary:
            staging = Path(temporary.name)
            temporary.write(data)
            temporary.flush()
            os.fsync(temporary.fileno())
        staging.replace(path)
    finally:
        if staging is not None:
            staging.unlink(missing_ok=True)


def measure(frames, collisions, dt):
    if len(frames) < 2:
        raise ValueError("At least two frames are required")
    for before, after in zip(frames, frames[1:]):
        elapsed = after["elapsed_seconds"] - before["elapsed_seconds"]
        if after["frame"] != before["frame"] + 1 or not math.isclose(elapsed, dt, abs_tol=1e-5):
            raise ValueError("Missing frame or divergent fixed timestep")
    distances = np.array([math.dist([row[f"ego_{axis}"] for axis in "xyz"],
                                    [row[f"lead_{axis}"] for axis in "xyz"]) for row in frames])
    accelerations = np.array([row["ego_longitudinal_acceleration"] for row in frames])
    if not np.isfinite(distances).all() or not np.isfinite(accelerations).all():
        raise ValueError("Nonfinite raw telemetry")
    minimum = int(distances.argmin())
    return {
        "collision_count": collisions,
        "minimum_center_distance_m": float(distances[minimum]),
        "minimum_distance_frame": frames[minimum]["frame"],
        "longitudinal_jerk_abs_p95_m_s3": float(np.quantile(np.abs(np.diff(accelerations) / dt), .95, method="linear")),
        "frame_count": len(frames),
        "duration_seconds": frames[-1]["elapsed_seconds"] - frames[0]["elapsed_seconds"],
    }


def load_replay(directory, manifest):
    replay = read_json(directory / "replay.json")
    rerun, recorder = (replay[key] for key in ("scenario_rerun_command", "recorded_replay_command"))
    for command, script in ((rerun, "run_follow.py"), (recorder, "replay_recording.py")):
        if (not isinstance(command, list) or len(command) < 4
                or not all(isinstance(arg, str) and arg for arg in command)
                or command[1].replace("\\", "/").split("/")[-1] != script
                or len(command[2:]) % 2):
            raise ValueError("Invalid replay command")
    flags = dict(zip(rerun[2::2], rerun[3::2]))
    record_flags = dict(zip(recorder[2::2], recorder[3::2]))
    role = manifest["comparison_role"]
    suffix = f"/{manifest['run_id']}/{manifest['attempt_id']}/recording.log"
    if (flags.get("--role") != role or flags.get("--seed") != str(manifest["seed"])
            or flags.get("--config", "").replace("\\", "/").split("/")[-1] != f"{role}.json"
            or not flags.get("--package-root")
            or not record_flags.get("--recording", "").replace("\\", "/").endswith(suffix)):
        raise ValueError("Replay command does not locate the selected attempt")
    return {"rerun": rerun, "recording": recorder}


def load_run(root, identity, role):
    run_id, attempt_id = (identity[key] for key in ("run_id", "attempt_id"))
    if not re.fullmatch(r"[0-9a-f]{64}", run_id) or not re.fullmatch(r"\d{8}T\d{6}Z-[0-9a-f]{8}", attempt_id):
        raise ValueError("Invalid attempt identity")
    directory = (root / run_id / attempt_id).resolve()
    if not directory.is_relative_to(root):
        raise ValueError("Attempt leaves run root")
    manifest_path = directory / "manifest.json"
    if not manifest_path.resolve().is_relative_to(directory):
        raise ValueError("Manifest leaves attempt directory")
    manifest = read_json(manifest_path)
    if (manifest["status"], manifest["run_id"], manifest["attempt_id"], manifest["comparison_role"]) != (
        "complete", run_id, attempt_id, role,
    ):
        raise ValueError("Attempt manifest does not match selected identity or is incomplete")
    artifacts = {}
    for entry in manifest["artifacts"]:
        name = entry["path"]
        path = (directory / name).resolve()
        if (not path.is_relative_to(directory) or path.relative_to(directory).as_posix() != name
                or name in artifacts or not path.is_file() or path.stat().st_size != entry["bytes"]
                or checksum(path) != entry["sha256"]):
            raise ValueError(f"Artifact verification failed: {attempt_id}/{name}")
        artifacts[name] = entry["sha256"]
    if not REQUIRED <= artifacts.keys():
        raise ValueError("Required run artifacts are missing from the manifest")
    frames = pq.read_table(directory / "frames.parquet").to_pylist()
    events = [json.loads(line) for line in (directory / "events.jsonl").read_text(encoding="utf-8").splitlines()]
    collision_frames = [row["frame"] for row in events if row["type"] in COLLISIONS]
    criteria = read_json(directory / "criteria.json")
    collision_criteria = [row["actual_value"] for row in criteria["criteria"] if row["name"] == "CollisionTest"]
    if (not frames or len(collision_criteria) != 1 or len(collision_frames) != collision_criteria[0]
            or any(type(frame) is not int or not frames[0]["frame"] <= frame <= frames[-1]["frame"]
                   for frame in collision_frames)):
        raise ValueError("Collision events do not reconcile with official criteria and frames")
    full = measure(frames, len(collision_frames), manifest["clock"]["fixed_delta_seconds"])
    saved = read_json(directory / "metrics.json")
    if (any(not math.isclose(value, saved[key], rel_tol=1e-9, abs_tol=1e-9) for key, value in full.items())
            or criteria["timeout"] is not saved["scenario_timeout"]):
        raise ValueError("Stored run metrics diverge from raw telemetry")
    return dict(manifest=manifest, frames=frames, collisions=collision_frames, full=full, criteria=criteria,
                artifacts=artifacts, manifest_sha256=checksum(manifest_path), replay=load_replay(directory, manifest))


def summarize(run, samples, dt):
    manifest = run["manifest"]
    frames = run["frames"][:samples]
    start, end = frames[0]["frame"], frames[-1]["frame"]
    collision_count = sum(start <= frame <= end for frame in run["collisions"])
    metrics = measure(frames, collision_count, dt)
    scope = f"run://{manifest['run_id']}/{manifest['attempt_id']}"
    sources = {name: {"uri": f"{scope}/{name}", "sha256": run["artifacts"][name]} for name in sorted(REQUIRED)}
    sources["frames.parquet"]["uri"] += f"#frames={start}-{end}"
    sources["manifest.json"] = {"uri": f"{scope}/manifest.json", "sha256": run["manifest_sha256"]}
    return dict(run_id=manifest["run_id"], attempt_id=manifest["attempt_id"],
                source_commit=manifest["agent"]["source_commit"], sources=sources, window_frame_range=[start, end],
                full_run_frames=run["full"]["frame_count"], full_run_duration_seconds=run["full"]["duration_seconds"],
                scenario_timeout=run["criteria"]["timeout"], scenario_tree_status=run["criteria"]["scenario_tree_status"],
                window_metrics={key: metrics[key] for key in (*METRICS, "minimum_distance_frame")}, replay=run["replay"])


def compare(root: Path, selection: dict):
    roles = ("baseline", "candidate")
    source = selection["attempts"]
    if len(source["baseline"]) != len(source["candidate"]) or len(source["baseline"]) < 2:
        raise ValueError("Provide at least two attempts per role in paired order")
    identities = [(row["run_id"], row["attempt_id"]) for role in roles for row in source[role]]
    comparison_id = input_digest(identities)
    if len(identities) != len(set(identities)) or selection["comparison_id"] != comparison_id:
        raise ValueError("Duplicate attempt or mismatched comparison identity")
    runs = {role: [load_run(root, row, role) for row in source[role]] for role in roles}
    records = runs["baseline"] + runs["candidate"]
    first = records[0]["manifest"]
    clock = first["clock"]
    version = (f"carla-{first['simulator']['release']}+sr-{first['scenario_runner']['release'].removeprefix('v')}"
               f"+metrics-{first['metrics_revision']}")
    if (version != KNOWLEDGE_VERSION or first["map"]["name"] != "Town01"
            or first["scenario"]["id"] != "FollowLeadingVehicle_1"
            or clock["synchronous"] is not True or clock["fixed_delta_seconds"] != .05):
        raise ValueError("Attempt version or scenario has no matching Town01 contract")
    for record in records:
        current = record["manifest"]
        if any(current[key] != first[key] for key in INPUTS):
            raise ValueError("Simulation inputs differ between attempts")
        if any(current["agent"][key] != first["agent"][key] for key in ("source_sha256", "source_files", "state_access")):
            raise ValueError("Agent source differs between attempts")
    configuration = {role: runs[role][0]["manifest"]["agent"]["config"] for role in roles}
    for role in roles:
        if any(row["manifest"]["agent"]["config"] != configuration[role] for row in runs[role]):
            raise ValueError(f"{role} configuration differs between attempts")
    base, head = (configuration[role] for role in roles)
    if (base.keys() != head.keys() or {key for key in base if base[key] != head[key]} != {"target_gap_m"}
            or not all(4 <= config["target_gap_m"] <= 18 for config in configuration.values())):
        raise ValueError("Expected only the valid target gap setting to differ")
    samples = min(len(row["frames"]) for row in records)
    dt = clock["fixed_delta_seconds"]
    attempts = {role: [summarize(row, samples, dt) for row in runs[role]] for role in roles}
    metrics = {}
    for metric in METRICS:
        values = {role: [run["window_metrics"][metric] for run in attempts[role]] for role in roles}
        metrics[metric] = {role: {"minimum": min(group), "median": median(group), "maximum": max(group)}
                           for role, group in values.items()}
        metrics[metric]["paired_candidate_minus_baseline"] = [
            after - before for before, after in zip(values["baseline"], values["candidate"])
        ]
    return dict(comparison_id=comparison_id, comparable=True, knowledge_version=version, map=first["map"]["name"],
                scenario=first["scenario"]["id"], seed=first["seed"], configuration=configuration,
                attempts_per_role=len(runs["baseline"]), attempts=attempts, metrics=metrics,
                window=dict(start_seconds=0, end_seconds=round((samples - 1) * dt, 9), endpoint="inclusive",
                            frames_per_attempt=samples, jerk_samples_per_attempt=samples - 1, step_seconds=dt))
