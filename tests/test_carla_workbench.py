import hashlib
import json
from pathlib import Path

import pytest

pytest.importorskip("langgraph")
pa = pytest.importorskip("pyarrow")
pq = pytest.importorskip("pyarrow.parquet")

from examples.carla_workbench.evidence import QUERIES
from examples.carla_workbench.telemetry import input_digest
from examples.carla_workbench.workflow import audit_report, execute
from kilokb.snapshots import capture_manifest, digest, serialized


def write_json(path, value):
    path.write_text(json.dumps(value), encoding="utf-8")


def write_run(root, role, attempt, gap, distance, accelerations):
    run_id = hashlib.sha256(role.encode()).hexdigest()
    attempt_id = f"20261129T05170{attempt}Z-12345678"
    directory = root / run_id / attempt_id
    directory.mkdir(parents=True)
    rows = [
        dict(frame=100 + i, elapsed_seconds=i * .05, ego_x=0., ego_y=0., ego_z=0., lead_x=distance,
             lead_y=0., lead_z=0., ego_longitudinal_acceleration=acc)
        for i, acc in enumerate(accelerations)
    ]
    pq.write_table(pa.Table.from_pylist(rows), directory / "frames.parquet")
    (directory / "events.jsonl").write_bytes(b"")
    (directory / "recording.log").write_bytes(b"test recorder artifact")
    write_json(directory / "criteria.json", dict(timeout=False, scenario_tree_status="SUCCESS",
                                               criteria=[dict(name="CollisionTest", actual_value=0)]))
    write_json(directory / "metrics.json", dict(collision_count=0, minimum_center_distance_m=distance,
                                               longitudinal_jerk_abs_p95_m_s3=abs(accelerations[1]) / .05,
                                               frame_count=len(rows), minimum_distance_frame=100,
                                               scenario_timeout=False, duration_seconds=(len(rows) - 1) * .05))
    write_json(directory / "replay.json", dict(
        scenario_rerun_command=["python", "run_follow.py", "--package-root", "package", "--config",
                                f"{role}.json", "--role", role, "--seed", "17", "--host", "127.0.0.1", "--port", "2000"],
        recorded_replay_command=["python", "replay_recording.py", "--recording", str(directory / "recording.log"),
                                 "--host", "127.0.0.1", "--port", "2000"],
    ))
    files = [dict(path=p.name, bytes=p.stat().st_size, sha256=hashlib.sha256(p.read_bytes()).hexdigest())
             for p in directory.iterdir()]
    write_json(directory / "manifest.json", dict(
        status="complete", run_id=run_id, attempt_id=attempt_id, comparison_role=role,
        simulator={"release": "0.9.15"}, scenario_runner={"release": "v0.9.15"}, map={"name": "Town01"},
        scenario={"id": "FollowLeadingVehicle_1"}, clock={"fixed_delta_seconds": .05, "synchronous": True}, seed=17,
        random_sources={}, weather_sha256="fixed", metrics_revision="mvp-1", scenario_timeout_seconds=60,
        agent=dict(config={"target_gap_m": gap}, source_sha256="same", source_files={}, state_access="actor truth",
                   source_commit="b" * 40), artifacts=files,
    ))
    return dict(run_id=run_id, attempt_id=attempt_id), directory


@pytest.fixture
def case(tmp_path):
    runs = tmp_path / "runs"
    baseline = [write_run(runs, "baseline", i, 15, 15.4, [0., 1., 2.]) for i in range(2)]
    candidate = [write_run(runs, "candidate", i, 8, 8., [0., 2., 4.]) for i in range(2)]
    attempts = {"baseline": [row for row, _ in baseline], "candidate": [row for row, _ in candidate]}
    ordered = [tuple(row.values()) for group in attempts.values() for row in group]
    selection = tmp_path / "selection.json"
    write_json(selection, dict(attempts=attempts, comparison_id=input_digest(ordered)))
    documents = []
    replies = {}
    for key, spec in QUERIES.items():
        path, anchor = spec["path"], spec["anchor"]
        text = f"{anchor} {input_digest(ordered)}"
        local = Path(path).name
        raw = f"# Source\n{text}\n".encode()
        (tmp_path / local).write_bytes(raw)
        documents.append(dict(path=path, snapshot=local, commit="c" * 40, sha256=hashlib.sha256(raw).hexdigest()))
        replies[spec["query"]] = dict(
            status="complete", resolved_versions=["v1"], trace_id=f"trace-{key}",
            groups=[dict(release="v1", hits=[dict(chunk_id=key, path=path, raw_text=text, source_commit="c" * 40,
                        start_line=2, end_line=2, source_url=f"https://github.com/kilohexin/KiloKB/blob/{'c' * 40}/{path}#L2-L2")])],
        )
    manifest = tmp_path / "manifest.json"
    write_json(manifest, dict(repo="kilohexin/KiloKB", kb_id="carla_mvp", default_release="v1",
                             aliases={"carla-0.9.15+sr-0.9.15+metrics-mvp-1": "v1"}, releases={"v1": documents}))
    generation = digest(serialized(capture_manifest(manifest)))
    for reply in replies.values():
        reply["generation_id"] = generation
    args = dict(runs=runs, selection=selection, manifest=manifest, generation=generation,
                endpoint="http://localhost:8766", workspace=tmp_path / "work")
    return args, replies, baseline[0][1]


def test_durable_resume_keeps_evidence_and_publishes_once(case):
    args, replies, _ = case
    calls = []

    def search(endpoint, body):
        assert body["generation_id"] == args["generation"]
        assert body["versions"] == ["v1"] and body["profile"] == "hybrid_rrf"
        calls.append(body["query"])
        return replies[body["query"]]

    paused = execute(**args, search=search, pause_after_evidence=True)
    assert paused["status"] == "paused"
    assert not list(args["workspace"].glob("*/report.json"))
    result = execute(**args, search=search, resume=True)
    assert result["status"] == "pass"
    report = json.loads(Path(result["json"]).read_bytes())
    assert len(report["rubric"]) == 5 and all(check["pass"] for check in report["rubric"])
    assert [claim["direction"] for claim in report["claims"]] == ["unchanged", "decreased", "increased"]
    assert any(ref["uri"].endswith("frames.parquet#frames=100-102") for ref in report["evidence"].values())
    modified = Path(result["json"]).stat().st_mtime_ns
    assert execute(**args, search=search, resume=True) == result
    assert Path(result["json"]).stat().st_mtime_ns == modified
    assert len(calls) == 3


@pytest.mark.parametrize("failure", ["missing", "wrong_generation", "changed_quote", "missing_trace"])
def test_invalid_retrieval_needs_review(case, failure):
    args, replies, _ = case
    query = QUERIES["metrics"]["query"]
    if failure == "missing":
        replies[query]["groups"][0]["hits"] = []
    elif failure == "wrong_generation":
        replies[query]["generation_id"] = "f" * 64
    elif failure == "changed_quote":
        replies[query]["groups"][0]["hits"][0]["raw_text"] += " unverifiable"
    else:
        replies[query]["trace_id"] = ""
    result = execute(**args, search=lambda _, body: replies[body["query"]])
    report = json.loads(Path(result["json"]).read_bytes())
    assert report["status"] == "needs_review"
    assert not report["rubric"][2]["pass"]
    assert any(gap["id"] == "metrics" and gap["follow_up"] for gap in report["gaps"])


def test_artifact_changed_after_checkpoint_is_detected(case):
    args, replies, run = case
    search = lambda _, body: replies[body["query"]]
    execute(**args, search=search, pause_after_evidence=True)
    (run / "frames.parquet").write_bytes(b"changed")
    result = execute(**args, search=search, resume=True)
    report = json.loads(Path(result["json"]).read_bytes())
    assert report["status"] == "needs_review"
    assert not report["rubric"][1]["pass"]


@pytest.mark.parametrize("tamper", ["metric", "hypothesis"])
def test_offline_audit_rejects_altered_claim(case, tamper):
    args, replies, _ = case
    result = execute(**args, search=lambda _, body: replies[body["query"]])
    path = Path(result["json"])
    assert audit_report(args["runs"], args["manifest"], path)["verified"]
    report = json.loads(path.read_bytes())
    if tamper == "metric":
        report["claims"][2]["paired_deltas"][0] = 0
    else:
        report["hypotheses"][0]["statement"] = "该配置保证无碰撞。"
    write_json(path, report)
    with pytest.raises(ValueError, match="rubric"):
        audit_report(args["runs"], args["manifest"], path)
