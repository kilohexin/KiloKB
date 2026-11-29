"""Run or resume the Town01 diagnosis workflow with a local SQLite checkpoint."""

from contextlib import closing
import json
from pathlib import Path
import re
import sqlite3
from time import perf_counter
from typing import TypedDict

from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph
from langsmith import tracing_context

from .evidence import collect, documents_from, KB_ID, post_search, RELEASE
from .report import draft_diagnosis, grade, render_markdown
from .telemetry import checksum, compare, input_digest, read_json, write_atomic


class State(TypedDict, total=False):
    job_id: str
    steps: list[dict]
    comparison: dict | None
    input_error: str | None
    matches: dict
    retrieval_gaps: list[dict]
    retrieval_trace: list[dict]
    draft: dict
    report: dict


EXPECTED_ERRORS = (OSError, ValueError, TypeError, KeyError, IndexError, OverflowError)
EMPTY_DRAFT = {"claims": [], "hypotheses": [], "evidence": {}, "gaps": []}


def gap(identifier, reason, follow_up):
    return {"id": identifier, "reason": reason, "follow_up": follow_up}


def compile_workflow(checkpointer, runs, selection, manifest, generation, endpoint, search, pause):
    def validate_and_compare(state):
        try:
            return {"comparison": compare(runs, selection), "input_error": None}
        except EXPECTED_ERRORS as exc:
            return {"comparison": None, "input_error": str(exc)}

    def collect_evidence(state):
        if state["comparison"] is None:
            return {"matches": {}, "retrieval_gaps": [], "retrieval_trace": []}
        try:
            matches, gaps, trace = collect(manifest, endpoint, generation, state["comparison"]["comparison_id"], search)
        except EXPECTED_ERRORS as exc:
            matches, trace = {}, []
            gaps = [gap("knowledge_manifest", str(exc), "恢复固定提交的语料快照后，重新生成索引清单。")]
        return {"matches": matches, "retrieval_gaps": gaps, "retrieval_trace": trace}

    def diagnose(state):
        if state["comparison"] is None:
            return {"draft": {**EMPTY_DRAFT, "gaps": [
                gap("run_inputs", state["input_error"], "恢复所选 attempt 的原始产物及匹配的版本后重新执行。"),
            ]}}
        return {"draft": draft_diagnosis(state["comparison"], state["matches"], state["retrieval_gaps"])}

    def verify_report(state):
        initial, draft, matches = (state[key] for key in ("comparison", "draft", "matches"))
        fresh = None
        verification_gaps = []
        if initial is not None:
            try:
                fresh = compare(runs, selection)
                if fresh != initial:
                    raise ValueError("Run artifacts diverged from the first checkpoint")
            except EXPECTED_ERRORS as exc:
                verification_gaps.append(gap("raw_run_data", str(exc), "按原始 manifest 恢复产物并核对 SHA-256。"))
        try:
            docs = documents_from(manifest, generation)
        except EXPECTED_ERRORS:
            docs = {}
        rubric = grade(draft, initial, fresh, matches, docs, generation, state["retrieval_gaps"])
        score = sum(check["pass"] for check in rubric)
        usable = rubric[1]["pass"] and rubric[3]["pass"]
        if usable and not rubric[2]["pass"] and not state["retrieval_gaps"]:
            verification_gaps.append(gap("citations", "原文引用复查未通过。", "重新核对检索代次、原文哈希和引用行号。"))
        report = {
            **(draft if usable else EMPTY_DRAFT), "schema_version": 1, "job_id": state["job_id"],
            "kb_id": KB_ID, "release": RELEASE, "generation_id": generation,
            "comparison": fresh if usable else None, "rubric": rubric, "score": score,
            "status": "pass" if score == len(rubric) else "needs_review",
            "gaps": [*draft["gaps"], *verification_gaps], "retrieval_trace": state["retrieval_trace"],
        }
        return {"report": report}

    def timed(name, node):
        def invoke(state):
            started = perf_counter()
            update = node(state)
            elapsed = round((perf_counter() - started) * 1000, 3)
            return {**update, "steps": [*state.get("steps", []), {"node": name, "duration_ms": elapsed}]}
        return invoke

    nodes = {
        "validate_and_compare": validate_and_compare,
        "collect_evidence": collect_evidence,
        "draft_diagnosis": diagnose,
        "verify_report": verify_report,
    }
    builder = StateGraph(State)
    for name, node in nodes.items():
        builder.add_node(name, timed(name, node))
    order = [START, *nodes, END]
    for source, target in zip(order, order[1:]):
        builder.add_edge(source, target)
    return builder.compile(checkpointer=checkpointer, interrupt_after=["collect_evidence"] if pause else None)


def publish_once(path, data):
    if path.is_file():
        if path.read_bytes() != data:
            raise ValueError(f"Published report differs from checkpoint: {path}")
        return
    write_atomic(path, data)


def audit_report(runs, manifest, path, *, expect=None):
    report = read_json(path)
    if report["status"] != "pass" or report["kb_id"] != KB_ID or report["release"] != RELEASE:
        raise ValueError("Audit requires a passed Town01 report")
    comparison = report["comparison"]
    fresh = compare(runs.resolve(), comparison)
    generation = report["generation_id"]
    docs = documents_from(manifest, generation)
    matches = {
        key.removeprefix("doc:"): {field: value for field, value in ref.items() if field not in ("kind", "uri")}
        for key, ref in report["evidence"].items() if ref["kind"] == "document"
    }
    checks = grade(report, comparison, fresh, matches, docs, generation, [])
    if report["rubric"] != checks or report["score"] != len(checks) or not all(item["pass"] for item in checks):
        raise ValueError("Report failed offline rubric and provenance checks")
    if expect is not None:
        actual = {
            "comparison_id": fresh["comparison_id"],
            "window": fresh["window"],
            "attempts_per_role": fresh["attempts_per_role"],
            "directions": {claim["metric"]: claim["direction"] for claim in report["claims"]},
            "hypotheses": [row["id"] for row in report["hypotheses"]],
            "gaps": [row["id"] for row in report["gaps"]],
        }
        if read_json(expect) != actual:
            raise ValueError("Report differs from the independently labeled case expectations")
    return {"verified": True, "comparison_id": comparison["comparison_id"], "generation_id": generation,
            "attempts": 2 * fresh["attempts_per_role"], "frames_per_attempt": fresh["window"]["frames_per_attempt"],
            "case_expectations_checked": expect is not None}


def execute(*, runs, selection, manifest, generation, endpoint, workspace,
            search=post_search, pause_after_evidence=False, resume=False):
    if not re.fullmatch(r"[0-9a-f]{64}", generation):
        raise ValueError("Specify the full published generation ID")
    runs, manifest, workspace = (path.resolve() for path in (runs, manifest, workspace))
    selection = read_json(selection)
    job_id = input_digest({
        "schema": 1, "runs": str(runs), "comparison_id": selection["comparison_id"],
        "attempts": {role: [{key: row[key] for key in ("run_id", "attempt_id")} for row in group]
                     for role, group in selection["attempts"].items()},
        "manifest": str(manifest), "manifest_sha256": checksum(manifest), "generation": generation, "endpoint": endpoint,
    })
    folder = workspace / job_id
    folder.mkdir(parents=True, exist_ok=True)
    config = {"configurable": {"thread_id": job_id}}

    # Hold an independent SQLite write lock so concurrent invocations for the
    # same job cannot independently advance its checkpoint or publish twice.
    with closing(sqlite3.connect(folder / "job.sqlite", timeout=10)) as lock, lock:
        lock.execute("BEGIN IMMEDIATE")
        with closing(sqlite3.connect(folder / "checkpoint.sqlite", check_same_thread=False)) as connection:
            serde = JsonPlusSerializer(allowed_msgpack_modules=[])
            checkpointer = SqliteSaver(connection, serde=serde)
            graph = compile_workflow(checkpointer, runs, selection, manifest, generation, endpoint, search,
                                     pause_after_evidence)
            state = graph.get_state(config)
            if resume and not state.values:
                raise ValueError("No matching checkpoint to resume")
            if not state.values or (resume and state.next):
                with tracing_context(enabled=False):
                    graph.invoke(None if resume else {"job_id": job_id, "steps": []}, config)
                state = graph.get_state(config)
        if state.next:
            return {"status": "paused", "job_id": job_id, "completed": state.values["steps"],
                    "next": list(state.next)}
        report = {**state.values["report"], "steps": state.values["steps"]}
        json_path, markdown_path = folder / "report.json", folder / "report.md"
        publish_once(json_path, (json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode())
        publish_once(markdown_path, render_markdown(report).encode())
        return {"status": report["status"], "score": report["score"], "job_id": job_id,
                "json": str(json_path), "markdown": str(markdown_path)}
