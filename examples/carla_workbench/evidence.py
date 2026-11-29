"""Look up Town01 evidence through the versioned KiloKB HTTP contract."""

import json
import subprocess
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from kilokb.snapshots import capture_manifest, digest, serialized

from .telemetry import KNOWLEDGE_VERSION, write_atomic


KB_ID = "carla_mvp"
RELEASE = "v1"
REPO = "kilohexin/KiloKB"
QUERIES = {
    "scenario": dict(
        query="同步仿真的固定时间步长是多少，哪个组件负责场景步进？",
        path="docs/carla/town01-scenario.md", anchor="ScenarioManager",
    ),
    "metrics": dict(
        query="纵向加加速度百分位怎样用相邻帧计算，距离测的是哪里？",
        path="docs/carla/window-metrics.md", anchor="NumPy",
    ),
    "case": dict(
        query="跟车间距变短后，统一观测窗口下的最小距离和纵向加加速度如何变化？",
        path="docs/carla/town01-repeat-case.md", anchor="最小三维中心点距离",
    ),
}


def build_manifest(checkout, commit, output):
    def git(*args):
        return subprocess.check_output(["git", "-C", str(checkout), *args])

    revision = git("rev-parse", "--verify", "--end-of-options", f"{commit}^{{commit}}").decode().strip()
    files = {spec["path"]: git("show", f"{revision}:{spec['path']}") for spec in QUERIES.values()}
    snapshots = output.parent / "sources" / revision
    snapshots.mkdir(parents=True, exist_ok=True)
    documents = []
    for path, raw in files.items():
        local = snapshots / path.rsplit("/", 1)[-1]
        write_atomic(local, raw)
        documents.append(dict(path=path, snapshot=local.relative_to(output.parent).as_posix(),
                              commit=revision, sha256=digest(raw)))
    manifest = dict(repo=REPO, kb_id=KB_ID, default_release=RELEASE,
                    releases={RELEASE: documents}, aliases={KNOWLEDGE_VERSION: RELEASE})
    write_atomic(output, (json.dumps(manifest, indent=2) + "\n").encode())


def documents_from(manifest, generation):
    captured = capture_manifest(manifest)
    if digest(serialized(captured)) != generation:
        raise ValueError("Published generation does not match this source manifest")
    scope = captured["scope"]
    if scope["kb_id"] != KB_ID or scope["aliases"].get(KNOWLEDGE_VERSION) != RELEASE:
        raise ValueError("Manifest does not bind the Town01 knowledge version")
    documents = {doc["path"]: doc for doc in scope["releases"][RELEASE].values()}
    expected = {query["path"] for query in QUERIES.values()}
    if not expected <= documents.keys() or any(documents[path]["repo"] != REPO for path in expected):
        raise ValueError("Required public Town01 source documents are missing")
    return documents


def post_search(endpoint, body):
    request = Request(endpoint.rstrip("/") + "/v1/search", data=json.dumps(body).encode(),
                      headers={"Content-Type": "application/json"})
    with urlopen(request, timeout=90) as response:
        return json.load(response)


def verify_hit(hit, source):
    lines = source["text"].splitlines()
    start, end = hit["start_line"], hit["end_line"]
    url = f"https://github.com/{source['repo']}/blob/{source['commit']}/{source['path']}#L{start}-L{end}"
    if (type(start) is not int or type(end) is not int or not 1 <= start <= end <= len(lines)
            or hit["path"] != source["path"] or hit["source_commit"] != source["commit"]
            or hit["source_url"] != url or hit.get("raw_text") != "\n".join(lines[start - 1:end])
            or not isinstance(hit.get("chunk_id"), str) or not hit["chunk_id"]):
        raise ValueError("Citation does not match the pinned document lines")


def verified_match(reply, spec, documents, generation):
    groups = reply["groups"]
    if (reply["generation_id"] != generation or reply["resolved_versions"] != [RELEASE]
            or len(groups) != 1 or groups[0]["release"] != RELEASE):
        raise ValueError("Response returned an unexpected generation or version")
    if not isinstance(reply.get("trace_id"), str) or not reply["trace_id"].strip():
        raise ValueError("Response did not include a trace ID")
    if reply["status"] != "complete":
        raise ValueError(f"Search returned {reply['status']}")
    for rank, hit in enumerate(groups[0]["hits"][:5], 1):
        if hit["path"] == spec["path"] and spec["anchor"] in hit["raw_text"]:
            verify_hit(hit, documents[spec["path"]])
            return dict(hit=hit, rank=rank, trace_id=reply["trace_id"], generation_id=generation, release=RELEASE,
                        query=spec["query"], source_sha256=documents[spec["path"]]["sha256"])
    raise ValueError("Expected source and anchor did not reach Top 5")


def collect(manifest, endpoint, generation, comparison_id, search):
    documents = documents_from(manifest, generation)
    matches, gaps, traces = {}, [], []
    for key, spec in QUERIES.items():
        body = dict(kb_id=KB_ID, mode="single", versions=[RELEASE], top_k=5, profile="hybrid_rrf",
                    generation_id=generation, query=spec["query"])
        trace = {"id": key, "request": body}
        traces.append(trace)
        try:
            reply = search(endpoint, body)
            trace["trace_id"] = reply.get("trace_id")
            trace["resolved_versions"] = reply.get("resolved_versions")
            trace["generation_id"] = reply.get("generation_id")
            match = verified_match(reply, spec, documents, generation)
            if key == "case" and comparison_id not in documents[spec["path"]]["text"]:
                raise ValueError("Case source describes a different set of attempts")
            matches[key] = match
            trace["status"] = "verified"
        except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
            reason = f"HTTP {exc.code}" if isinstance(exc, HTTPError) else str(exc)
            trace["status"] = "needs_review"
            gaps.append(dict(id=key, reason=reason,
                             follow_up=f"在固定代次 {generation} 核对 {spec['path']} 的检索与原文。"))
    return matches, gaps, traces
