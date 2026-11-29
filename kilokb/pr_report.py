"""Compare search evidence between two Git commits using a fixed scoring protocol."""

import argparse
import hashlib
import io
import json
import re
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path
from statistics import mean
from urllib.parse import quote


ROOT = Path(__file__).resolve().parents[1]
LABEL_PATH = "evals/pr-retrieval.json"
PROTOCOL_FILES = ("kilokb/pr_report.py", "kilokb/pr_probe.py")
MODEL_FILES = {
    "kilokb/rrf.py", "kilokb/dense.py", "kilokb/rerank.py", "kilokb/rerank_experiment.py",
    "kilokb/search.py", "kilokb/markdown.py", "kilokb/confidence.py", "requirements-dense.txt",
}
EXIT_CODES = {"pass": 0, "warn": 0, "fail": 1, "needs_review": 2}
TOP_K = 5


def relocate(anchor: dict, old: str, new: str) -> tuple[tuple[int, int] | None, str | None]:
    lines = anchor["quote"].splitlines()
    start = anchor["start"] - 1
    if not lines or start < 0 or old.splitlines()[start:start + len(lines)] != lines:
        return None, "invalid_base_anchor"
    if old == new:
        return (start + 1, start + len(lines)), None
    revised = new.splitlines()
    matches = [index for index in range(len(revised) - len(lines) + 1)
               if revised[index:index + len(lines)] == lines]
    if len(matches) != 1:
        return None, "ambiguous" if matches else "changed_or_removed"
    index = matches[0]
    return (index + 1, index + len(lines)), None


def provenance(hit: dict, sources: list[dict], *, verify_text: bool = False) -> list[str]:
    releases = []
    for source in sources:
        if hit["source_commit"] != source["commit"] or hit["path"] != source["path"]:
            continue
        start, end = hit["start_line"], hit["end_line"]
        lines = source["text"].splitlines()
        url = (f"https://github.com/{source['repo']}/blob/{source['commit']}/"
               f"{quote(source['path'])}#L{start}-L{end}")
        if hit["source_url"] != url or not 1 <= start <= end <= len(lines):
            continue
        if verify_text and "\n".join(lines[start - 1:end]) != hit["raw_text"]:
            continue
        releases.append(source["release"])
    return releases


def evidence_rank(source: dict, span: tuple[int, int], hits: list[dict]) -> int | None:
    remaining = set(range(span[0], span[1] + 1))
    for rank, hit in enumerate(hits, 1):
        if not provenance(hit, [source]):
            continue
        remaining.difference_update(range(hit["start_line"], hit["end_line"] + 1))
        if not remaining:
            return rank
    return None


def inspect(case: dict, run: dict, anchors: list[tuple[int, dict, tuple[int, int]]]) -> dict:
    result = run["queries"][case["qid"]]
    hits = result["hits"]
    stages = result["stages"]
    error = result.get("error", {}).get("code")
    wrong, broken = [], []
    for tag, group in hits.items():
        if tag not in case["versions"]:
            wrong.append(f"scope/{tag}")
        for hit in group:
            origins = provenance(hit, run["sources"], verify_text=True)
            if not origins:
                broken.append(hit["source_url"])
            elif tag not in origins:
                wrong.extend(f"{tag}/{origin}" for origin in origins)
    ranks = {}
    candidate_ranks = {}
    for index, source, span in anchors:
        tag = source["release"]
        ranks[index] = evidence_rank(source, span, hits.get(tag, [])[:TOP_K])
        ids = stages.get(tag, {}).get("bm25", [])
        candidate_ranks[index] = evidence_rank(source, span, [run["chunks"][key] for key in ids])
    return {
        "evidence_ranks": ranks, "candidate_ranks": candidate_ranks,
        "coverage": sum(rank is not None for rank in ranks.values()) / len(ranks) if ranks else None,
        "wrong_version": sorted(set(wrong)), "bad_citations": sorted(set(broken)),
        "unexpected_error": error if error != case.get("expected_error") else None,
        "conflict_rejected": case.get("expected_error") == "version_conflict" and error == "version_conflict",
        "missing_expected_error": bool(case.get("expected_error") and error != case["expected_error"]),
        "unanswerable_return": any(hits.get(tag) for tag in case.get(
            "unanswerable_versions", [] if case["anchors"] else case["versions"],
        )) if not case.get("expected_error") else False,
        "ranked_sources": {tag: [hit["source_url"] for hit in group] for tag, group in hits.items()},
    }


def compare_case(case: dict, base: dict, head: dict) -> dict:
    source_maps = [{(source["release"], source["path"]): source for source in run["sources"]}
                   for run in (base, head)]
    old_anchors, new_anchors, review = [], [], []
    for index, anchor in enumerate(case["anchors"], 1):
        key = anchor["release"], anchor["path"]
        old, new = (sources.get(key) for sources in source_maps)
        label = f"{key[0]}:{key[1]}:{anchor['start']}"
        if old is None or new is None or old["repo"] != new["repo"]:
            review.append(f"{label}: source_unavailable")
            continue
        span, reason = relocate(anchor, old["text"], new["text"])
        if reason:
            review.append(f"{label}: {reason}")
            continue
        start = anchor["start"]
        old_anchors.append((index, old, (start, start + len(anchor["quote"].splitlines()) - 1)))
        new_anchors.append((index, new, span))
    before, after = inspect(case, base, old_anchors), inspect(case, head, new_anchors)
    lost = [index for index, rank in before["evidence_ranks"].items()
            if rank is not None and after["evidence_ranks"][index] is None]
    lost_side = []
    for tag in case["versions"]:
        indices = [index for index, source, _ in old_anchors if source["release"] == tag]
        if indices and all(before["evidence_ranks"][index] is not None for index in indices) and any(
            index in lost for index in indices
        ):
            lost_side.append(tag)
    stage = None
    if after["wrong_version"] or any(after["candidate_ranks"][index] is None for index in lost):
        stage = "candidate_generation"
    elif lost:
        stage = "top_k"
    return {
        "qid": case["qid"], "query": case["query"], "versions": case["versions"],
        "base": before, "head": after, "review": review,
        "first_loss_stage": stage, "lost_complete_sides": lost_side,
        "critical_failure": bool(case["critical"] and (
            after["wrong_version"] or after["bad_citations"] or after["unexpected_error"]
            or after["missing_expected_error"]
            or (not review and len(case["versions"]) == 2 and lost_side)
        )),
    }


def summarize(rows: list[dict], side: str) -> dict:
    scored = [row[side]["coverage"] for row in rows if row[side]["coverage"] is not None]
    comparisons = [row for row in rows if len(row["versions"]) == 2 and row[side]["coverage"] is not None]
    return {
        "evidence_recall_at_5": mean(scored) if scored else None,
        "evidence_queries": len(scored),
        "compare_complete": sum(row[side]["coverage"] == 1 for row in comparisons),
        "compare_queries": len(comparisons),
        "wrong_version_queries": sum(bool(row[side]["wrong_version"]) for row in rows),
        "unanswerable_returns": sum(row[side]["unanswerable_return"] for row in rows),
        "version_conflicts_rejected": sum(row[side]["conflict_rejected"] for row in rows),
    }


def write_report(output: Path, cases: list[dict], base: dict, head: dict, metadata: dict) -> dict:
    rows = [compare_case(case, base, head) for case in cases]
    comparable = [row for row in rows if not row["review"]]
    changed = [row for row in rows if row["review"] or row["base"] != row["head"]]
    before, after = (summarize(comparable, side) for side in ("base", "head"))
    delta = (after["evidence_recall_at_5"] - before["evidence_recall_at_5"]
             if after["evidence_recall_at_5"] is not None else None)
    failed = [row["qid"] for row in rows if row["critical_failure"]]
    blocked = [row["qid"] for row in rows if row["review"]]
    if failed:
        status, reason = "fail", "Critical evidence or version regression"
    elif blocked or not comparable or metadata.get("scoring_changed") or metadata.get("labels_changed"):
        status, reason = "needs_review", "Gold anchors, comparable cases or scoring protocol require review"
    elif delta is not None and delta < -0.05:
        status, reason = "warn", "Macro evidence recall dropped by more than 0.05"
    else:
        status, reason = "pass", "No configured regression gate fired"
    summary = {
        "status": status, "exit_code": EXIT_CODES[status], "reason": reason,
        "comparable_queries": len(comparable), "changed_queries": len(changed),
        "failures": failed, "review": blocked, "base": before, "head": after, "recall_delta": delta,
    }
    output.mkdir(parents=True, exist_ok=True)
    trace_dir = output / "traces"
    trace_dir.mkdir(exist_ok=True)
    for side, run in (("base", base), ("head", head)):
        (trace_dir / f"{side}.json").write_text(json.dumps(run["queries"], indent=2), encoding="utf-8")
    for name, record in (("run", metadata), ("summary", summary)):
        (output / f"{name}.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    (output / "diff.jsonl").write_text("".join(json.dumps(row) + "\n" for row in changed), encoding="utf-8")
    metric_rows = "\n".join(f"| {key} | {value} | {after[key]} |" for key, value in before.items())
    findings = "\n".join(f"- `{row['qid']}` — {', '.join(row['review']) or row['first_loss_stage'] or 'ranking changed'}"
                         for row in changed)
    details = "\n".join(
        f"| {row['qid']} | {row['base']['evidence_ranks']} | {row['head']['evidence_ranks']} |"
        for row in changed
    )
    (output / "summary.md").write_text(
        f"# PR retrieval report · {status}\n\n{reason}\n\n"
        f"Base `{metadata['base']}` · Head `{metadata['head']}`\n\n"
        f"BM25 Top 5 · {len(comparable)} comparable queries · {len(changed)} changed\n\n"
        f"| Metric | Base | Head |\n|---|---:|---:|\n{metric_rows}\n\n"
        f"{findings or 'No query ranking changed.'}\n\n"
        f"| Query | Base anchor ranks | Head anchor ranks |\n|---|---|---|\n{details}\n\n"
        f"Full model run required — {metadata.get('full_model_run_required', False)}.\n\n"
        "See `run.json`, `diff.jsonl` and `traces/` in the workflow artifact.\n",
        encoding="utf-8",
    )
    return summary


def git(repo: Path, *args: str) -> bytes:
    return subprocess.check_output(["git", *args], cwd=repo)


def checkout(repo: Path, sha: str, destination: Path) -> None:
    with zipfile.ZipFile(io.BytesIO(git(repo, "archive", "--format=zip", sha))) as archive:
        archive.extractall(destination)


def compare_revisions(repo: Path, base: str, head: str, output: Path, bootstrap: bool) -> dict:
    base, head = (git(repo, "rev-parse", "--verify", "--end-of-options", f"{ref}^{{commit}}").decode().strip()
                  for ref in (base, head))
    if any(not re.fullmatch(r"[0-9a-f]{40}", sha) for sha in (base, head)):
        raise ValueError("Expected a Git commit SHA")
    files = [name.decode() for name in git(repo, "diff", "--name-only", "-z", base, head).split(b"\0") if name]
    with tempfile.TemporaryDirectory(prefix="kilokb-pr-") as directory:
        old, new = (Path(directory) / side for side in ("base", "head"))
        checkout(repo, base, old)
        checkout(repo, head, new)
        scoring_root = ROOT
        if not bootstrap and any((ROOT / path).read_bytes() != (old / path).read_bytes()
                                 for path in (*PROTOCOL_FILES, LABEL_PATH)):
            raise ValueError("Run the scorer from the base revision or explicitly bootstrap a first baseline")
        labels = (scoring_root / LABEL_PATH).read_bytes()
        cases = json.loads(labels)
        old_labels = {row["qid"]: row for row in cases}
        head_labels = {row["qid"]: row for row in json.loads((new / LABEL_PATH).read_bytes())}
        label_changes = {
            "added": sorted(head_labels.keys() - old_labels.keys()),
            "removed": sorted(old_labels.keys() - head_labels.keys()),
            "modified": sorted(qid for qid in old_labels.keys() & head_labels.keys()
                               if old_labels[qid] != head_labels[qid]),
        }
        runs = [json.loads(subprocess.check_output(
            [sys.executable, "-I", str(scoring_root / "kilokb" / "pr_probe.py"), str(path)],
            input=labels, cwd=path, timeout=120,
        )) for path in (old, new)]
    metadata = {
        "base": base, "head": head, "bootstrap": bootstrap,
        "baseline_created": bootstrap, "profile": "ci_small", "retriever": "bm25",
        "dense_or_reranker_executed": False, "label_sha256": hashlib.sha256(labels).hexdigest(),
        "scorer_sha256": {path: hashlib.sha256((ROOT / path).read_bytes()).hexdigest() for path in PROTOCOL_FILES},
        "changed_files": files, "scoring_changed": not bootstrap and bool(set(files) & set(PROTOCOL_FILES)),
        "labels_changed": not bootstrap and LABEL_PATH in files,
        "label_changes": label_changes,
        "full_model_run_required": bool(set(files) & MODEL_FILES) or any(
            name.startswith(("corpora/", "configs/", "kilokb/snapshot")) for name in files
        ),
        "index_cost": {"vector_recompute": "not_run", "vector_reuse": "not_run"},
        "reproduce": f"python -m kilokb.pr_report --base {base} --head {head}"
                     + (" --bootstrap" if bootstrap else ""),
    }
    return write_report(output, cases, *runs, metadata)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=ROOT)
    parser.add_argument("--base", required=True)
    parser.add_argument("--head", required=True)
    parser.add_argument("--output", type=Path, default=Path("pr-retrieval-report"))
    parser.add_argument("--bootstrap", action="store_true", help="Explicitly establish the first scorer baseline")
    args = parser.parse_args()
    try:
        result = compare_revisions(args.repo, args.base, args.head, args.output, args.bootstrap)
    except (OSError, ValueError, KeyError, subprocess.SubprocessError) as exc:
        args.output.mkdir(parents=True, exist_ok=True)
        result = {"status": "fail", "exit_code": 1, "reason": f"Evaluation could not complete: {exc}"}
        (args.output / "run.json").write_text(json.dumps({
            "base": args.base, "head": args.head, "bootstrap": args.bootstrap,
            "retriever": "bm25", "comparison_completed": False,
        }, indent=2), encoding="utf-8")
        (args.output / "summary.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
        (args.output / "summary.md").write_text(
            "# PR retrieval report · fail\n\nThe comparison could not complete. "
            "See summary.json in the workflow artifact.\n", encoding="utf-8",
        )
    print(json.dumps(result, indent=2))
    sys.exit(result["exit_code"])


if __name__ == "__main__":
    main()
