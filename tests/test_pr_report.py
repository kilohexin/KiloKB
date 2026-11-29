import json
import shutil
import subprocess
from pathlib import Path

import pytest


FIXTURES = Path(__file__).parent / "fixtures" / "pr_reports"


@pytest.mark.parametrize("scenario", ["pass", "degraded", "review", "overflow"])
def test_pr_gate_outcomes(tmp_path, scenario):
    from kilokb.pr_report import write_report

    anchor = {
        "release": "v2", "path": "models.md", "start": 2,
        "quote": "Use new_widget for the current version.",
    }
    cases = [{
        "qid": "widget", "query": "new_widget", "versions": ["v1", "v2"],
        "anchors": [{"release": "v1", "path": "models.md", "start": 2,
                     "quote": "Use old_widget for the old version."}, anchor], "critical": True,
    }]
    sources = [
        {"release": "v1", "path": "models.md", "commit": "a" * 40, "repo": "demo/docs",
         "text": "# Models\nUse old_widget for the old version.\n"},
        {"release": "v2", "path": "models.md", "commit": "b" * 40, "repo": "demo/docs",
         "text": "# Models\nUse new_widget for the current version.\n"},
    ]

    def hit(source):
        release, path, commit = (source[key] for key in ("release", "path", "commit"))
        return {"chunk_id": release, "source_commit": commit, "path": path, "start_line": 1, "end_line": 2,
                "raw_text": source["text"].rstrip("\n"),
                "source_url": f"https://github.com/demo/docs/blob/{commit}/{path}#L1-L2"}

    def run(docs, groups, stage_sources=None):
        traces = {}
        for release, items in groups.items():
            traces[release] = {"bm25": [h["chunk_id"] for h in items]}
        return {"sources": docs, "queries": {
            "widget": {"hits": groups, "stages": stage_sources or traces},
        }, "chunks": {item["chunk_id"]: item for group in groups.values() for item in group}}

    base = run(sources, {doc["release"]: [hit(doc)] for doc in sources})
    docs = sources
    groups = {tag: list(items) for tag, items in base["queries"]["widget"]["hits"].items()}
    if scenario == "degraded":
        groups["v2"] = [hit(sources[0])]
    if scenario == "overflow":
        irrelevant = {**hit(sources[1]), "chunk_id": "heading", "end_line": 1,
                      "raw_text": "# Models",
                      "source_url": f"https://github.com/demo/docs/blob/{'b' * 40}/models.md#L1-L1"}
        groups["v2"] = [irrelevant] * 5 + groups["v2"]
    if scenario == "review":
        revised = {**sources[1], "text": "# Models\nUse a generic replacement.\n", "commit": "c" * 40}
        docs = [sources[0], revised]
        groups["v2"] = [hit(revised)]
    head = run(docs, groups)

    result = write_report(tmp_path, cases, base, head, {"base": "a" * 40, "head": "b" * 40})
    expected = json.loads((FIXTURES / f"{scenario}.json").read_bytes())
    assert {key: result[key] for key in ("status", "exit_code", "comparable_queries", "changed_queries")} == expected
    diff = [json.loads(line) for line in (tmp_path / "diff.jsonl").read_text().splitlines()]
    if scenario == "degraded":
        assert diff[0]["head"]["wrong_version"] == ["v2/v1"]
        assert diff[0]["first_loss_stage"] == "candidate_generation"
    if scenario == "review":
        assert diff[0]["review"] == ["v2:models.md:2: changed_or_removed"]
    if scenario == "overflow":
        assert diff[0]["head"]["evidence_ranks"][str(2)] is None
        assert diff[0]["first_loss_stage"] == "top_k"
    assert (tmp_path / "summary.md").is_file()
    assert (tmp_path / "traces" / "head.json").is_file()


def test_gold_relocation_accepts_unique_quote_and_rejects_ambiguous_quote():
    from kilokb.pr_report import relocate

    anchor = {"start": 2, "quote": "The same answer.\nA second line."}
    assert relocate(anchor, "# Title\nThe same answer.\nA second line.",
                    "# Changed\n\nThe same answer.\nA second line.") == ((3, 4), None)
    assert relocate(anchor, "# Title\nThe same answer.\nA second line.",
                    "# Title\nThe same answer.\nA second line.\nThe same answer.\nA second line.") == (
        None, "ambiguous"
    )


@pytest.mark.parametrize("scenario,status", [
    ("pass", "pass"), ("degraded", "fail"), ("review", "needs_review"),
    ("labels", "needs_review"),
])
def test_real_commit_comparison_runs_each_revisions_search_code(tmp_path, scenario, status):
    from kilokb.pr_report import ROOT, compare_revisions

    repo = tmp_path / "repo"
    repo.mkdir()
    for folder in ("kilokb", "corpora", "evals"):
        shutil.copytree(ROOT / folder, repo / folder, ignore=shutil.ignore_patterns("__pycache__"))

    def git(*args):
        return subprocess.check_output(["git", *args], cwd=repo).decode().strip()

    git("init")
    git("config", "user.name", "Regression Test")
    git("config", "user.email", "test@example.invalid")
    git("config", "core.autocrlf", "false")
    git("add", ".")
    git("commit", "-qm", "fixed source and scorer baseline")
    base = git("rev-parse", "HEAD")
    if scenario == "pass":
        (repo / "README.md").write_text("An unrelated explanation.\n")
    elif scenario == "labels":
        labels = repo / "evals/pr-retrieval.json"
        cases = json.loads(labels.read_bytes())
        cases[-1]["query"] += " a modified label"
        labels.write_text(json.dumps(cases), encoding="utf-8")
    elif scenario == "degraded":
        source = repo / "kilokb/search.py"
        text = source.read_text(encoding="utf-8")
        needle = '        self.device = device'
        assert text.count(needle) == 1
        source.write_text(text.replace(needle, '''
        self.chunks["v2.7.4"] = self.chunks["v1.10.15"]
        self.sources["v2.7.4"] = self.sources["v1.10.15"]
''' + needle), encoding="utf-8")
    else:
        import hashlib

        source = repo / "corpora/pydantic/v2.7.4-models.md"
        source.write_bytes(source.read_bytes().replace(
            b"co_model = CompanyModel.model_validate(co_orm)", b"co_model = revised_model_parser(co_orm)",
        ))
        lock_path = repo / "corpora/pydantic.lock.json"
        lock = json.loads(lock_path.read_bytes())
        lock["releases"]["v2.7.4"]["sha256"] = hashlib.sha256(source.read_bytes()).hexdigest()
        lock_path.write_text(json.dumps(lock), encoding="utf-8")
    git("add", ".")
    git("commit", "-qm", scenario)
    head = git("rev-parse", "HEAD")
    result = compare_revisions(repo, base, head, tmp_path / "report", False)
    assert result["status"] == status
    run = json.loads((tmp_path / "report/run.json").read_bytes())
    assert run["base"] == base and run["head"] == head
    assert run["profile"] == "ci_small" and not run["dense_or_reranker_executed"]
    if scenario in ("pass", "labels"):
        assert result["changed_queries"] == 0
    else:
        assert result["changed_queries"] > 0
    if scenario == "labels":
        assert run["labels_changed"] and run["label_changes"]["modified"]


def test_cli_failure_preserves_diagnostics(tmp_path):
    from kilokb.pr_report import ROOT
    import sys

    completed = subprocess.run(
        [sys.executable, "-m", "kilokb.pr_report", "--base", "not-an-existing-ref",
         "--head", "HEAD", "--output", str(tmp_path / "report")],
        cwd=ROOT, capture_output=True,
    )
    assert completed.returncode == 1
    result = json.loads((tmp_path / "report/summary.json").read_bytes())
    assert result["status"] == "fail"
    assert json.loads((tmp_path / "report/run.json").read_bytes())["comparison_completed"] is False
