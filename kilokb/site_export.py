"""Export the fixed KiloKB experiments as a self-contained static website."""

import json
from pathlib import Path
import re
import shutil

from .corpus import load_source, read_lock

ROOT = Path(__file__).resolve().parents[1]
REPORT_FILES = {
    "hybrid": "pydantic-orm-hybrid-cpu.json",
    "rerank": "pydantic-orm-rerank-cuda.json",
    "confidence": "pydantic-confidence-cuda.json",
    "pr8": "pages/pr8.json",
    "regression": "pages/controlled-regression.json",
}
ANCHORS = {
    "v1.10.15": {"128": "orm_mode", "129": "from_orm"},
    "v2.7.4": {"241": "from_attributes", "285": "model_validate"},
}
PRESETS = {"orm-compare-api": "ORM 迁移（带 API 名）",
           "orm-compare": "ORM 迁移（纯中文）", "orm-v2": "V2 属性读取（纯中文）"}


def read_reports(directory: Path) -> dict:
    return {name: json.loads((directory / path).read_bytes()) for name, path in REPORT_FILES.items()}


def evidence_presets(hybrid: dict, rerank: dict) -> list[dict]:
    lock = read_lock()
    documents = {release: load_source(lock, release) for release in ANCHORS}
    frozen = {(case["qid"], case["version"]): case for case in rerank["cases"]}
    presets = []
    for qid, label in PRESETS.items():
        cases = [case for case in hybrid["cases"] if case["qid"] == qid]
        versions = []
        for case in cases:
            release = case["version"]
            source = documents[release]
            lines = source.text.splitlines()
            maxsim = frozen[qid, release]["maxsim"]
            profiles = {name: case[name] for name in ("bm25", "dense", "hybrid")}
            profiles["maxsim"] = maxsim
            anchors = [
                {"line": int(line), "api": name, "text": lines[int(line) - 1],
                 "url": f"https://github.com/{source.repo}/blob/{source.commit}/{source.path}#L{line}",
                 "ranks": {method: row["evidence_ranks"][line] for method, row in profiles.items()}}
                for line, name in ANCHORS[release].items()
            ]
            hits = {method: [{key: hit[key] for key in ("start_line", "end_line", "url")}
                             for hit in row["hits"]] for method, row in profiles.items()}
            versions.append(dict(release=release, path=source.path, commit=source.commit, anchors=anchors, hits=hits))
        presets.append(dict(id=qid, label=label, query=cases[0]["query"], versions=versions))
    return presets


def build_site(reports: Path, output: Path, base_path: str) -> None:
    if not re.fullmatch(r"/(?:[A-Za-z0-9_-]+/)*", base_path):
        raise ValueError("Base path must begin and end with a slash")
    data = read_reports(reports)
    hybrid, rerank, confidence = (data[key] for key in ("hybrid", "rerank", "confidence"))
    regression = data["regression"]
    pr_cases = json.loads((ROOT / "evals/pr-retrieval.json").read_bytes())
    confidence_cases = json.loads((ROOT / "evals/pydantic-confidence.json").read_bytes())
    export = {
        "presets": evidence_presets(hybrid, rerank),
        "pr": data["pr8"],
        "regression": {
            "run": regression["run"], "summary": regression["summary"],
            "example": next(row for row in regression["diff"] if row["qid"] == "orm-migration"),
            "anchors": next(row["anchors"] for row in pr_cases if row["qid"] == "orm-migration"),
        },
        "hybrid": {key: hybrid[key] for key in ("runtime", "summary", "summary_by_question_set")},
        "rerank": {key: rerank[key] for key in ("runtime", "summary", "summary_by_question_set", "latency", "settings", "freeze")},
        "confidence": {
            "threshold": confidence["policy"]["threshold"],
            "runtime": confidence["runtime"],
            "holdout_conflicts": sum(case["split"] == "holdout" and case["kind"] == "version_conflict"
                                     for case in confidence_cases),
            "splits": {split: {key: values[key] for key in ("questions", "baseline", "calibrated", "version_conflicts_rejected")}
                       for split, values in confidence["splits"].items()},
        },
    }
    output.mkdir(parents=True, exist_ok=True)
    template = (ROOT / "site/index.html").read_text(encoding="utf-8")
    (output / "index.html").write_text(template.replace("__BASE_PATH__", base_path), encoding="utf-8")
    for asset in ("app.js", "style.css"):
        shutil.copyfile(ROOT / "site" / asset, output / asset)
    (output / "data.js").write_text("window.KILOKB_DATA = " + json.dumps(export) + ";\n", encoding="utf-8")
    for relative in REPORT_FILES.values():
        destination = output / "reports" / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(reports / relative, destination)
