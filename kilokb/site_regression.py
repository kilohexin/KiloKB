"""Reproduce the controlled ranking regression shown on the public showcase."""

import argparse
import json
from pathlib import Path
import subprocess
import tempfile

from .pr_report import ROOT, compare_revisions, git

BASE = "6bda86a2b7dbc2fab5f7c95f54763558386779c6"
LOOKUP = "            bm25 = search_bm25(request.query, self.chunks[tag], RRF_CANDIDATES)"
DEGRADED = (
    '            chunks = [] if tag == "v2.7.4" and request.mode == "compare" else self.chunks[tag]\n'
    "            bm25 = search_bm25(request.query, chunks, RRF_CANDIDATES)"
)


def reproduce(output: Path) -> None:
    with tempfile.TemporaryDirectory(prefix="kilokb-site-regression-") as tmp:
        repo = Path(tmp) / "repo"
        repo.mkdir()
        # Preserve the actual base revision and create the experimental commit
        # in a disposable clone. The checked-out repository is read-only here.
        subprocess.run(["git", "clone", "--quiet", "--no-checkout", str(ROOT), str(repo)], check=True)
        git(repo, "config", "core.autocrlf", "false")
        git(repo, "checkout", "--quiet", "--detach", BASE)
        source = repo / "kilokb/search.py"
        text = source.read_text(encoding="utf-8")
        if text.count(LOOKUP) != 1:
            raise ValueError("Could not locate the version source assignment")
        source.write_bytes(text.replace(LOOKUP, DEGRADED).encode())
        git(repo, "add", "kilokb/search.py")
        git(repo, "-c", "user.name=KiloKB Demo", "-c", "user.email=demo@example.invalid",
            "commit", "-qm", "Remove V2 candidates from comparisons for the showcase")
        head = git(repo, "rev-parse", "HEAD").decode().strip()
        summary = compare_revisions(repo, BASE, head, output, bootstrap=False)
        if summary["status"] != "fail":
            raise ValueError("The expected retrieval gate did not fail")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    reproduce(parser.parse_args().output)
