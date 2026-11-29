"""Read-only adapter executed once per checked-out revision by the base evaluator."""

import json
import sys
from dataclasses import asdict
from pathlib import Path


def main() -> None:
    root = Path(sys.argv[1]).resolve()
    sys.path.insert(0, str(root))
    from kilokb.search import SearchRequest, SearchService
    from kilokb.version_scope import SearchError

    service = SearchService()
    sources = list(service.sources.values())
    chunks = {}
    for source in sources:
        for chunk in service.chunks[source.release]:
            key = source.chunk_id(chunk)
            record = source.hit(chunk, 0)
            chunks[key] = {
                "chunk_id": key, "source_commit": source.commit, "start_line": chunk.start_line,
                "end_line": chunk.end_line, "path": source.path, "source_url": record["url"],
            }

    queries = {}
    for case in json.load(sys.stdin):
        versions = tuple(case["versions"])
        request = SearchRequest(
            query=case["query"], versions=versions, top_k=5, profile="bm25",
            mode="compare" if len(versions) == 2 else "single",
        )
        try:
            result = service.search(request)
        except SearchError as exc:
            queries[case["qid"]] = {"hits": {}, "stages": {}, "error": exc.detail}
            continue
        trace = service.trace(result["trace_id"])
        hits = {group["release"]: group["hits"] for group in result["groups"]}
        stages = {
            group["release"]: {stage: [item["chunk_id"] for item in entries]
                               for stage, entries in group["stages"].items()}
            for group in trace["groups"]
        }
        queries[case["qid"]] = {"hits": hits, "stages": stages, "trace": trace}
    print(json.dumps({"sources": [asdict(source) for source in sources], "queries": queries, "chunks": chunks}))


if __name__ == "__main__":
    main()
