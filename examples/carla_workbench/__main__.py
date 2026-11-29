"""Replay and audit the existing CARLA Town01 regression."""

import argparse
import json
from pathlib import Path
import subprocess

from .evidence import build_manifest
from .workflow import audit_report, execute


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    manifest = commands.add_parser("manifest", help="Copy the source files from a fixed KiloKB commit")
    manifest.add_argument("--repo", required=True, type=Path)
    manifest.add_argument("--commit", required=True)
    manifest.add_argument("--output", required=True, type=Path)
    run = commands.add_parser("run", help="Run or resume the graph")
    audit = commands.add_parser("audit", help="Recheck a report against original frames and documents")
    for command in (run, audit):
        command.add_argument("--runs", required=True, type=Path)
        command.add_argument("--manifest", required=True, type=Path)
    run.add_argument("--selection", required=True, type=Path)
    run.add_argument("--generation", required=True)
    run.add_argument("--endpoint", default="http://127.0.0.1:8766")
    run.add_argument("--workspace", required=True, type=Path)
    mode = run.add_mutually_exclusive_group()
    mode.add_argument("--pause-after-evidence", action="store_true")
    mode.add_argument("--resume", action="store_true")
    audit.add_argument("--report", required=True, type=Path)
    audit.add_argument("--expect", type=Path, help="Independent acceptance labels for the selected case")
    args = parser.parse_args()
    try:
        if args.command == "manifest":
            build_manifest(args.repo, args.commit, args.output)
            result = {"manifest": str(args.output.resolve())}
        elif args.command == "run":
            result = execute(**{key: value for key, value in vars(args).items() if key != "command"})
        else:
            result = audit_report(args.runs, args.manifest, args.report, expect=args.expect)
    except (OSError, ValueError, TypeError, KeyError, subprocess.CalledProcessError) as exc:
        parser.exit(2, f"{exc}\n")
    print(json.dumps(result, indent=2))
    return 2 if result.get("status") == "needs_review" else 0


if __name__ == "__main__":
    raise SystemExit(main())
