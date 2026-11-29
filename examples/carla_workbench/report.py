"""Structured diagnosis, rubric, and Markdown projection for a Town01 comparison."""

from .evidence import QUERIES, RELEASE, verify_hit
from .telemetry import METRICS


LABELS = {
    "collision_count": ("窗口内碰撞次数", "次"),
    "minimum_center_distance_m": ("窗内最小中心距", "m"),
    "longitudinal_jerk_abs_p95_m_s3": ("窗内纵向 jerk P95", "m/s³"),
}


def direction(deltas):
    signs = {(value > 0) - (value < 0) for value in deltas}
    return {-1: "decreased", 0: "unchanged", 1: "increased"}[signs.pop()] if len(signs) == 1 else "mixed"


def draft_diagnosis(comparison, matches, retrieval_gaps):
    evidence = {}
    for role, runs in comparison["attempts"].items():
        for index, attempt in enumerate(runs, 1):
            for artifact, source in attempt["sources"].items():
                evidence[f"{role}-{index}:{artifact}"] = {
                    **source, "kind": "telemetry", "attempt_id": attempt["attempt_id"],
                }
    for key, match in matches.items():
        evidence[f"doc:{key}"] = {
            **match, "uri": match["hit"]["source_url"], "kind": "document",
        }
    claims = []
    for metric in METRICS:
        values = comparison["metrics"][metric]
        deltas = values["paired_candidate_minus_baseline"]
        artifacts = {"frames.parquet", "events.jsonl", "criteria.json"} if metric == "collision_count" else {"frames.parquet"}
        refs = [key for key in evidence if key.split(":")[-1] in artifacts]
        if "doc:metrics" in evidence:
            refs.append("doc:metrics")
        claims.append(dict(metric=metric, baseline_median=values["baseline"]["median"],
                           candidate_median=values["candidate"]["median"], paired_deltas=deltas,
                           direction=direction(deltas), evidence=refs))
    hypotheses = []
    if ("doc:case" in evidence and claims[1]["direction"] == "decreased" and claims[2]["direction"] == "increased"):
        hypotheses.append(dict(
            id="gap_and_jerk", status="hypothesis",
            statement="较小的基础跟车间距可能提高此规则控制器的纵向 jerk P95。",
            test="固定场景和时窗，在至少两个新种子上按 8、11、15 m 成组复跑。",
            falsifier="若新种子内更小间距的 jerk P95 反复持平或下降，则当前趋势未复现。",
            evidence=[*claims[2]["evidence"], "doc:case"],
        ))
    gaps = [*retrieval_gaps, dict(
        id="scenario_coverage", reason="当前观测覆盖单一场景和种子，业务阈值待校准。",
        follow_up="保留同一配置差和观测窗口，增加场景族及种子，统计方向一致性和组内波动。",
    )]
    return dict(claims=claims, hypotheses=hypotheses, evidence=evidence, gaps=gaps)


def grade(draft, initial, fresh, matches, docs, generation, retrieval_gaps):
    """Grade current disk evidence and the structured candidate independently."""
    paired = fresh is not None and initial["comparison_id"] == fresh["comparison_id"] and fresh["comparable"]
    unchanged = paired and fresh == initial
    try:
        citations = unchanged and not retrieval_gaps and set(matches) == set(QUERIES)
        if citations:
            for key, spec in QUERIES.items():
                match = matches[key]
                source = docs[spec["path"]]
                verify_hit(match["hit"], source)
                citations &= (match["generation_id"] == generation and match["release"] == RELEASE
                              and match["query"] == spec["query"]
                              and match["source_sha256"] == source["sha256"] and bool(match["trace_id"])
                              and spec["anchor"] in match["hit"]["raw_text"] and 1 <= match["rank"] <= 5)
                if key == "case":
                    citations &= fresh["comparison_id"] in source["text"]
    except (KeyError, TypeError, ValueError):
        citations = False

    expected = draft_diagnosis(fresh, matches, retrieval_gaps) if unchanged else None
    numerical = expected is not None and draft["claims"] == expected["claims"]
    grounded = (numerical and draft["evidence"] == expected["evidence"]
                and draft["hypotheses"] == expected["hypotheses"])
    actual_gaps = {gap["id"]: gap for gap in draft["gaps"]}
    actionable = (expected is not None and draft["gaps"] == expected["gaps"]
                  and all(gap["reason"] and gap["follow_up"] for gap in actual_gaps.values()))
    checks = [
        ("compatible_inputs", paired, "比较 ID、场景、种子、软件版本和控制器配置已核对。"),
        ("metrics_recomputed", numerical, "对照产物重新校验，逐帧回算与报告数字一致。"),
        ("citations_and_replay", citations, "三份固定版本原文逐行核对，复跑参数与所选 attempt 一致。"),
        ("explanation_supported", grounded, "方向来自每组差值，候选解释列出证据和可证伪条件。"),
        ("gaps_actionable", actionable, "逐项列出证据缺口与补测动作。"),
    ]
    return [{"id": key, "pass": bool(ok), "criterion": text} for key, ok, text in checks]


def render_markdown(report):
    comparison = report.get("comparison")
    lines = ["# CARLA Town01 回归诊断", "", f"判定 **{report['status']} · {report['score']}/5**", "",
             f"知识版本 `{RELEASE}`，代次 `{report['generation_id']}`。", ""]
    if comparison:
        window = comparison["window"]
        gap = comparison["configuration"]
        lines.extend([
            f"比较 `{comparison['comparison_id']}`，种子 {comparison['seed']}。",
            f"每组 {comparison['attempts_per_role']} 次，基础间距 {gap['baseline']['target_gap_m']} m "
            f"→ {gap['candidate']['target_gap_m']} m。",
            f"观测窗 [{window['start_seconds']}, {window['end_seconds']}] s（两端包含），"
            f"每次 {window['frames_per_attempt']} 帧。", "", "## 实测结论", "",
        ])
        for claim in report["claims"]:
            label, unit = LABELS[claim["metric"]]
            deltas = "、".join(f"{value:+.4g}" for value in claim["paired_deltas"])
            refs = "、".join(f"`{key}`" for key in claim["evidence"])
            lines.append(f"- {label}中位数 {claim['baseline_median']:.6g} → {claim['candidate_median']:.6g} {unit}，"
                         f"配对差值 {deltas} {unit}。证据 {refs}。")
        lines.extend(["", "## 原始帧与复跑", "",
                      "| 角色 | Attempt | 原始帧窗 | 最小距离帧 | 全程超时 |",
                      "| --- | --- | --- | ---: | --- |"])
        for role, attempts in comparison["attempts"].items():
            for index, attempt in enumerate(attempts, 1):
                frames = attempt["sources"]["frames.parquet"]
                outcome = "是" if attempt["scenario_timeout"] else "否"
                lines.append(f"| {role}-{index} | `{attempt['attempt_id']}` | `{frames['uri']}` | "
                             f"{attempt['window_metrics']['minimum_distance_frame']} | {outcome} |")
        lines.extend(["", "完整 SHA-256、碰撞事件与原始复跑参数见同目录的 `report.json`。", ""])
    lines.extend(["## 固定版本文档", ""])
    for key, ref in report["evidence"].items():
        if ref["kind"] == "document":
            lines.append(f"- `{key}`，第 {ref['rank']} 名，trace `{ref['trace_id']}`。"
                         f" [查看原文]({ref['uri']})")
    if report["hypotheses"]:
        lines.extend(["", "## 候选解释", ""])
        for hypothesis in report["hypotheses"]:
            lines.extend([hypothesis["statement"], "", f"- 补测。{hypothesis['test']}",
                          f"- 可证伪条件。{hypothesis['falsifier']}"])
    lines.extend(["", "## 缺口与验收", ""])
    lines.extend(f"- {gap['reason']} {gap['follow_up']}" for gap in report["gaps"])
    lines.append("")
    for check in report["rubric"]:
        verdict = "通过" if check["pass"] else "需复核"
        lines.append(f"- {verdict} · `{check['id']}`")
    return "\n".join(lines) + "\n"
