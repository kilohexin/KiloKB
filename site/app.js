"use strict";

const data = window.KILOKB_DATA;
const labels = {
  bm25: "BM25", dense: "BGE-M3 Dense", hybrid: "混合检索 RRF",
  rrf: "不重排（RRF）", cross_encoder: "BGE Cross-Encoder", maxsim: "BGE-M3 MaxSim",
};
const $ = (id) => document.getElementById(id);

function element(tag, text, className) {
  const node = document.createElement(tag);
  if (text !== undefined) node.textContent = text;
  if (className) node.className = className;
  return node;
}

function link(label, url) {
  const node = element("a", label);
  node.href = url;
  return node;
}

function table(caption, columns, rows) {
  const wrap = element("div", undefined, "table-wrap");
  wrap.tabIndex = 0;
  wrap.setAttribute("role", "region");
  wrap.setAttribute("aria-label", caption);
  const tableNode = element("table");
  tableNode.append(element("caption", caption, "sr-only"));
  const row = tableNode.createTHead().insertRow();
  for (const column of columns) {
    const heading = element("th", column);
    heading.scope = "col";
    row.append(heading);
  }
  const body = tableNode.createTBody();
  for (const values of rows) {
    const row = body.insertRow();
    values.forEach((value, index) => {
      const cell = element(index === 0 ? "th" : "td");
      if (index === 0) cell.scope = "row";
      cell.append(value);
      row.append(cell);
    });
  }
  wrap.append(tableNode);
  return wrap;
}

function evidencePanel(version, method) {
  const panel = element("article", undefined, `panel evidence ${version.release.startsWith("v2") ? "v2" : "v1"}`);
  const header = element("div", undefined, "panel-head");
  header.append(element("h3", `Pydantic ${version.release}`), element("code", version.path));
  panel.append(header);
  for (const anchor of version.anchors) {
    const row = element("div", undefined, "evidence-row");
    const rank = anchor.ranks[method];
    const heading = element("div", undefined, "line-heading");
    heading.append(element("code", anchor.api), element("span", rank === null ? "未进 Top 5" : `第 ${rank} 名`, rank === null ? "absent" : ""));
    row.append(heading);
    if (rank !== null) {
      const quote = element("div", undefined, "source-line");
      quote.append(element("span", String(anchor.line)), element("code", anchor.text.trim()));
      row.append(quote, link(`查看原文 · L${anchor.line}`, anchor.url));
    }
    panel.append(row);
  }
  const details = element("details", undefined, "hit-details");
  const hits = version.hits[method];
  details.append(element("summary", hits.length ? `全部返回证据（${hits.length} 条）` : "全部返回证据（0 条）"));
  if (hits.length) {
    const list = element("ol");
    for (const hit of hits) {
      const entry = element("li");
      entry.append(link(`${version.path} · L${hit.start_line}–${hit.end_line}`, hit.url));
      list.append(entry);
    }
    details.append(list);
  }
  panel.append(details);
  return panel;
}

function renderEvidence() {
  const preset = data.presets.find(({ id }) => id === $("preset").value);
  $("query").textContent = preset.query;
  $("evidence-grid").replaceChildren(...preset.versions.map((version) => evidencePanel(version, $("method").value)));
}

for (const preset of data.presets) {
  const option = element("option", preset.label);
  option.value = preset.id;
  $("preset").append(option);
}
$("preset").addEventListener("change", renderEvidence);
$("method").addEventListener("change", renderEvidence);
renderEvidence();

function percent(value) {
  return `${(100 * value).toFixed(1)}%`;
}

const pr = data.pr;
$("pr-count").textContent = pr.summary.comparable_queries;
$("version-count").textContent = data.presets[0].versions.length;
$("pr-status").textContent = `${pr.summary.status} · 退出码 ${pr.summary.exit_code}`;
$("ci-link").href = pr.actions_url;
for (const [label, value] of [
  ["可比题数", pr.summary.comparable_queries],
  ["排名变化", pr.summary.changed_queries],
  ["证据覆盖@5", `${percent(pr.summary.base.evidence_recall_at_5)} → ${percent(pr.summary.head.evidence_recall_at_5)}`],
  ["范围", "ci_small · BM25 Top 5"],
  ["Base / Head", `${pr.run.base.slice(0, 7)} / ${pr.run.head.slice(0, 7)}`],
]) {
  $("pr-facts").append(element("dt", label), element("dd", value));
}

const regression = data.regression;
$("demo-status").textContent = `${regression.summary.status} · 退出码 ${regression.summary.exit_code}`;
$("regression-query").textContent = regression.example.query;

function renderRevision() {
  const side = document.querySelector('input[name="revision"]:checked').value;
  const { base, head } = regression.example;
  const rows = regression.anchors.map((anchor, index) => {
    const key = String(index + 1);
    const rank = regression.example[side].evidence_ranks[key];
    const before = base.evidence_ranks[key];
    const after = head.evidence_ranks[key];
    const doc = data.presets[0].versions.find((version) => version.release === anchor.release);
    const url = doc.anchors[0].url.split("#")[0] + "#L" + anchor.start;
    const change = before === after ? "不变" : `↓ 第 ${before} 名 → Top 5 外`;
    return [link(`${anchor.release} · L${anchor.start}`, url), rank === null ? "未命中" : `第 ${rank} 名`,
      element("span", change, before === after ? "" : "absent")];
  });
  $("regression-ranks").replaceChildren(table("变更前后证据排名", ["原文证据", "当前排名", "变更"], rows));
}

$("revision").addEventListener("change", renderRevision);
renderRevision();

function bars(metrics) {
  const graph = element("ul", undefined, "bars");
  for (const [method, result] of Object.entries(metrics)) {
    const row = element("li");
    const meter = element("span", undefined, "bar");
    meter.setAttribute("aria-hidden", "true");
    const fill = element("span");
    fill.style.width = percent(result.all_evidence_cases / result.total_cases);
    meter.append(fill);
    row.append(element("span", labels[method]), meter, element("strong", `${result.all_evidence_cases}/${result.total_cases}`));
    graph.append(row);
  }
  return graph;
}

function renderExperiment() {
  const kind = document.querySelector('input[name="experiment"]:checked').value;
  const subset = $("subset").value;
  const experiment = data[kind];
  const metrics = subset === "all" ? experiment.summary : experiment.summary_by_question_set[subset];
  const rerank = kind === "rerank";
  const tableMode = $("view-toggle").getAttribute("aria-pressed") === "true";
  const rows = Object.entries(metrics).map(([method, values]) => [
    labels[method], `${values.all_evidence_cases}/${values.total_cases}`, `${values.anchors_found}/${values.total_anchors}`,
  ]);
  const quality = tableMode ? table("证据覆盖对照", ["方法", "版本侧", "证据锚点"], rows) : bars(metrics);
  const costs = Object.keys(metrics).map((method) => {
    const value = experiment.latency?.[method];
    const p95 = value ? `${value.p95_ms.toFixed(value.p95_ms < 0.01 ? 4 : 2)} ms` : "待测";
    return [labels[method], p95, "待测", "待测"];
  });
  $("experiment-results").replaceChildren(quality, table("延迟与未测指标", ["方法", "P95", "nDCG@10", "索引占用"], costs));
  $("scope").textContent = rerank
    ? `${experiment.runtime.processor} · 每种方法 40 次热回放，单并发。P95 用全部题的冻结候选，含查询处理、打分与排序。报告提交于 2026-11-27。`
    : `${experiment.runtime.processor} · CPU · 112 词切块 · 8 个问题版本侧。报告提交于 2026-11-23。`;
  $("experiment-report").href = rerank ? "./reports/pydantic-orm-rerank-cuda.json" : "./reports/pydantic-orm-hybrid-cpu.json";
}

$("experiment").addEventListener("change", renderExperiment);
$("subset").addEventListener("change", renderExperiment);
$("view-toggle").addEventListener("click", (event) => {
  const button = event.currentTarget;
  const showTable = button.getAttribute("aria-pressed") === "false";
  button.setAttribute("aria-pressed", String(showTable));
  button.textContent = showTable ? "查看图表" : "查看数据表";
  renderExperiment();
});
renderExperiment();

$("corpus-links").append("语料提交 ",
  ...data.presets[0].versions.flatMap((version, index) => [
    index === 0 ? "" : " · ", link(`${version.release} ${version.commit.slice(0, 7)}`, version.anchors[0].url.split("#")[0]),
  ]));

const { dev, holdout } = data.confidence.splits;
$("confidence-setup").textContent = `开发集 ${dev.questions} 题校准阈值 ${data.confidence.threshold}，留出集 ${holdout.questions} 题独立评估。`;
const ratio = (group, key) => `${group[key].count}/${group[key].total}`;
const confidenceRows = [
  ["无答案侧误返回", ratio(holdout.baseline, "false_accept"), ratio(holdout.calibrated, "false_accept")],
  ["有答案侧误拒", ratio(holdout.baseline, "false_reject"), ratio(holdout.calibrated, "false_reject")],
  ["版本冲突拦截", ...Array(2).fill(`${holdout.version_conflicts_rejected.length}/${data.confidence.holdout_conflicts}`)],
];
$("confidence-table").append(table("留出集拒答对比", ["指标", "直接返回", "启用阈值"], confidenceRows));
