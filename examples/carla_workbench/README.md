# CARLA Town01 证据报告

这个示例把已经采集的 Town01 跟车数据接入 KiloKB。工作流按 `validate_and_compare`、`collect_evidence`、`draft_diagnosis`、`verify_report` 四个 LangGraph 节点执行。分析阶段只读取原始产物，可以在未启动 CARLA 的机器上运行。

## 输入与依赖

- Python 3.11 或更新版本。工作流依赖与 KiloKB 的模型服务可以使用不同的虚拟环境。
- 原始运行根目录应包含 `<run_id>/<attempt_id>/`、每次运行的 manifest、Parquet、criteria、events、metrics、replay 与 recorder。Town01 复跑的 `common-window.json` 用于指定两组有序 attempt 和比较 ID。比较器从原始帧重新计算窗口，验证版本、控制器配置、选定身份和文件哈希。
- KiloKB 服务需提供 `carla_mvp` 的 `v1` 快照。三个来源文档以原始 Git 文件字节入库，所提供的代次必须与清单计算出的代次一致。

```sh
python -m pip install -r examples/carla_workbench/requirements.txt
python -m examples.carla_workbench manifest --repo . --commit v0.1.0 --output work/carla/manifest.json
```

已有快照时可以直接用它的清单和代次。首次构建需在 KiloKB 服务环境发布清单，再用 `KILOKB_SNAPSHOT_DB` 指向该数据库，运行 `python -m uvicorn kilokb.api:app --host 127.0.0.1 --port 8766`。 [增量索引步骤](../../README.md#增量索引与版本快照)

将以下命令的变量替换为实际路径和 `active_generation`。

```powershell
$runs = '<原始运行根目录>'
$manifest = '<已发布清单的路径>'
$generation = '<active_generation>'
$inputArgs = @('--runs', $runs, '--selection', "$runs/common-window.json", '--manifest', $manifest,
               '--generation', $generation, '--endpoint', 'http://127.0.0.1:8766', '--workspace', 'work/town01')
python -m examples.carla_workbench run @inputArgs --pause-after-evidence
$result = python -m examples.carla_workbench run @inputArgs --resume | ConvertFrom-Json
python -m examples.carla_workbench audit --runs $runs --manifest $manifest --report $result.json --expect examples/carla_workbench/town01-rubric.json
```

直接执行 `run` 可一次完成。暂停后用相同输入执行 `--resume`，从 SQLite 保存的下一节点恢复，复用已获取的检索证据。同一任务保留一份 JSON 和一份 Markdown，重复恢复核对文件内容。证据缺失、输入不兼容或原始文件校验失败时写出 `needs_review`，退出码为 2。

## 报告与验收

JSON 保存各节点耗时、已完成的检索请求、trace ID、结构化观察结果和候选解释。每个数字连接到原始 attempt 的 Parquet 帧窗与 SHA-256。碰撞同时引用事件和官方 criterion，复跑命令来自相同 attempt 的 `replay.json`。Markdown 提供固化提交的文档原文链接，完整哈希和命令保存在 JSON。

五项 rubric 覆盖同口径配对、原始数据回算、固定版本引用与复跑参数、候选解释的证据支撑、缺口与补测。诊断用规则形成结构化描述，因果解释保留为带证伪条件的候选项。最后两项用代码检查规则及独立的 Town01 验收标签，真实任务的标签来自既有 [重复运行案例](../../docs/carla/town01-repeat-case.md)。

`audit` 从磁盘重新计算原始帧、复核所有引用，再对照报告。可以在 KiloKB 服务停止后执行。真实结果使用既有的 4 次原始运行。GitHub CI 用明确构造的合成数据验证中断恢复、零重复发布、错代次、缺证据、篡改引用或数值，以及帧文件损坏。

```sh
python -m pytest -q tests/test_carla_workbench.py
```
