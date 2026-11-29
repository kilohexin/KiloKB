# Town01 跟车场景与仿真配置

知识发布标签为 `v1`，对应 `carla-0.9.15+sr-0.9.15+metrics-mvp-1`。场景使用 CARLA 0.9.15 的 Town01 和 ScenarioRunner v0.9.15 的 `FollowLeadingVehicle_1`。该场景的固定 XML 与 Python 行为树来自 ScenarioRunner 提交 `d12d8bb788201ebf6f03e55b9c5169f9dcb2ea87`。

## 同步仿真与录制

世界运行于同步模式，固定时间步长为 0.05 s，物理子步最大 0.01 s。正式场景由 ScenarioManager 负责步进，创建场景前由运行器推进初始化。比较从每个 attempt 的首个已采集场景帧对齐。录制开始后保存原始 recorder 文件和逐帧 Parquet 表，表中保留仿真帧号、时间戳和 actor 状态。

## 对照参数

固定种子 17、相同出生点和天气。自车控制器读取仿真 actor 真值，目标距离等于基础跟车距离加自车速度乘以 0.7 s。baseline 将基础距离设为 15 m，candidate 设为 8 m。各次运行启动独立服务进程，运行级报告分别保存官方结束状态与超时标志。

[CARLA 0.9.15 同步与时间步长](https://carla.readthedocs.io/en/0.9.15/adv_synchrony_timestep/) · [CARLA 录制 API](https://carla.readthedocs.io/en/0.9.15/adv_recorder/) · [场景 XML](https://github.com/carla-simulator/scenario_runner/blob/d12d8bb788201ebf6f03e55b9c5169f9dcb2ea87/srunner/examples/FollowLeadingVehicle.xml) · [场景实现](https://github.com/carla-simulator/scenario_runner/blob/d12d8bb788201ebf6f03e55b9c5169f9dcb2ea87/srunner/scenarios/follow_leading_vehicle.py)
