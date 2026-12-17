# Engine 初始化阶段的 60 秒预算

用户于 2026-11-08 确认：受损 engine 若一分钟仍无法完成初始化，按 Host 超时
结束该登记 trial。此项属于明确记录的失败判定标准更新，故障模型、BER、mask、
seed、GPU kernel、GPU 映射/驻留/中性门限及每个成功 trial 的 10k 图片保持原样。

## 精确定义

- 从原生 `RUNTIME_BEGIN` 的 monotonic 时间开始，到 `BINDINGS_READY` 为止，
  覆盖 TensorRT engine 加载、执行上下文和绑定初始化，预算 60 秒。
- 图片缓存准备和 pre-allocation gate 之前的 prelude 不计入此预算。
- 观察器持续排空事件环；初始化完成后回到原 gate 等待函数，剩余的原 7200 秒
  预算继续生效。GPU 前置推理、L2 测量及正式 GPU 注入/推理没有统一缩为 60 秒。
- 超时只终止当前原生子进程，经原 G5 清理流程保存摘要和观察器数据；确认进程
  退出后才能进入下一 trial。若清理延迟，仍按既有终态核验规则等待。
- 有实际 Host 损伤、没有进入 GPU 注入且证据完整时收录 `HOST_TIMEOUT`，并记录
  `timeout_phase=engine_initialization`、`timeout_limit_seconds=60`。它表示超过
  实验预算，不声称该 engine 永远不可能完成初始化。

G5 新增可选参数 `--engine-init-timeout-seconds`，默认不启用，保留旧 GPU 运行入口
的默认行为。G10 对六模型统一传入 60。新结果绑定不可变策略文件
`artifacts/g10_host_gpu/policies/engine_init_60s_v1.json`。原始五份科学资产清单没有修改。

## 旧结果核查

已遍历既有日志：1,827 个完成初始化且有对应阶段记录的样本，均未超过 60 秒。
各模型最大值：ResNet 5.81 秒、MobileNet 4.35 秒、EfficientNet 0.74 秒、DeiT
1.33 秒、Swin 38.44 秒、ViT 0.18 秒。此核查包含完成初始化后继续推理或失败的
样本，不代表 1,827 次都成功完成 10k 推理。

没有证据表明新预算会将这些已完成初始化的样本改判为超时。未完成初始化的旧
样本仍保留原失败类别及旧 7200 秒协议来源，不静默改写。已有 3,140 个结果的
SHA 保持不变。审计文件为 `policy_change_60s/historical_audit.json`。

## 当前 t037 的现场处理

Swin L4/t037 在策略确认时已经挂起。先保存 Host/seed、原生 PID、RUNTIME 行
摘要、阶段和实际 elapsed，再通过 pidfd 终止该用户的原生进程，原 G5 父进程
继续保存原始 FAIL_CLOSED 摘要。观察器丢失为零，原进程最终退出码为 -15；
没有生成 GPU fault work、没有进入前置推理或 GPU 故障注入。

该次实际等待约 2551 秒，明确标记 `live_policy_adoption=true`，没有把原始时间
伪装成恰好 60 秒。以新预算收录 `HOST_TIMEOUT`，不重放该样本。
`init_timeout_intervention.json` 和独立证书保留新策略对这个正在运行样本的应用依据。

## 验证与部署

61 项相关测试及 G5 离线自检通过。新增真实 CPU 子进程测试覆盖初始化挂起、
初始化完成后继续运行超过短预算、prelude 不计时、自然错误退出不冒充超时，
以及阶段/观测丢失/损伤/预算不足时拒绝分类。优化 runner 的原验证仍通过。

已审查更新守护程序基线，记录于 `policy_change_60s/activated.json`。自动控制器
从 t038 继续，后续有效科学样本不补抽，所有历史结果和证据保持原样。

真实 t038 已完成初始化、进入 GPU 注入并按标准验证为 `GPU_PROCESS_FATAL`；
其结果绑定 60 秒策略，引用证据的 SHA 全部通过校验，队列已继续后续 L4 trials。
实际 G5 命令同时包含 `--engine-init-timeout-seconds 60` 与 `--timeout-seconds 7200`。
初始化正常完成后的 GPU 故障实验路径得以保留。
