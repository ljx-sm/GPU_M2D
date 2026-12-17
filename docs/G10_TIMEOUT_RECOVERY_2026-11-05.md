# G10 前置推理超时与清理异常修复（2026-11-05）

队列在 ResNet-50 L5 t090 停止，此前已有 501 个验证结果。磁盘和 inode 充足：
检查时项目盘可用约 138 GiB，本机临时盘约 146 GiB。

## 原因

原始 attempt 于 01:10:05 创建，01:10:15 已写出 GPU binding mapping，直到
03:10:20 外层控制器退出，总历时约 7,215.1 秒。CPU 故障候选含 121 个可见 DRAM
翻转。该进程没有产生 GPU `work.csv` 或 `cache_work.csv`，未进入 GPU 故障注入。

受损候选未完成前置推理，触发既定 7,200 秒 campaign-gate 超时。旧清理代码先等
SIGTERM 2 秒，再发 SIGKILL 并等 2 秒；第二次 wait 再次抛出 TimeoutExpired，覆盖
原有错误，并跳过 observer.close 和 harness 日志写入。G5 因此未生成 summary，
G10 在检查 summary 数量时退出。异常不是磁盘满，也不是新的 GPU 注入故障。

## 修复

- stdout 随读取实时写入 harness.log，后续清理异常不再导致此前日志全部丢失。
- SIGKILL 后给予最多 30 秒收尾等待，并显式记录清理超时和子进程最终存活状态；
  **正式 campaign-gate 超时仍为 7,200 秒**。
- 清理超时本身不会跳过 observer 关闭和日志保存；若旧 GPU 子进程仍存活，仍按工具
  异常停止，不能把它记成已解析 Host 失败后继续启动下一进程。
- 没有 summary 的部分 attempt 会给出明确错误，不自动覆盖日志或盲目重跑。
- 4 项新增清理回归测试、16 项 G10 回归测试和原 G5 self-test 通过。

注入模型、BER、seed、候选 mask、10k 图片、GPU kernel 和故障恢复门控均未改变。

## 独立确认与断点恢复

在同一 GPU 上进行无 GPU 故障、无 L2 探针的独立诊断：

- 原始引擎完整执行 10k，预测与冻结 golden 逐条一致。
- 同一受损候选进入 `CLEAN_PASS_BEGIN` 后未完成该遍历，在辅助诊断的 120 秒门限
  下复现超时。新清理路径正常保存 summary，观测丢失数为零，子进程最终已退出。

120 秒只用于这次辅助确认；t090 正式失败的判定依据仍包含原始超过 7,200 秒的
运行记录。结合原始 mapping、无 GPU 注入 work 的现场及独立复现，将原始 t090
恢复为既有类别 `HOST_TIMEOUT`，不换 seed、不重跑 GPU 故障样本，也不计为 GPU crash。

旧原始 harness、observer 输出及 summary 确已因旧清理错误未保存，恢复时没有伪造
补写。该条 result 明确记录其证据来源和缺失，依据保存的原始 console/时间/映射与
新的独立诊断共同确认。原始 observer lost count 未知，没有把诊断的零丢失冒充
原始观测。此条不带原始 `gpu_summary`，保留专门的 `outcome_provenance`。

证据位于 `artifacts/g10_host_gpu/trials/resnet50/L5/t090/`：

- `gpu.log`、`gpu/`：原始 console 与 binding mapping，原样保留。
- `timeout_diagnostic/`：原始引擎对照、受损候选复现及摘要。
- `timeout_recovery/proof.json`：原始时长、命令、来源及恢复规则。
- `timeout_recovery/existing_results.json`：恢复前 501 个结果的 SHA。
- `result.json`：恢复后的 `HOST_TIMEOUT`，精度为空、无 GPU 注入。

可审查的恢复入口为 `tools/g10_host_gpu/recover_legacy_timeout.py`；它拒绝覆盖已有
结果，且必须同时满足原时长、命令、候选身份、无 GPU work 和独立诊断等条件。
后续正常超时将通过修复后的标准路径自动收录，无需该旧版本恢复入口。
