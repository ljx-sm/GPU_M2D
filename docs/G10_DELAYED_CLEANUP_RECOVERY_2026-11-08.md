# Swin-T L4/t028：正式超时后延迟退出的恢复

## 原始失败

该候选包含 87 个 CPU DRAM 可见位变化、0 个 SRAM 可见位变化。原 runner
在引擎初始化阶段停止推进，没有到达 `BINDINGS_READY`、首次推理或 campaign gate。
原始 7,200 秒门限触发后，G5 执行既有终止/清理流程，但等待结束时子进程仍未退出。
原始摘要记录 `campaign_gate_timeout=true`、`runner_cleanup_wait_timeout=true`、
`runner_alive_after_cleanup=true`，自然退出码未知，观察器丢失为零。

G10 因不能在旧 GPU 子进程仍可能存活时继续启动而停止。守护程序继续等待相关
工作进程退出；之后 GPU 0 空闲且原 PID 2567484 已不存在，但恢复器仍直接根据
历史 `runner_alive_after_cleanup=true` 抛出永久审查异常，没有补充现场退出核验。
自动守护处于运行状态，其保护性停止造成队列未继续。

原始 summary 的 SHA-256 为
`8251b873e24af81f226d96e2241aa3a373e5600f1d5a0a277cf77669a7f196db`，保持不变。
全过程没有 GPU fault work、release 或注入事件，不记作 GPU crash/DUE/SDC。

## 修复

新增 `tools/g10_host_gpu/late_timeout.py`。只有同时满足以下证据才收录：

- 原摘要明确记录单 trial、7,200 秒正式超时及清理等待超时，观察器丢失为零，
  CPU 候选有实际损伤；原运行总时长至少 7,200 秒。
- 原 harness 的 PID/TGID、摘要、观察器数量和全部原始文件摘要一致。
- 未到 campaign gate，没有注入事件，也没有生成 GPU work/release 文件。
- 在服务器 PID 命名空间重新核验原进程已不存在或成为终态，并核验原 GPU UUID
  一致且 GPU 0 无计算进程。普通运行、睡眠或 D 状态不能冒充终态。

原始 G5 摘要、日志、Host mask、候选 SHA 和 GPU seed 不修改。单独保存后续
退出确认和原证据的绑定证书，在内存中将“已确认退出”交给原 Host 分类器，
收录 `HOST_TIMEOUT`。未知的最终退出码继续记为未知，不补造 -9 或其他退出码。
该样本占用原登记名额，准确率为空，没有重新运行 GPU 科学样本。

原进程仍存活或 GPU 清理暂不可观测时，守护程序保持等待状态，不能直接继续，
也不会仅因为这个已识别的延迟清理状态生成永久审查报告。其他未知错误仍按原规则
停止。另将并发 `ensure` 启动锁竞争改为安静返回，避免正常 cron 竞争写出 traceback。

## 验证与实际恢复

共 54 项相关回归检查通过，新增检查覆盖延迟超时边界、进程终态、D 状态、
GPU UUID、GPU 空闲及私有 PID 命名空间误判。将真实 t028 原文件复制到隔离
目录后，自动恢复模块成功以原证据离线发布 `HOST_TIMEOUT`，没有启动 GPU 注入。

恢复前 3,131 个已发布结果、五份冻结配置及原 Host/summary 的 SHA 保持不变。
原审查报告保留于 `delayed_cleanup_recovery/review_required.original.json`。
审查更新基线后，守护程序自动收录真实 t028 并启动剩余 Swin-T、ViT 控制器。

证据均位于：

`artifacts/g10_host_gpu/trials/swin_tiny_patch4_window7_224/L4/t028/`

- `delayed_cleanup/verification.json`：原始超时与后续实际退出的独立证书。
- `delayed_cleanup/sources/`：证书使用的验证与分类源码副本，后续修改工具不会
  改变本条结果的证据。
- `delayed_cleanup_recovery/`：恢复前清单、旧源码、旧审查报告、隔离验证和基线审查。
- `result.json`：真实收录的 `HOST_TIMEOUT`，保留原 FAIL_CLOSED 摘要引用。

本次新控制器由 `g10_watchdog` 启动，实时输出在该会话和既有 `formal.log` 中；
旧 `g10_joint` 窗口保留先前控制器的退出信息。

恢复后新执行的 t029 已按标准路径发布为 `HOST_PROCESS_FATAL`，这是一次有效的
Host 故障实验结果；随后 t030 已创建新的正式 GPU 运行。新 t029 的引用证据全部
通过 SHA 校验，继续运行的证明保存为 `delayed_cleanup_recovery/continued.json`。
