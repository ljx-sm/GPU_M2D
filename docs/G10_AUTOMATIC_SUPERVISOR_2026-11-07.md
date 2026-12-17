# G10 自动审查与续跑

2026-11-08 补充：仅因物理页超出G3已测范围而在注入前被拒绝时，可在固定一次
无故障bootstrap通过原表覆盖后，有界恢复同一身份一次；不外推表内容，重测全部
现场映射/驻留，其他映射错误仍审查。见 [物理表覆盖恢复记录](G10_TABLE_COVERAGE_RECOVERY_2026-11-08.md)。

2026-11-08 后续补充：原 runner 的固定独立进程无探针对照可确认跨进程 Host
参考变化，并在既有 `HOST_UNSTABLE_REFERENCE` 下单列 scope。条件、证据及
Swin L5/t076 的实际恢复见 [跨进程参考恢复记录](G10_CROSS_PROCESS_REFERENCE_RECOVERY_2026-11-08.md)。

## 本次中断与恢复

Swin-T L2/t036 的 CPU 受损候选包含 19 个 DRAM 可见位变化。首次参考推理触发
CUDA 717：`synchronize inference stream failed: operation not supported on global/shared address space`。
原观察器丢失为零，进程自然退出码为 1，清理完成；尚未完成初始推理，没有开始
L2 测量，也没有到达 campaign gate 或开始 GPU 故障注入。

原 `host_failure()` 已识别同阶段的 CUDA 715 和 716，漏掉了 717。本次仅补充该
主错误字符串，保留阶段、候选损伤、退出码及清理检查，收录为 `HOST_PROCESS_FATAL`。
原 G5 摘要继续保留 `FAIL_CLOSED`，没有重放原 GPU 科学样本或覆盖原始摘要。

固定无 GPU 注入对照：原始引擎完整推理 10k，预测与冻结 golden 一致；同一受损
候选再次在首次推理阶段崩溃，主错误为 CUDA 700。该错误码差异被明确保留，没有
通过追加重复挑选特定错误码。恢复前 **2,939** 个结果和五份冻结配置的 SHA 不变。
证据：`trials/swin_tiny_patch4_window7_224/L2/t036/address_space_recovery/`。

## 自动处理范围

| 历史情况 | 自动处理 |
| --- | --- |
| 已识别的 Host 加载、Context、接口、首次执行致命错误和正式 7200 秒超时 | 保留原证据，按原 Host 类别收录，继续下一身份，不补抽成功样本 |
| 正式超时且清理等待超时，子进程后来退出 | 等待并现场核验终态、原 GPU UUID 和 GPU 空闲，保留原摘要，单独保存证书并收录原 HOST_TIMEOUT，不重放样本 |
| GPU 完整摘要已生成，结果未发布或持久提交未结束 | 校验并提交原文件，通过原生产路径发布，禁止重启 GPU 科学样本 |
| 注入后已支持的 CUDA 718 首张推理致命错误 | 由现有离线验证器复核地址、种子、故障计划及实际翻转后记 GPU crash，不重放注入 |
| 有明确共卡干扰记录，且尚未注入 | 沿用既有归档及等待空闲规则，使用原候选和种子重测 |
| 单一 L2 顺序效应或模糊区门限拒绝 | 固定 pristine→candidate→pristine→candidate 四轮无注入对照；全部通过才允许原身份恢复一次；再失败则审查 |
| 候选反复仅违反模糊区 0.50% 门限，原始引擎均通过 | 沿用用户已确认的 `GPU_RESIDENCY_UNSUPPORTED` 单列协议缺失规则 |
| 项目盘低于 32 GiB 余量 | 等待空间恢复，不删除模型、数据或科学证据 |
| GPU 被占用、驱动暂不可用 | 记录并等待，不结束他人进程、不重置 GPU |
| 重启清空 `/tmp` | 校验重连/重建原派生输入，由冻结 mask 重建原候选，保留完成的 CPU 计划 |
| 重启留下无摘要的 GPU 部分测量 | 仅在 boot ID 证明重启、持久日志证明前置阶段，且不存在任何 GPU work/release 文件时，归档后按原身份恢复一次 |
| 重启留下无候选且未完成的 CPU 原生计划 | 归档未完成文件，沿用原身份准备；已完成计划由原校验器读取 |
| 未知错误、已注入却无可验证结果、观察器丢失、映射/恢复失败、代码或证据 SHA 变化 | 写入持久审查报告，停止自动启动，不猜测结论或盲目重试 |

脚本执行固定规则，不会自行改代码、故障模型或统计口径。用户本次明确授权自动
审查与续跑，因此此前手工进行的有界前置测量恢复被纳入自动规则。BER、每档
100 个身份、10k 图片、GPU kernel、采样、现场物理映射、每进程驻留测量、中性
验证和全部原门限保持不变。普通推理/L2 测量时日志安静不会被当作超时，正式
7200 秒门限保持原样。

## 常驻与开机启动

`supervisor.py` 使用 supervisor 锁、原 campaign 锁和项目工作进程检查。已有手动
控制器持锁时只监测，退出后才审查续跑。新控制器只选择尚未完成 700 个身份的
模型。已发布结果由递增 SHA 清单保护。所有身份处理完后完整校验 evidence，保存
实际完成状态和协议缺失信息，然后退出。

守护程序运行于 **`g10_watchdog`**。用户 cron 的 `@reboot` 和每分钟一次的
`ensure` 负责拉起；已有守护进程时直接返回，不重复启动。无需保持聊天或 SSH
连接。安装保留已有 crontab，并保存安装前文本。

```bash
# 自动审查会话；当前已有的手动控制器仍可在 g10_joint 查看。
tmux attach -t g10_watchdog

# 状态及最近已发布进度。
/usr/bin/python3 -B tools/g10_host_gpu/supervisor.py status

# 暂停自动启动/续跑，已运行控制器继续工作。
# 要手动结束整个实验，先执行此命令，再停止正式控制器。
/usr/bin/python3 -B tools/g10_host_gpu/supervisor.py pause

# 重新启用。此命令不会绕过未知错误审查报告。
/usr/bin/python3 -B tools/g10_host_gpu/supervisor.py enable
```

主要文件位于 `artifacts/g10_host_gpu/watchdog/`：

| 文件 | 内容 |
| --- | --- |
| `baseline.json` | 冻结配置、已审查代码/二进制、初始结果的 SHA |
| `published_hashes.json` | 已发布结果的递增 SHA 清单 |
| `status.json`、`events.jsonl` | 状态、进度、空间及状态变化 |
| `gpu_occupancy.jsonl` | 每五秒一次 GPU 0 占用采样，不能排除更短干扰 |
| `recoveries.jsonl` | 自动恢复动作及 trial、类别、证书 |
| `review_required.json` | 未知错误、调用栈、保留证据和停止启动的状态 |
| `cron_installation.json`、`installation/` | 原 crontab、安装文本和安装摘要 |
| `completed.json`、`final_verification.log` | 最终证据检查及实际完成状态 |

原始 GPU 文件继续保存在持久盘，控制台追加到 `formal.log`。自动归档先保存事务
记录，若恰在移动文件时重启，先完成归档和身份绑定，再启动前置测量。
被冻结的执行代码修改后需要审查，论文 Markdown 编辑不属于这项校验。
删除自动启动时，使用 `crontab -e` 仅移除 `BEGIN/END GPU_M2D_G10_SUPERVISOR`
块，避免覆盖后来添加的其他计划任务。

## 验证

回归覆盖注入阶段边界、事件丢失、清理、候选重建、存储提交、缺失统计、单实例
锁、手动控制器接管、结果修改检测、归档中途重启、原生完成计划保留、未知错误
停机、cron 条目保留和项目孤儿进程检查。

另将真实 t036 原始证据复制到隔离临时目录，执行自动恢复模块，成功发布
`HOST_PROCESS_FATAL`；生产发布器的代码禁令确保没有启动 GPU 注入子进程。
原正式目录的结果和摘要 SHA 不变。证明：`watchdog_validation/offline_integration.json`。

共 **46 项**相关回归检查通过。真实续跑已完成 L2/t037 至 t044，原始 t036
没有重放。另在守护程序处于暂停且没有实验子进程时结束它，随后仅等待 cron：
**32.05 秒**后守护程序自动重新拉起，正式控制器 PID **1840772** 始终不变。
证明：`watchdog_validation/restart_test.json`。这验证了守护程序退出后的自动恢复；
未为测试而重启服务器，开机入口由已安装的 `@reboot` 配置负责。

本机 `crontab` 会截断超过 100 字符的配置文件参数，安装器因此使用相对于实验根
目录的短路径；原文件及 SHA 继续保存在持久盘。修复和基线审查记录位于
`watchdog/installation/reviewed_short_path_fix.json`。

2026-11-08 补充延迟清理终态核验，并使 cron `ensure` 锁竞争安静返回。
实际 t028 恢复及 54 项检查见 [延迟清理恢复记录](G10_DELAYED_CLEANUP_RECOVERY_2026-11-08.md)。
