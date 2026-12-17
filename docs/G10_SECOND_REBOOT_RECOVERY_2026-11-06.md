# G10 第二次服务器重启后的续跑（2026-11-06）

服务器于 2026-11-06 02:48 PST（10:48 UTC）再次启动，原 `g10_joint` 会话及
控制器消失。恢复时 GPU 0 的 UUID、驱动与既有实验一致，GPU 0 无其他计算进程，
HugeTLB 共 2,500 页且均空闲；项目盘仍有约 661 GiB 可用空间。

本次已有 1,408 份正式记录：ResNet-50 和 MobileNetV3 各 700，其余四模型各 2。
其中保留此前用户确认的 1 份 L2 测量协议缺失。恢复前结果摘要、关键冻结文件
摘要及控制台摘要保存在 `artifacts/g10_host_gpu/reboot_recovery/20261106_0648_restart/before.json`。
该目录为本次恢复标识；实际启动时间以上述 `last -x` 记录为准。

上一轮增加的持久存储保住了四份输入缓存和未发布的 GPU 测量。本次只校验完整
payload 并重新连接冻结的 `/tmp` 路径，未重新预处理图片或改变 runner。

断点 EfficientNet-B0 L1/t001 的原 GPU 运行
`run_L1_gpu0_1793956352779447374` 已在重启前完成：
`G5_CAMPAIGN_VERIFIED`、10k 图片、观察器丢失为零。恢复工具使用原生产验证和
发布路径，同时显式禁止启动 GPU 子进程；提交 38 份原始文件后，发布为
`SDC_TOP1`、Top-1 **76.99%**。没有重复注入，没有重抽 Host 故障，原 summary
SHA 不变。详见恢复目录 `recovered_trial.json`。

还有 16 个 Host 目录没有最终 manifest。其中 7 个原生 DRAM 计划已有完整
`completed` 状态、PFN 和位翻转证据；保留这些文件并从原生产校验路径恢复。
其余目录没有原生测量文件，继续按原身份准备。16 个目录的原外层日志已复制保留，
原文件摘要见 `unpublished_host_before.json`；7 个完整计划的 63 份原生文件摘要
核验不变，未重新分配或抽样这些已完成计划。

新 tmux 会话沿用 `g10_joint`。首次启动因缓存核验尚持有实验锁而被拒绝，未执行
GPU 试验；缓存完成后通过等待锁、补写原 t001 结果、运行原正式入口的顺序恢复。
BER、模型、seed、100 trials、10k 图片、GPU 探针/地址/驻留门控均不变。

当前原命令为：

```bash
bash scripts/run_g10_joint.sh --device 0 --host-workers 8 --formal-only \
  2>&1 | tee -a artifacts/g10_host_gpu/formal.log
```

恢复脚本为恢复目录 `resume.sh`，实际新进度以 `progress.json` 与该目录最终核验
快照为准。查看会话：`tmux attach -t g10_joint`，不要重复启动第二个控制器。

## 续跑实测核验

恢复后新执行的 EfficientNet L1/t002 已通过 `G5_CAMPAIGN_VERIFIED`，完整 10k
推理结果为 `SDC_TOP1`、Top-1 77.31%。其引用证据和存储清单内 38 个原始文件
均已逐字节 SHA 校验；原 t001 已保存的结果只补写一次，未重新执行 GPU。

最终核验时正式控制器 PID 为 1390778，会话存活，共 1,410 份记录。恢复前的
1,408 份结果及五份冻结文件摘要完全不变，6,946 个旧证据路径的完整 SHA 校验
通过，旧控制台前缀保留。七个完整 CPU DRAM 计划的 63 份原生文件也保持不变。
精确 UTC 时间、后续进度和空间快照见恢复目录 `summary.json`。
