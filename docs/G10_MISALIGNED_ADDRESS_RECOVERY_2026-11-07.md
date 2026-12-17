# DeiT L2/t021 地址未对齐错误与队列恢复

## 原始停止原因

控制器在 DeiT-S L2/t021 报 `Unclassified GPU/tool failure` 后退出。
本次没有服务器重启、磁盘耗尽或未清理的试验进程。该身份的 Host 候选包含
20 个 DRAM 位变化，SRAM 源翻转及读取可见位均为零。候选 SHA-256 为
`23d9178e4d74c9224708fff420ce89bafca6ffb9b96396e7bd09a2607e759539`。

原运行 `run_L2_gpu0_1794021040084327494` 完成反序列化、上下文建立和绑定，
在第一次无 GPU 注入的 clean pass 中报：

```
GPU_M2D_G1_5_FAIL: synchronize inference stream failed: misaligned address
```

观察器丢失为零，子进程退出码 1，清理前后均未存活。clean pass 尚未结束，
L2 驻留测量、campaign gate 和 GPU 注入均未开始。原始输出已完整提交到项目。
上一次增加的初始 CUDA fatal 分支仅识别 illegal instruction，尚未包含本次
misaligned address，因此保守地将它留作未分类并停止队列。

## 分类修复与验证

将两种已观察到的初始 CUDA 主错误放入同一个明确的允许列表，保留原有的
非零 Host 损伤、单 trial、单段、零事件丢失、退出码前后均为 1、进程已清理、
clean pass 开始但未结束、尚未开始 L2 或 GPU 注入等条件。只匹配完整主错误行，
不根据 TensorRT 析构时的 secondary CUDA 报错归因。

19 项 Host/GPU/存储检查及 3 项 L2 缺失检查通过。两种主错误均覆盖接受正例，
以及拒绝零 Host 损伤、观察器丢失、工具错误、错误阶段、仅析构报错、其他退出码
和未清理进程等反例。GPU runner、故障模型、BER、门限、100 trials、10k 图片和
统计类别不变。

使用原 runner 的 bootstrap 模式按固定顺序进行 pristine 和同一受损候选对照，
不采样或释放 GPU 故障、不调用 L2 探针。原始引擎已完成 10k 且与冻结 golden
逐条一致。检查最初看到 GPU 0 利用率约 100%、无计算进程；pristine 完成后
读数恢复 0%，无需据此重启或重置 GPU。

恢复前 2,226 个结果及五份冻结文件摘要核验不变，原 t021 文件按存储清单完整
SHA 校验。修复前代码、对照、原摘要及恢复核验位于：

`artifacts/g10_host_gpu/trials/deit_small_patch16_224/L2/t021/misaligned_address_recovery/`

同一受损候选在辅助 bootstrap 中复现同一完整主错误行；两份对照均零观察器
丢失且无 GPU 故障注入。复核完成后，原正式尝试直接发布为既有
`HOST_PROCESS_FATAL`，表示 Host 引擎损伤导致的初始执行致命错误，不计为 GPU
故障注入后的 crash 或协议缺失。发布工具显式禁止重启正式 GPU 测量，原候选、
seed、summary 和日志不变。

控制器已在原 `g10_joint` 会话重启，PID 212047。恢复时只校验、跳过已完成
身份，从 t022 继续。最终实测核验见该目录 `resumed.json`。

新 t022 已完成完整 10k 推理，`G5_CAMPAIGN_VERIFIED`、零观察器丢失，结果
`SDC_TOP1`、Top-1 78.29%。t021/t022 的引用证据及 GPU 存储清单内全部文件
均通过完整 SHA 校验。恢复前 2,226 份结果及五份冻结文件摘要不变；原 t021
summary 与 Host 计划不变。核验时共有 2,228 份记录，控制器继续运行。
