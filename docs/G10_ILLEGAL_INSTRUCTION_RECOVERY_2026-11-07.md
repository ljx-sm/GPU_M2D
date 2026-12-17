# DeiT 初始推理非法指令的分类与续跑

## 原因

控制器在 DeiT-S L1/t026 停止，报 `Unclassified GPU/tool failure`。本次未发生
服务器重启或空间耗尽；检查时项目卷仍有约 586 GiB，GPU 0 空闲。

原 GPU 尝试为 `run_L1_gpu0_1794000898826225215`。Host 候选由 4 个 DRAM 位变化
生成，SRAM 源翻转为零，候选 SHA-256 为
`e812e894fd07f9efd95e37e24687fa3c757ba6b45b465d6582f07d147258ff79`。
反序列化及执行上下文建立成功；首次无 GPU 故障的 clean pass 开始后，出现：

```
GPU_M2D_G1_5_FAIL: synchronize inference stream failed: an illegal instruction was encountered
```

观察器丢失为零，子进程退出码为 1 并已清理；尚未完成 clean pass、尚未进行
L2 驻留测量，也未到 GPU 故障注入门控。原分类器已有非法访存、device assert
等 `HOST_PROCESS_FATAL` 分支，但遗漏 CUDA illegal instruction 的主报错。
因此科学失败未被分类，队列按既定保护机制退出。

## 复核与修复

使用原冻结 runner，固定顺序运行一次 pristine 和一次同候选的 bootstrap 对照。
两者均不采样、不释放 GPU 故障，也不调用 L2 探针：

- pristine 完成 10k，类别及概率与冻结 golden 逐条一致。
- 同一候选在初始 clean pass 复现同一主错误，退出码 1、零观察器丢失、清理完成。

辅助 bootstrap 的 cleanup 字段位于 summary 顶层；诊断核验将这些字段适配为
单段结构后复用分类检查。首次审计因未适配该辅助格式而拒绝发布，随后只重读了
已完成的两份对照，未挑选或重新执行对照。正式 campaign 的结构要求保持原样。

`run.py` 新分支仅接受该主同步错误，并要求非零 Host 损伤、单个 fail-closed
trial、零事件丢失、clean pass 已开始而未结束、未进入 L2 或 GPU 注入、退出码
前后均为 1、子进程已清理。不匹配仅在析构时出现的 secondary CUDA 报错。

18 项 Host/GPU/存储检查及 3 项 L2 缺失检查通过。新增测试覆盖正例，以及
零 Host 损伤、观察器丢失、工具错误、clean pass 后/L2 中/GPU 注入后错误、
仅析构报错、其他退出码和子进程未清理等反例。

原正式尝试直接归入既有 `HOST_PROCESS_FATAL`，属于 GPU 故障注入前的 Host
引擎损伤结果；不计为 GPU 注入后的 crash，也不计为协议缺失。发布工具显式
禁止重新启动正式 GPU 测量。候选、seed、原 summary 和原始日志均保留。

恢复前 2,131 份结果及五份冻结文件的摘要核验不变。本次仅补充分类器及回归
测试，未修改 GPU runner、故障模型、BER、门限、100 trials 或 10k 图片口径。

全部对照、修复前代码、原结果摘要和发布证明位于：

`artifacts/g10_host_gpu/trials/deit_small_patch16_224/L1/t026/illegal_instruction_recovery/`

正式控制器继续使用原 `g10_joint` 会话。实际续跑核验见该目录 `resumed.json`。

## 续跑验证

控制器 PID 895854 已越过原断点。新的 DeiT L1/t027 完成原 10k 图片，
`G5_CAMPAIGN_VERIFIED`、零观察器丢失，结果 `SDC_TOP1`，Top-1 为 78.66%。
t026 原 summary/Host 计划及恢复前 2,131 份结果摘要完全不变；t026/t027 的
引用证据和存储清单内原始文件均已完整 SHA 校验。核验时共 2,133 份记录，
原 tmux 会话与控制器继续运行。
