# DeiT L7/t099：注入后 CUDA 718 与原记录离线验证

## 原因与阶段

本次控制器在 DeiT 最后一个身份 L7/t099 停止，之前已有 2,803 份结果。
服务器未重启，项目卷仍有约 620 GiB。原运行
`run_L7_gpu0_1794055108654534944` 已完成 CPU 候选的初始 10k 推理、L2
驻留测量、地址快照、两类故障采样，并进入正式 GPU 注入。

候选的 Host DRAM 有 174 个变化位；SRAM 有 3 次源翻转、0 个读取可见位。
候选 SHA-256 为 `f0c1a9ca62423dfdf0c873cf32d7e58dbe2bdb2c8fac189231f69ab959d32bd2`。
GPU seed 为 14163664773121640673。日志证明 2,081 个 GDDR 翻转已执行，
随后第 0 张图片前的 3 个 L2 翻转执行完毕，首次受 GPU 注入影响的推理报：

```
GPU_M2D_G1_5_FAIL: synchronize inference stream failed: invalid program counter
```

CUDA 12.4 本机 `include/driver_types.h` 将其列为 `cudaErrorInvalidPc=718`，
并说明其使进程的 CUDA 状态不一致，需要结束并重新启动进程。

此错误发生在 GPU 注入之后，不能归入前两次的 `HOST_PROCESS_FATAL`。
旧 G5 producer 的进程死亡识别仅接受 illegal memory access 和 invalid address
space 两类字符串；其余退出形状一律 fail-closed。因此原 summary 保留
`FAIL_CLOSED`，G10 当时将它留作未分类并停止队列。

## 原试验的独立离线核验

新增 `tools/g10_host_gpu/gpu_death_recovery.py`，只读取已保留证据。原 G5 文件、
GPU runner、注入/采样/测量逻辑均未改动，不更换 candidate、seed 或试验身份。
在私有离线模块实例中，复用原 G5 的死亡形状检查，识别这一条精确 CUDA 主错误。
只有单 trial、单段、零已完成前缀、唯一打开的首个 trial、完整 GDDR 翻转集、
第 0 张图片的完整 cache 翻转前缀、退出码 1、零观察器丢失且进程已清理才适用。

核验覆盖：

- 按原 storage manifest 逐文件 SHA 校验，原始 summary 和全部原始文件保留。
- 从原观察器事件重建 gate ledger 和 VA→PA map，序列化后与原 map 精确一致。
- 用原 GDDR 表重建 snapshot，manifest/物理关联和原快照一致。
- 原 level 和 seed 重建 GDDR 计划及其 CSV，逐项/逐字节一致。
- 原 L2 binary map、neutrality、质量门限、驻留规则、类别及原 seed 重建 cache
  时间计划，CSV 与原文件精确一致。计划共 20,809 个位置；只有第 0 张图片前的
  3 个实际执行，后续计划没有执行，不能宣称全部注入完成。
- 原主存翻转日志的顺序、地址、目标、XOR mask 和 before/after 位值读回，以及
  首张图片的 3 个 cache 翻转地址、时间和位值均与原计划一致。
- 原 G5 的已完成前缀 CSV、trial/event 结构、registry 稳定性、单 GPU UUID、
  单 UVM 地址空间和零观察器丢失检查。

离线重建产物和验证器源码副本保留在原 trial 的 `gpu_death_verification/` 下。
源码副本独立留存，避免以后修改工具源文件导致旧证书摘要失效。新证书明确标为
`GPU_POST_INJECTION_FATAL_OFFLINE_VERIFIED`，不将旧 summary 改写成 G5 成功。

G10 只在这些条件全部通过时把原记录发布为既有 `GPU_PROCESS_FATAL`，排除精度
均值并计入 GPU 注入后的 crash。其他未知退出、Host 阶段错误、丢事件、计划或
地址不一致仍停止。新的首图事件测试包含 CACHE_FLIPPED 本来不含 allocation_id
的格式，通过原计划和已验证 registry 的精确 VA 关联，不虚构这个字段。

19 项 Host/GPU/存储测试、3 项 L2 缺失测试、6 项新死亡验证测试和 4 项清理测试
均通过，原 G5 self-test 通过。新测试拒绝错误阶段、未完成翻转集、错误位值/地址、
缺少 cache 翻转、未知主错误和注入后已结束的 trial。

## 发布与续跑

原 trial 已直接发布，发布工具显式禁止启动新的 GPU 测量。原 G5 source、
原 summary 和以前的 2,803 份结果均不变。原始 GPU 错误与离线证书同时保留，
没有用重跑结果替换该随机身份。

四个已处理模型现各有 700 个身份。为减少重启时反复读取旧逐图结果的开销，
在核验完成模型的全部结果摘要、各档身份计数、合法状态及冻结配置后，续跑入口
只选择仍有请求未处理的 Swin 和 ViT。待跑 trial 仍走原现场测量和独立验证，
整个队列结束后照常执行 `analyze.py --verify-evidence` 的全量证据检查。
该选择不改变 4,200 个预登记身份，也保留此前用户确认的协议缺失记录。

恢复目录：
`artifacts/g10_host_gpu/trials/deit_small_patch16_224/L7/t099/invalid_pc_recovery/`。
`before.json` 保存恢复前摘要，`published.json` 记录无重跑发布，
`resume_selection.json` 记录已完成数量和选中的剩余模型；实际后续运行核验见
`resumed.json`。会话仍为 `g10_joint`。

## 续跑实测

新控制器 PID 941482 已进入 Swin。新的 Swin L1/t001 完成原 10k 推理，
`G5_CAMPAIGN_VERIFIED`、零观察器丢失，结果 `SDC_TOP1`、Top-1 81.12%。
原 t099 和新 Swin 试验的全部结果引用及 GPU 存储清单文件均经完整 SHA 核验。
恢复前 2,803 份结果、五份冻结配置、原 G5 producer source、原 t099 summary
和 Host 计划不变。核验时共 2,805 份记录，四个模型各 700 个身份，
剩余 Swin/ViT 队列继续运行。
