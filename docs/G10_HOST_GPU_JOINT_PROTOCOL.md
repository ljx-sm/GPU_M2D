# G10：Host DRAM/L1D → GPU GDDR/L2 联合故障实验

用户于 2026-11-04 确认本协议的参数与时间口径。六个模型、INT8 TensorRT 引擎、ImageNet
10,000 张评测图片、预处理和 GPU 故障方法全部复用 G8 ρ=10 的正式实验。

2026-11-08 经用户确认，新增 RUNTIME_BEGIN→BINDINGS_READY 的 **60 秒引擎
初始化预算**，超时单列为 Host 初始化超时；其他阶段原门限保持不变。历史结果
保留原判定来源，新结果绑定版本化策略。详见
[一分钟初始化预算与旧结果核查](G10_ENGINE_INITIALIZATION_TIMEOUT_60S_2026-11-08.md)。

实现和运行入口见 [G10 工具说明](../tools/g10_host_gpu/README.md)。正式实验的实时完成
状态以 `artifacts/g10_host_gpu/analysis/summary.json` 为准；检查点通过不代表 4,200 个
联合 trials 已完成。

| 档位 | CPU DRAM BER | CPU SRAM 参考 BER | GPU GDDR BER | GPU L2 BER |
| --- | ---: | ---: | ---: | ---: |
| L1 | 1e-8 | 1e-7 | 1e-7 | 1e-6 |
| L2 | 5e-8 | 5e-7 | 5e-7 | 5e-6 |
| L3 | 1e-7 | 1e-6 | 1e-6 | 1e-5 |
| L4 | 3e-7 | 3e-6 | 3e-6 | 3e-5 |
| L5 | 5e-7 | 5e-6 | 5e-6 | 5e-5 |
| L6 | 7e-7 | 7e-6 | 7e-6 | 7e-5 |
| L7 | 1e-6 | 1e-5 | 1e-5 | 1e-4 |

每模型每档请求 100 个独立 Host 故障样本，共 4,200 个联合 trials。成功完成的 trial
推理全部 10,000 张图片。CPU 加载/执行失败的 trial 仍占请求名额，不补抽为成功样本。
ResNet 的 GPU 原等级 L3–L9 按 BER 对应上述 L1–L7，其他模型使用原 L1–L7。

CPU SRAM BER 定义在该引擎无故障反序列化窗口 T_D 上：

```
λ_D = −ln(1−BER_D) / T_D
λ_S = −ln(1−BER_S) / T_D
μ_D = −ln(1−BER_D) × Engine_ROI_bits
E_S = Σ_j(eligible_bits_j × residency_duration_j)
μ_S = λ_S × E_S
N_D ~ Poisson(μ_D), N_S ~ Poisson(μ_S)
```

这显式替代旧 CPU 实验的 k_sigma=30000；不同时施加旧速率比。每个新引擎独立采集
5 次无插桩计时和 5 次读取轨迹，按旧规则选择完整 canonical run，并归一化到无插桩
中位 T_D。缓存几何、驻留、77/18/5 空间事件及逐读取 XOR 传播沿用 REMU；主存沿用
真实 PFN、HugeTLB、domain-aware LPDDR4 逻辑地址模型及 90/9/1 事件。

CPU 可见错误经精确 Hamming 检查后交付候选引擎。每个候选使用新 GPU 进程、现场
VA→PA snapshot 和 L2 驻留图；不复用其他进程的物理地址。GPU 注入面、MobileNet
排除规则、SEU/MCU、ρ=10、采样、故障恢复和验证全部沿用现有实现。候选布局与原冻结
注入面不一致时保留协议异常，不绕过 R 或 allocation 验证。

始终保留两个参照：原始 clean Engine 的预测用于端到端 SDC 与真实标签精度；当前
Host 候选的无 GPU 故障预测用于现有 GPU 注入恢复和探针中性验证。

结果分别记录 Host 反序列化/接口/Context/执行失败、GPU 无效输出和 GPU
PROCESS_FATAL。基础设施错误和需要动态交付而尚不可表达的 SRAM 场景不得冒充 DUE，
不得通过换 seed 或重新抽样隐藏。精度同时报告正常完成 trial 的条件均值和失败记零的
全请求有效精度；所有失败比例使用请求的 100 个 trial 作分母。

若受损候选在 GPU 注入前违反原有输出一致性检查，独立诊断必须先证明：原始引擎的
无探针重复推理完全一致，而同一受损候选在无 GPU 注入、无 L2 探针的重复推理中不一致。
只有该证据完整时才记录 `HOST_UNSTABLE_REFERENCE`，单列为 Host 检测失败，不记为
GPU 崩溃；否则仍按未分类工具/协议异常停止。正式 GPU 的一致性门限保持不变。

2026-11-04 的全部 4,200 组 SRAM seed 预检：2,982 次计划源翻转，0 次 CPU 读取可见
翻转，0 个动态交付场景。该配置下，缓存故障在冻结的驻留/读取轨迹中全部被屏蔽，
静态交付引擎的实际损伤来自 DRAM。此结果不得被解释为 SRAM 没有源故障或普遍不敏感。

新代码和产物位于 `tools/g10_host_gpu/` 与 `artifacts/g10_host_gpu/`，旧实验保持原有身份。

Host 计划可以使用至多 8 个 CPU worker 并行准备，默认 8 个；每个 trial 的源计数、
事件类别与科学 seed 独立于调度顺序。GPU 仍逐 trial 串行运行。用户已明确授权在现有
固定科研 root 入口中添加受限 `g10hostdram` 分支，不修改 sudoers。GPU 编排器增加
清理前自然退出码和超时原因记录，用于区分 Host 失败与基础设施异常；空闲轮询缩短为
5 秒，原始对照的 bootstrap 也遵守空闲要求，空闲判定条件保持原样。

按用户确认的复用方式，正式运行只使用 `runtime/candidate.engine` 一个候选文件槽位。
CPU worker 只保存独立故障计划、XOR mask、预期 SHA 和 Hamming；轮到 GPU 执行时，
控制器从原始引擎重建该 trial 的候选，完整校验后交付 GPU。上一 GPU 子进程退出后才
覆盖槽位，每次从 clean 内容恢复，防止错误跨 trial 累积。所有故障证据和统计永久保留，
无需保存 4,200 份完整引擎；既有检查点备份保留用于诊断。

2026-11-04 的性能优化仅替换 CPU 统计、驻留记录、输入 SHA-256 和派生文件存储实现。
L2 阈值 440 cycles、每 SM 16、32B unit、every=1、auto stride、alternate=1、
10k 测量遍历、故障采样和全部恢复门控保持原样。所有可执行 GPU kernel 的 SASS
与原二进制完全一致。原 GPU runner 二进制保留，正式控制器仅在 18 项验证及证据哈希
通过后选择优化版，详见 [性能报告](G10_PERFORMANCE_OPTIMIZATION_2026-11-04.md)。

只在证据明确证明其他 GPU 计算进程干扰、且尚未到达 GPU 注入阶段时，允许保存整次
被拒绝尝试后，以相同候选与 GPU seed 重新等待空闲和测量。此类环境拒绝不计 DUE，
不更换 CPU 计划，不重试已注入的科学样本，也不隐藏其他协议错误。

2026-11-06 UTC，用户确认增加一种单列的协议缺失：若受损候选在 GPU 注入前仅因
L2 时延模糊区占比超出原 0.50% 门限而被拒绝，且固定的两轮原始/受损引擎无注入
对照复测均证明原始引擎通过、同一受损引擎持续仅违反该项检查，则记录
`PROTOCOL_UNRESOLVED / GPU_RESIDENCY_UNSUPPORTED` 并继续剩余登记身份。
原始尝试、两轮复测和摘要全部保留；不重抽样，不放宽门限，不把缺失计作 Host
失败、GPU DUE、crash、SDC 或正常完成。每档仍以 100 个请求计数，单列可解析数、
协议缺失数和待运行数；含缺失时不发布完整有效精度，只保留已有准确率界限。
其他映射、观测丢失、恢复或未分类错误仍停止队列。见
[L2 测量缺失恢复记录](G10_L2_QUALITY_RECOVERY_2026-11-06.md)。

2026-11-04 的明确 ENOSPC 基础设施恢复另有完整记录：t034 的逐图输出为零字节，
无法验证精度，因此归档无效尝试，并沿用原 Host 候选与 GPU seed 重测同一登记身份。
该无效尝试不计 DUE，不覆盖有效故障结果，不形成自动重试任意 GPU 错误的规则。
后续加入本机暂存、完整 SHA 提交和 32-GiB 余量等待，详见
[存储修复记录](G10_STORAGE_RECOVERY_2026-11-04.md)。
