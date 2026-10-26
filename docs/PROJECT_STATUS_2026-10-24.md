# GPU_M2D 项目现状与接续工作（2026-10-24）

本记录依据源码、Git 历史、实验 summary、原始 CSV 和项目外已被代码引用的模型摘要整理。初次审计时 HEAD 为 `b7f8013`。日期按北京时间。

**后续范围更新：FP16/FP32 实验已取消，不再运行或分析。用户确认其余整数精度注入面后已启动并完成实验。截至北京时间 2026-10-26，ResNet-50 和 ViT-B 的 W4A8/W16A8 共 28 个联合注入等级与 4 个 L7 DRAM 证据实验全部 VERIFIED，crash 全为 0。本记录下文保留 10 月 24 日审计时的历史状态；最新结果以 [四组整数精度结果核查](G9_NATIVE_RESULTS_2026-10-26.md) 为准。**

该项分析已完成：[ResNet-50 W4A8 高 DUE 率归因](G9_RESNET50_W4A8_DUE_ANALYSIS.md)。最高 BER 的 77 个首次 DUE 图像均已重现；移除分类头 group-scale 最高指数位故障后，76 个恢复有效，另 1 个定位到保留的 TensorRT 常量池。当前结果与适用边界以该分析记录为准。

三个引擎的范围、参数保留明细、缓存检查调整和验证证据见 [其余整数精度引擎注入面审查](G9_NATIVE_SURFACE_REVIEW.md)。它们现已完成正式注入；本轮逐图复算及全量位点范围核查见上述最新结果记录。

后续六组 INT4/INT8/INT16 的图、按模型和按精度的对照分析，以及新三组 DUE 的重放证据，见 [六组量化精度对照](G9_QUANTIZATION_COMPARISON.md)。

对 ViT INT8 高于 INT16 的进一步诊断已定位到常量池中 A8 FP32 广播系数的额外暴露，完成了正常输出失准 trial 的配对抽样消融；正式图和注入面尚未改动，见 [定向诊断](G9_VIT_INT8_VS_INT16_DIAGNOSIS.md)。

## 1. 本轮检查覆盖范围

- 逐项建立文件清单：49,556 个文件，逻辑大小约 455.08 GB，排除 `.git` 与本轮审计目录；硬链接按路径计数，因此这不是实际磁盘占用量。
- `artifacts/` 原有 48,741 个文件；解析了其中 336 份 `summary.json`，包括历史失败、冒烟、bootstrap 和正式实验，不能把它们全部算成正式 campaign。
- 为 135 份项目源码、脚本和 Markdown 建立了结构索引；检查了构建入口、核心实现、阶段报告、最新提交和未提交修改，并提取阅读了两份参考 PDF 的摘要及结论。
- 大体积二进制、历史逐图 CSV 和日志采用目录清单、摘要及针对性证据检查；没有逐字读取全部 455 GB，也没有重新计算全部历史文件的哈希。
- 对当前已完成的两组精度实验，额外复算逐 trial 分类、正常完成 trial 的准确率，并完整扫描 DRAM/cache site-result CSV 检查数量与注入边界。

审计产物位于 `artifacts/project_audit/2026-10-24/`：

| 文件 | 内容 |
| --- | --- |
| `file_inventory.csv` / `inventory_summary.json` | 原有文件路径、大小、时间、类别及目录统计 |
| `source_outline.json` | 源码定义与文档标题索引 |
| `campaign_inventory.json` | 336 份运行摘要的状态索引 |
| `checks.json` | 本轮基础验证命令、退出状态、完整输出 |
| `audit_precision.py` | 两组精度实验的离线复算脚本，可从仓库根目录重跑 |
| `precision_results.csv` / `.json` | 14 个精度实验等级的复算结果及原始运行目录 |

## 2. 我们在做什么

M2D 是面向离散 GPU 上 DNN 推理的内存感知故障注入研究。它把 REMU 的双向寻址思路迁移到 RTX 4090/GDDR6X，并增加按驻留时间控制生命周期的 L2 数据故障模型。

DRAM 路径：

```text
allocation / byte / bit ↔ GPU VA ↔ framebuffer PA ↔ GDDR bank/row 关系
                                                ↓
                          按 SEU/MCU 模型选址 → 设备 XOR → 推理结果
```

L2 路径：每个推理进程重新测量自己的驻留图，以 `round(BER_cache × R_eff_bits)` 计算预算，在图像边界施加并移除故障。只读数据持续到该驻留段结束；引擎写入的数据最多持续一个图像。

结果区分 BENIGN、SDC、DUE 和 PROCESS_FATAL。DUE 是无效输出，PROCESS_FATAL 是进程/CUDA context 死亡，二者不能合并解释。准确率沿用现有协议，只在正常完成的 trials 上平均，DUE/crash 另报比例。

已经实现的语义边界：公共输入输出 binding 可以定位到 tensor/element/bit；TensorRT 内部通常只能定位到 allocation/byte/bit。通用的内部 layer/weight-element 映射尚未完成。

## 3. 文件与实现分工

| 目录或文件 | 实际职责 |
| --- | --- |
| `include/`、`src/semantic/`、`tests/` | allocation 生命周期、tensor 地址转换、驻留图及基础验证 |
| `src/injector/` | CUDA XOR 和 L2 latency probe |
| `apps/resnet50_int8_g1_5.cpp` | 实际运行器；虽保留早期名称，已支持多模型、campaign、cache 和 G9 plugin |
| `tools/g2_observer/` | 只读 eBPF PTE 观察、版本锁定解码、每进程 VA→PA 映射 |
| `tools/g3_probe/` | timing 测量、历史解析器和当前使用的 empirical mapping table 查询 |
| `tools/g4_dualaddr/` | 将 registry、VA→PA 和 GDDR 表接成每次运行的 snapshot |
| `tools/g5_faultinj/` | 冻结参数、SEU/MCU 采样、campaign 编排、崩溃重启、统计 |
| `tools/g7_prep/` | 数据划分、预处理、ONNX/QDQ、引擎、clean eval、冻结 workload |
| `tools/g8_cache/` | 驻留测量/验证、cache 采样、idle 审计和图表 |
| `tools/g9_intprec/` | packed INT4/INT16 权重 plugin、引擎构建、INT4 敏感层选择与 clean eval |
| `scripts/run_g8_precision.sh` | bootstrap → 冻结 → DRAM 证据 → 生命周期分类 → 七等级联合故障实验 |
| `artifacts/` | 实验原始证据，Git 默认忽略；包含失败、被替代和正式运行 |
| `third_party/radiation-error-emulator/` | REMU 参考子模块，不是当前 GPU campaign 的主运行器 |
| `research_notes/`、`reports/` | SRAM/DRAM 错误率文献调查与建模讨论 |
| `M2D.md` | 论文草稿；方法和实验设置已成形，结果分析、精度对照、语义分析仍有占位内容 |
| `configs/` | 当前为空 |

大型模型和数据按既有设计复用 `/data1/luojx/g7_models/`、`/data1/luojx/datasets/imagenet1k/` 以及旧 REMU 环境，没有复制进仓库。

## 4. 做到哪一步了

| 阶段 | 核实后的状态 |
| --- | --- |
| G1 / G1.5 | tensor/allocation ↔ VA、CUDA XOR、TensorRT 集成已通过，历史记录覆盖三张卡 |
| G2 | 每进程 VA→PA 的只读观察链已通过；不把 CUDA 指针或 VMM handle 当作 PA |
| G3 | 已完成；当前路线是 EMT table v4。闭式地址 hash 求解是已归档的负结果，不是待继续的主线 |
| G4 | 双向寻址 snapshot 和 live gated injection 已通过 |
| G5 / G6 | RESISC45 单模型实验与第一轮归因已完成 |
| G7-v2 | 六个 ImageNet-1K INT8 模型已完成，各自有冻结注入面与等级 |
| G8 | 六模型三模式对照已完成；ρ=1 与后来采用的 ρ=10 均有完整结果。ρ=300/5000 主要保留探索性运行 |
| G8 精度扩展 | 四个 FP 引擎及 clean eval 已备妥；正式注入目前只完成 ResNet-50 FP16 七等级 |
| G9 | 四个整数权重引擎及 clean eval 已备妥；ResNet-50 W4A8 的 native-equivalent 注入面七等级已完成，其余尚未完成正式注入 |

G8 的当前结果入口是 [G8_T4_RHO10_RESULTS.md](G8_T4_RHO10_RESULTS.md)。`README.md` 与总研究计划主要停在 G7；`G8_CACHE_FAULT_PLAN.md` 开头仍写 T4 in progress，但其后文和运行证据已经记录完成。后续判断必须看具体结果和产物，不能只读文档开头。

## 5. 最新工作：ResNet-50 W4A8 注入面修正已经跑完

原始 `g9i_*` 使用引擎实际分配的完整注入面。ResNet-50 W4A8 的该路线仅 L1–L3 完成；L4 中断，不能纳入完整七等级结果，也不应作为当前路线直接恢复。

最新 `g9n_imagenet1k_resnet50_w4a8` 复用同一个引擎，但排除为 FP32 展开/计算引入的区域：

- 完整 workload 分配为 44,325,800 B，冻结的注入面为 **16,463,272 B**。
- 排除 `trt-internal-1` 和 `trt-internal-35`；`trt-internal-2` 只保留前 22,528 B。
- 规则在 `freeze_g7v2_workload.py::NATIVE_SURFACE` 中绑定具体引擎 SHA256 和 allocation 大小。另三个整数精度引擎现已分别审查并添加各自规则，不能照抄 allocation 编号。
- 该 W4A8 是混合精度：31 层使用 packed INT4，23 个敏感层保留 INT8；激活沿用 INT8 Q/DQ，plugin 展开后由 FP32 路径计算。报告不能简称为“全模型原生 INT4 运算”。
- 七等级均 `G5_CAMPAIGN_VERIFIED`；最后一个等级于北京时间 **2026-10-24 21:38** 完成。启动记录显示 GPU 空闲，驻留图 stride=1，预算与冻结注入面一致。

本轮复算结果如下。每级 100 trials，每个正常完成 trial 为 10,000 张图像；SRAM 列是计划预算，DUE 提前终止时后续 cache sites 不再施加。

| BER | DRAM bits/trial | SRAM bits/trial | 正常完成 | DUE | Crash | 正常完成 trials 的 top-1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1e-7 | 13 | 132 | 100 | 0 | 0 | 74.85% |
| 5e-7 | 66 | 659 | 96 | 4 | 0 | 69.29% |
| 1e-6 | 132 | 1,317 | 90 | 10 | 0 | 63.10% |
| 3e-6 | 395 | 3,951 | 64 | 36 | 0 | 37.46% |
| 5e-6 | 659 | 6,585 | 44 | 56 | 0 | 24.47% |
| 7e-6 | 922 | 9,219 | 34 | 66 | 0 | 13.88% |
| 1e-5 | 1,317 | 13,171 | 23 | 77 | 0 | 7.54% |

Clean top-1 为 **75.46%**。本轮完整扫描了这七组运行的 DRAM/cache site-result CSV，没有发现落入排除区或越过保留前缀的位点；数量与预算一致，逐 trial sanity 均通过。零 crash 不代表没有严重故障，最高等级仍有 77% trials 发生 DUE。

## 6. 精度研究的真实完成矩阵

下表 clean top-1 使用对应 TensorRT 引擎，不能把原始 torch FP32 的 ResNet-50 80.61% 当成 TensorRT FP32 的 80.57%。新建的八个 FP/整数引擎均有 PASS 的 clean 评估和重复一致性记录；本轮读取这些记录，没有重新跑全部 clean eval。

| 模型 | 精度/权重配置 | Clean top-1 | 正式联合故障实验（ρ=10） |
| --- | --- | ---: | --- |
| ResNet-50 | FP32 | 80.57% | 未开始 |
| ResNet-50 | FP16 | 80.60% | 七等级完成，但每级均 100/100 DUE |
| ResNet-50 | INT8 | 78.42% | G8 已完成 |
| ResNet-50 | W16A8 | 78.86% | 未开始；native-equivalent 注入面尚未定义 |
| ResNet-50 | W4A8，敏感层 INT8 | 75.46% | native-equivalent 七等级完成 |
| ViT-B | FP32 | 79.41% | 未开始 |
| ViT-B | FP16 | 79.39% | 未开始 |
| ViT-B | INT8 | 78.21% | G8 已完成 |
| ViT-B | W16A8 | 78.49% | 未开始；native-equivalent 注入面尚未定义 |
| ViT-B | W4A8 | 77.10% | 未开始；native-equivalent 注入面尚未定义 |

**FP16 是当前最需要解释的结果。** ResNet-50 FP16 从最低 BER=1e-7 起，每级 100 trials 全部 DUE，七级 crash 均为 0。因此按现有协议，它的条件准确率为 **N/A**，既不是 0%，也不能画成正常 accuracy 曲线。流程验证通过只说明注入和恢复符合实现协议，不替代对这个现象的归因。

## 7. 历史接续建议（10 月 24 日，已被后续决定取代）

以下保留初次审计时的建议，不作为当前执行计划。用户随后取消 FP16/FP32 实验及分析；其余整数实验与对照分析已经完成，最新状态见本文开头链接。

### 第一优先级：把现有精度结果闭环，并解释 FP16 DUE

1. 将本轮已经复算的 W4A8、FP16 与既有 INT8 放入统一的结果表和出图入口：至少同时报告正常完成数、DUE、crash、条件准确率和各自 clean baseline。高 DUE 下，只看剩余 trials 的准确率会产生幸存者偏差。
2. 现有 `threeway_table.py` 面向 G7-v2，且 `run_stats()` 对空的正常 trial 集合直接调用 `statistics.mean()`，不适合直接处理这组全 DUE 的 FP16。新增精度汇总时必须显式处理 N/A。
3. 从 FP16 L1 选少量已知故障集合，做零故障复核、DRAM/cache 分离以及单点重放，检查第一个无效输出的位置和浮点位型。目标是区分数据值/scale 的数值故障与运行时状态、判定逻辑问题。现有结果尚不能给出确定根因。
4. 小的报表问题：`eval_intprec_clean.py` 从 clean summary 顶层读取 `int8_top1`，但实际字段为 `int8.top1_accuracy`，所以当前 G9 clean 摘要的 `int8_engine_top1` 是 null。后续汇总应读取正确字段；此问题不改变已经记录的 G9 top-1。

### 第二优先级：补齐尚缺的精度实验

- 已具备条件的下一组正式 workload 是 ResNet-50 FP32。现有入口为 `scripts/run_g8_precision.sh resnet50 fp32`，会依次完成 bootstrap、冻结、证据运行、分类和七等级实验。
- 然后补齐 ViT-B 的 FP16/FP32，保持同一个 eval split、BER、ρ 和统计协议。
- 在跑另外三个整数 workload 前，分别证明它们的 FP32-compute-only 区域，新增绑定各自 SHA256/分配大小的 `NATIVE_SURFACE` 项，做采样与驻留边界验证，再冻结并运行。已有 ResNet-50 W4A8 的 allocation ID/偏移不具备跨引擎通用性。
- `scripts/run_g8_precision.sh all-int` 默认仍是 **as-built 的 g9i 路线**，不代表已经采用 native-equivalent 方案；不能以它代替上述逐引擎工作。
- 精度比较需要同时说明注入面 R、驻留面 R_eff、bit 预算及 clean 精度差异。不能仅凭绝对 top-1 差异归因于位宽。

### 第三优先级：语义敏感性分析与论文收尾

- `M2D.md` 已把精度对比和 layer/element sensitivity 列为待完成的实验部分。接续时可以从有明确布局的 G9 plugin 权重/scale 开始建立 layer→allocation→byte 映射，再考虑通用 TensorRT 内部数据；不能把当前 allocation 级归因描述成已经完成 layer 级归因。
- G8 讨论已提出利用 cache fault 的起始图像定位导致 collapse/DUE 的单个故障。它是精度研究之后可复用现有日志的具体分析任务，尚没有完整实现结果。
- 论文需统一 ρ=10 的当前选择与旧文档的 ρ=1/推导讨论，明确其建模与曝光窗口假设；本轮没有重新验证辐射文献，不能据此宣称 ρ 是 RTX 4090 的实测值。
- 草稿中的“126 million fault-injected inferences”需要区分计划图像槽位和实际执行次数；DUE 早停与 crash 后不能把填充日志行算成真实推理，应按 `evaluated` 和运行证据统计。
- 图 2/3、精度图、语义分析、Abstract/Conclusion 和标为 `to verify` 的参考文献仍待收尾。

## 8. 接续必须保持的约束

- GDDR 只提供带 provenance 的 bank/row 关系，尚未恢复可验证的完整 channel/column/DQ 坐标。
- L2 是通过数据地址和测量的生命周期模拟故障，不是直接定位物理 SRAM 的 slice/set/way/tag。
- VA→PA snapshot 和 cache residency map 均属于当前进程，重启后重新测量；只复用 G3 硬件关系表。
- cache 测量按既有规则使用空闲 GPU 0；观察器只作用于目标进程，不能停止其他用户任务。
- 驱动/kernel/PTE contract 仍需保持版本一致；系统 Python 用于 BCC，ML 环境沿用 `vit_fault`，ModelOpt 保持隔离。
- 本轮开始时已有 `fault_model.py` 的未提交冻结更新，以及未跟踪的 `M2D.md`、GeForge PDF。这些均予以保留，未提交或覆盖。最新 native workload 的冻结配置正在这些未提交更新内。

## 9. 本轮验证及改动

- 现有 `build-g1.5` 的 4 项 CTest 全部通过，包含 GPU 0 CUDA injector。
- 10 个 Python 自检全部通过：VA/PA lookup、G4 snapshot/live 注入验证、fault model、campaign 编排、L2 校准/分析、驻留图、cache sampler、生命周期分类。
- 两个已冻结精度 workload 的 `freeze_g7v2_workload.py --check` 均通过，未重写参数。
- 两组精度 campaign 的 14 个等级完成独立 CSV 复算及 site 数量/边界检查。
- 本轮没有启动新的长时间故障 campaign，也没有修改原有实验实现或参数；新增此状态记录及 Git 忽略的离线审计产物。
