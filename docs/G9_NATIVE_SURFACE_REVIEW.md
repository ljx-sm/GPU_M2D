# G9 其余三个整数精度引擎的注入面审查（2026-10-24）

本轮已为 ResNet-50 W16A8、ViT-B W4A8、ViT-B W16A8 准备独立的 `g9n_*` 注入面规则。沿用已完成的 ResNet-50 W4A8 修正版口径：排除 packed-weight FP32 展开/计算路径的整个执行工作区，保留实际模型参数、量化 scale、参数常量池、运行时辅助块和输入输出 binding。

**本节记录审查时的阶段：修改和验证完成，等待用户审查；当时尚未启动这三组正式故障实验，也未冻结正式 bootstrap 的 R/等级/生命周期分类。FP16/FP32 模型实验已取消。** 审查阶段仅运行无位翻转的内容诊断、clean 推理和 L2 只读探测，以及离线参数推导和采样验证。

后续状态（北京时间 2026-10-26）：用户确认后已完成这三组正式实验；上段是审查时状态。四组整数精度的最终结果及核查见 [实验结果记录](G9_NATIVE_RESULTS_2026-10-26.md)。

## 1. 三组最终范围

所有大小单位均为字节（B）。分配编号只适用于下列已绑定 SHA256 的引擎，不能在引擎重建后直接沿用。

| 引擎 | 完整分配 R_full | 整块排除 | 排除字节 | 保留注入面 R |
| --- | ---: | --- | ---: | ---: |
| ResNet-50 W16A8 | 81,059,368 | `trt-internal-56` | 29,028,864 | **52,030,504** |
| ViT-B W4A8 | 63,975,120 | `trt-internal-52` | 16,094,720 | **47,880,400** |
| ViT-B W16A8 | 191,056,080 | `trt-internal-52` | 16,094,720 | **174,961,360** |

三组均不增加 `keep_prefix` 裁切。ResNet-50 W4A8 原有的“排除 `trt-internal-1`、排除 `trt-internal-35`、仅保留 `trt-internal-2` 前 22,528 B”保持原规则。

## 2. 排除了什么，为什么

这三个末尾分配均在创建 execution context 时登记，是 TensorRT 执行工作区。当前 plugin 每次推理将 packed 权重展开为 FP32 输出张量，交给后续 FP32 Conv/MatMul/Gemm 路径使用；展开输出和其他执行临时张量由 TensorRT 的工作区承载。packed 权重和持久 FP32 scale 在另外的 plugin 缓冲中。

16 张 clean 图像的前后内容对比显示：ResNet-50 W16A8 工作区有 26,540,834 B 改写，ViT W4A8 有 13,167,276 B 改写，ViT W16A8 有 14,522,779 B 改写；其余登记的 TRT 内部分配均未变化。内容变化结合 plugin 实现和分配阶段用于确认用途，**并非把“发生写入”本身当成排除理由**。

本轮没有发现 ResNet-50 W4A8 中那种可独立识别的 18,944 B FP32 tactic 索引副本，也没有其 41,472 B 控制块附加尾部。三个引擎的前两个内部分配分别是参数常量池和 2,048 B 上下文辅助块，随后是 packed-weight 缓冲与整个工作区。因此不照抄 W4A8 的小块排除编号或 22,528 B 前缀规则。

**适用边界：这里沿用的是整个工作区排除的既定口径。工作区混合了 FP32 展开权重、reformat、激活和其他计算临时张量；ViT 还包含注意力计算临时数据。不能宣称其中每一个字节在所有原生整数实现中都不存在，也没有逐字节重建原生整数 kernel 的激活/softmax 工作区。** 这一取舍与 ResNet-50 W4A8 修正版一致。

## 3. 保留了什么，为什么

| 保留内容 | ResNet-50 W16A8 | ViT-B W4A8 | ViT-B W16A8 |
| --- | ---: | ---: | ---: |
| packed INT16 / INT4 权重 | 51,005,824 | 43,146,240 | 172,584,960 |
| plugin 内实际 FP32 scale | 110,240 | 2,696,640 | 338,848 |
| plugin 对齐填充 | 96 | 64 | 96 |
| `trt-internal-0` 参数常量池（整体） | 310,176 | 1,433,288 | 1,433,288 |
| `trt-internal-1` 上下文辅助块 | 2,048 | 2,048 | 2,048 |
| 输入输出 bindings 合计 | 602,120 | 602,120 | 602,120 |
| **合计** | **52,030,504** | **47,880,400** | **174,961,360** |

- ResNet-50 W16A8 的 `trt-internal-2` 至 `-55` 共 54 块，ViT 两种精度的 `trt-internal-2` 至 `-51` 各 50 块，全部保留。通过原始 ONNX、既有 quantize/pack 实现重新计算并匹配每块 scale 前缀及 packed payload 的 SHA256，确认三组共 154 块的内容。plugin 在不同进程中的层与编号对应顺序可能改变；本规则不依赖具体层占用哪个 plugin 编号。
- **FP32 scale 是量化模型的真实参数，完整保留。** 它们出现指数位翻转后可能造成 NaN/Inf/DUE，这仍是当前实验要观察的敏感性，不能按是否容易造成 DUE 来删除。INT4 采用 group scale，数量大于 INT16 的逐通道 scale，与既有构建配置一致。
- 常量池完整保留，不按 FP32 格式删除。ResNet 池中精确匹配到 54 个原始浮点 initializer 数组，共 110,240 B；ViT 池匹配到 102 个，共 1,100,704 B，包括 `classifier.patch_embed.proj.bias`、`classifier.cls_token`、`classifier.pos_embed`、各 block 的 LayerNorm weight/bias 等。该匹配是对真实参数的正面确认，并不是对整个常量池逐字节的完整语义标注。
- ViT W4A8 与 W16A8 的 1,433,288 B 常量池内容 SHA256 相同，因此两者都完整保留。未证实为 FP32 仿真实现专属的数据继续保留。
- 2,048 B 辅助块沿用 ResNet-50 W4A8 修正版的保留原则。输入、probability 和 class/index bindings 分别为 602,112、4、4 B，仍在注入面中。保留 plugin 的少量对齐填充，沿用 allocation 范围口径。

## 4. 修改位置与防止误用的检查

1. `tools/g7_prep/freeze_g7v2_workload.py`：添加三个 `NATIVE_SURFACE` 条目，分别绑定 engine SHA256、排除块大小、常量池大小及辅助块大小；缺失分配或大小不符即停止。修复生成单元素 `surface_excludes` 时遗漏元组逗号的问题，防止排除列表被写成字符串。
2. `tools/g5_faultinj/fault_model.py`：在三个 `g9n_*` 占位项写入已审查的排除规则和缓存驻留策略。正式 R/等级仍为 bootstrap 占位值，后续由现有启动流程测量并冻结；没有把本轮 clean 诊断冒充正式 bootstrap 或 evidence。
3. `tools/g5_faultinj/run_g5_campaign.py`：为这三个引擎支持明确登记的部分 L2 驻留策略，记录该策略到运行摘要。其他 workload 默认沿用原有检查。
4. `tests/test_native_surface.py`：覆盖三个表面字节预算、所有持久区域保留、错误引擎/错误大小/缺失分配拒绝、单元素排除配置生成及原 ResNet W4A8/as-built 规则回归。

引擎 SHA256：

| 引擎 | SHA256 |
| --- | --- |
| ResNet-50 W16A8 | `1e4df57a24400c050a8ccf4470044c33bfb76161f78be11c48f8c6a860a57fe9` |
| ViT-B W4A8 | `8083913efde266d847cd647678141cf904cef630626ecf0c7a2ceaa8fbb05e7e` |
| ViT-B W16A8 | `8c6e7e2316e936a6c2ef96f8cc86559976e438021d4404c81ef1545aaa363b8c` |

复用原引擎和 plugin，没有重建模型或改变模型数值逻辑。plugin SHA256 为 `285fa00f31facbdcf24ef22ed4d3d1dcc4a8d4c1d0f33bdf67809389e652281e`。

## 5. 为什么需要调整 L2 空闲检查

从注入面排除一个工作区不会让它停止参与实际计算或占用 L2。G7 经验规则“注入面 ≤64 MiB 时，空闲 GPU 应有 R_eff ≥99.9% 且 auto stride=1”不能直接套用到这三个引擎。否则 ResNet W16A8 和 ViT W4A8 即使没有其他 GPU 进程也会在正式注入前被错误拒绝。

本轮在 GPU 0 无其他 compute app 时分别完成 128 张和 1,024 张图像的 clean/probe 验证。1,024 张结果如下，仅用于验证流程，**不是正式 10,000 图像驻留预算**：

| 引擎 | 保留 ranges 数 | 探测图像数 | 输出不一致 | auto stride | R_eff / 注入面 | R_eff（十进制 MB） |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| ResNet-50 W16A8 | 59 | 1,024 | 0 | 64 | 90.002% | 46.829 |
| ViT-B W4A8 | 55 | 1,024 | 0 | 64 | 99.738% | 47.755 |
| ViT-B W16A8 | 55 | 1,024 | 0 | 256 | 33.091% | 57.896 |

三组显式设置 `cache_idle_full_residency=False`，仅取消上述“必须全驻留”的推断。保留启动前/驻留测量后的其他 GPU 进程检查、原有 in-gap/order-effect 阈值、映射地址与范围检查、输出中性检查，并继续以本进程实测 `round(BER_cache × R_eff_bits)` 决定 SRAM 位数。DRAM 位数使用正式冻结的注入面 R。这不是将 SRAM 预算直接设置为 DRAM 的十倍。

原 ResNet-50 W4A8 修正版和 G7/INT8 workload 未设置这一新标志，默认检查保持原口径。

## 6. 验证与产物

- 三组 16-image 内容审查：所有 54/50/50 个 packed+scale 缓冲均已匹配；持久 TRT 区域内容不变。
- 三组实际 C++ 运行器分别完成 128-image 和 1,024-image clean/probe；选中范围字节数准确，排除块不在范围内，输出逐位一致。
- 1,024-image map 的每个 sector 均获得探测，重算校验及原有 map self-check 全部通过。
- 在这三份 map 上使用诊断生命周期分类，各离线采样一个 L7/ρ=10 trial，检查位点范围和生命周期，没有施加任何位翻转。诊断分类不写入正式配置；正式生命周期分类仍由既有 DRAM evidence 流程生成。
- 三组七等级位数已离线推导，穷举 solver 与默认 solver 全部一致：ResNet W16 为 42/208/416/1249/2081/2914/4162；ViT W4 为 38/192/383/1149/1915/2681/3830；ViT W16 为 140/700/1400/4199/6998/9798/13997。这些是预检查值，正式冻结仍须与 bootstrap registry 一致。
- 五项离线回归测试通过，fault model 与 campaign 自检通过，Python 编译检查及 `git diff --check` 通过。

诊断产物在 `artifacts/g9_intprec/native/surface_review/`，与正式 `native/bootstrap`、`native/evidence`、`native/rho10` 分开。每个 `<model>_<precision>/` 包含：

| 文件 | 用途 |
| --- | --- |
| `allocations.json` | 分配大小、阶段、前后内容 SHA、packed/scale 匹配与 16 张 clean 预测 |
| `trt-internal-*_before.bin` / `*_after.bin` | 部分常量/plugin 缓冲和工作区内容证据 |
| `constant_pool_matches.json` | ResNet W16/ViT W4 常量池中原始 initializer 的精确匹配 |
| `cpp_clean_probe_1024_*` | 实际运行器 clean 结果、范围、逐图中性检查、驻留图及启动前 compute app 记录 |
| `cpp_validation_1024.json` | 图像/范围/探测覆盖、map self-check 和离线采样验证 |
| `budget_derivation_check.json` | 预检查用七等级位数与组成 |

审查后的启动流程为 bootstrap → 冻结 → DRAM evidence → 生命周期分类 → 七等级联合故障。用户已确认并完成该流程，最终结果见本文开头的实验结果记录。
