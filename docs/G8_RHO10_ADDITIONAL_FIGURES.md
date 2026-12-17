# G8 ρ=10：主实验新增四张总览图

日期：2026-10-27（北京时间）。在原 10 张图之外，新增一张 trial 结局堆叠图和三张按故障模式比较六个模型的精度图。仅使用已经完成的主实验，不增加实验、不修改原始预测或原有图点。

## 1. 图文件

全部输出位于 `artifacts/g8/rho10/fig/`，每张均提供 300 dpi PNG、嵌入 TrueType 字体的矢量 PDF，以及可编辑文本的 SVG。

| 图 | 文件名主干 | 横轴 / 纵轴 |
| --- | --- | --- |
| 联合故障 trial 结局堆叠图 | `trial_outcomes_dram_sram` | 六个模型 / trials 百分比，0–100% |
| DRAM-only 六模型精度 | `fig_mode_dram_only` | 七档 DRAM BER / Top-1，0–85% |
| SRAM-only 六模型精度 | `fig_mode_sram_only` | 七档参考 DRAM BER / Top-1，0–85% |
| DRAM+SRAM 六模型精度 | `fig_mode_dram_sram` | 七档 DRAM BER / Top-1，0–85% |

[堆叠图](../artifacts/g8/rho10/fig/trial_outcomes_dram_sram.png) · [DRAM-only](../artifacts/g8/rho10/fig/fig_mode_dram_only.png) · [SRAM-only](../artifacts/g8/rho10/fig/fig_mode_sram_only.png) · [DRAM+SRAM](../artifacts/g8/rho10/fig/fig_mode_dram_sram.png)

## 2. 堆叠图口径与准确计数

每个模型合并七个 BER、每档 100 个 trials，共 **700 个**。三类结局互斥且总和为 700：

- **Completed**：完整评测 10,000 张图像且输出有效的 trial，包含 BENIGN 和 SDC。它不代表所有图片都预测正确，也不等同于 `summary.trials_completed`（后者含 DUE）。
- **DUE**：非法输出终止的 trial。
- **Crash**：PROCESS_FATAL trial。

使用绿色、金色、橙红色分别表示三类，柱内标签为百分比；小段使用引线标注，零值不绘制额外高度。七个 BER 等权合并，这张图用于总体结局概览，不表示任一单独 BER 的发生率。

| 模型 | Completed | DUE | Crash | 合计 |
| --- | ---: | ---: | ---: | ---: |
| ResNet-50 | 672 | 28 | 0 | 700 |
| MobileNetV3-L | 591 | 109 | 0 | 700 |
| EfficientNet-B0 | 369 | 33 | 298 | 700 |
| DeiT-S | 653 | 23 | 24 | 700 |
| Swin-T | 382 | 11 | 307 | 700 |
| ViT-B | 673 | 23 | 4 | 700 |
| **合计** | **3,340** | **227** | **633** | **4,200** |

归档数据：[G8_RHO10_TRIAL_OUTCOMES.csv](G8_RHO10_TRIAL_OUTCOMES.csv)，与图旁的 `trial_outcomes_dram_sram_points.csv` 一致，含精确计数和未舍入百分比。

## 3. 三张精度图的比较口径和风格

每图六条线，每线七个真实均值；三图共 **126 个点**，对应原六张三模式图中完全相同的实验组合。均值使用上一轮从原始逐图预测与真实标签独立复算的完整精度值，不从两位小数的文档表格重新取近似值，也不平滑曲线。

精度仍只平均正常完成的 trials，排除 DUE 和 crash。含 SRAM 的模式固定 `BER_SRAM=10×BER_DRAM`；SRAM-only 横轴是参考 DRAM BER。ResNet 原 L3–L9 与其余模型 L1–L7 按 BER 数值对齐。

模型颜色、marker、线型直接复用现有 crash/DUE 图：

| 模型 | 颜色 | 标记 | 线型 |
| --- | --- | --- | --- |
| ResNet-50 | `#2a78d6` 蓝 | 圆 | 实线 |
| MobileNetV3-L | `#eb6834` 橙红 | 方 | 实线 |
| EfficientNet-B0 | `#1baf7a` 绿 | 菱形 | 实线 |
| DeiT-S | `#eda100` 金 | 上三角 | 虚线 |
| Swin-T | `#e87ba4` 粉 | 下三角 | 虚线 |
| ViT-B | `#008300` 深绿 | 加号 | 虚线 |

三图统一 0–85% 纵轴、log BER 横轴，采用现有白底、灰色横网格、字体与坐标轴色；双列图例将 CNN 与 Transformer 分列。只画六条精度线，不加入额外 clean 水平线或误差线。

归档数据：[G8_RHO10_OVERVIEW_POINTS.csv](G8_RHO10_OVERVIEW_POINTS.csv)，与图旁 `fig_modes_points.csv` 一致，逐行保留完整精度、正常/DUE/crash 数、trial 标准差、均值近似区间、原始运行路径和 engine SHA256。

## 4. 数据核查与复现

脚本：[plot_rho10_overview.py](../tools/g8_cache/plot_rho10_overview.py)。

默认流程使用 [上一轮原始逐图审计记录](EXPERIMENT_FIGURE_AUDIT_2026-10-27.json) 指向的 `runs.json`，并重新核对：

1. 原始审计结果本身的 SHA256。
2. 126 组当前 `summary.json`、clean CSV、trial CSV 的 SHA256；逐图文件大小与审计记录一致。
3. 正式 VERIFIED 状态、workload/模式/BER 等级、引擎 SHA、每组请求 100 次及结局守恒。
4. 各正常 trial 完整评测 10,000 图像、trial sanity 通过；从保存的逐 trial 准确率重算均值。
5. 完整精度与原图四位小数、主实验结果表两位小数在各自舍入误差内一致；126 个组合无缺失或重复。
6. 42 个联合故障组合聚合后，每个模型严格为 700 次，总体为 4,200 次。
7. 新图生成前后，原十张图及其原始配套文件的 SHA256 保持不变。

当前核查通过。此次复用已完成的全量逐图复算，不重复执行推理或全量解析原始逐图文件。审计记录为图旁 `main_overview_audit.json`；图注口径见 `main_overview_caption.txt`。默认流程执行上述来源和统计校验；仅重绘时应明确使用导出的审计 CSV。

从当前本地实验与审计重新生成：

```bash
/data1/luojx/miniforge3/envs/vit_fault/bin/python \
  tools/g8_cache/plot_rho10_overview.py
```

仅用归档的完整精度 CSV 重绘，不需要 GPU、模型或大体积原始日志：

```bash
/data1/luojx/miniforge3/envs/vit_fault/bin/python \
  tools/g8_cache/plot_rho10_overview.py \
  --points-csv docs/G8_RHO10_OVERVIEW_POINTS.csv \
  --outdir /tmp/g8_rho10_overview_review
```

导出的点、聚合数和图像均已按第二条路径重新验证。默认导出移除了 PDF/SVG 的时间戳，固定 SVG 标识符盐值，便于重绘文件哈希比较。
