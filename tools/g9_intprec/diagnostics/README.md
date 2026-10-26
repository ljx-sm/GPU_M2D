# G9 诊断脚本归档

这些脚本来自 2026-10-24 至 26 日已完成的注入面审查、结果核查和定向重放。它们原先放在 Git 忽略的 `artifacts/g9_intprec/native/` 下；此处保存可提交的源码，输出仍写入各自原有的 artifacts 目录。原始脚本路径和 SHA256 记录在 [诊断证据归档](../../../docs/G9_DIAGNOSTIC_EVIDENCE.json)，不包含模型引擎、图像、逐图日志、内存快照或共享库。

整理时只调整源码/输出路径，并让原 ResNet W4 专用工具按 workload 和 engine SHA 选择 bootstrap、按 workload 选择 campaign，避免四组实验共用目录后误选其他引擎。未修改正式注入规则、模型、故障集合或结果。

| 目录 | 用途与范围 |
| --- | --- |
| `surface_review/inspect_allocations.py` | 内容、分配阶段和 packed 权重/scale 匹配；无故障推理 |
| `results_audit/audit_results.py` | 四组正式实验的逐图统计和全量故障范围核查 |
| `analysis_due/` | 原 ResNet-50 W4A8 DUE 归因、首次 DUE 图像重放和 INT8 系数对照；仅适用于该原始记录 |
| `quantization_analysis/replay_due.py` | 其余三个 W4/W16 workload 首次 DUE 图像的故障消融 |
| `vit_int8_int16_analysis/` | ViT W16 正常输出 trial 的抽样配对重放及真实单点故障示例 |

## 依赖与数据

从仓库根目录运行，使用 `vit_fault` Python 环境及项目既有的 TensorRT 8.6/CUDA 动态库环境。需要本机 `/data1/luojx/g7_models/` 中的原始引擎/ONNX/构建摘要、ImageNet 评测集、packed-weight plugin，以及报告中引用的原始 artifacts。仅从 GitHub 克隆源码即可用已归档 CSV 重绘精度图；GPU 重放还需要上述本地原始证据。

这些入口是研究诊断程序，不是新的正式 campaign 启动器。重放沿用原始位点及生效时间，检查 clean 和原故障预测；消融结果只描述指定图像/原 trial 群体，不能代替完整 trial 的准确率或 DUE 率。运行前应保存已有诊断输出，或为支持 `--tag` 的工具使用新标签。

## 常用入口

```bash
# 只重新渲染已核查的 42 个正式曲线点，无须 GPU 或原始逐图 CSV。
python tools/g9_intprec/plot_quantization.py \
  --points-csv docs/G9_QUANTIZATION_RESULTS.csv --outdir /tmp/g9-fig-review

# 下列诊断需要本地原始实验数据；stats/sites 只读取正式结果。
python tools/g9_intprec/diagnostics/results_audit/audit_results.py stats
python tools/g9_intprec/diagnostics/results_audit/audit_results.py sites

python tools/g9_intprec/diagnostics/quantization_analysis/replay_due.py \
  vit_base_patch16_224_w16a8
# --residual-only 依赖前一条生成的 *_replay.json。
# --activation-broadcast 依赖已归档的 activation_scales_layout.json。

# 编译用于正常 trial 配对重放的逐 byte XOR 辅助库。
nvcc -shared -Xcompiler -fPIC \
  tools/g9_intprec/diagnostics/vit_int8_int16_analysis/trace_xor.cu \
  -o artifacts/g9_intprec/native/vit_int8_int16_analysis/libtrace_xor.so
python tools/g9_intprec/diagnostics/vit_int8_int16_analysis/replay_accuracy.py \
  --level L7 --samples 128 --tag review_l7_normal
```

`replay_accuracy.py` 在施加位点前先验证重复地址的 XOR 合并和恢复；未修改故障的分支必须逐图复现原日志预测。FP16/FP32 模型实验不在这些入口的使用范围内。
