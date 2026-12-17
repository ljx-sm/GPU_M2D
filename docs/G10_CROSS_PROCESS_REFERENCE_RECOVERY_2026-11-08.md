# Swin-T L5/t076：跨进程参考输出变化

## 故障与固定对照

该候选有149个CPU DRAM可见位变化，SRAM可见变化为零。原clean pass和L2
probe pass均执行10k图片，第1858张图片类别一致、概率不一致，原中性检查拒绝
`neutral_mismatches=1`。原G5摘要保留FAIL_CLOSED，观察器丢失为零，清理完成，
没有进入GPU故障注入。

原有无探针重复诊断的同步、异步重复都与各自进程参考一致，结果仍保留为
`NO_HOST_INSTABILITY_CONFIRMED`。比较进程间输出发现，原正式runner在probe
开始之前的参考概率为0.976189792，独立进程中同一候选为0.980678737。类别均
为185，图片路径、标签以及其余9999条预测一致。

随后固定执行原正式优化runner的四个bootstrap进程，均无探针、无GPU注入：

| 顺序 | 对照结果 |
| --- | --- |
| pristine 0 | 10k预测与冻结golden逐项一致 |
| candidate 0 | 第1858张概率0.980678737，与原clean参考不同 |
| pristine 1 | 10k预测与冻结golden逐项一致 |
| candidate 1 | 第1858张概率0.980678737，与原clean参考不同 |

原正式clean pass在调用probe之前完成，因此比较双方均没有先行probe或GPU
注入。四轮顺序固定、结果全部保留。所有对照核验同一runner SHA和候选SHA。
该结果证实同一受损engine的参考输出存在跨进程变化；具体TensorRT内部根因
和对应损伤位尚未定位，也不能将中性失败单独归因于探针。

## 恢复规则

新增 `diagnose_cross_process.py` 和 `cross_process_reference.py`。验证器从原始
CSV重新计算差异，核验固定顺序、图片身份、pristine golden、候选/runner SHA、
观察器、清理、无probe/无注入，以及原始失败文件的SHA。

在既有 `HOST_UNSTABLE_REFERENCE` 类别下补充已独立确认的跨进程参考不稳定，
单列 `reference_instability_scope=cross_process`。只有Host实际损伤、原中性
失败、零事件丢失、清理完成且未进入GPU注入时才允许归类。对照不能确认时仍
停止审查，不能把所有探针异常自动归为Host失败。

原中性门限、故障模型、BER、mask、seed、地址/驻留测量和GPU kernel不变。
原FAIL_CLOSED摘要、原进程内诊断都不修改；不重抽样，不重放原科学样本。
辅助对照不计入100个登记trials，t076占原身份，准确率为空，不计GPU DUE、
GPU crash、SDC或完整联合推理。原Host-only参考pass作为独立指标保留。

66项相关检查通过。新检查覆盖错误runner/候选/顺序、pristine不一致、probe或
注入、单轮未确认和图片身份错误。验证源码以不可变副本绑定本条结果。
此前3279个结果及冻结配置的SHA不变。守护程序已审查更新，从t077继续。

所有证据位于
`artifacts/g10_host_gpu/trials/swin_tiny_patch4_window7_224/L5/t076/`：

- `gpu/`：原始拒绝及前置参考。
- `repeat_diagnostic/`：原进程内重复诊断，保留原结论。
- `cross_process_diagnostic/`：四轮原runner无探针对照。
- `cross_process_recovery/`：旧清单、原审查报告、验证证书、源码副本和更新记录。
- `result.json`：最终Host失败归类，保留原G5摘要引用。
