# GPU 内部对象到 DNN 模块映射：可行性评估

本评估针对 Fig. 4 的 GPU-only DRAM+SRAM 六模型、每模型 700 次原实验。
本次只检查代码与文档，未启动 GPU 采集、重建引擎或重跑故障试验。

## 结论

不应先重跑 4,200 次故障实验。先做有明确停止条件的映射可行性验证。
有希望先覆盖部分稳定权重/常量和优化后融合模块，但不能事先保证六模型全覆盖。
包含动态工作区、运行时元数据且精确到所有元素的版本，属于较大的研究扩展。

## 已具备与缺失

- 具备原始 engine/ONNX、engine SHA、逐进程 allocation 注册表、原 VA/PA 和逐位实际注入日志。
- 已逐日志哈希核验全部 42 个 GPU 联合故障运行，累计 39,194,735 次源 bit XOR 应用；恢复 XOR 不计。
- `tools/g7_prep/inspect_engine_precision.py` 已封装 Engine Inspector，可复用作层信息读取起点。
- `apps/resnet50_int8_g1_5.cpp` 使用 IGpuAllocator 记录大块分配，内部 tensor 子区间尚未记录。
- `build_g7_explicit_engine.py`、`build_g7_int8_engine.py` 未显式设置 DETAILED profiling verbosity；原引擎实际包含多少细节须先检查，不能假定完整可用。
- 本地有 Nsight Systems 入口和 CUPTI 头文件；未发现已集成的 NVBit 内存访存追踪器。工具入口存在不等于整个采集流程已经验证可用。

## 核心难点

1. 层名与地址是两份信息。Inspector/NVTX 可帮助关联优化后层和 kernel，但不直接提供完整的内部 allocation 子区间所有权表。
2. TensorRT 的融合、INT8 重排和 padding 会改变原 ONNX 的存储布局，不能按原始参数顺序分配字节归属。
3. 激活/工作区有时间复用；同一偏移可在不同阶段代表不同张量。一次源错误也可能在读取前被覆盖。
4. kernel 可能读取多个层的参数或共享状态；“某 kernel 访问过”不等于“该区间唯一归属于此层”。
5. 运行时控制状态与共享工作区本来就可能没有唯一的 DNN 层所有者，应保留独立类别。

## 是否重跑原实验

| 情况 | 对原结果的处理 |
|---|---|
| 原 engine 不变，稳定参数子区间的模块归属和跨进程相对布局已验证 | 补无故障映射采集，按 allocation 相对 offset 离线回填旧翻转日志，不必重跑全部故障试验 |
| 只有部分区间映射成功 | 只对这些区间归因，公开覆盖率；其余保留 Unknown/Runtime/Shared，不强行命名 |
| 动态复用区间缺少原运行的张量生命周期/消费证据 | 不能靠一份新 clean trace 唯一还原所有旧故障的层归属；保留未解析或开展独立的针对性补充实验 |
| 必须重建 engine、增加中间输出、关闭融合或改变执行方式才能取地址 | 新布局不能直接回填旧实验；若要以该版本的故障结果作证据，需要独立新实验 |

物理地址和 VA 不跨进程照搬。可尝试迁移的是经验证的对象相对布局；引擎 SHA、分配尺寸相同只是必要检查，不足以证明 tensor 子区间一致。
旧日志的 before/after/mask 可以交叉校验已观察到的字节，但不能单独替代完整布局证明。
若插桩用于新故障实验，须重新检查其对缓存驻留、时序和故障观察的影响。

## 建议的最小路线及工期

以下是工程工作日的初步估计，不是计算运行时长，也不是已验证的交付承诺。

- **可行性验证：1–2 个工作日。** 先用 ResNet-50 和一个 Transformer，读取原引擎信息、采集少量无故障运行，检查能否把明确命名的参数/常量区间映射回原 allocation offset。少量图片用于验证思路，不据此声称覆盖完整 10k。
- **若验证通过，有限覆盖的模块级版本：再约 5–10 个工作日。** 实现区间映射与验证，扩展六模型，处理融合/重排，回填旧日志并报告覆盖率。Transformer 不透明融合子图可能使该阶段失败或显著延长。
- **全内部张量、动态生命周期、元素级版本：数周起，可能更久。** 不保证 TensorRT 8.6 的可见性足以达到完整覆盖。
- **仅完善现有运行时对象级分类：约 1–3 个工作日。** 较易实现，但仍不能称为真实 DNN layer Top-5。

验证通过的判断标准：至少一组明确命名的非 I/O 模块对应到可复核的字节区间；多次新进程与样本下相对布局稳定；独立内容/访存证据验证；能够交叉核对原日志；不依赖改写原 engine。
若只得到层名、kernel 名和大块 allocation，而没有子区间证据，判定尚未打通，不能继续按名称画图。

主目标建议设为“优化后模块/融合算子的参数或常量归属”，先不追求 element。
Top-5 应注明其统计范围，并把未解析比例一起报告；若要声称全网络 Top-5，还需证明未解析部分不会改变排名。
不建议默认重采六模型 × 七档 × 100 次，更不涉及重新跑 CPU→GPU 联合实验。

## 主要技术依据

- NVIDIA TensorRT 8.6 系列指南，Engine Inspector：可见细节取决于构建时 verbosity，部分 next-generation optimizer 子图未完整暴露。
  https://developer.nvidia.com/docs/drive/drive-os/6.0.7/public/drive-os-tensorrt/developer-guide/index.html#engine-inspector
- 同一指南，CUDA Profiling Tools：NVTX 可关联层与 kernel；一个层可对应多个 kernel，并可能插入数据重排。
  https://developer.nvidia.com/docs/drive/drive-os/6.0.7/public/drive-os-tensorrt/developer-guide/index.html
- NVIDIA NVBit：提供动态 SASS 插桩和内存访存追踪的工具基础，但不自动完成 DNN 语义归因，且插桩有额外开销。
  https://github.com/NVlabs/NVBit

这些文档用于评估方法边界；本项目实际六个 8.6.1 引擎的可见性与映射覆盖率尚待原引擎探测确认。
