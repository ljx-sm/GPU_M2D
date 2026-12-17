# G10 性能优化与六模型验证（2026-11-04）

优化已经接入正式运行入口，并通过 18 项六模型验证。正式全量队列尚未启动：原来的
12 个科学检查点仍占用原始 t000，剩余 4,188 个 trial，性能复测单独保存。CPU 侧
另外准备了 ResNet L1 的 t001–t008 计划，用于验证 8-worker 并行，不执行新正式 GPU trial。

## 已实现的优化

1. **L2 CPU 计数按实际 phase/stride 遍历。** 原先 hits/probed 两个函数每张图都
   扫描全部 unit 并做取模；现在只访问原先实际观测的 unit，观测数量用区间公式
   计算。相同 latency 输入的 hit/probed 输出逐项一致，没有删减测量。
2. **驻留记录按每轮 sweep 批量提交。** 原先对每个 unit 调用一次 observe、重复
   校验和写 last_seen；现在每轮校验一次规则后，以相同 unit 顺序记录相同 periods。
   等价测试覆盖首次命中向前补齐、miss 关闭、重入、跳帧、空 phase 和短范围，
   offsets、periods、observed_units、resident_time、R_eff 全部与原实现一致。
3. **输入缓存继续完整校验，改用 OpenSSL EVP SHA-256。** 原来的 portable SHA
   每次校验约 6.02 GB 数据，在独立基准中仅 hash 就需约 32 秒。优化后仍逐字节
   SHA-256，缓存格式不变。新二进制的缓存 key 重新绑定；预处理代码与原始 payload
   不变，4 份不同预处理数据供六模型复用，全部做了完整摘要验证。
4. **派生文件使用本机较快磁盘。** 约 22.43 GiB 的输入缓存位于
   `/tmp/gpu_m2d_g10_inputs_perf2`；逻辑 `runtime/` 指向 `/tmp/` 中独立候选槽位。
   一次只保留一个活跃候选，缺失的 scratch 缓存可从冻结原始缓存重新派生并完整校验，
   候选始终从 clean Engine 与当前 mask 重建。正式日志、地址和结果留在项目目录。
5. **CPU 准备默认 8 路并行，GPU 仍串行。** 原生 REMU 二进制、PFN 校验和抽样规则
   原样使用。新增八个实际 Host 计划均通过验证，SRAM 计划 SHA 与预先冻结的对应
   seed 一致。独立 seed 不受线程完成顺序影响，不跨 trial 复用物理邻接 catalog。
6. **减少空闲调度等待与重复准备。** GPU 空闲轮询由 30 秒降到 5 秒，判定标准不变；
   bootstrap 同样等空闲。无探针不稳定性诊断复用同预处理的已校验输入缓存。明确的
   GPU 注入前共驻拒绝会完整归档，以相同候选/seed 重试；不计 DUE，不重试已注入
   trial。既有科学检查点和已完成 CPU 计划按证据哈希继续复用。

## 实测收益

单位秒，比较相同六个低档 t000 候选、相同 GPU seed 的完整 GPU 子流程：输入准备、
候选反序列化、无 GPU 故障 10k、L2 测量 10k、故障推理 10k 和恢复验证。
不含并行 CPU 计划生成；优化版扣除了日志中明确记录的 GPU 空闲等待。

| 模型 | 原 GPU 子流程 | 优化版活跃耗时 | 加速比 | 其中优化版 L2 遍历 |
| --- | ---: | ---: | ---: | ---: |
| ResNet-50 | 226.4 | 109.7 | 2.06× | 69.7 |
| MobileNetV3-L | 140.1 | 69.1 | 2.03× | 28.5 |
| EfficientNet-B0 | 175.7 | 107.6 | 1.63× | 52.7 |
| DeiT-S | 218.0 | 104.1 | 2.09× | 63.4 |
| Swin-T | 327.1 | 165.7 | 1.97× | 113.0 |
| ViT-B/16 | 310.4 | 86.6 | 3.58× | 28.1 |

ResNet 和 EfficientNet 的优化验证分别另等了 90、345 秒 GPU 空闲，原始总耗时为
199.7、452.6 秒；这些时间保留在报告中。一次 EfficientNet 测量期间有其他计算
进程进入 GPU，原门控拒绝该尝试；完整证据位于 `environment_rejected/`，没有
把该环境问题算成故障结果。墙钟数据来自单次复测，会受到服务器负载影响。

高档六个候选的原有 Host 失败归因均保持：执行失败、反序列化失败、上下文失败，
以及 DeiT 的已独立证明输出不稳定。多数提前失败的 GPU 子流程从约 43–47 秒降为
约 15–17 秒；DeiT 含测量一致性检查需约 90.8 秒，独立诊断另计。

## 保持实验逻辑的验证

- 六个原始 Engine 的 10k 类别和概率逐条与冻结 golden 完全一致。
- 六个低档受损候选的无 GPU 故障预测，与对应旧检查点候选的预测完全一致；全部
  完成原 G5/G8 独立验证。高档六个候选的失败归因有对应日志或独立诊断证据。
- 新旧可执行 CUDA kernel 的 SASS dump 同为 57,716 字节，SHA-256 均为
  `17c1f19b1e61f125a1248c29e0680e3c7345db4dbe310817b2c6f29cc14014e7`。
  新构建保持旧版 SM 52 目标、CUDA 12.4 和 TensorRT 8.6.1，未改 GPU kernel。
- 12 项 Python 回归测试、probe statistics / residency map / SHA-256 三项 CPU
  测试和原 G5 self-test 通过。测试包含缓存末字节篡改仍被拒绝、候选重建不会累积
  上次错误，以及优化前后故障参数和 seed 完全保留。

独立诊断路径另做了一组验证：编译时补齐优化构建的宏，确保该路径也实际使用 EVP
SHA。DeiT 高档同一候选在无 GPU 注入、无 L2 探针下重复推理；原始引擎的 sync/async
重复均 0 差异，受损候选分别有 8,388 / 8,312 张图片改变类别，两种方式均有 10k
概率改变。与旧证明一致，确认 `HOST_INSTABILITY_CONFIRMED`；包括编译在内共 81.4 秒。
这组诊断单独保存，不覆盖原始证明或正式 trial 结果。

每个新进程仍使用现场 GPU VA→PA 和观测驻留图，因此故障注入后的具体预测可以
与旧单次检查点不同；不能将“相同 seed”理解成跨进程物理故障位置或注入结果逐字节
一致。原来的 12 个正式检查点精度没有被性能复测覆盖。

保留原 BER、CPU SRAM 的 T_D 口径、故障空间模型、100 trials、10k 图片、ρ=10、
GPU 注入面和排除规则、440-cycle 阈值、16-per-SM、32B unit、every=1、auto stride、
alternate=1、每候选一次完整驻留测量以及全部恢复/中性/地址校验。

## L2 测量能否直接复用

本次保留每 trial 现场测量。只读比较旧 G8 同一 pristine Engine 在两个不同进程的
驻留图，并按 allocation/local unit 对齐后，六模型均有 unit 的驻留 periods 不同。
ViT 为 15,897 / 2,933,369 个，约 0.54%；其他模型分别为 547、459、596、60、224 个。
总 R_eff 很接近，并不能证明逐位置、逐时间的驻留窗口相同。候选受损内容及新进程
物理映射也可能改变，直接套一个模型模板会改变当前采样依据。

相同候选、相同进程和分配现场下分组重复注入可另行设计；当前预登记计数中只有
115/4,200 个零 DRAM 翻转候选，加上已知 SRAM 可见翻转为零，能回到 pristine 内容。
这仅是可分组规模的线索，未证明其余候选绝不重复。当前没有为这少量候选改编排或
跨进程共享驻留图。已通过等价 CPU 处理显著缩短测量开销。

CPU 高档的另一热点是原 REMU 依据实际 PFN 构造物理邻接 anchor catalog，ViT
原生单次约 618 秒。不同分配不能直接共享该 catalog；本次用 8 路准备与 GPU 重叠。
在同一张 GPU 并发 trials 会破坏原空闲条件，未采用。其他 GPU 由其他用户使用，
本次仍以 GPU 0 的单卡控制器交接。

## 全量工期与运行

六模型每端点各一次实测，将低/高成本等权映射到各 700 个 trial，考虑 8 路 CPU
准备吞吐，约 3.79 天；每模型均取较慢端点成本，约 6.09 天。两种场景都额外保留
原 DeiT 独立诊断的完整 121.5 秒成本预算；该诊断在性能验证中复用旧证明，没有用
后续额外测得的 81.4 秒诊断成本去压低估计。CPU 吞吐外推假设 8 worker 能重叠工作。

可按 **单卡约 4–7 天，另加 GPU 排队时间** 规划，较原先 8–13 天显著缩短。两个
端点场景不是置信区间或耗时上下界；中间档失败比例、并行吞吐、I/O、共享负载和
超时仍可能改变实际时长。新增 18 项性能验证不会增加正式的 4,200 个试验名额。

正式命令会自动校验并启用优化 runner，无需额外添加性能参数：

```bash
cd /data1/luojx/GPU_M2D
set -o pipefail
bash scripts/run_g10_joint.sh --device 0 --host-workers 8 --formal-only \
  2>&1 | tee -a artifacts/g10_host_gpu/formal.log
```

单次启动一个控制器；已有结果按证据恢复，正式全量由用户在自己的 tmux 会话启动。

关键证据位于 `artifacts/g10_host_gpu/performance_optimization/`：

- `validation/3d9c2d26d38a/validation.json`：18 项验证、阶段时间与证据哈希。
- `prepared_perf2.json`：六模型输入缓存、原始数据来源及完整摘要。
- `device_code_audit_perf2.json`：新旧 SASS 一致性。
- `cpu_parallel_validation.json`：八个额外 Host 计划的 PFN、mask 与冻结 SRAM 计划核对。
- `diagnostic_validation_fast/`：独立诊断的构建参数、原始/受损重复推理与完整证据。
- `l2_reuse_audit.json`：同引擎跨进程驻留图比较。
- `summary.json`：实测提速与工期场景；可用
  `python3 -B tools/g10_host_gpu/summarize_performance.py` 重新生成，不运行 GPU。

当前优化 runner 为 `build-g10-perf2/gpu_m2d_resnet50_int8_g1_5`，SHA-256
`3d9c2d26d38a7741b419b29688fe92cfa86661d798514c87459a6a45b9221416`。
原 `build-g1.5/` runner 保持原 SHA，优化版独立构建；不覆盖已验证的旧科学二进制。
