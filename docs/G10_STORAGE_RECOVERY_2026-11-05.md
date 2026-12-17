# G10 第二次存储等待恢复（2026-11-05）

## 触发与原进程恢复

MobileNetV3 L1/t085 已完成 GPU 测量并通过 `G5_CAMPAIGN_VERIFIED`，但项目共享卷
再次耗尽空间。32 GiB 保护线使提交停在 `G10_STORAGE_WAIT`，数据完整保留于本机
scratch。控制器 PID 3749298 保持运行，空间回升后自行提交同一 GPU attempt
`run_L1_gpu0_1793888362316348194` 并继续后续 trial；没有重新测量、换 seed 或补抽样。

## 删除的可重建缓存

- pip 下载缓存约 6.6 GiB；不含已安装环境。
- 242 个 conda 安装压缩包和 REMU 的 DynamoRIO、TensorRT 下载包，合计
  1,660,000,282 字节。安装后的依赖目录保留。
- 超过 24 小时的 npm 下载缓存和 VS Code 扩展安装包缓存，合计
  1,378,814,376 字节；已安装模块、扩展和用户配置保留。

除 pip 的近似占用外，删除清单保留文件名、大小、时间；conda/REMU 下载包还保留
SHA-256。清单位于 `artifacts/g10_host_gpu/storage_recovery/20261105/`。

## 冷数据迁移，完整保留历史分析能力

历史 G8 rho=10 的 `cache_work.csv` 被崩溃归因分析读取，属于原始故障计划证据，
不能当作普通缓存删除。已迁移 1,454 个独立文件、1,505 个路径，
共 92,774,877,470 字节（86.40 GiB），释放源卷物理占用
86.41 GiB。

持久存储位置为 `/data/luojx/g8cw/`，位于与项目不同的物理文件系统；这不是 `/tmp`。
复制时计算原文件 SHA-256，完成写入后重新读取目标核对摘要，通过后才替换原路径。
每个原路径保留为链接，原有分析代码仍可直接读取；原硬链接别名共同指向同一副本。
迁移最终检查了全部目标大小、时间和 1,505 个链接。

`/data/luojx/g8cw/` 现在保存这些文件的持久副本，属于实验数据，不是可丢弃缓存。
完整映射、原 SHA-256 和迁移状态保存在该目录的 `manifest.jsonl`，项目中也保留
`storage_recovery/20261105/cold_evidence_manifest.jsonl` 副本。

## 控制台日志恢复

原外层 `tee` 在 ENOSPC 后仍向终端输出，但不再更新文件。旧文件原样保留为
`artifacts/g10_host_gpu/formal_before_enospc_20261105.log`，原摘要见
`storage_recovery/20261105_console_recovery.json`。

现有 `formal.log` 路径链接到本机盘
`/tmp/gpu_m2d_g10_console_1057/formal_20261105.log`，由被动 tmux 输出镜像续写。
辅助程序 `tools/g10_host_gpu/console_recovery.py` 随原包装脚本退出而结束，不参与注入
或结果分类。中断期间由 `result.json` 重建的进度行有 `G10_RECOVERED_RESULT` 标记，
没有伪造原始控制台字节；tmux 历史快照另行保存。控制台镜像位于临时盘，正式逐 trial
证据和统计仍保存在项目持久目录。

## 核验与空间口径

- 清理前 794 份结果逐文件 SHA-256 完全一致。
- 固定 assets、trial inventory、运行配置和 GPU runner 共 4 份文件摘要一致。
- 6 个原始引擎、42 份 GPU-only 对照 summary 的摘要与冻结记录一致。
- t085 提交的是阻塞前的同一 attempt；原进程连续产生新结果。
- BER、故障模型、采样种子、100 trials、10k 图像、GPU 映射/驻留/恢复和超时均未改。

核验时已记录 825/4,200 次结果，项目卷可用
896.8 GiB。共享卷同时发生了其他占用变化，因此不能
把全部可用空间增长归功于本次操作。本次删除缓存约
9.4 GiB，另迁出 86.4 GiB。
具体时间、进度和空间快照见 `storage_recovery/20261105/summary.json`。
