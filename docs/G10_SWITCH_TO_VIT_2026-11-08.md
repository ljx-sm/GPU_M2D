# 用户取消 Swin 剩余高强度试验并切换 ViT

用户于2026-11-08明确要求停止Swin-T，取消未完成的L6、L7，直接进行ViT的
700个原登记trials。没有将未运行身份推断或补记为Host失败。

## Swin 收尾

先暂停自动拉起并冻结旧控制器，使其不再启动新trial；让已经启动的L6/t034
原生子进程按现有60秒初始化门限正常收尾。其原始观察器和摘要完整保留，清理
结束后，退出被冻结的旧控制器，用原生产校验路径离线发布该次HOST_TIMEOUT，
没有重新执行故障试验。旧结果3337份的SHA保持不变。

最终保留Swin实测536次：L1–L5各100次，L6为35次（t000–t034），L7为已有
检查点t000共1次。取消L6/t035–t099共65次、L7/t001–t099共99次，总计164次。
原Host计划和已有结果均不删除。

`artifacts/g10_host_gpu/cancellations.json`逐项记录取消身份；不生成假的
`result.json`，不计入Host失败、GPU失败、SDC、正常完成或协议缺失。

## ViT 运行范围

守护配置 `watchdog/execution_scope.json` 将 `active_models` 设为
`vit_base_patch16_224`。所有自动启动、恢复和完成判定都遵守该范围，重启后也
不会自动恢复被取消的Swin。原来已完成的四个模型保持原结果。

ViT七档、每档100次，总计700个原登记身份；复用原来的L1/t000和L7/t000
两个检查点，还需新增698次。保留同一seed、BER、引擎、ImageNet10k图片、
60秒初始化预算及原GPU方法/门限，没有另起一套700次或重复原检查点。

## 统计与完成状态

`point_stats`新增显式 `cancelled_trials`，并核验取消身份与实测结果没有重叠。
统计满足：

`resolved + protocol_missing + cancelled + pending = requested`。

取消不计失败或零精度，原每档100个请求的完整有效精度仍不可发布。已观测
条件精度保留，准确率上下界仍包含取消身份的不确定性。原4200身份清单不改写。
当前有164次取消，待执行只统计ViT剩余身份。

选定范围结束后仍执行完整证据检查，并保存
`ALL_42_POINTS_FINISHED_WITH_CANCELLATIONS`和取消数量；守护终态为
`SELECTED_SCOPE_FINISHED`，不会宣称4200个科学样本全部实测完成。

新增5项测试覆盖计数守恒、精度边界、取消与结果重叠、范围选择、忽略已取消
模型的残留目录及非法范围；已有Host/GPU统计、协议缺失及守护回归通过。
切换证据与代码基线更新位于 `artifacts/g10_host_gpu/switch_to_vit/`。

实验和自动守护仍通过 `tmux attach -t g10_watchdog` 查看。
