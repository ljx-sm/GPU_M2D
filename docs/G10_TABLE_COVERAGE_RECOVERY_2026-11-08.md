# ViT L1/t056：注入前的实测物理地址表覆盖拒绝

## 原因

ViT完成L1/t055后，在t056停止。t056的Host候选有13个可见DRAM位变化，
candidate SHA为 `2207e27e3eea6135940a175cf1a4c629cb976d8974743452b0205c0f0292e6f4`，
GPU seed为 `9821771572912520801`。前置10k推理和L2探针中性检查均通过。

观察器现场映射显示，该进程部分active allocation被分配到现有G3表未覆盖的
低物理地址区间，最低PA为 `0x11c00000`。根据原始完整map重新核对，共49个
active PA页不属于原表的已测universe。G3表最低页面为 `0x1ee00000`。
原snapshot按既有规则拒绝，没有外推物理bank/row关系；G5保留FAIL_CLOSED，
观察器丢失为零，子进程在注入前清理退出，没有执行GPU fault work。

该次不能计作Host失败、GPU DUE/crash或SDC，也不能把未知页伪装成已测页。

## 独立覆盖检查

同一候选使用原正式优化runner、原10k输入和原G3表，固定执行一次bootstrap。
该辅助进程不调用L2探针或GPU故障注入。它完成clean pass，并通过原观察器、
VA→PA、G3 snapshot及原表覆盖检查，状态为G5_BOOTSTRAP_MEASURED。
新进程的最低PA回到 `0x1ee00000`，最高为 `0x24800000`，snapshot全部页面
均属于原始已测表。没有补写、扩张或重建G3表。

这证明新进程在当前条件下能满足原表覆盖；没有证明驱动物理页分配变化的具体
内部原因，也不保证任意后续进程都会落在表内。

## 有界恢复规则

新增 `mapping_coverage.py`，并在自动审查中加入以下严格分支：

- 只接受唯一原因为OUTSIDE G3 table universe的snapshot拒绝，其他映射缺失、
  alias、观测丢失或恢复失败不能匹配。
- 原进程必须完成参考与L2测量、到达gate，但尚未施加GPU故障，且已清理。
- 仅执行一次固定的无故障bootstrap覆盖检查；必须保持候选、runner、GPU UUID、
  workload和G3表相同，并通过实际snapshot覆盖检查。
- 完整归档被拒绝的测量，不计科学结果；每个身份最多允许一次此类恢复。
  同一候选、同一GPU seed进入新的正式进程，重新获取观察器地址与L2驻留图，
  所有原门限必须再次通过，不复用bootstrap的PA或驻留图。
- bootstrap仍在表外或恢复后的正式测量再次被拒绝时，停止审查。需要补测未知
  PA关系时必须真实测量，不能重复重试直到通过或外推GDDR关系。

这是一项有明确证据的注入前测量可行性恢复，不重试任何已注入的科学结果，
不根据准确率选择重复，不更换Host mask/seed。新进程的实际物理位置不声称
与被拒绝进程相同。BER、fault model、表内容、GPU kernel、L2中性/质量门限
及每个成功trial的10k图片保持原样。

原表外尝试保存在t056的 `automatic_recovery/rejected_*/gpu/`，归档证书给出
原逻辑路径到保存路径的对应关系；旧JSON内嵌路径不改写。bootstrap与原PA差异
证据在 `mapping_coverage_recovery/`，新正式结果仍使用t056原登记身份。

## 校验

76项相关测试通过。新增检查覆盖精确错误类型、多个表外页、注入后拒绝、观察器
丢失、清理、错误候选/binary/GPU/table以及bootstrap中出现探针/注入的拒绝。
恢复前3393个已发布结果及冻结配置的SHA保持不变。Swin已取消的164个身份不恢复。

策略文件：`artifacts/g10_host_gpu/policies/g3_coverage_retry_once_v1.json`。
现场目录：`artifacts/g10_host_gpu/trials/vit_base_patch16_224/L1/t056/`。

## 续跑实测

新的t056正式进程通过全部原门限，G5_CAMPAIGN_VERIFIED，零观察器丢失，
完成10k图片，Top-1为77.87%，端到端分类SDC_TOP1。候选SHA和GPU seed均与
原身份一致，原拒绝摘要未变，表/辅助bootstrap/归档证据的SHA均核验通过。
随后t057已启动，守护状态RUNNING；Swin实测数仍为536。证明见
`mapping_coverage_recovery/continued.json`。
