# M2D 的 GPU L1 数据暴露量与 ResNet-50 算例

这份说明对应 [M2D.md](../M2D.md) 中的 **GPU L1 data exposure** 和 **ResNet-50 worked example** 两段。三联图按计算顺序展示三个问题。图 (a) 说明推理时每个 SM 给 L1 留了多少空间，以及走绕行路径的 kernel 占多少时间。图 (b) 用访存轨迹估算整个 GPU 在一次推理中平均有多少目标数据驻留在 L1。图 (c) 把这个暴露量乘以 BER，得到最高档的 L1 源翻转位数，再和正式实验的 GDDR、L2 位数比较。

![六个模型的 GPU L1 暴露量三联图](../artifacts/g14_l1/analysis/multi_image_20261202/gpu_l1_exposure.png)

[原始三联图 PDF](../artifacts/g14_l1/analysis/multi_image_20261202/gpu_l1_exposure.pdf) · [绘图数据 CSV](../artifacts/g14_l1/analysis/multi_image_20261202/figure_data.csv)

## 1. 图 (a) 先看每个 SM 的容量分配与数据路径

RTX 4090 有 128 个 SM。每个 SM 有 128 KiB SRAM 供 shared memory 与 L1/texture 缓存共享，driver 会为一次 kernel launch 选择相应的分区。设第 $k$ 次 launch 分给 shared memory 的容量为 $S_k$，那么该次 launch 在**每个 SM** 上可用于 L1/texture 的容量上限为

$$
C_k = 128\,\mathrm{KiB} - S_k.
$$

例如，$S_k=100\,\mathrm{KiB}$ 时，$C_k=28\,\mathrm{KiB}$。容量公式及后续乘法中的 $C_k$ 按 byte 计，图例用 KiB 展示，其中 $1\,\mathrm{KiB}=1024\,\mathrm{B}$。$C_k$ 是这块分区最多可以容纳的数据量，目标数据实际驻留多少要由图 (b) 的访存轨迹来估算。

### 用原生推理时间给每次 launch 加权

同一个 kernel 可以执行多次，编号 $k$ 对应一次具体调用。每张图像先预热一次，再取八次原生推理计时。对第 $r$ 次计时，$t_{k,r}$ 是第 $k$ 次 launch 的执行时长，$T_{\mathrm{inf},r}$ 从第一个 kernel 开始到最后一个 kernel 结束，包含 kernel 之间的间隔。实作用下式计算该 launch 在一次推理窗口中的典型时间权重。

$$
\alpha_k =
\operatorname{median}_{r=1,\ldots,8}\!
\left(\frac{t_{k,r}}{T_{\mathrm{inf},r}}\right).
$$

$\alpha_k$ 无量纲。例如，$\alpha_k=0.03$ 表示该 launch 通常占整段推理窗口约 3%。对于 ResNet-50 算例，所有 launch 的 $\sum_k\alpha_k$ 约为 0.831。图 (a) 的纵轴以 **kernel 活跃时间** 为分母，所以还要除以这个和。

$$
P_c = \frac{\sum_{k:\,C_k=c}\alpha_k}{\sum_k\alpha_k},
\qquad
P_{\mathrm{bypass}} = \frac{\sum_{k\in\mathcal{B}}\alpha_k}{\sum_k\alpha_k}.
$$

- **堆叠柱**展示 $P_c$。$c$ 是一个具体的每 SM L1/texture 容量档。分子把采用这个分区的 launch 的时间权重相加。每个模型对五张图像的各档占比分别取均值，柱高合计为 100%。ResNet-50 的算例图像中，28、64 和 96 KiB 分别对应约 **94.59%、3.76%、1.66%** 的 kernel 时间。
- **空心菱形**展示 $P_{\mathrm{bypass}}$。$\mathcal{B}$ 是实际执行过至少一次 L1 绕行异步拷贝的 launch 集合。ResNet-50 的算例图像中，这些 launch 占 kernel 时间的 **93.60%**。菱形取五张图像的中位数，短竖线给出观测的最小值和最大值。

绕行拷贝把全局内存数据送入 SM 的 shared memory，跳过 L1 数据缓存。以 $\mathrm{cp.async.cg}$ 为例，读取可以由 L2 命中服务，L2 未命中时则需要向 GDDR 取数。这个指标按 **launch 时间**计，一个 launch 内执行过一次便将其纳入 $\mathcal{B}$，该 launch 仍可同时包含会经过 L1 的访问。另一个指标按实际执行异步拷贝的线程 lane 次数计，ResNet-50 有 **76.59%** 的异步拷贝 lane 执行走绕行路径，六模型范围为 **45.7%–100%**。两套分母分别回答这种路径活跃了多久、在计数到的异步拷贝中有多常见。图 (b) 的驻留量由访问事件重建，图 (a) 帮助解释其量级。

## 2. 图 (b) 从容量上界算到目标数据的有效暴露量

图 (b) 横轴仍是六个模型，纵轴是**整张 GPU 在一次推理窗口内的平均暴露量**，单位 MiB，使用对数刻度。蓝色空心三角是按容量推得的上界，绿色实心圆是根据轨迹重建的目标数据驻留量。每种点分别取五张图像的中位数，短竖线展示五张图像的最小值到最大值。

### 2.1 容量上界 $R_{\mathrm{cap}}$

$$
R_{\mathrm{cap}} =
\sum_{k\in\mathcal{K}}
  \alpha_k\,8C_k\,\min(N_{\mathrm{SM}},n_k).
$$

| 物理量 | 含义与单位 |
| --- | --- |
| $\mathcal{K}$ | 有访存轨迹覆盖的 launch 集合。ResNet-50 共 57 次 launch，其中 54 次纳入计算。 |
| $n_k$ | 第 $k$ 次 launch 的线程块数，也称 CTA 数。 |
| $N_{\mathrm{SM}}$ | GPU 上的 SM 总数，本实验为 128。 |
| $\min(N_{\mathrm{SM}},n_k)$ | 该 launch 最多可能使用的 SM 数。一个线程块在一个 SM 上执行，32 个块最多用到 32 个 SM。 |
| $8C_k$ | 单个 SM 可用 L1/texture 分区的容量，换算为 bit。 |
| $\alpha_k$ | 此 launch 占整段推理窗口的时间比例。 |

先用每个 SM 的容量乘以最多可能参与的 SM 数，得到这一 launch 执行期间的整卡容量上限。再假设这些分区在 launch 的整个执行期间始终装满，乘以它在整段推理中的时间比例，就得到该 launch 对整段推理平均容量上界的贡献。对有轨迹的 launch 求和，就可以和同一组 launch 重建出的目标驻留量比较。

### 2.2 目标数据的有效暴露量 $R_{\mathrm{L1}}$

实验根据记录的访存事件，在每个 SM 上重放一个组相联缓存代理，用 **32-byte sector** 为驻留跟踪单位。每次 launch 从空状态开始。访问使一个 sector 进入代理缓存时开始一个窗口，逐出、写入导致的模型失效或该 SM 的观测结束会关闭相应窗口。绕行访问和标记为只查找的访问不会分配新的驻留 sector。目标数据驻留时间只统计完整落在本实验登记的推理目标缓冲区中的 sector。同一地址若在两个 SM 上各有一份副本，两份都计入，因为它们分别占用各自的 L1 SRAM。[驻留重建实现](../tools/g14_l1/replay_exposure.cpp)

$$
\bar R_k =
\frac{\sum_{w\in\mathcal{W}_k}256\,\Delta t_{k,w}}{T_k^{\mathrm{trace}}},
\qquad
R_{\mathrm{L1}} = \sum_{k\in\mathcal{K}}\alpha_k\bar R_k.
$$

| 物理量 | 含义与单位 |
| --- | --- |
| $\mathcal{W}_k$ | 第 $k$ 次 launch 内所有已登记目标 sector 的重建驻留窗口集合，按 SM 和各次驻留分别计数。 |
| $256$ | 一个 sector 的 bit 数，即 $32\,\mathrm{B}\times8\,\mathrm{bit/B}$。 |
| $\Delta t_{k,w}$ | 窗口 $w$ 内该 sector 驻留了多久，单位为轨迹 tick。 |
| $T_k^{\mathrm{trace}}$ | 第 $k$ 次 launch 的轨迹跨度，单位同为 tick。 |
| $\bar R_k$ | 在该 launch 内，平均每个时刻驻留的目标数据量，单位为 bit。 |
| $R_{\mathrm{L1}}$ | 在整个推理窗口内，折算到同一时刻的整卡 L1 平均目标数据量，单位为 bit。 |

第一个公式算的是**占用量对时间的积分，再取时间平均**。例如，一个 256-bit sector 在某次 launch 的一半时间里有效驻留，它就贡献 $256\times 0.5=128$ 个平均暴露 bit。如果两个 sector 各驻留一半、且时间上正好交替，它们的总贡献仍是 256 bit。可见驻留时长与同时驻留的数据量共同决定 bit-time。公式中的每个 $256\,\Delta t_{k,w}$ 是一个窗口的 bit·tick，求和再除以总 tick，结果回到 bit。

第二个公式把轨迹重建的 **launch 内平均驻留量**放回无插桩的推理时间轴。具体是先用 $t_{k,r}/T_k^{\mathrm{trace}}$ 将同一 launch 的轨迹时长按比例换算为原生时长，再除以 $T_{\mathrm{inf},r}$。以一次原生计时为例，可以把这两步写成

$$
\frac{1}{T_{\mathrm{inf},r}}\,
\frac{t_{k,r}}{T_k^{\mathrm{trace}}}\,
\sum_{w\in\mathcal{W}_k}256\,\Delta t_{k,w}
=
\frac{t_{k,r}}{T_{\mathrm{inf},r}}\,\bar R_k.
$$

实现采用八次原生计时的比例中位数 $\alpha_k$，并在每次 launch 内按同一个比例换算轨迹时间。整段推理的分母已经包含在 $\alpha_k$ 中。重建以单次 launch 为边界，因此这一口径只累计有轨迹的 kernel 内驻留。ResNet-50 算例的 54 次 launch 覆盖约 **96.27% 的原生 kernel 时间**。[原生计时及聚合实现](../tools/g14_l1/analyze_multi_image.py)

### 2.3 代入 ResNet-50 第 47 次 launch

正文选用五张图像中 **L1 暴露量处于中位数**的那一张，即测试样本索引 0。对其第 47 次 launch，$n_{47}=32$，$C_{47}=28\,\mathrm{KiB}$，所以这次 launch 内的容量上限为

$$
28\,\mathrm{KiB}\times\min(128,32)=896\,\mathrm{KiB}.
$$

重放轨迹得到目标数据的总驻留量 $5{,}659{,}784{,}118{,}272\,\mathrm{bit\cdot tick}$，该 launch 的轨迹跨度是 $958{,}465\,\mathrm{tick}$。由此得到

$$
\bar R_{47} =
\frac{5{,}659{,}784{,}118{,}272\,\mathrm{bit\cdot tick}}
     {958{,}465\,\mathrm{tick}}
\approx 5{,}905{,}050\,\mathrm{bit}
\approx 720.83\,\mathrm{KiB}.
$$

该 launch 占整段推理窗口约 $2.965\%$，因此它对整段推理暴露量的贡献为

$$
\alpha_{47}\bar R_{47}
\approx 0.0296484 \times 720.83\,\mathrm{KiB}
\approx 21.37\,\mathrm{KiB}.
$$

把 54 次 launch 的贡献相加，得到 $R_{\mathrm{cap}}=1.7070\,\mathrm{MiB}$，以及 $R_{\mathrm{L1}}\approx 2{,}159{,}922\,\mathrm{bit}=0.2575\,\mathrm{MiB}$。两者相除约为 **15.08%**，表示在这个输入上，登记目标数据的时间平均驻留量约占对应容量上界的 15.08%。换算时，$1\,\mathrm{MiB}=2^{20}\,\mathrm{B}=2^{23}\,\mathrm{bit}$。图 (b) 的三角和圆分别取各自指标的五图中位数，因此 ResNet-50 的三角约为 $1.7117\,\mathrm{MiB}$，而圆与算例取同一个 $0.2575\,\mathrm{MiB}$。[ResNet-50 逐 launch 数据](../artifacts/g14_l1/analysis/multi_image_20261202/resnet50/multi_image_exposure.json)

## 3. 图 (c) 从暴露量换算成每个 trial 的源翻转位数

对任意存储层 $X$，$R_X$ 是这个存储层的注入口径下的 bit 数，$\mathrm{BER}_X$ 是该档给定的参考位错误率。把每个暴露 bit 对应的参考错误概率相加，得到期望的源翻转位数，再按当前实验口径四舍五入成整数预算 $N_X$。

$$
N_X = \operatorname{round}\!\left(R_X\,\mathrm{BER}_X\right).
$$

乘法计算期望位数，只需要各 bit 在模型中的参考概率，仍可用空间相关的故障模型选择具体位点。例如，一个覆盖多个 bit 的故障事件会贡献多个源翻转位。$N_X$ 计的是计划中的源 bit 数，后续错误能否被读到并传播到推理输出要由读写和执行行为决定。

| 存储层 | ResNet-50 的 $R_X$ | 最高档 $\mathrm{BER}_X$ | 乘积与整数预算 |
| --- | ---: | ---: | ---: |
| L1 | $2{,}159{,}922$ bit，按整段推理折算的目标数据暴露量 | $10^{-4}$ | $215.99\rightarrow\mathbf{216}$ |
| L2 | $230{,}656{,}250$ bit，来自正式实验的有效暴露量 | $10^{-4}$ | $23{,}065.62\rightarrow\mathbf{23{,}066}$ |
| GDDR | $230{,}658{,}144$ bit，正式实验登记的目标区域大小 | $10^{-5}$ | $2{,}306.58\rightarrow\mathbf{2{,}307}$ |

图 (c) 的纵轴是 **每个 trial 的源翻转位数**，同样采用对数刻度。绿色空心圆为五张图像的 L1 估算中位数与范围，蓝色方块和橙色三角分别为正式 GDDR 和 L2 预算。绿色百分比是五张图像的 L1/L2 预算比的中位数。对于 ResNet-50，可以直接读作

$$
\frac{216}{23{,}066}\approx 0.94\%,
\qquad
\frac{216}{2{,}307}\approx 9.36\%.
$$

L1 和 L2 用同样的最高档 SRAM BER，所以两者的预算差距主要由注入面的大小决定。GDDR 的目标区域在这个算例中和 L2 的有效暴露量相近，约为 27.50 MiB。GDDR 最高档 BER 低一个数量级，所以 L1 相对于 GDDR 的预算比约为相对于 L2 的十倍。五张图像的 ResNet-50 L1 预算为 **215–217 位**。若让另外 3 次未追踪的 launch 在代理模型中按潜在参与 SM 的分区容量持续装满，则本算例增加约 $1{,}199{,}221$ 个平均暴露 bit，预算升至 $\operatorname{round}((2{,}159{,}922+1{,}199{,}221)\times 10^{-4})=336$ 位，约为 L2 的 **1.46%**。[正式 GDDR/L2 预算记录](../artifacts/g8/rho10/campaign/run_L9_gpu0_1791901986545930266/summary.json)

## 4. 三张子图合起来支持什么结论

图 (a) 给出访问路径与容量分配的证据。一部分时间里每个 SM 可用于 L1 的空间较小，执行频繁的异步拷贝也可以绕过 L1 来复用 shared memory 中的数据。图 (b) 把访问与驻留转成可比较的整卡 bit-time 结果。对于 ResNet-50 算例，目标驻留量从对应覆盖范围内的容量上界 **1.7070 MiB** 折算为实际重建的平均 **0.2575 MiB**。图 (c) 则用相同口径去回答这一量级会产生多少源翻转，最高档约为 **216 位**。

这组观察覆盖六个模型、每个模型五张来自不同类别的图像。30 组模型和输入的 L1 暴露量约为 **0.095–0.474 MiB**，对应最高档 **80–398 位**，约为各自 L2 预算的 **0.22%–1.20%**。在逐 launch 的代理模型里，将未追踪 launch 的容量补满后，这一比例也至多 **1.50%**。这些结果给出了本文将正式 GPU 故障注入集中在 GDDR 和 L2 的定量依据。结论的适用范围是 RTX 4090、这六个 INT8 TensorRT 引擎和该驻留代理所覆盖的目标数据。L1 对准确率、SDC 或崩溃率的影响是有待实际注入测量的独立问题。
