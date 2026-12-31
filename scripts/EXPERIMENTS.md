# Nash 实验顺序与结果回传

## 第一次只跑试验组

在登录节点的 Bash 中执行。若仓库内有自己的修改，先用 `git status --short` 检查并保存。

```bash
cd ~/GPU_project
git pull --ff-only origin main
micromamba activate gpu_deps
bash scripts/first.sh
```

这条命令会保存编译日志，并在同一个 Slurm 作业里依次完成以下检查。

| 阶段 | 算例和检查项 | 如何判断 |
|---|---|---|
| check | 118、300 母线的 Jacobian 有限差分、参考节点隔离、两跳收益、预算及 PV 转 PQ | 4 项都通过 |
| smoke | 118 母线，CPU 和 GPU 分别做一跳拟合、混合拟合、完整潮流 | 6 个任务通过，`comparisons.txt` 中 5 项对照都通过 |
| pilot | 118、300 母线，CPU KLU，CPU 和 GPU 上的两种 ILU 排序及 gain | 共 14 次，检查 `pilot/failures.csv`、最终失配和耗时 |

模型或数值一致性检查失败时脚本会停下。pilot 按对照实验处理，各方法的失败会保留，
不因某个基线不收敛而取消其他基线。试跑不做预热，每项只跑一次，不据此写加速比。
如果只有编译错误或出现 GPU 错误，也请保留压缩包。先诊断再决定是否跑长实验。

最后一行形如 `Return this file: runs/first-XXXXXXXX.tar.gz`。在自己电脑的终端执行
下面的命令，替换用户名和实际文件名，然后把文件上传到对话。可在上传前检查
`environment.txt` 和日志里的机器名、路径等信息。

```bash
scp login@nash.ensimag.fr:GPU_project/runs/first-XXXXXXXX.tar.gz .
```

如果学校需要额外的 Kerberos 登录选项，使用日常可用的 scp 或 SFTP 配置。

## 试跑通过后再做正式实验

以下命令使用首轮已编译的程序。从登录节点仓库根目录执行，每次重新登录时恢复
环境。正式实验按网络分开提交，避免单个作业超时丢掉其他网络的数据。
每个作业只运行一个驱动进程，CPU 与 GPU 对照在同一节点顺序进行。
默认资源和时限是示例，先根据 pilot、可用分区和队列限制调整。重复提交时输出目录应改名。

```bash
cd ~/GPU_project
micromamba activate gpu_deps
export BIN=build-nash/pfbench
mkdir -p runs/report
```

### 1. 结构统计和数值基准

```bash
srun --ntasks=1 --cpus-per-task=1 --mem=4G bash scripts/run.sh shapes runs/report/shapes
METHODS=oracle srun --ntasks=1 --cpus-per-task=1 --mem=4G \
  bash scripts/run.sh validate runs/report/oracle
```

`shapes` 对六个网络统计任务尺寸、超限比例和被上限排除的拟合损失。
`oracle` 在两个小网络计算精确两跳收益用于排序，仍采用预算前缀规则。
它用于解释筛选误差，运行时间不能当成给定预算下的最优时间。

### 2. 主实验，优先完成

先单独提交 118 母线，查看 `pfbench-<作业号>.out` 和 `failures.csv`。主实验按每种
方法预热 3 次、独立计时 11 次的协议执行。每个网络有 20 个变体，共 220 次计时。
完整两跳、大型网络和逐层 ILU 可能更慢，后续作业要按实际情况增加时限。

```bash
CASES=case118 sbatch --time=01:00:00 scripts/run.sbatch main runs/report/main-case118
squeue -u "$USER"
```

确认首个作业正常后再提交其余网络。若学校限制排队作业数，可分批运行。

```bash
for c in case300 case1354pegase case2869pegase case9241pegase case13659pegase; do
  CASES="$c" sbatch --time=02:00:00 --mem=8G scripts/run.sbatch main "runs/report/main-$c"
done
```

这一组回答三个问题。首先，CPU 与 GPU 的同一算法有多少加速。其次，GPU gain
能否在相同精度下快过单核 KLU 或 ILU。最后，相比一跳、全两跳、低成本优先或按残差选点，
按试探收益筛选究竟省了多少构造时间、GMRES 迭代和总时间。报告同时保留不收敛和超时记录。
同一分组缺少任何一次成功记录都不报告该组速度比。对比不同算法前还要核对收敛到的电压。

### 3. GPU 并行设计和消融

先用 118 和 1354 两个算例。条件允许时把下面的列表扩展至其余四个网络。

```bash
for c in case118 case1354pegase; do
  CASES="$c" sbatch --time=02:00:00 --mem=8G scripts/run.sbatch ablations "runs/report/ablations-$c"
  CASES="$c" REPS=3 sbatch --time=01:00:00 --mem=8G scripts/run.sbatch profile "runs/report/profile-$c"
done
```

`ablations` 分别改变预算、尺寸上限、是否立即扩展、单流或双流、融合评分、
PQ 共用 QR、任务分组和行乘法。使用无逐次事件计时的完整求解时间比较变体。
`profile` 用 CUDA 事件分解常规 QR 和预条件器应用时间，提供同一初值的矩阵对照。
看融合评分时要把分流前的拟合和后面的汇合区间一起看。不要把有计时插桩的
总时间混进主实验，也不要把重叠阶段相加作为端到端时间。

### 4. CPU 扩展和容差敏感性

```bash
srun --ntasks=1 --cpus-per-task=4 --mem=4G bash scripts/run.sh scaling runs/report/scaling
for c in case118 case1354pegase; do
  CASES="$c" sbatch --time=02:00:00 --mem=8G scripts/run.sbatch sensitivity "runs/report/sensitivity-$c"
done
```

`scaling` 在 1354 和 9241 母线上测 1、2、4 线程的局部 QR。能分到 8 核时可改用
`--cpus-per-task=8`。记录实际 CPU 绑定。敏感性对照改变线性容差、自适应策略和
初始电压，每个网络 660 次计时。时间允许时可覆盖六个网络。报告只描述实际覆盖的范围。

### 5. 可选的硬件计数器和时间线

只有节点安装 Nsight 且允许使用性能计数器时再跑。第一条观察计算和筛选的时间线，
第二条对部分 QR 与行乘法内核采样。共享 GPU 上应注明资源竞争。
如果工具不可用，保留报错，不用逻辑访存字节替代实测 DRAM 流量。
完整 Roofline 图还需要可复现的持续带宽测量和硬件峰值，单独的事件耗时无法提供这些数据。

```bash
mkdir -p runs/report/nsight
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
srun --gres=shard:1 --cpus-per-task=4 --mem=4G \
  nsys profile --trace=cuda --sample=none --cpuctxsw=none -o runs/report/nsight/streams \
  "$BIN" --backend gpu --case data/case1354pegase.m --method gain --mode linear \
  --out runs/report/nsight --tag timeline >runs/report/nsight/nsys.log 2>&1
srun --gres=shard:1 --cpus-per-task=4 --mem=4G \
  ncu --kernel-name 'regex:fit_kernel|rows_kernel' --launch-count 16 \
  --section SpeedOfLight --section MemoryWorkloadAnalysis --section Occupancy \
  --csv --log-file runs/report/nsight/kernels.csv \
  "$BIN" --backend gpu --case data/case1354pegase.m --method gain --mode linear \
  --out runs/report/nsight --tag counters >runs/report/nsight/ncu.log 2>&1
```

工具说明见 [Nsight Systems](https://docs.nvidia.com/nsight-systems/UserGuide/index.html)
和 [Nsight Compute CLI](https://docs.nvidia.com/nsight-compute/NsightComputeCli/index.html)。

## 正式结果怎么发回

等相关作业结束后，保留 `runs/report/` 下的原始文件。每组压缩一次，方便分批发送。
如有作业超时，没有生成完整汇总，也把已有输出和相应的 Slurm 日志一起发回。
不要把实验输出推到公共仓库。

```bash
for d in runs/report/*/; do
  [ -d "$d" ] || continue
  tar -czf "runs/$(basename "$d").tar.gz" "$d"
done
ls -lh runs/*.tar.gz
```

先发 `shapes.tar.gz` 和 `main-case118.tar.gz`，再发其他网络与消融组。
文件过大时先发以下精简版，并在服务器上保留完整目录供复核。

```bash
find runs/report -type f \( -name 'summary.csv' -o -name 'failures.csv' -o -name 'plan.csv' \
  -o -name 'exits.csv' -o -name 'environment.txt' -o -name '*.steps.csv' -o -name '*.caps.csv' \) \
  -print0 | tar -czf runs/report-small.tar.gz --null -T -
```

精简包用于先做统计。完整的最终电压、逐次时间、拟合误差和失败原因要检查
`*.state.csv`、各次原始 CSV、`*.tiles.csv` 和 `*.log`。
