# How to design a GPU-friendly Preconditioner for Newton–GMRES Power Flow

本项目包含独立的 Overleaf 稿件 [report/main.tex](report/main.tex)、六个
[MATPOWER 算例](data/README.md)、C++17 顺序基准和单卡 CUDA 实现。
主方法为静态 `--method cap64`。它用约化电网和母线类型确定各局部 QR 的尺寸，
把能放入 64 行、32 列内核的任务扩展到两跳。求解期间复用稀疏结构，每步重算系数。
[论文 PDF](report/report.pdf) 中的 GPU 先导数据来自原动态版本。

## 在 Nash 跑最后一轮 Cap64 实验

在 Nash 登录节点执行以下命令。若服务器上有未提交的 README 修改，请先保留副本或用
`git stash push -- README.md` 保存，再更新仓库。

```bash
cd ~/GPU_project
git pull --ff-only origin main
micromamba activate gpu_deps
bash scripts/final.sh
```

脚本编译到 `build-nash/`，用 `srun` 申请一个 GPU shard、4 个 CPU 和 4G 主机内存。
默认计算能力 7.5，可用 `PF_ARCH=86 bash scripts/final.sh` 覆盖。通过一致性检查后，
六个网络各跑 15 种配置，每种计时 5 次。1354 和 9241 母线另跑 GPU 分项测试。
对容易在短重启下停滞的 13659 母线，脚本自动另跑 GMRES(500)，保持每个系统
1000 次迭代上限及原容差。需要单独重跑这一组时用 `bash scripts/final.sh m500`。
比较耗时时分别查看 `main/` 和 `m500/`，保留主实验中所有不收敛的记录。
先回传 `runs/final-XXXXXXXX-index.tar.gz`，各网络的完整压缩包留在服务器上供复核。
只查看清单用 `bash scripts/final.sh --plan`，只编译和校验用 `bash scripts/final.sh check`。

**[实验顺序、对应命令和结果回传](scripts/EXPERIMENTS.md)**。下面是首次安装和手动分步运行的说明。

## 在 Nash 上编译和运行

在登录节点准备环境、编译并提交作业。单个程序或整组实验都由 Slurm 分配计算节点。
以下命令使用 Bash，在仓库根目录执行。用户名 `login` 按学校账号替换。

### 第一次登录和检查资源

```bash
ssh -K login@nash.ensimag.fr
git clone https://github.com/tritianyu/GPU_project.git
cd GPU_project
sinfo -o "%15P %10a %25G %N"
srun --gres=shard:1 --cpus-per-task=4 --mem=4G \
  nvidia-smi --query-gpu=name,compute_cap,memory.total --format=csv
```

已有仓库时直接进入该目录。使用整卡配额时可按分区配置把 `--gres=shard:1` 换为
`--gres=gpu:1`。按课程 Lab 1 的共享 GPU 设置，以下示例申请一个 shard。
`--mem=4G` 指每个节点的主机内存。共享 GPU 上的其他作业可能影响计时，
正式实验要保留作业号、设备型号、资源申请和重复测量的分布。
参见 [Slurm 共享 GPU](https://slurm.schedmd.com/gres.html#Sharding) 和
[srun 资源参数](https://slurm.schedmd.com/srun.html)。

### 准备登录节点上的依赖

已有 `gpu_deps` 时只需激活。首次安装可按
[micromamba 官方说明](https://mamba.readthedocs.io/en/latest/installation/micromamba-installation.html)
在用户目录安装，按安装提示重新打开终端或加载 Bash 配置。以下命令只需执行一次。

```bash
"${SHELL}" <(curl -fsSL https://micro.mamba.pm/install.sh)
# 安装并初始化 Bash 后重新登录，再创建环境
micromamba create -n gpu_deps -c conda-forge openblas liblapacke suitesparse -y
```

每次登录后，在编译、`srun` 或 `sbatch` 前激活相同的环境。下面的 `nvcc`
使用集群提供的 CUDA Toolkit。找不到时先查看学校可用的 CUDA 模块。

```bash
cd ~/GPU_project
micromamba activate gpu_deps
echo "$CONDA_PREFIX"
cmake --version
nvcc --version
(cd data && sha256sum -c SHA256SUMS)
```

需要 CMake 3.23 或更高、C++17、OpenMP、CUDA Toolkit 12 或更高（含 cuBLAS、
cuSPARSE 和 CUB）、LAPACKE、BLAS/LAPACK 和 SuiteSparse KLU。
汇总脚本使用 Python 3.8 以上的标准库。程序直接读取 .m 数值表，无需 MATLAB。
若系统 CMake 或 Python 过旧，可用
`micromamba install -n gpu_deps -c conda-forge 'cmake>=3.23' 'python>=3.8'`。

### 登录节点编译

下例按计算节点报告的算力 7.5 选择 `75`。如果分配到其他设备，按查询结果改写
架构编号，例如 8.6 对应 `86`。登录节点可能看不到 GPU，请显式指定目标架构。
参见 [CMake CUDA_ARCHITECTURES](https://cmake.org/cmake/help/latest/prop_tgt/CUDA_ARCHITECTURES.html)。

```bash
cmake -S . -B build \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_ARCHITECTURES=75 \
  -DCMAKE_PREFIX_PATH="$CONDA_PREFIX"
cmake --build build --parallel 4
```

配置输出会显示 LAPACKE 和 KLU 的头文件目录、库文件及 CUDA 架构。
如果旧缓存仍指向另一个环境，换用新构建目录，并设置 `BIN` 指向对应的 pfbench。
只做 CPU 对照时可加 `-DPF_CUDA=OFF` 并设置 `BACKENDS=cpu`。缺少 KLU 或 OpenMP
时可加 `-DPF_KLU=OFF` 或 `-DPF_OPENMP=OFF`，相应排除 KLU 或多线程实验。

### 计算节点检查

```bash
srun --gres=shard:1 --cpus-per-task=4 --mem=4G ./build/device_query
srun --ntasks=1 --cpus-per-task=1 --mem=4G bash scripts/run.sh validate runs/check
srun --gres=shard:1 --cpus-per-task=4 --mem=4G bash scripts/run.sh smoke runs/smoke
```

`device_query` 查询当前作业可见的 CUDA 设备。`validate` 只需要 CPU。
`smoke` 在一次分配中顺序完成 CPU 和 GPU 两端的拟合及潮流求解。
每次使用全新的输出目录。省略末尾的目录名会按作业号自动命名。
在已有的计算节点交互式作业内可直接执行 `bash scripts/run.sh smoke`。

## 建议的检查顺序

1. 查看 `runs/check/failures.csv` 和单次日志。`validate` 用有限差分核对
   AC Jacobian，检查三节点参考母线反例，独立重算局部残差、嵌套 QR 增益、
   混合矩阵行长及两项预算。`switch` 把一个 PV 母线放到其无功上限，
   和从数据重新建立的 PQ 系统比较。小算例的 `oracle` 也可能因为 GMRES 达到上限而失败。
2. 查看 `runs/smoke/failures.csv`，分别检查首步一跳拟合与同一初值下立即
   重新拟合的混合模式。以下花括号写法需要 Bash。只有两端都收敛时才比较最终状态。

```bash
python3 scripts/compare.py runs/smoke/case118_{cpu,gpu}_gain_default_fit_r1.inverse.csv
python3 scripts/compare.py runs/smoke/case118_{cpu,gpu}_gain_mixed_fit_r1.tiles.csv
python3 scripts/compare.py runs/smoke/case118_{cpu,gpu}_gain_mixed_fit_r1.inverse.csv
python3 scripts/compare.py runs/smoke/case118_{cpu,gpu}_gain_default_solve_r1.state.csv
```

3. 在同一个作业里跑两组小算例，确认运行时间和内存需求。直接执行单个求解器时也要限制 BLAS 线程数。

```bash
CASES="case118 case300" REPS=1 WARMUP=0 METHODS="gain ilu klu" \
  srun --gres=shard:1 --cpus-per-task=4 --mem=4G bash scripts/run.sh main runs/pilot

srun --gres=shard:1 --cpus-per-task=4 --mem=4G \
  env OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  ./build/pfbench --case data/case118.m --backend gpu --method gain \
  --mode solve --out runs/manual --tag example
```

### 长实验与作业管理

主实验有 6 个网络，每个网络 20 个变体，每个变体 11 次独立计时。
每次计时在同一进程内预热 3 次。可以先在登录节点生成清单，再按算例分批提交。
下例的时限和内存仅为起点，按试跑估计和分区限制调整。

```bash
PLAN_ONLY=1 bash scripts/run.sh main runs/preview
CASES=case118 sbatch --time=00:30:00 scripts/run.sbatch main
squeue -u "$USER"
```

`scripts/run.sbatch` 默认申请一个 shard、4 个 CPU 和 4G 主机内存。
日志为 `pfbench-<作业号>.out`，上例的结果为 `runs/main-<作业号>/`。
优先检查 `failures.csv`。完整的分组计时通过检查后才计算速度比。
完整两跳拟合可能需要更多内存。CPU 扩展实验只申请 CPU。

```bash
srun --ntasks=1 --cpus-per-task=1 --mem=4G bash scripts/run.sh shapes
srun --ntasks=1 --cpus-per-task=4 --mem=4G bash scripts/run.sh scaling
```

更多筛选参数和统计定义见 [scripts/README.md](scripts/README.md)。
单次命令使用相同目录和标签会覆盖原始输出。批处理拒绝复用旧目录。

## 算法和对照

| 参数 | 含义 |
|---|---|
| cap64 | 静态尺寸规则，首步使用混合支撑。加 `--delay` 则首步只用一跳，第二步启用预先确定的混合支撑 |
| gain | 在初始一跳 QR 后按每单位附加 QR 工作量的试探收益排序，在工作量和存储预算内截取最长前缀 |
| one / two | 从首步开始固定一跳或完整两跳，完整两跳忽略选择上限 |
| loss / cost | 按一跳损失除以附加工作量排序，或在正试探收益中优先选择低成本任务 |
| mapped | 探索性对照，按试探收益除以估算的额外 warp 归约阶段数排序，尚未按设备计时标定 |
| oracle | CPU 对每个两跳块完整求解，用真实收益密度排序，仍采用前缀规则，不保证全局最优 |
| none / jacobi / block | 无预条件、标量 Jacobi、按母线的 1×1 或 2×2 块 Jacobi |
| ilu | ILU(0)，可加 `--rcm` 以母线为单位重排，CUDA 按依赖层逐层执行 |
| klu | 单线程 SuiteSparse KLU，复用符号分析，每步重做数值分解并检查真残差 |

动态 Cap64 对照沿用 `--method loss --bw 1000000 --bn 1000000 --pmax 64 --qmax 32`，
仅保留一跳损失为正的可扩展母线。加 `--immediate` 则首步筛选后立即重做混合拟合。
静态 Cap64 固定尺寸上限，不读取数值评分，不受 `--bw` 或 `--bn` 限制。
单独调用程序且省略 `--method` 时仍运行旧版 `gain`。

对用预算筛选的算法，默认 `--bw 1 --bn 0.25` 分别表示可额外使用一跳 QR 模型工作量的 100%
和一跳系数槽位的 25%。工作量以三倍浮点操作数计成整数。候选尺寸默认
`--pmax 64 --qmax 32`。同分按输入母线次序处理。选中模式从第二个
Newton 系统开始使用，各步重新拟合系数。`--immediate` 在首步立即重做
整个混合拟合。`--separate-pq` 将 PQ 的两个右端拆开，预算仍按配对的模型计。
`--serial` 在进入 GMRES 前等待选点，`--split` 独立计算试探收益，
`--exact-widths` 按实际列数分开启动，内核分配仍按 8 列取整。
`--nu 1` 改变每行的协作线程数，`--library` 使用 cuSPARSE 乘以 Z。
`--threads` 仅并行 CPU 的局部拟合。

默认初始角取参考角、PQ 电压幅值取 1。可用 `--case-start` 改用算例给定状态。
固定母线类型，忽略 OPF 和自动无功限值切换。网络要求单一参考母线，
算例为常功率注入，索引为 32 位。非线性停止条件为无穷范数不超过 1e-8，
最多 20 步，Armijo 搜索最多减半 12 次。内层使用 FP64、右预条件 GMRES(50)、
两遍经典 Gram–Schmidt 和显式真残差，默认相对容差 1e-2、500 次迭代上限。
最后一轮对所有配置显式设置 `--limit 1000`。失败时保留最后的状态和原因，不切换到另一个求解器。

## 实现与计时边界

- [grid.cpp](src/grid.cpp) 负责解析、导纳矩阵和极坐标导数。[main.cpp](src/main.cpp)
  管理 Newton、回溯和输出。[gmres.hpp](src/gmres.hpp) 在两个后端共享投影问题和重启逻辑。
- [spai.cpp](src/spai.cpp) 在主机构造约化图的邻域、列索引、稀疏槽位和任务表，
  并提供 LAPACKE 顺序 QR。[cpu.cpp](src/cpu.cpp) 是匹配的 CPU 实现。
- [local.cu](src/local.cu) 中，至多 32 行的任务由一个 warp 处理，两个 warp
  各做一块。33 到 64 行时，128 个线程合作处理一块，每轮更新两列。
  两类都最多 32 列。超出尺寸或出现异常时，CPU 重算异常任务并回传修复后的系数数组。
  这部分可能占完整两跳对照的大量时间。
- [select.cu](src/select.cu) 在 GPU 做稳定基数排序和双预算前缀扫描。
  [gpu.cu](src/gpu.cu) 仅在动态筛选时创建第二个流和排序工作区。GPU 上保留基向量，
  每个 Arnoldi 步把一列 Hessenberg 数据和范数传回 CPU。主机汇总损失和收益。
  Jacobi 的小逆块由 CPU 生成并上传。[ilu.cu](src/ilu.cu) 在设备端分解和求解。
- `solve` 计完整潮流时间，`linear` 只解初始系统，`fit` 只构造初始预条件器。
  计时不包括文件读取和诊断文件写入。`shapes`、`validate`、`switch` 只用于检查。
- `*.csv` 包含每次计时、迭代数和失败原因。`*.steps.csv` 记录每一步的真残差、
  首次乘积偏差、重启长度、工作量、填充、实际收益和上界。`setup_ms` 是
  `symbolic_ms + fit_ms + select_ms` 的累计值。传入 J 和右端另记 `transfer_ms`。
  `fallback_ms` 包含在 `fit_ms` 内。异步阶段有重叠，比较总时间应使用 `total_ms`。
  `layouts` 统计新建的稀疏布局，`oversize` 统计各次拟合中超出尺寸的任务，
  `fallback` 统计实际 GPU 回退，含数值异常。动态立即启用时首步有两次拟合。
  `cycle_lengths` 与 `cycle_residuals` 分别记录每轮长度和更新后的真相对残差。
  `summary.csv` 中 `cgs2_flops` 和 `basis_bytes` 是按实际周期推算的正交化工作量
  和按重启参数分配的基向量字节数。二者均不代表实测的 DRAM 流量。
- `--profile` 开启 GPU 应用计时和规则 QR 批次的 `device_fit_ms`，并导出最后一次
  成功计时的末次拟合矩阵及局部信息。`join_ms` 从分流到汇合，比较融合与拆分时
  还需计入分流之前的拟合时间。`sampled_bytes` 是步骤结束时相对空闲显存的变化，
  峰值显存、DRAM 字节数、占用率及并发时间线需另用 Nsight 等工具采集。
  主实验不使用逐次 GPU 事件计时。未测量的字段写作 nan。
- `*.state.csv` 使用外部母线编号和弧度，PV 幅值固定，记录为 nan。
  `*.inverse.csv` 使用从 0 开始的约化矩阵下标。`*.tiles.csv` 的 selected 指
  当前实际拟合的支持集，首步延迟模式下为零。g0 记录初始化时的分数分子，
  oracle 使用精确收益。所选收益与上界的比值只描述逆拟合质量，无法单独预测 GMRES 迭代数。
