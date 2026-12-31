# How to design a GPU-friendly Preconditioner for Newton–GMRES Power Flow

本项目包含独立的 Overleaf 稿件 [report/main.tex](report/main.tex)、六个
[MATPOWER 算例](data/README.md)、C++17 顺序基准和单卡 CUDA 实现。
论文里的主方法对应 `--method gain`。当前交付为源码，尚未编译、运行或测量性能。
报告中的数值例子来自数学推导。

## 在服务器上开始

先进入含有 CMakeLists.txt 的目录。目标环境为 Linux、CMake 3.24 或更高、
支持 C++17 的主机编译器、CUDA Toolkit 12 或更高（含 nvcc、cuBLAS、cuSPARSE、CUB）、
LAPACKE、BLAS/LAPACK、SuiteSparse KLU 和 OpenMP。批处理使用 Bash 和
Python 3.8 以上的标准库。程序直接读取 .m 文件中的数值表，无需 MATLAB。
Debian 或 Ubuntu 上可用下面的包安装 CPU 端依赖。学校集群可以加载等价模块。

```bash
sudo apt-get install build-essential cmake liblapacke-dev libopenblas-dev libsuitesparse-dev
```

在能够看到目标 GPU 的节点上执行以下命令。编译节点看不到卡时，按实际设备设置
`-DCMAKE_CUDA_ARCHITECTURES=80`（A100 示例）或其他匹配的算力编号。

```bash
(cd data && sha256sum -c SHA256SUMS)
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=native
cmake --build build --parallel 4
bash scripts/run.sh validate runs/check
bash scripts/run.sh smoke runs/smoke
```

只需要 CPU 时可另建目录，加上 `-DPF_CUDA=OFF`。缺少 KLU 或 OpenMP 时可以
分别用 `-DPF_KLU=OFF` 和 `-DPF_OPENMP=OFF`，同时从相应的批处理中排除
KLU 或多线程任务。完整对照需要这两个组件。单线程基线建议绑定一个物理核，
并将所有 BLAS 线程数限制为 1。脚本设置了库线程数，CPU 资源和绑核由服务器作业分配决定。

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

3. 先做一次小规模完整求解，再决定长实验的作业时限。每次批处理使用新目录。
   默认主实验包含 6 个网络，每个网络 20 个变体，每个变体 11 次独立计时。
   每次计时在同一进程内预热 3 次。输出含失败记录，只有整组成功才给出速度比。

```bash
CASES="case118 case300" REPS=1 WARMUP=0 METHODS="gain ilu klu" bash scripts/run.sh main runs/pilot
bash scripts/run.sh shapes runs/shapes
bash scripts/run.sh main runs/main
bash scripts/run.sh ablations runs/ablations
bash scripts/run.sh sensitivity runs/sensitivity
bash scripts/run.sh profile runs/profile
bash scripts/run.sh scaling runs/scaling
```

可用 `PLAN_ONLY=1` 先生成实验清单。更多筛选参数和统计定义见
[scripts/README.md](scripts/README.md)。手动运行单个算例的方式如下。

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 build/pfbench --case data/case118.m \
  --backend gpu --method gain --mode solve --out runs/manual --tag example
build/pfbench --help
```

单次命令使用相同目录和标签会覆盖原始输出。批处理拒绝复用旧目录。

## 算法和对照

| 参数 | 含义 |
|---|---|
| gain | 在初始一跳 QR 后按每单位附加 QR 工作量的试探收益排序，在工作量和存储预算内截取最长前缀 |
| one / two | 从首步开始固定一跳或完整两跳，完整两跳忽略选择上限 |
| loss / cost | 按一跳损失除以附加工作量排序，或在正试探收益中优先选择低成本任务 |
| mapped | 探索性对照，按试探收益除以估算的额外 warp 归约阶段数排序，尚未按设备计时标定 |
| oracle | CPU 对每个两跳块完整求解，用真实收益密度排序，仍采用前缀规则，不保证全局最优 |
| none / jacobi / block | 无预条件、标量 Jacobi、按母线的 1×1 或 2×2 块 Jacobi |
| ilu | ILU(0)，可加 `--rcm` 以母线为单位重排，CUDA 按依赖层逐层执行 |
| klu | 单线程 SuiteSparse KLU，复用符号分析，每步重做数值分解并检查真残差 |

默认 `--bw 1 --bn 0.25` 分别表示可额外使用一跳 QR 模型工作量的 100%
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
失败时保留最后的状态和原因，不切换到另一个求解器。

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
  [gpu.cu](src/gpu.cu) 管理两个流、cuBLAS 和 cuSPARSE。GPU 上保留基向量，
  每个 Arnoldi 步把一列 Hessenberg 数据和范数传回 CPU。主机汇总损失和收益。
  Jacobi 的小逆块由 CPU 生成并上传。[ilu.cu](src/ilu.cu) 在设备端分解和求解。
- `solve` 计完整潮流时间，`linear` 只解初始系统，`fit` 只构造初始预条件器。
  计时不包括文件读取和诊断文件写入。`shapes`、`validate`、`switch` 只用于检查。
- `*.csv` 包含每次计时、迭代数和失败原因。`*.steps.csv` 记录每一步的真残差、
  首次乘积偏差、重启长度、工作量、填充、实际收益和上界。`setup_ms` 是
  `symbolic_ms + fit_ms + select_ms` 的累计值。传入 J 和右端另记 `transfer_ms`。
  `fallback_ms` 包含在 `fit_ms` 内。异步阶段有重叠，比较总时间应使用 `total_ms`。
- `--profile` 开启 GPU 应用计时和规则 QR 批次的 `device_fit_ms`，并导出最后一次
  成功计时的末次拟合矩阵及局部信息。`join_ms` 从分流到汇合，比较融合与拆分时
  还需计入分流之前的拟合时间。`sampled_bytes` 是步骤结束时相对空闲显存的变化，
  峰值显存、DRAM 字节数、占用率及并发时间线需另用 Nsight 等工具采集。
  主实验不使用逐次 GPU 事件计时。未测量的字段写作 nan。
- `*.state.csv` 使用外部母线编号和弧度，PV 幅值固定，记录为 nan。
  `*.inverse.csv` 使用从 0 开始的约化矩阵下标。`*.tiles.csv` 的 selected 指
  当前实际拟合的支持集，首步延迟模式下为零。g0 记录初始化时的分数分子，
  oracle 使用精确收益。所选收益与上界的比值只描述逆拟合质量，无法单独预测 GMRES 迭代数。
