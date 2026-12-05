# 3D-Perception-Lab 进度总结

项目目前可以从真实 LiDAR 文件一路算到 ROI、体素、BEV 和主平面。可以打开首帧剖面，读出拟合平面的位置，再从原始点重算内点数。[本轮项目审查](../reports/archive/2026-11-22_项目审查.md) · 真实剖面与残差图（本地归档 `outputs/plane_fit_04/plane_residuals.png`）

面向学习的阶段摘要见下文。逐 Step 状态和验收比例在[项目总进度](../reports/archive/PROJECT_PROGRESS.md)中持续更新。

## 1. 到底做了什么

| 阶段 | 实际完成的功能 | 验收证据 | 状态 |
|---|---|---|---|
| 1. 三维坐标与刚体变换 | 右手系的 X/Y/Z 旋转矩阵、点旋转和平移、组合变换及其逆变换 | 16 项测试，合成点演示能恢复输入坐标。算法在 [transforms.py](../src/perception_lab/geometry/transforms.py) | 已验收并提交 `9668692` |
| 1.4 齐次变换补齐 | 用一个 4×4 矩阵表达、应用和组合刚体变换 | 新增 20 项测试，三帧最大正逆往返误差 7.105e−15 m。[手算和实测报告](../reports/archive/progress/01_04_齐次刚体变换.md) | 已验证，待验收 |
| 2. KITTI 点云读取 | 把小端 `float32` 的 Velodyne `.bin` 读成 `(N, 4)`。检查空数据、非法长度和非有限值，统计 XYZ 与强度范围 | 14 项测试，分别用模拟数据与真实 KITTI 单帧保存了图。算法在 [kitti.py](../src/perception_lab/pointcloud/kitti.py) | 已验收并提交 `16881ef` |
| 3. ROI 和 Voxel | 用 XYZ 闭区间筛点，再用 `floor(XYZ / 边长)` 分组。每个体素输出一个 XYZ 质心和平均强度 | 22 项模拟点测试，三帧真实数据的点数和质心与独立实现核对一致。算法在 [processing.py](../src/perception_lab/pointcloud/processing.py) | 已验收，[归档报告](../reports/archive/progress/03_03_真实数据对比与验收.md) |
| 4. BEV | 将 XY 映射到网格，聚合最高 Z、平均强度和点数，输出可跨帧对照的四联图 | 复审后 57 项 BEV 测试，三帧真实数据与独立参考一致。[批量对比与验收](../reports/archive/progress/04_05_KITTI04批量BEV.md) | 4.1–4.5 已验证，待统一验收 |
| 5.1 主平面拟合 | 三点采样、全帧距离评分、支持点精化、单位法向量与偏移 | 20 项专项；三帧的支持点数与原始字节独立复算吻合。[拟合实验](../reports/archive/progress/05_01_RANSAC平面拟合.md) | 已验证，待验收 |

2026-11-22 重新运行全量测试，结果是 **157 项通过、0 项失败**。其中几何 36、KITTI 读取 14、ROI/Voxel 30、BEV 57、RANSAC 20。使用项目内的 `.venv` 与 CPU。

## 2. 用一帧数据看懂成果

本地有 KITTI Odometry 序列 `04` 的前三帧，合计约 `5.68 MiB`。处理对比使用 `000000.bin`，每点四列为 X、Y、Z、强度。

| 对这帧做的操作 | 点数 | 如何理解 |
|---|---:|---|
| 读取并校验原始文件 | 124,231 | 数组 shape 是 `(124231, 4)`，类型是 `float32` |
| 按 X `[-10, 35]`、Y `[-12, 12]`、Z `[-2.5, 2]` 米裁剪 | 72,273 | 保留盒子里的原始点，约占整帧的 58.18% |
| 对 ROI 用 `0.5 m` 体素降采样 | 3,134 | 每个有点的体素输出一行，点数较裁剪后再减少 95.66% |
| 直接在 ROI 原始点上拟合平面 | 58,420 | 共有 80.83% 的 ROI 点距离拟合平面在 0.10 m 内，内点距离 RMSE 为 5.39 cm |

先看真实点云处理前后对比图（本地归档 `outputs/point_cloud_processing_000000.png`）。左图是整帧和 ROI 投影，右上是裁剪后的局部，右下是同一范围内的体素质心。也可以打开模拟点云图（本地归档 `outputs/point_cloud_simulated.png`），对照规则平面在俯视图和三维视图里的样子。

## 3. 现在处于什么进度

| 维度 | 评估 |
|---|---|
| 工程进度 | 50 步中 18 步已实现和验证，11 步已获用户验收。下一个算法任务是 5.2 的地面候选判定。 |
| 验证范围 | 点云读取、ROI 与 Voxel 已用序列 `04` 三帧真实文件验证。复核使用同一组 ROI 和体素参数。模拟测试另外覆盖闭区间边界、负坐标、空结果和异常输入。 |
| 离长期目标的距离 | 已从 LiDAR 前处理走到第一个场景模型，可以解释投票、平面参数和残差。地面识别、聚类、融合与里程计仍需独立验证。 |
| 个人学习进度 | 这里的测试证明项目代码能运行。能否解释每一步、独立重写关键几行和预判参数改变的结果，需要用下面的练习自评。 |

复习第三阶段时，可以先在运行前说清每一步改变了哪批点，以及点数为什么变了。下面的练习用于检查这些基本功。

## 4. 三个自评练习

每项可以记下自己达到的程度。**能跑通**代表能独立复现命令，**能解释**代表能先手算再核对，**能独立改**代表能修改核心逻辑或参数并用测试解释结果。

1. **几何。** 手算点 `(2, 0, 1)` 绕正 Z 轴转 `90°` 后的位置。写出 `rotation_z`，并解释为什么一批按行存储的点要右乘 `R.T`。[坐标系与刚体变换](coordinate_conventions.md)
2. **读取。** 一个 `.bin` 有 48 字节，分别算出 `np.fromfile` 读出的元素数量、`reshape(-1, 4)` 后的 shape。想一想多出 1 字节时，在哪一步应该报错。[KITTI 文件格式与校验](kitti_pointcloud.md)
3. **处理。** 取 X 为 `-0.25`、`0.25`、`0.75` 的三个点，其他坐标取零，强度分别取 `0.8`、`0.2`、`0.6`。用 X 闭区间 `[-0.25, 0.75]` 裁剪，再手算边长为 `1` 时的格号、质心和强度均值。最后用项目函数核对。[ROI 与 Voxel 的手算和验收标准](pointcloud_processing.md)

## 5. 最短复现命令

在 `E:\3D-Perception-Lab` 的 PowerShell 中运行。

~~~powershell
$env:PYTHONPATH = (Resolve-Path -LiteralPath .\src).Path
$env:MPLCONFIGDIR = Join-Path (Resolve-Path -LiteralPath .\.venv).Path 'mplconfig'
& .\.venv\Scripts\python.exe -B -m pytest -q
& .\.venv\Scripts\python.exe -B .\scripts\demo_pointcloud_processing.py
~~~
