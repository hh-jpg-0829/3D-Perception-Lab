# 3D-Perception-Lab

KITTI 三维感知与定位实验平台。用 NumPy 和 SciPy 在 CPU 上实现地面分割、障碍物几何聚类、LiDAR–Camera 投影与连续帧里程计。每项真实实验保留帧号、输入口径、参数和可复算的原始指标。[总进度与验收状态](reports/PROJECT_PROGRESS.md) · [整体审核入口](reports/2026-11-24_v2_整体验收.md)

```mermaid
flowchart LR
    L[Velodyne 原始点与行号] --> R[ROI 裁剪]
    R --> G[三段地面拟合]
    G --> V[非地面体素]
    V --> D[DBSCAN 与几何 AABB]
    S[SemanticKITTI 标签] --> E[双口径逐点评估]
    G --> E
    I[相机图像和标定] --> P[LiDAR 到图像投影]
    L --> P
    D --> P
    R --> C[三种采样的连续帧 ICP]
    G --> C
    C --> T[轨迹累乘]
    T --> M[内部 ATE 与 RPE]
    GT[相机参考位姿转至雷达系] --> M
```

![KITTI 四项实测。04 首帧展示三段地面、聚类框和深度投影。07 转弯段展示 150 帧的参考轨迹与恒速初值的混合体素 ICP。](docs/figures/v2_kitti_overview.png)

上排是序列 04 首帧：左图按三段拟合标出地面，右图给出非地面簇的 15 个几何候选框。左下是同帧相机深度叠图。右下比较 07 的 150 帧轨迹，图中的 CV 表示恒速初值。前三图出自同一帧；公开两段轨迹的全部采样配置，便于核查不同场景下的误差。[拼图生成脚本](scripts/build_project_overview.py) · [图像输入指纹](docs/figures/v2_kitti_overview.json)

| 模块 | 实际评测范围 | 核心结果 |
|---|---|---|
| 地面分割 | 两序列 421 帧，固定验证集 295 帧 | 验证集三段模型的严格道路 / 扩展地面 micro-IoU 为 0.5078 / 0.8230。[评估与失败案例](reports/progress/v2_01_地面分割与逐点评估.md) |
| Voxel、DBSCAN 与 AABB | 与地面相同的 421 帧 | 完整 ROI 体素输出逐帧与参考实现相同，逐帧加速比中位数 4.88×；CPU 流水线中位数 109.04 ms，P95 134.39 ms。[流水线与计时边界](reports/progress/v2_02_体素聚类与感知流水线.md) |
| LiDAR–Camera 融合 | 04 前 30 帧，每帧 12 种外参扰动 | 偏航 +1° 的像素位移中位数 14.29 px、P95 20.39 px；标称投影耗时中位数 6.72 ms。[投影与扰动](reports/progress/v2_03_相机投影与外参扰动.md) |
| ICP 里程计 | 04 直道和 07 转弯各 150 帧，每段 6 条轨迹 | 恒速初值下，04 去地面组首帧对齐 ATE RMSE 5.10 m，07 混合组 0.94 m；04 混合组为 16.81 m。[所有条件与内部 ATE/RPE](reports/progress/v2_04_连续ICP里程计.md) |
| 跨模块鲁棒性 | 相同两段共 300 帧，5 种条件，1,490 次相邻配准 | 5 cm XYZ 噪声使共同原行上的扩展地面 micro-IoU 下降 0.09162；单步平移 RPE 均值从 7.53 升至 9.48 cm。[鲁棒性实测与较差帧](reports/progress/v2_05_鲁棒性与展示.md) |

KITTI 04/07 提供扫描、图像、标定与参考位姿，SemanticKITTI 提供语义标签。图对真实输入做了地面着色、几何框、像素深度叠加与轨迹绘制。数据归属 Geiger、Lenz、Urtasun 等（KITTI）和 Behley 等（SemanticKITTI）；数据及衍生可视化的来源、非商业和相同方式共享许可见项目记录。[来源与许可](reports/daily/2026-11-24_data_plan.md) · [正式实验协议](docs/v2_real_data_protocol.md)

## 从哪里开始

- 学习几何与数据流可依次读[坐标系与手算](docs/coordinate_conventions.md)、[KITTI 二进制格式](docs/kitti_pointcloud.md)、[ROI 与体素](docs/pointcloud_processing.md)、[三帧 BEV](reports/progress/04_05_KITTI04批量BEV.md)。
- 复现实验先配置下方的项目环境。代码与虚拟环境在 E 盘；已校验输入位于 P40 上的 `F:\3D-Perception-Lab\data\kitti_odometry`。各脚本都可传入其他数据路径，重新生成结果时选择新的输出目录。[Stage 1–3 复现命令](reports/daily/2026-11-24_v2_复现.md) · [Stage 4–5 复现与审核材料](reports/2026-11-24_v2_整体验收.md)
- 面向实习评估时，可按感知融合或定位方向选读量化实验、失效案例和复现记录。[两版项目经历](docs/v2_实习项目经历.md)

## 环境

在项目根目录打开 PowerShell。首次创建环境时，先确认 `python` 指向 Python 3.11，再创建虚拟环境并安装依赖。已配置好 `.venv` 的工作区可以直接运行下一节。

~~~powershell
python -c "import sys; print(sys.version); print(sys.executable)"
python -m venv .venv
& .\.venv\Scripts\python.exe -m pip install -r requirements.txt
~~~

## 测试与演示

~~~powershell
$env:PYTHONPATH = (Resolve-Path -LiteralPath .\src).Path
$env:MPLCONFIGDIR = Join-Path (Resolve-Path -LiteralPath .\.venv).Path 'mplconfig'
& .\.venv\Scripts\python.exe -B -m pytest -q
& .\.venv\Scripts\python.exe -B .\scripts\demo_transform.py
$runDir = Join-Path .\outputs ('plane_fit_' + (Get-Date -Format 'yyyyMMdd_HHmmss_fff'))
& .\.venv\Scripts\python.exe -B .\scripts\demo_plane_fit.py --output-dir $runDir
~~~

`pytest.ini` 为仓库根目录启动的 pytest 加入 `src`，单独运行全量测试只需 `& .\.venv\Scripts\python.exe -B -W error -m pytest -q -p no:cacheprovider`。上面的 `PYTHONPATH` 设置还使独立实验脚本可以导入同一个包。全量 pytest 使用合成输入；平面拟合演示读取本地 KITTI 04 的前三帧。复验时为实验指定新的输出目录。

## 目录

| 目录 | 用途 |
|---|---|
| `src/perception_lab/geometry/` | 刚体变换实现 |
| `src/perception_lab/pointcloud/` | KITTI 读取、地面分割、体素、聚类与 ICP 配准 |
| `src/perception_lab/visualization/` | BEV 行列映射、高度、强度和点数聚合 |
| `src/perception_lab/fusion/`、`evaluation/` | 相机投影、逐点语义度量与内部轨迹误差 |
| `tests/` | 合成输入的算法单测与脚本集成测试 |
| `scripts/` | 真实数据实验、冻结范围核查和教学演示 |
| `docs/` | 数学约定、推导和手算例子 |
| `reports/` | 总进度、逐步测试与实验报告 |
| `configs/` | 冻结的数据范围、管线、融合及 ICP 参数 |
| `outputs/` | 预留给本地实验输出，由 Git 忽略 |

## 第一阶段基础变换验收标准

- 三个轴的正向直角旋转与手算一致，旋转矩阵满足正交性和行列式为 1。
- 纯平移、先旋转后平移和多点广播得到预期坐标，输出 shape 与点输入一致。
- 逆变换恢复输入点，绝对误差不超过 `1e-12`。
- `(0, 3)` 空点集可以变换，错误的点、矩阵或平移 shape 触发 `ValueError`。
- 测试全数通过，演示报告 `Round trip passed: True`。
