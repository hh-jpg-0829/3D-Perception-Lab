# 3D-Perception-Lab

第一阶段用 NumPy 在 CPU 上学习三维坐标系和刚体变换。演示使用三个合成点，涵盖绕轴旋转、平移以及正逆变换。数学推导和手算例子见[坐标系约定](docs/coordinate_conventions.md)。

第二阶段读取 KITTI Velodyne 二进制点云，校验记录并统计 XYZ 和强度范围。格式、演示命令及样本来源见[KITTI 点云读取](docs/kitti_pointcloud.md)。

第三阶段对点云做 ROI 裁剪与 Voxel 体素降采样。手算例子、真实点云对比图的运行方法和验收标准见[点云基础处理](docs/pointcloud_processing.md)。

各阶段验收状态、测试记录和 Step 报告见[项目总进度](reports/PROJECT_PROGRESS.md)。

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
& .\.venv\Scripts\python.exe -B -m pytest -v tests/test_transforms.py
& .\.venv\Scripts\python.exe -B .\scripts\demo_transform.py
~~~

`PYTHONPATH` 让当前 PowerShell 会话启动的 Python 能找到 `src` 中的包。无需激活环境，命令已显式使用 `.venv` 的解释器。

## 目录

| 目录 | 用途 |
|---|---|
| `src/perception_lab/geometry/` | 刚体变换实现 |
| `src/perception_lab/pointcloud/` | KITTI 单帧读取、校验、统计、ROI 裁剪与体素降采样 |
| `tests/` | 旋转方向、变换顺序、数值误差和输入形状测试 |
| `scripts/` | 可运行的演示 |
| `docs/` | 数学约定、推导和手算例子 |
| `reports/` | 总进度、逐步测试与实验报告 |
| `configs/` | 预留给后续实验配置 |
| `outputs/` | 预留给本地实验输出，由 Git 忽略 |

## 验收标准

- 三个轴的正向直角旋转与手算一致，旋转矩阵满足正交性和行列式为 1。
- 纯平移、先旋转后平移和多点广播得到预期坐标，输出 shape 与点输入一致。
- 逆变换恢复输入点，绝对误差不超过 `1e-12`。
- `(0, 3)` 空点集可以变换，错误的点、矩阵或平移 shape 触发 `ValueError`。
- 测试全数通过，演示报告 `Round trip passed: True`。
