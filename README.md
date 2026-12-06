# 3D-Perception-Lab

基于 nuScenes 和 KITTI 的自动驾驶三维感知实验与工程仓库，涵盖雷达辅助 LiDAR 缺损恢复、三维检测部署、地面分割与激光里程计。

**开发周期**　2026-11-19 – 2026-12-05

| 核心成果 | 真实数据结果 |
|---|---|
| **nuScenes · 雷达补点** | 冻结 CenterPoint 评测 **150 场景、6,019 帧**。模拟前向 30° 盲区的动态 AP 从静态补偿的 **5.9% 提高到 14.9%（+9.0 pp）**，比同点数速度置乱高 **2.1 pp**。[合成运动与门控测试](tests/test_v5_paired_inputs.py) |
| **RTX 5090 · TensorRT FP16** | 稠密 BEV 主干和检测头 P50 **9.3 → 1.0 ms（9.0×）**，端到端 P50 **56 → 45 ms**。固定 **520 帧**子集 mAP 下降 **0.015 pp**。 |
| **KITTI / SemanticKITTI · 感知与定位** | 在留出三序列上，几何增强 PointNet 扩展地面 IoU **0.83 → 0.88**，Huber 局部子图 ICP 的首帧对齐 ATE **1.3 → 0.66 m**。旋转框 IoU 修复在 **3,769 帧**冻结预测上复核。 |

pp 表示百分点。Clean 的官方评测为 50.0% mAP、60.7% NDS。门控雷达在模拟盲区提高了前向动态 AP，全图 NDS 相对置乱略低。TensorRT 采用混合部署，原始检测头数值误差超出预设阈值。KITTI 轨迹使用内部 ATE/RPE，地图为局部累积，聚类 AABB 为几何候选框。 [V5 完整报告](reports/v5_nuscenes_fullval_radar_benchmark.md) · [逐组检测与部署结果](reports/v5_full150_deployment_e87.md) · [KITTI 数值复核](reports/v4_final_completion_report.md) · [三序列对照](reports/v33_多场景独立评估.md) · [PointNet 在线计时](reports/v34_P3在线性能.md)

![150 场景五组检测对照与前向动态 AP 差值分布](docs/figures/v5_fullval_radar_recovery_main.png)

| 实景检测案例 | TensorRT 延迟与精度 |
|---|---|
| ![固定选帧的三类实景检测案例](docs/figures/v5_radar_qualitative_cases.png) | ![RTX 5090 上的 TensorRT 延迟与 520 帧子集精度](docs/figures/v5_tensorrt_latency_accuracy.png) |

## 本地 CPU 单元测试（无需数据集）

在仓库根目录使用 Python 3.11 和 PowerShell。V5 雷达门控、速度传播及扇区评分使用合成输入，CPU 环境即可运行。PyTorch 相关的检测头测试在未安装 PyTorch 时跳过。

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -B -W error -m pytest -q -p no:cacheprovider tests/test_v5_paired_inputs.py tests/test_v5_paired_scores.py tests/test_v5_tensorrt.py tests/test_rotated_iou.py
```

## 完整实验（需要数据集与权重）

V5 使用 nuScenes v1.0-trainval、冻结的 CenterPoint 权重和 OpenPCDet CUDA 环境。TensorRT 基准另需 NVIDIA GPU 和对应的 TensorRT 运行时。KITTI 复现使用相应的 Odometry／Object 数据、SemanticKITTI 标签及各实验指定的权重。模型版本、数据划分、校验值和评分命令见报告。 [nuScenes 复现](reports/v5_nuscenes_fullval_radar_benchmark.md#复核和复现) · [KITTI 复现](reports/v4_final_completion_report.md) · [数值门限](configs/v5_tensorrt_numeric_limits.json) · [软件许可](LICENSE) · [数据及第三方归属](NOTICE)

V5 的 Linux 实测版本清单包含 GPU 驱动、CUDA Toolkit、PyTorch、OpenPCDet 源码提交、spconv、nuScenes devkit 和 TensorRT。 [V5 GPU 环境清单](reports/logs/environment_v5.txt) · [实验复核方法](reports/review_methods.md)

## 前期原型与方法说明

### nuScenes-mini 多模态原型

在相同已知区、约 +0.5 s 的占据评价中，当前帧延续为 **37.9%**，LiDAR 时序模型 M1 为 **50.2%（+12.3 pp）**，三模态 M7 为 49.8%。全图障碍物回波采用另一口径，M7 为 **20.63%**，低于延续的 **32.21%**。固定最多 512 点、0.30 m 匹配容差的模拟盲区中，动态框三维 F-score 为静态 55.79%、雷达速度补偿 80.51%、速度置乱 55.53%；99.1% 的动态参考点来自同一场景。 [对齐图](docs/figures/mm_wm_alignment_check.png) · [BEV 预测图](docs/figures/mm_wm_bev_compare.png) · [三维补点图](docs/figures/mm_wm_3d_recovery_cases.png)

### KITTI 感知、里程计与恢复

- KITTI Odometry 上实现地面拟合、几何聚类、相机投影和连续配准。局部地图分别使用估计位姿与参考位姿累积，可用于检查垂直漂移。
- [坐标约定](docs/coordinate_conventions.md) · [点云格式](docs/kitti_pointcloud.md) · [ROI 与体素](docs/pointcloud_processing.md) · [KITTI 数据划分](docs/v2_real_data_protocol.md)
- [PointNet 训练协议](docs/v3_逐点地面实验方案.md) · [三序列评估](reports/v33_多场景独立评估.md) · [V4 复现与示例](docs/v4_reproduction_demo.md)

## 仓库结构

| 目录 | 内容 |
|---|---|
| `src/perception_lab/` | 几何、点云、融合、里程计、学习、鲁棒性和世界模型 |
| `scripts/` | 批处理实验、评测、绘图和部署入口 |
| `tests/` | 算法单测和合成输入的集成测试 |
| `configs/` | 实验配置与数值门限 |
| `docs/`、`reports/` | 方法说明、展示图、实测记录和复现步骤 |
