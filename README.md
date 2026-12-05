# 3D-Perception-Lab

面向自动驾驶的三维感知实验仓库，覆盖 LiDAR 缺损恢复、LiDAR–雷达融合、三维检测部署，以及 KITTI 地面分割与激光里程计。

| 核心成果 | 真实数据结果 |
|---|---|
| **nuScenes Full Val · 雷达运动补偿** | 150 场景、6,019 关键帧。冻结的 CenterPoint 与官方基线对齐（**50.0% mAP、60.7% NDS**）。定位动态柱推理的 GPU 数值差异后，确定性模式下两次百帧预测逐字节一致。对约 0.25 s 的前向 30° 模拟 LiDAR 盲区，物理门控的毫米波雷达速度补点将动态目标 **AP 从 5.9% 提到 14.9%（+9.0 pp）**，召回 **40% → 67%**，ATE **0.81 → 0.52 m**。在 142 个有前向动态真值的场景中，较静态补偿胜 123 场；较同候选、同点数的帧内速度置乱（12.8% AP）高 **2.1 pp**、胜 95 场。 |
| **RTX 5090 · ONNX / TensorRT 10 FP16** | 混合部署稠密 BEV 主干和检测头，P50 **9.3 → 1.0 ms（9.0×）**，端到端 P50 **56 → 45 ms**。固定 520 帧子集的 mAP 下降 **0.015 pp**；检测头原始数值误差仍超出项目预设阈值。 |
| **KITTI / SemanticKITTI · 感知与定位** | 修复旋转框 IoU 的共同平移数值问题并复评 **3,769 帧**；几何增强 PointNet 在留出三序列上的扩展地面 IoU **0.83 → 0.88**，同一模型在另一组开发窗口上的在线 P95 **76 → 49 ms**；点到面 ICP 加 Huber 损失与滑动局部子图，在留出三序列上的首帧对齐 ATE **1.3 → 0.66 m**。 |

pp 表示百分点。雷达增益针对模拟盲区下的前向动态目标；全图 NDS 相对置乱略低。TensorRT 结果来自单张 RTX 5090 的混合流水线。KITTI 轨迹使用内部 ATE/RPE，地图为局部累积，聚类 AABB 为几何候选框。[V5 完整报告](reports/v5_nuscenes_fullval_radar_benchmark.md) · [逐组检测与部署结果](reports/progress/v5_full150_deployment_e87.md) · [KITTI 数值复核](reports/progress/v4_final_completion_report.md) · [三序列对照](reports/progress/v33_多场景独立评估.md) · [PointNet 在线计时](reports/progress/v34_P3在线性能.md)

![150 场景五组检测对照与前向动态 AP 差值分布](docs/figures/v5_fullval_radar_recovery_main.png)

![固定选帧的三类实景检测案例](docs/figures/v5_radar_qualitative_cases.png)

![RTX 5090 上的 TensorRT 延迟与 520 帧子集精度](docs/figures/v5_tensorrt_latency_accuracy.png)

## 本地验证

在仓库根目录使用 Python 3.11 和 PowerShell。关键 V5 测试使用合成输入，CPU 环境可运行。安装 PyTorch 和 nuScenes devkit 后，可同时覆盖检测头包装和官方评分入口的两项可选测试。

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -B -W error -m pytest -q -p no:cacheprovider tests/test_v5_paired_inputs.py tests/test_v5_paired_scores.py tests/test_v5_tensorrt.py
```

数据、权重和模型引擎由使用者按原项目许可准备。全量真实实验所需模型版本、权重校验值、输入与评分定义见报告。[V5 复现步骤](reports/v5_nuscenes_fullval_radar_benchmark.md#复核和复现) · [数值门限配置](configs/v5_tensorrt_numeric_limits.json) · [数据来源与许可](reports/daily/2026-11-24_data_plan.md)

## 历史原型与阶段报告

### nuScenes-mini 多模态原型

在相同已知区、约 +0.5 s 的占据评价中，当前帧延续为 **37.9%**，LiDAR 时序模型 M1 为 **50.2%（+12.3 pp）**，三模态 M7 为 49.8%。全图障碍物回波采用另一口径，M7 为 **20.63%**，低于延续的 **32.21%**。固定最多 512 点、0.30 m 匹配容差的模拟盲区中，动态框三维 F-score 为静态 55.79%、雷达速度补偿 80.51%、速度置乱 55.53%；99.1% 的动态参考点来自同一场景。[V2.3-Fix 对照与失败案例](reports/progress/nuscenes_mini_v23fix.md) · [对齐图](docs/figures/mm_wm_alignment_check.png) · [BEV 预测图](docs/figures/mm_wm_bev_compare.png) · [三维补点图](docs/figures/mm_wm_3d_recovery_cases.png)

### KITTI 感知、里程计与恢复

- [坐标约定](docs/coordinate_conventions.md) · [点云格式](docs/kitti_pointcloud.md) · [ROI 与体素](docs/pointcloud_processing.md) · [KITTI BEV](reports/progress/04_05_KITTI04批量BEV.md)
- [Stage 1 地面分割](reports/progress/v2_01_地面分割与逐点评估.md) · [Stage 2 聚类](reports/progress/v2_02_体素聚类与感知流水线.md) · [Stage 3 相机投影](reports/progress/v2_03_相机投影与外参扰动.md) · [Stage 4 里程计](reports/progress/v2_04_连续ICP里程计.md) · [Stage 5 鲁棒性](reports/progress/v2_05_鲁棒性与展示.md)
- [V2 整体复现](reports/2026-11-24_v2_整体验收.md) · [V2.1 实时地面与点到面 ICP](reports/progress/v2_06_实时地面与点面ICP.md) · [感知演示和局部地图](reports/progress/v2_07_成果冻结与局部地图.md)
- [PointNet 训练与诊断](reports/progress/v3_01_PointNet逐点地面分类.md) · [五序列评估](reports/progress/v33_多场景独立评估.md) · [KITTI 01 复验](reports/progress/v35_01独立复验.md) · [PointPillars 跨平台](reports/progress/v34_PointPillars_Linux逐帧核对.md) · [PointPillars 正式 AP](reports/progress/v35_PointPillars正式AP结果.md)
- [V3.5 综合报告](reports/2026-11-29_3D-Perception-Lab完整项目报告.md) · [V4 退化与检测总报告](reports/progress/v4_final_completion_report.md) · [V4 实验演示](docs/v4_interview_demo.md)
- [LiDAR-WM-Lite V2.1 时序预测](reports/progress/lidar_wm_v2_1_final_report.md) · [三维恢复复算](reports/audits/lidar_wm_v21_geometry_independent.md) · [项目总进度](reports/PROJECT_PROGRESS.md)

## 仓库结构

| 目录 | 内容 |
|---|---|
| `src/perception_lab/` | 几何、点云、融合、里程计、学习、鲁棒性和世界模型 |
| `scripts/` | 批处理实验、评测、绘图和部署入口 |
| `tests/` | 算法单测和合成输入的集成测试 |
| `configs/` | 实验配置与数值门限 |
| `docs/`、`reports/` | 方法说明、展示图、实测记录和复现步骤 |
