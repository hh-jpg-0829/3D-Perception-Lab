# 3D-Perception-Lab

![nuScenes scene-0103 的实景相机、静态补点、雷达速度补偿与 M7 补点四联演示](docs/figures/demo_blindzone_centerpoint_recovery.gif)

**实景演示 · nuScenes 官方 Val `scene-0103`**　连续 12 个关键帧，当前扫模拟前向 30° 缺损、512 点预算。比较 Static、雷达速度补偿与 M7 的冻结 CenterPoint 框。点云重算与输入校验状态标在各面板下方。[演示口径、复现与数据归属](docs/portfolio_demos.md)

用 nuScenes 和 KITTI 研究多模态占据预测、雷达辅助 LiDAR 缺损恢复和三维检测部署，覆盖数据审计、模型训练、配对评测与算子剖析。

**开发周期**　2026-11-19 至 2026-12-08

**实验覆盖**　nuScenes Full，630 个训练场景、70 个开发场景、150 个官方验证场景。预测使用 5,698 个完整验证窗口，当前扫恢复与检测使用 6,019 个关键帧。

|核心成果|实测结果|
|---|---|
|三模态占据与动态预测|七组模型中，三模态 CNN 的当扫 30° 缺损区表现最佳，已知区占据 IoU **68.13%**、动态头 F1 **73.48%**。带雷达运动先验的时空 Transformer 在约 **+0.5 s** 的动态头 F1 最高，为 **41.57%**。|
|雷达补点与冻结检测|单扫等点预算评测跑完 **22 组 / 132,418 条条件帧**，推理错误 **0**，2,200 条重复输出完全一致。512 点时三模态 CNN / Transformer 的前向动态 AP 为 **12.82% / 12.63%**，物理雷达门控为 **10.03%**。|
|TensorRT 混合部署|RTX 5090 上，冻结 CenterPoint 的稠密 BEV 主干及检测头 FP16 P50 加速 **9.0×**（9.3 → 1.0 ms），端到端 P50 **56 → 45 ms**。固定 520 帧的 mAP 下降 **0.015 个百分点**。|

![官方验证集未来占据和空闲空间 IoU](docs/figures/nuscenes_full_forecast.png)

[完整指标、评分口径与复现](docs/nuscenes_full_benchmark.md) · [全量检测原始汇总](docs/results/nuscenes_full/centerpoint.csv) · [RTX 5090 部署实测](reports/v5_full150_deployment.md)

## 占据预测与模态干预

![同一实景片段的受损 LiDAR、M7 当前占据、T3 未来动态预测与未来实测回波](docs/figures/demo_multimodal_bev_world_model.gif)

**M7 / T3 · 同一真实片段**　M7 使用受损当扫重建当前盲区。T3 沿用正式评测的干净历史窗口预测 +10 扫（约 0.5 s），与未来实测回波和可用的同刻动态标注并排对照。[逐帧核验与复现](docs/portfolio_demos.md)

输入历史观测为 −6/−4/−2/0 扫，未来目标为 +2/+6/+10 扫。按传感器时间戳进行因果匹配，射线监督区分 Occupied、Free 和 Unknown。七组模型各训练 10 轮、使用同一数据划分和随机种子，由开发集选权重。

|模型|当扫缺损 Occ IoU|当扫动态 F1|未来 Occ IoU +2/+6/+10（%）|+10 动态 F1|
|---|---:|---:|---:|---:|
|当前帧延续|1.79%|0.00%|61.72 / 52.07 / 47.35|0.00%|
|LiDAR CNN（M1）|67.13%|65.50%|73.14 / 66.16 / 62.01|33.83%|
|LiDAR + 相机 CNN（M4）|67.60%|66.01%|73.31 / 66.22 / 62.09|34.98%|
|LiDAR + 雷达 CNN（M5）|67.15%|70.91%|73.23 / 66.20 / 61.98|36.76%|
|三模态 CNN（M7）|**68.13%**|**73.48%**|**73.35 / 66.42** / 62.24|38.07%|
|LiDAR Transformer（T1）|54.90%|54.74%|72.96 / 66.10 / **62.35**|35.68%|
|三模态 Transformer（T2）|55.06%|61.34%|72.76 / 65.84 / 62.03|39.80%|
|三模态 Transformer + 运动先验（T3）|54.31%|66.70%|72.91 / 66.09 / 62.25|**41.57%**|

表中 Occ IoU 只对射线可证的已知格计分。全图回波采用另一评分域，当前帧延续在三个时距均领先。+2/+6 扫没有精确同刻的官方动态框评分。T3 通过 **2,486 个新增可训练参数**引入可微平面速度残差，模型权重保持冻结时，五项输入干预产生以下变化（百分点，干预减正常输入）。[全部 22 个 BEV 条件与混淆计数](docs/results/nuscenes_full/bev.csv)

|干预|当扫缺损 Occ IoU|当扫动态头 F1|+10 动态头 F1|
|---|---:|---:|---:|
|移除相机|−6.40|−4.85|−1.83|
|移除原生雷达与运动先验|−0.02|−29.00|−10.88|
|关闭运动先验、保留原生雷达|−1.31|−0.03|−1.09|
|速度置零|+0.10|−3.95|−5.13|
|速度置乱|−0.12|−6.21|−4.01|

这些结果衡量冻结模型对输入变化的响应。它们受推理时特征分布变化影响，单种子也限定了跨训练复现的证据范围。

## 三维恢复与冻结 CenterPoint

### 单扫缺损、固定点数预算

仅移除当前扫前向 30°，从因果历史的真实 LiDAR 点构造候选，将选中的历史补点传播到当前时刻并以 `dt=0` 输入同一冻结检测器。各组使用相同 6,019 帧、512/1,024 点预算及评分，补点不足时保留可见扫描。前向动态 AP 是自定义扇区指标，官方全图 mAP 范围为 **31.77%–33.43%**。

|补点方法|512 点动态 AP|1,024 点动态 AP|1,024 点动态 ATE|1,024 点 NDS|
|---|---:|---:|---:|---:|
|物理门控雷达|10.03%|11.22%|0.480 m|39.12%|
|三模态 CNN 后验排序|**12.82%**|12.70%|0.465 m|39.45%|
|雷达先验 Transformer 后验排序|12.63%|**12.87%**|**0.464 m**|**39.46%**|

512 点下，142 个可定义场景相对门控雷达的**场景等权**动态 AP 差分别为 **+3.39 [+1.22, +5.62]** 和 **+2.56 [+0.34, +4.72]** 个百分点（95% 配对场景 bootstrap，10,000 次）。整套帧合并计算的 AP 差使用另一统计量。1,024 点下，两种排序相对门控的场景等权区间均包含零。严格同源同预算的物理对照中，正确速度相对置乱的合并动态 AP 高 **1.14 / 1.43** 个百分点。

1,024 点时，物理门控的全域 Chamfer 为 **0.725 m**，CNN / Transformer 排序升至 **1.053 / 0.995 m**。动态框内 Chamfer 从 **0.359 m** 降至 **0.324 / 0.331 m**。评分支持前景补点与全域覆盖的取舍，动态框 Chamfer 只对有定义的帧汇总。T2 在静态候选池排序，T3 在运动补偿池排序，跨池结果含候选坐标的变化。[候选池映射](scripts/v23_full_recovery_eval.py#L58) · [三维恢复汇总](docs/results/nuscenes_full/recovery.csv) · [逐场景 AP](docs/results/nuscenes_full/dynamic_scene_ap.csv)

### 原版十扫雷达基准

原版 V5 遮挡十扫中的五个最近物理扫描，保留真实逐点时间差并使用历史点补偿。在同一 150 场景上，原版干净输入的全图 mAP/NDS 为 **50.0% / 60.7%**，模拟盲区前向动态 AP 从静态补偿的 **5.9%** 提高到门控雷达的 **14.9%**，比同点数速度置乱高 **2.1 个百分点**。十扫和单扫缺损的输入与预算各有定义，数字在各自协议内解释。[十扫雷达基准与复现](reports/v5_nuscenes_fullval_radar_benchmark.md)

![十扫协议下的雷达恢复检测对照](docs/figures/v5_fullval_radar_recovery_main.png)

## 部署与性能剖析

|项目|测量结果|
|---|---|
|OpenPCDet 重复性|冻结输入与 CUDA 确定性配置后，原十扫协议的两个独立进程 100 帧预测 JSON 的 SHA-256 完全一致。|
|RTX 5090 · ONNX / TensorRT 10.13 FP16|稠密部分由 TensorRT 执行，动态柱编码、框解码与 NMS 沿用 OpenPCDet。端到端约 **1.24×**，其余计算和 I/O 限制了整体提速。单扫新协议的检测评分采用原生 OpenPCDet 路径。|
|CNN / Transformer 同窗推理|独占 Batch=1，150 个共同锚点各测两遍。M1 / T1 热缓存到 CPU 概率 P50 **3.71 / 6.19 ms**，输入已在 GPU 时模型 P50 **0.70 / 3.07 ms**。|
|相机预缩放缓存|96 个真实窗口重复三次，输入与监督校验一致，数据准备从 **19.31 → 101.05 窗口/s（5.23×）**。|
|CPU 雷达配准 Profile|完整双分支搜索用 cKDTree 降低局部耗时，稀疏门控单分支 P50 **22.31 → 29.87 ms（+33.9%）**。该试验使用 mini 的同一组输入，覆盖几何准备，未计模型前向。|

|十扫协议的实景案例|RTX 5090 延迟与精度|
|---|---|
|![冻结选帧的检测框对照](docs/figures/v5_radar_qualitative_cases.png)|![TensorRT 部署延迟和 520 帧子集精度](docs/figures/v5_tensorrt_latency_accuracy.png)|

## 局限与后续工作

- **盲区细节损失。** T3 当扫缺损区占据 IoU 比三模态 CNN 低 **13.82 个百分点**。实现中有三处可能的限制：两次下采样后每个注意力 token 标称步长 **4 m**，[时序特征按四扫均值聚合](src/perception_lab/world_model/v24_model.py#L131)，[高分辨率跳连仅来自当扫 LiDAR](src/perception_lab/world_model/v24_model.py#L133)，因此缺损扇区无法从跳连直接取得实测细节。尚需独立消融确定各自贡献。[Patch 编码](src/perception_lab/world_model/v24_attention.py#L46) · [低 IoU 失败例](docs/figures/nuscenes_full_forecast_failure.png)
- **实验边界。** 单训练种子，模拟扇区缺损，传统毫米波雷达点云。公开数据用测量时间戳近似观测可用时间。场景重采样刻画当前验证集的场景变化，真实车载干扰和多种子稳定性待验证。
- **后续验证。** 用细粒度历史跳连与学习式时序聚合做独立消融，再扩展至 3D Occupancy 与 nuScenes-C 退化评测。TensorRT C++ Plugin 需先通过算子级数值校验和端到端 A/B 评价。

## 复现与仓库结构

CPU 单元测试使用合成数据。在 Python 3.11 环境从仓库根目录运行。缺少可选深度学习依赖的用例会跳过，并在输出中列出原因。

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -B -W error -m pytest -q -rs -p no:cacheprovider tests/test_v5_paired_inputs.py tests/test_v5_paired_scores.py tests/test_v5_tensorrt.py tests/test_rotated_iou.py tests/test_v23_full_windows.py tests/test_full_recovery.py tests/test_full_scene_metrics.py
```

正式训练、检测与部署需要相应的公开数据、预训练权重和 GPU 环境。[Full 复现入口](docs/nuscenes_full_benchmark.md) · [GPU 实测版本](reports/logs/environment_v5.txt) · [LICENSE](LICENSE) · [第三方归属](NOTICE)

|目录|内容|
|---|---|
|`src/perception_lab/`|世界模型、三维几何、点云、融合、里程计与鲁棒性|
|`scripts/`、`configs/`|训练、几何与检测评分、部署入口及冻结协议|
|`tests/`|合成输入的算法和集成测试|
|`docs/`、`reports/`|方法、技术图表、公开指标及复现说明|

[KITTI / SemanticKITTI 三序列评估](reports/v33_多场景独立评估.md) · [PointNet 在线计时](reports/v34_P3在线性能.md) · [KITTI 旋转框与 V4 复核](reports/v4_final_completion_report.md) · [坐标约定](docs/coordinate_conventions.md)
