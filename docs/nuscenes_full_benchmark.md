# nuScenes Full 多模态占据预测与雷达辅助恢复

实验在 nuScenes v1.0-trainval 上分别评价 BEV 占据预测、隐藏实测表面恢复，以及冻结 CenterPoint 的下游检测。三项实验使用相同的官方 Val 场景，评价单元和指标各自定义。

## 数据与时间协议

| 划分 | 场景数 | 2 Hz 关键帧 | 完整占据预测窗口 |
| --- | ---: | ---: | ---: |
| Train | 630 | 25,307 | 23,993 |
| Dev | 70 | 2,823 | 2,679 |
| 官方 Val | 150 | 6,019 | 5,698 |

Train 与 Dev 由官方 Train 的 700 个场景按场景拆分。Full 模型从随机权重训练。官方 Val 与 Full 训练隔离，同一验证集曾用于 V5。回放采用 `LIDAR_TOP`、`CAM_FRONT` 和 `RADAR_FRONT`。每个输入窗口包含锚点的 −6、−4、−2、0 LiDAR sweep，Camera 和 Radar 的采集时间戳不得晚于各自配对的 LiDAR sweep。+2、+6、+10 是 LiDAR 扫描序号偏移，实测中位时间分别为 100、300、500 ms。占据预测要求历史和未来窗口均完整，3D 恢复和检测保留官方 Val 的全部 6,019 个关键帧。

BEV 网格为 160 × 160，栅格尺寸 0.25 m，覆盖自车前方 0–40 m、横向 −20–20 m。栅格由 LiDAR 回波与 0.30–3.50 m 高度带内的射线通行证据标注为 Occupied、Free 或 Unknown。已知区评分排除 Unknown，判定阈值为 0.5。Full 监督准入要求 Train 与 Dev 各分区平均 Free 处于 15%–75%，且逐帧 Free 非零。独立抽查的 20 个 Train 场景和 20 个 Dev 场景分别测得 18.22% 和 17.55%，低覆盖帧继续参与正式评价。动态头使用精确同时间戳的关键帧标注，动态 F1 仅报告当前帧和符合条件的 +10 sweep。+2/+6 的空值代表监督不可用。

## BEV 占据预测

所有模型均训练 10 个 epoch，使用同一个训练种子 20261204。按 Dev 上当前缺损扇区及三个未来时长的已知占据 IoU 平均值选择 checkpoint。下表报告同一批官方 Val 窗口的已知占据 micro-IoU 及独立动态头的 micro-F1。两个指标均由汇总混淆计数计算。

| 模型 | 输入 | 最佳 epoch | 参数量 | +2 IoU | +6 IoU | +10 IoU | 当前动态 F1 | +10 动态 F1 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| M1 CNN | LiDAR | 9 | 26,460 | 73.14% | 66.16% | 62.01% | 65.50% | 33.83% |
| M4 CNN | LiDAR + Camera | 9 | 32,050 | 73.31% | 66.22% | 62.09% | 66.01% | 34.98% |
| M5 CNN | LiDAR + Radar | 9 | 29,582 | 73.23% | 66.20% | 61.98% | 70.91% | 36.76% |
| M7 CNN | LiDAR + Camera + Radar | 9 | 35,172 | 73.35% | 66.42% | 62.24% | 73.48% | 38.07% |
| T1 Transformer | LiDAR | 10 | 585,996 | 72.96% | 66.10% | 62.35% | 54.74% | 35.68% |
| T2 Transformer | LiDAR + Camera + Radar | 6 | 727,444 | 72.76% | 65.84% | 62.03% | 61.34% | 39.80% |
| T3 Transformer | LiDAR + Camera + Radar + 运动先验 | 9 | 729,930 | 72.91% | 66.09% | 62.25% | 66.70% | 41.57% |
| 当前帧延续 | 当前 LiDAR | — | — | 61.72% | 52.07% | 47.35% | — | — |
| 全占据常数 | — | — | — | 14.76% | 14.02% | 13.88% | — | — |
| 全空常数 | — | — | — | 0.00% | 0.00% | 0.00% | — | — |

T3 相对 T2 增加 2,486 个参数，+10 动态 F1 提高 1.76 个百分点。固定 T3 权重后，雷达速度归零、速度置乱、关闭 Radar 和关闭 Camera，+10 动态 F1 分别为 36.44%、37.56%、30.69% 和 39.73%。这些干预衡量同一组权重对输入的敏感性。T3 相对 T2 的 +10 已知占据 IoU 提高 0.22 个百分点，按场景配对 bootstrap 的 95% 区间为 [0.14, 0.30] 个百分点。该区间只描述固定权重的占据 IoU，模型训练只覆盖一个随机种子。评分范围扩展到整张图的真实回波后，当前帧延续的 +2/+6/+10 IoU 为 51.88% / 43.15% / 39.37%，三个时长均高于七个训练模型。完整计数和干预见 [BEV 结果](results/nuscenes_full/bev.csv)。

当前缺损扇区的已知占据 IoU 分别为 M7 68.13%、T1 54.90%、T3 54.31%。CNN 在 40 × 40 特征网格上处理历史，Transformer 将历史编码为 10 × 10 patch token 并融合时序，解码时拼接当前 LiDAR 的 40 × 40 跳连特征。历史局部细节可能受 patch 化和时间池化影响，尚无单因素消融能确认原因。[CNN 实现](../src/perception_lab/world_model/mini_model.py)与 [Transformer 实现](../src/perception_lab/world_model/v24_model.py)给出了各自的特征路径。

## 3D 恢复与冻结检测

当前 LiDAR 扫描施加模拟的前向 30° 缺损。补点来自过去三个采样 sweep 的实际回波，经坐标对齐后以 0.12 m 体素构建候选池。三维几何评价的高度范围为 [−0.50, 3.50) m。0.30 m 双向最近邻匹配用于计算重插入点相对隐藏实测回波的 Precision、Recall 和 F-score。动态框内指标与全域指标分别统计，Chamfer 平均值只覆盖两侧点集均可比较的帧。表中 AP 来自冻结 CenterPoint，使用前向 ±15°、50 m 范围内、速度至少 0.5 m/s 的目标和统一匹配规则，属于自定义分层指标。全图 mAP 和 NDS 由 nuScenes devkit 计算。原始回波与预测插入点按来源区分。

| 方法 | 动态框 F-score 512 / 1024 | 全域 F-score 512 / 1024 | 前向动态 AP 512 / 1024 |
| --- | ---: | ---: | ---: |
| 静态对齐 | 49.04% / 53.11% | 21.77% / 22.05% | 4.53% / 5.08% |
| 雷达速度补偿与物理门控 | 73.53% / 77.60% | 22.02% / 22.32% | 10.03% / 11.22% |
| 雷达速度置乱 | 71.16% / 75.38% | 21.99% / 22.30% | 8.86% / 9.85% |
| M7 筛选 | 75.73% / 79.72% | 6.94% / 11.97% | 12.82% / 12.70% |
| T3 筛选 | 73.13% / 79.42% | 6.79% / 12.39% | 12.63% / 12.87% |

匹配候选来源和预算后，物理门控补偿的动态 AP 在 512 / 1024 点档位较静态对齐高 5.39 / 6.17 个百分点，较雷达速度置乱高 1.14 / 1.43 个百分点。在单独的场景等权分析中，142 个具备动态 AP 分母的场景上，同源门控相对同源速度置乱分别高 1.71 / 1.69 个百分点，配对 bootstrap 95% 区间为 [1.04, 2.42] 和 [0.96, 2.47] 个百分点。M7 和 T3 改善了多项动态指标，全域表面召回和 F-score 均明显低于物理门控，并产生更多落入实测通行证据区的插入点。学习筛选同时改变了来源点和空间覆盖，速度本身的作用采用同源对照衡量。[几何恢复完整结果](results/nuscenes_full/recovery.csv)。

冻结检测共执行 22 种方法与预算组合、132,418 个条件帧，推理错误 0，记录 9,976 次候选不足或历史不可用时的仅保留可见点回退。100 帧冒烟和全量运行重叠的 2,200 条输出一致。表中 AP 是各方法汇集目标后重新计算的值，逐场景 AP 另行保存。512 和 1024 点档位的全图 mAP 最高均为 M7，分别为 33.36% 和 33.43%。[完整检测指标](results/nuscenes_full/centerpoint.csv)及[逐场景动态 AP](results/nuscenes_full/dynamic_scene_ap.csv)。

## 推理延迟与部署边界

以 RTX PRO 6000 Blackwell 上 PyTorch CUDA FP16 autocast、Batch=1 计时，任务为未来预测。M1 和 T1 使用相同的 150 个固定输入窗口，每场景一个窗口，每个模型各测两遍，每遍独立预热 12 次。

| 模型 | GPU logits P50 / P95 | 暖缓存至 CPU 概率 P50 / P95 | PyTorch 峰值分配显存 |
| --- | ---: | ---: | ---: |
| M1 | 0.70 / 0.99 ms | 3.71 / 5.28 ms | 5.97 MiB |
| T1 | 3.07 / 3.18 ms | 6.19 / 6.33 ms | 16.43 MiB |

暖缓存计时包含输入准备和传输，未包含原始传感器文件读取和缓存构建。峰值显存是 PyTorch 分配器统计。T1、T2 的未来和缺损恢复 ONNX 图通过 CPU ONNX Runtime 数值检查。T3 的真实 mini 样例通过，非空合成输入未通过原数值门槛。上述检测分数来自 PyTorch 路径。22 种条件的 TensorRT 检测精度尚未验证。既有 TensorRT 检测子集结果使用独立协议，见 [V5 部署基准](../reports/v5_full150_deployment.md)。

## 复现

公开 CSV 提供汇总与分场景核查入口。重跑需要自行准备 nuScenes v1.0-trainval 的指定传感器、元数据和官方地图，冻结的 M1–M7/T1–T3 训练产物，已通过的监督准入报告、射线遍历扩展、经校验的窗口清单，以及兼容的 GPU 软件环境与冻结 CenterPoint 权重。用包含 `audit.json` 的清单目录作为 `MANIFEST`。`CNN_RUNS` 和 `TRANSFORMER_RUNS` 分别指向同一冻结训练协议下的模型产物目录。用空的输出路径开始正式运行。

```bash
export PYTHONPATH="$PWD/src"
python -B scripts/v23_full_batch_eval.py \
  --root "$NUSCENES_ROOT" --manifest "$MANIFEST" --admission "$ADMISSION" \
  --kernel "$RAY_KERNEL" --cache "$CACHE_ROOT" --output "$EVALUATION" \
  --model-root "$CNN_RUNS" --model-root "$TRANSFORMER_RUNS" \
  --primary-seed 20261204 --device cuda
```

几何评测输出位置见 `$EVALUATION/complete.json` 的 `geometry` 字段。将 `GEOMETRY` 指向该相对路径解析出的目录，确认其中包含 `detector_inputs.csv`。以下命令在已装好 OpenPCDet 和 nuScenes devkit 的 Python 环境中执行。评分前请核对所有正式地图文件。

```bash
python -B scripts/v23_full_centerpoint.py infer \
  --root "$NUSCENES_ROOT" --recovery "$GEOMETRY" --checkpoint "$CENTERPOINT" \
  --tools-dir "$OPENPCDET/tools" --smoke-frames 100 --output "$DETECTION/smoke"
python -B scripts/v23_full_centerpoint.py infer \
  --root "$NUSCENES_ROOT" --recovery "$GEOMETRY" --checkpoint "$CENTERPOINT" \
  --tools-dir "$OPENPCDET/tools" --output "$DETECTION/full"
python -B scripts/v23_full_centerpoint.py compare-smoke \
  --smoke "$DETECTION/smoke" --inference "$DETECTION/full" --output "$DETECTION/overlap.json"
python -B scripts/v23_full_centerpoint.py score \
  --root "$NUSCENES_ROOT" --inference "$DETECTION/full" \
  --overlap "$DETECTION/overlap.json" --output "$DETECTION/scores"
```

脚本入口与冻结检查见 [BEV 和几何评测](../scripts/v23_full_batch_eval.py)、[CenterPoint 评测](../scripts/v23_full_centerpoint.py)、[同窗计时](../scripts/v24_compare_inference_latency.py)和 [Transformer 导出](../scripts/v24_transformer_export.py)。

这些结果来自离线公开数据回放、模拟 LiDAR 扇区缺损与传统汽车毫米波雷达。真实激光干扰、新传感器域和车载在线时延仍待实测。
