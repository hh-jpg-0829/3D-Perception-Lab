# V5 · 冻结 CenterPoint 的 nuScenes Full Val 复验

2026-12-05，北京时间。本报告跟随 E87 的实际运行更新。主机为 RTX 5090，显存 32,607 MiB。

## 数据与模型

nuScenes `v1.0-trainval` 官方验证划分包含 150 个场景、6,019 个关键帧。每个关键帧取当前和最多九个历史 LiDAR 扫。缺少历史的场景开头按官方 OpenPCDet 读取器填充。服务器从现有共享归档中选择性提取 LiDAR、前雷达及评测元数据。本轮使用 OpenPCDet 的动态 Pillar 0.20 m、十扫 CenterPoint，同一源码版本和同一权重贯穿实验。[模型与官方参考值](https://github.com/open-mmlab/OpenPCDet#nuscenes-3d-object-detection-baselines)

E87 提取回执共记录 96,899 个唯一的传感器文件，其中 LiDAR 关键帧文件 6,019 个、历史扫文件 52,047 个，前雷达关键帧文件 5,795 个、历史扫文件 33,038 个。归档清单和落盘复查的缺失数均为 0。另有 13 张元数据表和 4 份地图。不同传感器采样时间和频率不同，同一历史扫可以服务于多个检测窗口。复核入口为本次云端运行目录下的 `receipts_v1/summary.json` 和同目录逐文件 SHA-256 清单。

展示图使用 Motional（原 nuTonomy）的 nuScenes 数据。项目将原始扫描和标注变换到自车坐标系，在选定前向视野绘制点云与检测框，并汇总实测指标。基于 nuScenes 数据制作的展示图遵循 CC BY-NC-SA 4.0 及数据使用条款。[nuScenes 原论文](https://arxiv.org/abs/1903.11027) · [数据使用条款](https://www.nuscenes.org/terms-of-use) · [许可文本](https://creativecommons.org/licenses/by-nc-sa/4.0/)

| 固定项 | 值 |
|---|---|
| 源码版本 | `2cb28fd7614331094f5f93f991535f5c3ca34e1a` |
| 模型配置 | `cfgs/nuscenes_models/cbgs_dyn_pp_centerpoint.yaml` |
| 公开权重 | `cbgs_pp_centerpoint_nds6070.pth`，SHA-256 `955a3e38868b81f6ae74f09f84a774ef002d03484c6a8e1194b147069c0a6c2a` |
| 环境 | PyTorch 2.8.0+cu128，nuScenes devkit 1.2.0，spconv 2.3.8 |
| 正式准入标准 | 全量标准 `detection_cvpr_2019` 的 mAP、NDS 与作者 50.03%、60.70% 的偏差分别不超过 1.00 个百分点 |

## 首批 100 帧已实测

三个场景各 40、40、20 帧。冻结的 1,579 个传感器文件全部通过云端实读核验。预测只使用 LiDAR。100 帧成功，0 帧失败，0 帧跳过。官方预测解析器与本地离线复核均读回 14,035 个框。单帧端到端均值 62.75 ms、中位数 53.63 ms、P95 79.43 ms，包含读盘到框格式转换，首帧计入。原始预测和逐帧耗时可从证据包独立重算。[逐项复核](progress/v5_e87_smoke100.md) · [F 盘证据包](F:/3D-Perception-Lab/outputs/v5_e87_smoke100_20261205_1737/v5_e87_smoke100_evidence.tar.gz)

为验证标注读取、框过滤和匹配链路，还对冒烟清单中两个完整场景运行了官方算法。scene-0003 与 scene-0012 合计 80 帧，子集 mAP 为 28.98%、NDS 为 32.20%。这些数字仅用于验证评分代码能处理真实预测和标注，150 场景门禁单独计算。云端原始输出为本次运行目录下的 `official_smoke_80/official/metrics_summary.json`。

## 默认 GPU 推理的跨进程差异

同一冻结脚本分别跑完两个独立的 100 帧进程。逐帧输入日志的身份字段全部一致。按样本、检测类别与属性一对一匹配后，14,026 对框中有 5,781 对满足所有预设数值容差，8,245 对至少有一个字段超差。第一次另有 9 个框未配，第二次有 7 个。100 帧均未通过项目附加的严格逐框重复性检查。对已配对框，中心坐标最大分量差的 P95 是 0.00031 m，最大值为 0.502 m。少量较大差异应与大量微小波动分开核对。配对结果受分数排序、候选框与属性影响。

全量基线优先保留已经产生并归档的官方前 100 帧预测，余下 5,919 帧沿用同模型、同配置、同设备推理。合并前复核原始 LiDAR 哈希、标定、历史扫顺序、每帧来源和已冻结预测。所有 6,019 帧进入同一次官方评分。原始严格复跑结果独立保留。[全量接续入口](../scripts/v5_fullval_continue.py) · [数值复核入口](../scripts/v5_repeatability.py) · [独立官方评分](../scripts/v5_score_fullval.py)

## 全量精度、雷达补点与部署

三个真实关键帧的两次默认模式运行，CPU 与 GPU 上的输入点字节相同，首个观察到分歧的位置均是第一层 PFN 输入。切换为确定性算法后，另两个进程在这三帧的所有记录层都逐字节一致。在两个独立百帧进程中进一步验证，均输出 14,030 个框，100/100 帧在原严格阈值内，预测 JSON 的 SHA-256 均为 `854b33c6fdeb7cb5e69f6b6caca404b3026d6ebf25ac5653fbaf2218dea7727f`。该控制为后续各组在同一计算模式下的配对比较提供依据。开关和证据包包含运行命令、源码哈希、逐框对照和逐层记录。[重复性审核包](F:/3D-Perception-Lab/outputs/v5_e87_smoke100_20261205_1737/v5_e87_repeatability_100_evidence.tar.gz)

官方评分器已读入全部 150 个场景、6,019 帧实际预测。原始官方结果位于 `score_6019_canonical/official/metrics_summary.json`，门禁回执位于 `score_6019_canonical/clean_metrics.json`。

| 官方全量指标 | 作者公布 | E87 实测 | 差值（百分点） |
|---|---:|---:|---:|
| mAP | 50.03% | 50.0246% | −0.0054 |
| NDS | 60.70% | 60.7025% | +0.0025 |

五项官方 TP 误差分别为 mATE 0.3113 m、mASE 0.2604、mAOE 0.4289 rad、mAVE 0.2389 m/s、mAAE 0.1914。两项准入条件均通过。雷达干预和 TensorRT 优劣分别由配对实验和部署实验评价。

全量基线审核包已回传 F 盘，包含 71 个成员，共 6,416,495 字节，SHA-256 为 `1d5cb0578fd1f46a2ebe448d22d597c2dfdf4e91c7050da69805aa1037f9083a`。本机已逐成员校验。包内保留原始官方精度曲线、类别 AP、输入来源、预测哈希及两次百帧确定性结果。[全量基线证据包](F:/3D-Perception-Lab/outputs/v5_e87_fullval_20261205_1838/v5_e87_stage0_6019_evidence.tar.gz)

盲区按十扫中的五个最近物理扫描定义，速度传播使用各点所在扫描的真实时间差。在首批 100 帧中，97 帧具有完整历史。以当前扫为第一扫，第六扫的实测年龄范围为 249.359–299.709 ms，第十扫为 445.964–499.900 ms。因而 0.25 s 和 0.45 s 表示名义位置。三种来源相同的补点方案保留传播前的捐赠点清单，允许真实传播后离开原扇区。可获得时间采用数据集测量时间戳，传感器数据包到达主机的时延未知。[传感器时间清单](F:/3D-Perception-Lab/outputs/v5_e87_smoke100_20261205_1737/v5_e87_smoke100_evidence.tar.gz)

部署实验前预注册了两个精度模式的检测头输出诊断线。相对 PyTorch FP32，TensorRT FP32 的最大绝对误差、平均绝对误差和余弦相似度下限分别为 0.001、0.00001、0.99999。TensorRT FP16 分别为 0.1、0.005、0.999。这些数值是本次工程诊断选取的阈值。检测 AP 和 NDS 变化另行计算，包括检查同一完整场景子集的 FP16 mAP 绝对变化是否小于 0.2 个百分点。[冻结数值配置](../configs/v5_tensorrt_numeric_limits.json)

## 30 场景关联方式消融

提前按前雷达的有效运动回波选取 30 个场景，共 1,202 帧，六组逐帧成功。前向扇区内有 2,235 个动态真值框。静态补偿、门控雷达、置乱、1.5 m 最近邻的动态 AP 分别为 3.990%、14.641%、11.374%、15.776%。门控雷达相对静态补偿高 10.65 个百分点，相对同候选、同点数的速度置乱高 3.27 个百分点，低于最近邻 1.14 个百分点。门控逐场景 AP 同时高于静态及置乱的场景为 26/30。

门控的动态召回为 69.60%，置乱为 63.99%，但其全图 NDS 为 58.10%，低于置乱的 58.38%。全图 mAVE 也从置乱的 0.460 m/s 增至门控的 0.542 m/s。每组均保留这个权衡。试点是官方验证集中偏向运动场景的子集，全量五组重新评估所有场景。[完整试点表](progress/v5_pilot30_e87.md) · [试点逐组证据包](F:/3D-Perception-Lab/outputs/v5_e87_fullval_20261205_1838/v5_e87_pilot30_1202_evidence.tar.gz)

试点的原始行审计记录了 18,912,688 次盲区删点，各补偿组均回填同一批 7,139,267 个历史点。门控为其中 246,515 点分配雷达速度（3.45%），最近邻为 1,107,236 点分配速度（15.51%）。这给出了两种关联规则的实际覆盖差。更宽的覆盖是否足以解释最近邻的 AP 优势，还需要独立干预。这里累计的是检测窗口中的点行，同一物理回波可能被多个窗口重复使用。

## 全部 150 场景的正式结果

五组均使用同一套确定性推理配置，覆盖全部 6,019 帧，合计 30,095 次检测，失败 0 帧。动态评估含 6,025 个前向动态真值框。AP 在有真值的类别和四个中心距离门限上等权平均，Recall 按真值数统计后对四个门限取平均，ATE 是中心距离小于 2 m 的匹配框平均水平误差。不同方法的 ATE 可能对应不同数量的成功匹配。[全图、逐类、动态与静态完整表](progress/v5_full150_e87.md) · [正式评分审核包](F:/3D-Perception-Lab/outputs/v5_e87_fullval_20261205_1838/v5_e87_full150_radar_evidence.tar.gz)

| 方法 | 全图 mAP | 全图 NDS | 前向动态 AP | 前向动态 Recall | 前向动态 ATE |
|---|---:|---:|---:|---:|---:|
| Clean | 50.026% | 60.704% | 30.895% | 89.510% | 0.309 m |
| Dropout | 43.985% | 57.423% | 2.213% | 23.411% | 0.672 m |
| Static-Comp | 45.964% | 58.205% | 5.905% | 40.008% | 0.810 m |
| Gated-Radar-Vel-Comp | 47.284% | 58.561% | 14.888% | 67.174% | 0.522 m |
| Radar-Shuffle-Ctrl | 46.998% | 58.577% | 12.817% | 64.170% | 0.575 m |

置乱与门控使用相同的历史点和补点数量。正确速度相对置乱使动态 AP 增加 2.07 个百分点，召回增加 3.00 个百分点，匹配框中心误差由 0.575 m 降至 0.522 m。相对静态补偿，门控的动态 AP 增加 8.98 个百分点。置乱本身相对静态已带来提升，说明正确关联只解释了两者差距中的一部分。全图 mAP 相对置乱增加 0.286 个百分点，全图 NDS 则低 0.016 个百分点。自行车 AP 从静态补偿的 17.379% 降至门控的 17.041%，公交车 AP 从 51.389% 升至 58.169%。

150 个场景中，142 个有前向动态真值。门控对静态补偿为 123 胜、5 平、14 负，对置乱为 95 胜、11 平、36 负，同时高于两个对照的场景有 88 个。另 8 个场景无动态真值，保留在全图评价中。这些场景来自同一公开验证集；量化结论适用于本次模拟盲区和冻结检测器。

## 复核和复现

在仓库根目录运行以下命令可以离线复核已回传的证据，无需 GPU 或原始数据。汇总脚本会先核验成员哈希，再从原始指标生成 Markdown。

```powershell
$pack = 'F:\3D-Perception-Lab\outputs\v5_e87_fullval_20261205_1838\v5_e87_full150_radar_evidence.tar.gz'
python -B scripts/v5_assemble_evidence.py verify $pack
python -B scripts/v5_report_tables.py $pack
```

重跑同一实验需要完整验证集的传感器文件、冻结权重和 nuScenes 元数据。E87 的工作目录为 `/root/autodl-tmp/outputs/v5_nuscenes_full_20261205_163701/recheck_20261205_165140`。以下 Bash 命令在该目录执行，使用通过官方评分的 Clean 和原试点清单，将一轮全量复跑写入新目录。要重跑试点，将推理范围改为 `pilot`，省去 `--pilot-run`、`--approval` 和评分的 `--pilot-approval`，使用独立的新输出目录。

```bash
set -euo pipefail
R=$PWD
SRC="$R/paired_source_release_1759/official_scoring_final/frontal_atan2_v1"
DEP="$SRC/deployment_release"
PCDET="$R/pcdet_src/OpenPCDet-2cb28fd7614331094f5f93f991535f5c3ca34e1a"
PY=/tmp/v5_runtime_165140/bin/python
export PYTHONPATH="$SRC:$PCDET" CUBLAS_WORKSPACE_CONFIG=:4096:8
OUT=$(mktemp -d "$R/reproduce_XXXXXX")
DATA="$R/fullval_v1"
CLEAN="$R/clean_6019_canonical_continuation"
GATE="$R/score_6019_canonical/clean_metrics.json"
PILOT="$R/pilot_30_sensor_selection_atan2/manifest.json"
APPROVAL="$R/paired_pilot_scores/pilot_controls.json"
COMMON=(--dataroot "$DATA" --clean-dir "$CLEAN" --clean-score "$GATE")
"$PY" -B "$SRC/v5_paired_detector.py" "${COMMON[@]}" --scope full \
  --tools-dir "$PCDET/tools" --checkpoint "$R/cbgs_pp_centerpoint_nds6070.pth" \
  --smoke "$R/frozen_100" --determinism-root "$R" --pilot "$PILOT" \
  --pilot-run "$R/paired_pilot_deterministic" --approval "$APPROVAL" --output "$OUT/inference"
"$PY" -B "$SRC/v5_paired_scores.py" "${COMMON[@]}" --run "$OUT/inference" \
  --deterministic-root "$R" --pilot-manifest "$PILOT" --pilot-approval "$APPROVAL" \
  --metadata-receipt "$R/receipts_v1/v1.0-trainval_meta.csv" --output "$OUT/scores"
V5_PAIRED="$OUT/inference" V5_SCORES="$OUT/scores" \
  V5_PHASE2_RUN="$OUT/deployment" bash "$DEP/v5_stage2_runner.sh"
```

## RTX 5090 部署实测

在同一 RTX 5090 上，将稠密 BEV 主干和检测头导出为 ONNX opset 17，使用 TensorRT 10.13.3.9 构建 FP32、FP16 两个引擎。动态柱编码、框解码和 NMS 保留在 PyTorch/OpenPCDet 路径中。每个后端预热 20 次、测量 200 次。下表为同步墙钟时间。端到端从读取连续帧的原始扫描开始，到输出全局坐标检测框为止，包含未限制的系统文件缓存。[测速、数值差和子集原始精度表](progress/v5_full150_deployment_e87.md)

| 后端 | 稠密段 P50 / P95 | 端到端均值 | 端到端 P50 / P95 | 端到端平均 FPS | 峰值设备显存（采样） |
|---|---:|---:|---:|---:|---:|
| PyTorch FP32 | 9.292 / 9.314 ms | 58.441 ms | 56.054 / 75.074 ms | 17.11 | 1,763 MiB |
| TensorRT FP32 | 2.286 / 2.303 ms | 50.784 ms | 46.919 / 71.935 ms | 19.69 | 1,967 MiB |
| TensorRT FP16 | 1.032 / 1.043 ms | 49.604 ms | 45.285 / 71.183 ms | 20.16 | 1,857 MiB |

FP16 稠密段 P50 加速约 9.0 倍，整条流水线 P50 加速约 1.24 倍。均值吞吐加速约 1.18 倍，P95 从 75.074 ms 降至 71.183 ms。设备显存每 10 ms 采样一次，包含混合部署时仍驻留的 PyTorch 检测器。端到端对照的 PyTorch 分配器峰值在三个后端均约 431 MiB。

子集在运行前固定为 13 个完整场景、520 帧。PyTorch FP32、TensorRT FP32、TensorRT FP16 的 mAP 分别为 52.076%、52.076%、52.061%，NDS 分别为 57.172%、57.172%、57.154%。FP16 的 mAP 有符号变化为 −0.01491 个百分点，符合预设的 0.2 个百分点工程容差。原始检测头阈值更严格，两个 TensorRT 精度模式均超限。FP16 的最大绝对差 3.734、平均绝对差 0.01712、余弦相似度 0.999966。FP32 的相应值为 0.001942、0.00001029、0.999999999987。部署精度结论限于该子集。

## 实景案例、复核与简历素材

固定从低、中、高三个场景增益分位选帧。scene-0275 的示例帧里，四种受损输入都漏掉唯一动态机动车。在 scene-0555，静态补偿漏检，门控与置乱均命中。在 scene-0925，四种方法均命中。单帧中的框只用于解释现象，跨方法差异依据前述 150 场景统计。[全量结果图](F:/3D-Perception-Lab/outputs/v5_e87_fullval_20261205_1838/figures/v5_fullval_radar_recovery_main.png) · [三个实景案例](F:/3D-Perception-Lab/outputs/v5_e87_fullval_20261205_1838/figures/v5_radar_qualitative_cases.png) · [部署速度与精度](F:/3D-Perception-Lab/outputs/v5_e87_fullval_20261205_1838/figures/v5_tensorrt_latency_accuracy.png)

全仓回归实际通过 972 项，V5 专项通过 171 项，均为 0 失败、0 跳过，警告按错误处理。两组范围有重叠。云端官方依赖的运行警告保留在原始日志中。开发自检、官方评分及回传哈希复核已完成；独立综合审核和用户最终验收待进行。[全仓回归](../outputs/v5_resume_20261205_165650_9278/raw_evidence_final_repo_20261205_195221_649302.log) · [V5 专项](../outputs/v5_resume_20261205_165650_9278/raw_evidence_final_v5_20261205_195221_649302.log)

- 设计前向 30° 模拟 LiDAR 盲区补偿，在 nuScenes 全部 150 个验证场景上用冻结 CenterPoint 评测；前向动态目标 AP 较静态补偿、同点数速度置乱分别提高 9.0、2.1 个百分点。
- 将 CenterPoint 稠密主干与检测头部署为 TensorRT FP16；RTX 5090 端到端 P50 从 56 ms 降至 45 ms，520 帧固定子集 mAP 下降 0.015 个百分点。
