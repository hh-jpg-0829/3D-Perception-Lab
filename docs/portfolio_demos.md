# nuScenes 实景演示

两张动图使用 `scene-0103` 的零基关键帧 1–12。该场景同时存在于本地 nuScenes-mini 和官方 Full Val。每帧的传感器 token、观测时间和锚点均与正式评价清单核对。原始 2 Hz 序列跨 5.500 秒，动图以 4 fps 播放。片段按前向车辆可辨性和方法差异选取，正式性能以 150 场景结果为准。这个场景曾用于历史 mini 原型，演示中的 M7 和 T3 均为从随机权重开始、仅用官方训练场景训练的 Full 模型。[正式评测](nuscenes_full_benchmark.md)

## 四联检测对照

[盲区补点与冻结检测](figures/demo_blindzone_centerpoint_recovery.gif)展示前视相机以及三个同步 BEV 面板。相机上的阴影通过标定与位姿将模拟的 30° LiDAR 扇区投到路面高度，原始相机图像只做缩放与叠加。BEV 以锚点自车系绘制，三个面板共用显示范围。青色为由真实历史 LiDAR 重建的补点，绿色虚线为车辆真值框，橙色实线为冻结 CenterPoint 的归档原始预测。图中保留 `score >= 0.30` 的车辆类别预测，绿色圆点标记同一真值车辆。检测输出来自逐关键帧独立推理。

三个归档预测流均按原始评分凭证核验解压后的 SHA-256，并按样本 token 和原始框数逐帧匹配。Static 与物理雷达门控各有 11 帧重建点数组与归档检测输入字节一致，标为 `Point input SHA-256 matches`。两组的第 7 关键帧和全部 M7 帧标为 `Local point replay / frozen boxes`。这些帧的点层由已核实的真实历史扫描和原方法在本机回放，检测框取自对应正式归档。

作为定性阅读辅助，按前向 ±15°、50 m、真值速度至少 0.5 m/s，以及同类中心距离小于 2 m 和显示分数门槛，关注车辆 11 次可评价出现的匹配次数分别为 Static 0、门控雷达 5、M7 7。该计数描述所选目标和片段。第 3 关键帧门控雷达的匹配位置比 M7 更接近真值，第 2 和第 9–11 关键帧三个方法均未达到显示匹配条件。

## 世界模型对照

[M7 / T3 时空世界模型](figures/demo_multimodal_bev_world_model.gif)使用两个模型各自冻结的第 9 轮权重在本机推理。M7 使用隐藏前向扇区的当前扫和因果历史窗口预测当扫盲区。T3 的 +10 扫预测使用正式评价的干净因果输入窗口。T3 面板将预测动态格、未来实测动态回波及两者重合位置分色叠加。最右面板单独展示未来 LiDAR 回波与同刻官方动态框。最后一帧是无同刻官方框的实测未来扫，画面明确标明此处没有动态参考。未来 LiDAR 间隔为 499.323–500.438 ms。

对本机生成的预测独立重算混淆计数。12 个锚点的 M7 当扫缺损已知区占据与 T3 +10 动态头计数均逐帧匹配正式 CSV。此核验针对显示片段及对应评分域。可视化中的颜色层表示已观测回波、空闲空间、阈值化模型输出与标注框内回波。

## 复现入口

在仓库根目录使用带 PyTorch、Pillow、NumPy、SciPy 的环境。参数由调用者提供。`FINAL_ARCHIVE` 为包含正式清单、冻结模型元数据和检测回执的最终实验分包，`PREDICTIONS` 为原始 `.predictions.json.gz` 归档目录。`CNN_ARCHIVE` 保留 M7 正式 `best.pt`。`FREEZE`、`M7_CHECKPOINT`、`T3_CHECKPOINT` 分别是从各自归档取出的 `frozen_candidates.json` 与权重。`MINI_MANIFEST` 来自数据审计脚本的 `v1.0-mini` 文件核验。指定已有原生射线库可加速两段渲染，省略 `--kernel` 使用 Python 参考实现。输出和临时目录用新的路径。

```bash
python -B scripts/render_portfolio_gifs.py \
  --root "$NUSCENES_MINI" --manifest "$MINI_MANIFEST" \
  --archive "$FINAL_ARCHIVE" --weights-part "$CNN_ARCHIVE" --predictions "$PREDICTIONS" \
  --scene scene-0103 --start 1 --count 12 --learned M7 --fps 4 \
  --focus-instance c283b224a9984736bff67a2f347866fa \
  --work "$HERO_WORK" --output "$HERO_GIF"

python -B scripts/render_world_model_demo.py \
  --root "$NUSCENES_MINI" --manifest "$MINI_MANIFEST" --formal-manifest "$FINAL_ARCHIVE" \
  --cache "$CACHE" --freeze "$FREEZE" --m7 "$M7_CHECKPOINT" --t3 "$T3_CHECKPOINT" \
  --scene scene-0103 --start-anchor 53121f39e1a0434d8431777a05de3eec --frames 12 --fps 4 \
  --output "$WORLD_GIF" --receipt "$WORLD_RECEIPT"
```

## 数据归属

实景图像、点云和标注来自 Motional 的 nuScenes v1.0。两张动图包含缩放、扇区标注、配对画面及模型叠加，适用 CC BY-NC-SA 4.0 和 nuScenes 数据条款。[nuScenes 数据与条款](https://www.nuscenes.org/terms-of-use) · [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/) · [第三方归属](../NOTICE)
