# R3 研究接口：回波判断、局部结构与不确定度

截至 2026 年 12 月 1 日，接口和运行时校验已实现，27 项离线合成契约测试通过，0 项失败。当前没有训练 R3 网络，也没有学习型可信度、真实干扰识别或不确定度校准的实测成绩。R1 的 SOR、ROR 和球面补全实验继续使用各自冻结实现。

### 一帧如何通过两个接口

`run_research_recovery(observed, geometry=…, local_recovery=…, history=…)` 先调用几何一致性估计器，再将检查通过的输出交给局部恢复器。二者读取相同的当前观测和过去观测。一个估计器可以独立替换，便于未来单独检验可信度判断或结构恢复。预测接口的输入字段只包含观测值及过去估计位姿。[实现与类型声明](../src/perception_lab/robustness/v4_research.py)

| 位置 | 交给调用者的数据 |
|---|---|
| 当前扫描 | `observed` 是有限的 float32 `(N,4)` XYZI。XYZ 单位为 m。强度保留观测量纲。 |
| 时序上下文 | 每个 `PastScan` 包含同规格的过去扫描、`age_seconds` 与 `current_from_past`。年龄必须为正有限秒数，按从旧到新的顺序严格递减。4×4 位姿将过去扫描系坐标映到当前系，要求旋转正交、行列式为 +1、末行精确等于 `[0,0,0,1]`。无历史时传空元组。 |
| 几何一致性 | `GeometryConsistency` 输出 `GeometryAssessment`。逐行布尔 `supported` 表示是否有观察依据估计期望距离。对应的浮点 `range_residual_m` 为当前测距减去预测测距，有支持时必须有限，缺支持时必须为 NaN。正值表示回波比预测位置更远。 |
| 回波识别 | `echo_confidence` 和 `anomaly_probability` 是逐观测行、形状 `(N,)` 的独立数值，均须在 [0,1]。协议不要求两者相加为 1。几何支持不足时，调用者须制定并记录可信度先验或拒判规则。 |
| 局部恢复 | `LocalStructureRecovery` 输出 `LocalEstimate`，其中 `RecoveryResult.points` 是有限 float32 `(M,4)`，`input_index` 是 int64 `(M,)`。非负值追溯到当前观测行且不可重复；−1 表示恢复模块生成的新测量假设。将当前观测行再映射到 R0 清单，才能区分物理观测与模拟注入。 |
| 输出不确定度 | `output_sigma_m` 是 `(M,)` 的非负有限浮点数，单位为 m。调用者须定义不确定度对应的量，例如量程残差的标准差，并用数据验证其覆盖率。 |

当前与历史数组、几何诊断数组均以只读的私有快照交给回调。若时间、位姿或几何输出非法，调用会在局部估计前报错。保留的观测行还须与原观测 XYZI 逐元素一致，改写或新增的点须标记其生成身份。最终结果复用 `RecoveryEvidence` 汇集新点来源、逐输入置信与异常分数、逐输出不确定度。将干净扫描、语义标签或参考位姿排除在模型计算之外还需要审查具体实现和数据获取路径，接口自身只能检查输入格式与时间顺序。

### 已验证的行为与重跑方式

合成控件覆盖了一个有几何支持的点、一个拒判点、一条新增点以及两条历史扫描的传递。拒绝用例包括未来或重复时间、反射和非正交变换、错误末行、无效概率、错误残差标记、越界或重复的来源行以及负不确定度。测试不依赖实际数据、检测器或权重。

```powershell
& ./.venv/Scripts/python.exe -B -W error -m pytest -q -p no:cacheprovider tests/test_v4_research.py
```

[离线测试源码](../tests/test_v4_research.py) · [实际测试日志](F:/3D-Perception-Lab/outputs/v4_20261201_173721/r1_upstream/pytest_research.log) · [R1 真实扫描与公开方法对照](../reports/progress/v4_public_recovery.md)

12 月 1 日收口版新增角邻域量程可信度原型、身份输出和完整运行入口。单帧拒判、误报、召回及复现命令见[研究接口实测报告](../reports/progress/v4_research_interfaces.md)。
