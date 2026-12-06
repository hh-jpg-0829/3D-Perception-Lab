# V4 点云退化与三维检测复现

V4 对真实 KITTI 扫描施加可重放的缺线、串扰和异常点。点云行号贯穿退化、过滤和补点，检测阶段固定 PointPillars 权重。重复评估使用相同的真值、分数、匹配规则和 AP_R40 积分。[V4 结果和局限](../reports/v4_final_completion_report.md) · [观测与估计接口](v4_research_contract.md)

## CPU 冒烟

从仓库根目录执行。使用 [CPU 依赖](../requirements.txt) 和 Python 3.11。以下命令从合成点云验证退化、恢复、结果表和图像写入，在新目录保存结果。

```powershell
$out = Join-Path 'outputs' ('v4_cpu_' + (Get-Date -Format yyyyMMdd_HHmmss))
& ./.venv/Scripts/python.exe -B scripts/run_v4_full_pipeline.py --profile cpu-smoke --output $out
& ./.venv/Scripts/python.exe -B -W error -m pytest -q -p no:cacheprovider tests/test_rotated_iou.py
```

## 真实 KITTI 复现

进入真实检测前，准备 KITTI Odometry、带三维框标注的 KITTI Object、冻结权重，以及支持 CUDA 的 OpenPCDet 环境。将 [运行配置](../configs/v4_final_pipeline.json) 复制一份，按实际安装填写数据、权重、Linux Python、OpenPCDet 与 CUDA 路径。示例配置中的相对路径在仓库根目录解析。将 `V4_RUN_CONFIG` 指向该副本，将 `OUTPUT_ROOT` 指向实验输出父目录。

```powershell
$run = Join-Path $env:OUTPUT_ROOT ('v4_kitti_' + (Get-Date -Format yyyyMMdd_HHmmss))
& ./.venv/Scripts/python.exe -B scripts/run_v4_full_pipeline.py --profile kitti-smoke --config $env:V4_RUN_CONFIG --output $run
```

`kitti-smoke` 用于检查真实输入与检测链路。使用同样的配置和新的输出目录，将 profile 换成 `kitti-full` 可执行完整验证。已有结果可从评分表和逐帧证据核对。[复核方法](../reports/review_methods.md)

## 异常定位

| 样本 | 检查项 |
|---|---|
| Odometry 07/000359 | 检查实测行、模拟删除行与补点来源。20 cm 匹配容差下，补点数量与首次覆盖数量分开统计。 |
| Object/000089 | 对同一对旋转框施加共同平移，核对修复后的 3D IoU 不随坐标原点改变。固定预测上 306 项 AP 中有 6 项因此改变。 |
| Object/000966 | 比较原样输入与插值输入的两个行人匹配。该帧的失配与全体 AP 的变化按各自分母解读。 |
