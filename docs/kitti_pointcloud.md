# KITTI 单帧点云读取

## 从字节到点

KITTI Velodyne 单帧 `.bin` 由连续的 `x, y, z, intensity` 四元组组成。第四项是文件中存储的激光回波强度。一个 `float32` 占 4 字节，一个完整点占 `4 × 4 = 16` 字节。读取时使用小端的 NumPy dtype `"<f4"`。

1. 先检查文件长度。长度必须是 16 字节的倍数，否则末尾缺少完整点记录或含有多余字节。
2. `np.fromfile(stream, dtype="<f4")` 将字节解码为一维浮点数组。`dtype` 决定每个数由几个字节组成、按什么字节顺序解释。
3. `values.reshape(-1, 4)` 把连续的四个数排成一行。`-1` 让 NumPy 推断行数。`shape == (N, 4)` 表示 `N` 行点和 4 列字段。
4. 校验数组非空，且四列都只有有限值。`np.isfinite(points).all()` 会检查所有坐标和强度。

空文件的长度本身满足整除条件，因此还要单独验证点数。整除检查只验证记录边界。如果文件恰好少了一个完整点，格式本身无法检出这类缺失。有来源提供 CRC32 或其他校验值时，可以另做文件完整性检查。

[NumPy fromfile 文档](https://numpy.org/doc/stable/reference/generated/numpy.fromfile.html) · [SemanticKITTI 维护者的原始扫描读取实现](https://github.com/PRBonn/semantic-kitti-api/blob/master/auxiliary/laserscan.py)

## 三个函数

| 接口 | 行为 |
|---|---|
| `load_kitti_bin(file_path)` | 以二进制只读模式打开一帧并返回通过校验的 `(N, 4)`、`float32` 点云 |
| `validate_point_cloud(points)` | 验证 NumPy 数组是否非空且有四列有限实数。成功返回 `None`，错误 shape、空数组或非有限值抛出 `ValueError`，错误类型抛出 `TypeError` |
| `get_point_cloud_info(points)` | 先校验，再返回 `num_points`、`shape`、`dtype` 与 `x_range`、`y_range`、`z_range`、`intensity_range`。各范围是 `(最小值, 最大值)` |

统计用 `min(axis=0)`、`max(axis=0)` 沿行聚合，分别得到四列的上下界。校验与统计都只读取输入，保留数组 dtype。

## 运行

从项目根目录在 PowerShell 运行。绘图依赖 Matplotlib，可用 `.venv` 内的 pip 从 `requirements.txt` 安装。下列缓存路径让 Matplotlib 把字体缓存写入项目虚拟环境。

~~~powershell
$env:PYTHONPATH = (Resolve-Path -LiteralPath .\src).Path
$env:MPLCONFIGDIR = Join-Path (Resolve-Path -LiteralPath .\.venv).Path 'mplconfig'
& .\.venv\Scripts\python.exe -B -m pytest -v
& .\.venv\Scripts\python.exe -B .\scripts\demo_kitti_pointcloud.py
& .\.venv\Scripts\python.exe -B .\scripts\demo_kitti_pointcloud.py --kitti-bin .\data\kitti_odometry\sequences\04\velodyne\000000.bin
~~~

默认演示生成规则网格上的一个水平面和一个竖直面，写入临时 `.bin` 后用同一加载器读回。图标题和输出名 `outputs/point_cloud_simulated.png` 都标明来源。`--kitti-bin` 读取指定文件，首帧图保存为 `outputs/point_cloud_input_000000.png`。每张图都用整帧数据绘制三维正交视图和 XY 俯视图。颜色表示原始强度，两种视图共用一个色标。

## 真实样本来源

KITTI Odometry 官网提供登录后的 Velodyne 下载入口，标注整包约 80 GB。AWS 开放数据登记给出了公共 `avg-kitti` 存储桶。本项目通过 HTTP Range 从公开归档提取了序列 `04` 的前三帧。点云载荷范围见下表，HTTP `206`、`Content-Range`、成员长度和 ZIP 目录中的 CRC32 均已校验。 [KITTI Odometry 官网](https://www.cvlibs.net/datasets/kitti/eval_odometry.php) · [AWS 公开数据登记](https://registry.opendata.aws/kitti/) · [公开 S3 归档](https://s3.eu-central-1.amazonaws.com/avg-kitti/data_odometry_velodyne.zip)

| 帧 | S3 归档字节区间（含端点） | 字节数 | CRC32 | 点数 |
|---|---|---:|---|---:|
| `000000.bin` | `21957434606–21959422301` | 1,987,696 | `cc8537d7` | 124,231 |
| `000001.bin` | `21848836594–21850821985` | 1,985,392 | `0d1182c0` | 124,087 |
| `000002.bin` | `21784407538–21786389313` | 1,981,776 | `56267ea9` | 123,861 |

本地路径是 `data/kitti_odometry/sequences/04/velodyne/`，三个文件共 `5,954,864` 字节。原始样本和生成图片都由 Git 忽略。测试只用临时模拟文件，离线仍可运行。真实样本另做了逐帧读取校验。

## 验收标准

- 已知字节内容可按原记录顺序读成 `float32`、`(N, 4)`，统计值与手算一致。
- 空文件、错误长度、NaN、Inf 和错误 shape 都触发明确的异常。统计函数能处理只读数组。
- 全量 pytest 在离线条件下执行通过。三帧官方样本的 `N × 16` 等于各自的文件字节数。
- `outputs/` 中的模拟图和真实首帧图可打开，标题标明来源，坐标轴和强度色标可读。
