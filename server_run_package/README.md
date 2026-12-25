# 三维边界层网格服务器运行包

上传整个 `server_run_package` 文件夹，包含 `inputs/`、`optimized_v9/`、`optimized_v8/`、`optimized_v7/`、`optimized_v6/`、`optimized_v5/`、`optimized_v4/`、`optimized_v3/`、`optimized_v1/` 和 `baseline/`。Git 仅备份源码，输入 VTK 随完整压缩包分发。入口默认从头训练方向场，生成多层网格，再绘制损失曲线和网格质量图。

| 算例 | 初始 VTK |
| --- | --- |
| `pl001`（model1） | `inputs/pl001_xit.vtk` |
| `pl002`（model2） | `inputs/e24.vtk` |
| `rabbit`（model3） | `inputs/latest_r.vtk` |
| `f6`（本轮返稿主模型） | `inputs/f6.vtk` |
| `f6_fixed` | `inputs/f6_fixed.vtk` |
| `f6_oldmethod` | `inputs/f6_oldmethod.vtk` |

## V9 面向 20 层的方向优化和生成

已有输入时，将纯代码包解压合并到原 server_run_package，保留 inputs 文件夹。在 server_run_package 内执行

```bash
python run_case.py --case f6_fixed --variant optimized_v9 --seed 42 --device cuda --output runs/f6_fixed_joint_v9
```

从头训练 75000 步。NUM_LAYERS = 20 同时控制几何方向优化目标与生成层数。初始步长 0.00005、增长率 1.15，F6 累计路径长度约 17.4059。REFERENCE_LAYERS 保持 25，沿用 V8 的特征区域、采样范围和评价范围。比较 V8 固定权重延伸至 20 层的结果。先检查 train.log 中的直推筛查，再以生成后的 concave_check.csv 和 hash/fan_check.csv 为准。

## V8 方案 A，固定采样位置并统一优化列的监督方向

服务器已有输入时将纯代码包合并到原 server_run_package，保留 inputs 文件夹。在 server_run_package 中执行

```bash
python run_case.py --case f6_fixed --variant optimized_v8 --seed 42 --device cuda --output runs/f6_fixed_joint_v8
```

从头训练 75000 步，目标和生成层数均为 15。请显式指定版本。V7 几何预处理、原始内外端点、特征掩码、采样分布、网络、损失权重及推进公式保持不变。只在 reference_shift_deg > 0 的列，将外边界和域内混合场的余弦监督目标改成与内边界相同的最终参考方向（含凹角过渡权重）。未修正列继续用原侧棱方向。没有移动外顶点或重新构造单层几何。

hash/geometry_data_3d.npz 中 target_directions 和 input_outer_error_deg 对应原始侧棱，supervision_directions、outer_error_deg 和 min_error_deg 对应当前训练标签。supervision_changed 标识替换的列。hash/domain_check.csv 使用新标签，layer_direction.csv 和 probe_directions.py 沿用原始侧棱口径。比较 V7 时优先查看 concave_check.csv 的逐层局部穿插、反转和全局反转，以及 hash/fan_check.csv 的后缘表现。V8 和 V7 训练误差的目标不同，不能仅按损失高低评价。

## V7 面向 15 层的凹交线参考方向优化

将纯代码包解压到原 server_run_package 上一级，保留原 inputs。新环境使用完整包。进入 server_run_package 后执行

```bash
python run_case.py --case f6_fixed --variant optimized_v7 --seed 42 --device cuda --output runs/f6_fixed_joint_v7
```

从头训练 75000 步，生成 15 层。只修改凹交线附近的参考方向。原始侧棱方向仍用于监督，凹凸角识别、域内采样、训练损失、推进公式保持 V6 设置。NUM_LAYERS 决定优化目标和最终层数，REFERENCE_LAYERS 固定为 25，保持 V6 的作用范围、采样和检查区域。比较 V6 前 15 层。换目标层数需要重新准备参考方向和训练。

预处理在长凹交线邻域按目标累计步长直推，筛选有反转风险的三角形。在风险点周围使用 L-BFGS-B 优化单位方向，分三阶段惩罚雅可比 Bernstein 系数不足，最后沿用凹角权重进行混合。TargetReference.RADIUS 为输入坐标单位下的 12，MARGIN 为 0.22，沿用 F6 试验参数。更换模型尺度需复核半径。各阶段最多迭代 300 次，达到上限时保留有限的迭代结果。直推筛查只用于预处理，不能保证网络生成的网格有效。

查看 hash/target_reference.csv 中的壁面点号、转角及新参考方向。生成后查看 concave_check.csv 的 strict_front_pairs 和 local_inverted，以及 hash/fan_check.csv 和整机 global_inverted。翼根的 strict_front_pairs 包含同侧穿插。没有针对翼尖做新处理。

## V6 凸角自适应对照实验

服务器已有 V5 输入时，将纯代码包解压到原 `server_run_package` 的上一级，合并同名文件夹并保留 `inputs/f6_fixed.vtk`。新环境使用完整包。依赖不变。显式指定 `optimized_v6`，省略版本仍会运行 V2。

先运行主组，使用 42 号种子从头训练 75,000 步，生成 25 层并自动测量翼根和后缘。

```bash
cd server_run_package
python run_case.py --case f6_fixed --variant optimized_v6 --seed 42 --device cuda --output runs/f6_fixed_joint_v6
```

要单独测量凸角自适应的贡献，在同一个目录中运行对照组。

```bash
python run_case.py --case f6_fixed --variant optimized_v6 --no-convex --seed 42 --device cuda --output runs/f6_fixed_joint_v6_control
```

两组使用相同的 F6 单层网格、初始化种子、凹角参考方向、实际壁面法向构建的后缘截面坐标系和特征采样标记。对照组只关闭凸角参考方向。两组都不计算后缘等角损失和累计位移损失，也不在训练中虚拟推进。总损失为外边界方向 + 0.1 × 内边界方向 + 0.05 × 平滑 + 0.25 × 域内方向。V5 与 V6 同时改变了损失和参考方向，单独比较这两组无法分离凸角自适应的作用。

### 自适应范围

复用 V5 的凸棱配对和有序侧棱筛选，用原始几何法向计算并固定投影轴。识别出的后缘截面全部列使用输入侧棱单位方向作为参考。沿壁面边图到这些列的最短距离为 s，总设计步长为 H，向外以 0.83H 为过渡宽度。过渡系数取 smoothstep(1 − s/(0.83H))，其中 smoothstep 将输入截断到 [0,1] 后计算 x²(3 − 2x)。在距凹交线 0.83H 内保留原凹角参考，0.83H 到 H 之间将凸角系数从零平滑恢复。无匹配截面时保留 V5 参考。没有手工指定 F6 顶点，未插入几何优化、删柱和缩步。

内边界以新参考为训练目标，外边界和域内使用混合方向，正式生成继承相同参考。保存的 NPZ 和边界 VTK 中可查看 `convex_alpha`、`concave_alpha` 和 `reference_directions`。共享网络仍可能改变其他区域的预测。

### 输出和判断

输出目录在运行包的上一级，须为空或尚未创建。保持 25 层配置并检查第 5、10、15、25 层。改变设计层数会影响自适应宽度。

- `hash/fan_check.csv` 在生成完成后按实际网格的层号记录数据，V5 的同名表按训练步记录末层虚拟轨迹。比较时请使用相同层号和口径。`median_cv` 越小表示角间隔越均匀。`median_spacing_ratio` 为各截面相邻三维间距最小值与最大值之比的中位数，越接近 1 越好。`below_min_progress` 为内部列截面内净位移不足当前累计步长 90% 的数量。`fan_inverted` 和 `adjacent_inverted` 分别统计后缘带内和与其共享部分顶点的单元反转。未识别到截面时不输出这张表。
- `hash/fan_groups.npz` 保存截面点号和坐标轴。`hash/fan_angles_deg.csv`、`hash/fan_progress.csv` 为末层数据。V6 无需另行执行后缘测量脚本。
- `concave_check.csv` 保持 V5 的翼根口径，包含同侧及异侧的局部同层严格穿插面片对数和反转统计。它不涵盖全部三维单元间相交。
- 可运行 `python optimized_v6/test_convex.py`、`python optimized_v6/test_concave.py` 和 `python run_case.py --case f6_fixed --variant optimized_v6 --stage check`。

## V5 凹角自适应参考方向

已有 V4 环境时，将纯代码包解压到原 `server_run_package` 的上一级，合并同名目录并保留 `inputs/f6_fixed.vtk`。新环境使用完整包。显式指定 `optimized_v5`，省略版本仍运行 V2。

```bash
cd server_run_package
python run_case.py --case f6_fixed --variant optimized_v5 --device cuda --seed 42 --output runs/f6_fixed_joint_v5
```

输出目录相对于包的上一级，须为空或尚未创建。此命令从单层输入随机初始化全局 HashGrid，训练 75,000 步，生成 25 层，自动执行凹角检查和绘图。保留 V4 等角与累计位移损失、采样、层厚和混合系数。没有加载旧模型、额外几何优化、局部再训练、删柱或缩步。无需新增依赖。可选消融命令如下。

```bash
python run_case.py --case f6_fixed --variant optimized_v5 --no-concave --device cuda --seed 42 --output runs/f6_fixed_joint_v5_control
```

### 设计和首轮设置

1. 沿用 V4 的凹棱筛选，要求相邻面法向夹角大于 45° 且为凹角，连接成至少 16 个顶点的链。由所有合格链顶点同时出发，在原始壁面边图上求最短路径长度 s。没有匹配时使用原法向。
2. 设 H 为设计总步长，`optimized_v5/config.py` 中核心半径为 0.225H，过渡区外半径为 0.83H。令 x = clip((0.83H − s)/(0.83H − 0.225H), 0, 1)，α = x²(3 − 2x)。固定参考方向取 normalize((1 − α) n + α g)，n 为壁面法向，g 为输入侧棱单位方向。F6 的两个半径按输入尺度约为 8.135 和 30.009。H 会随层数变化，请在原 25 层设置下检查前 15 层。
3. 训练时内边界网络输出以参考方向为目标，外边界与域内混合场、后缘虚拟轨迹和正式生成使用同一参考方向。每个新点继承原壁面顶点的参考方向。离壁距离 d 仍按最近三角形计算，混合式为 normalize(0.1 ref + (1 − exp(−45d)) net)。特征采样标记和朝内判据保留原几何法向。α 不随层号重新计算。
4. 在 `hash/geometry_data_3d.npz` 和边界 VTK 中分别保留法向、`reference_directions` 与 `concave_alpha`。NPZ 的 `crease_distance` 为归一化壁面图距离，无连通路径时为无穷大。V5 使用独立的几何版本，不能套用 V4 权重和几何文件。

### 验收

- 查看运行目录的 `concave_check.csv`。每层取三个壁面起点均在距凹链顶点集欧氏距离 H 内的三棱柱，F6 每层 31,150 个。先检查 1 至 15 层的 `strict_front_pairs` 和 `local_inverted` 是否分别为零，另看 `global_inverted`。前者统计局部同层前沿上无共享顶点的三角面严格穿插对，包含同侧面片，排除单纯接触和共面。它不覆盖跨层或全部体单元相交。反转沿用 V4 的角点与中心缩放雅可比判据。没有合格凹链时跳过该表。检测在生成后执行，不改变网格。
- `layer_direction.csv` 记录核心区和过渡区的逐层方向偏差。`hash/fan_check.csv` 复查后缘均匀性和有效推进比例。共享网络可能在未改参考方向的区域也产生预测变化。
- 可先运行 `python optimized_v5/test_concave.py` 和 `python optimized_v5/test_fan.py`。可选运行 `python probe_directions.py --output runs/f6_fixed_joint_v5` 复查原后缘 17 点。

## V4 后缘等角约束与累计位移约束

服务器已有上一版输入时，在原 `server_run_package` 的上一级目录解压纯代码包，保留 `inputs/f6_fixed.vtk`。新环境使用完整包。无需新增依赖。显式指定 `optimized_v4`，省略版本仍会运行 V2。

```bash
cd server_run_package
python run_case.py --case f6_fixed --variant optimized_v4 --seed 42 --device cuda --output runs/f6_fixed_joint_v4
```

输出目录相对运行包的上一级，需为空或尚未创建。一次命令完成随机初始化、全模型 75,000 步训练、25 层生成、质量统计和绘图。无需任何旧权重或历史轨迹。可选运行 `python probe_directions.py --output runs/f6_fixed_joint_v4` 跟踪原先的 17 个顶点。

V4 只增加一项训练损失。每个采样截面沿用 V3 的层厚、混合方向和截面轴。将各层单位推进方向按各层步长占总步长的比例加权求和，取该向量在截面内的投影长度 r。只对去掉两端后的内部列计算 mean(max(0, 0.90 − r)²)，总损失为原 V3 损失加 0.05 倍此项。两项后缘损失共用一次网络前向和同一批截面。无匹配截面时均为零。该软约束不保证逐层无折返或单元均有效。

- `optimized_v4/config.py` 中 `MIN_FAN_PROGRESS=0.90` 和 `LAMBDA_PROGRESS=0.05` 是首轮设置。对照试验可在上述命令加 `--no-progress` 并改用新的输出目录，这只把新增项权重置零。
- `hash/loss_log.csv` 的 `Progress_Loss` 为每步抽样的未加权损失。每 250 步和首尾在全部匹配截面上重新追踪。查看 `hash/fan_check.csv` 的 `below_min_progress`、`interior_columns`、`p05_progress`、`median_cv` 和 `nonpositive_gaps`，同时检查外层凹陷和圆弧分布。
- `hash/fan_progress.csv` 记录最后一次虚拟推进的有效推进比例，行列对应 `fan_groups.npz` 中的 `wall_ids[:, 1:-1]`。该表无标题行。未检测到截面时不生成后缘检查表。正式几何质量仍以生成的 VTK 和反转统计为准。
- 可先运行 `python optimized_v4/test_fan.py` 验证损失与梯度，运行 `python run_case.py --case f6_fixed --variant optimized_v4 --stage check` 核对文件。

## V3 后缘等角约束 · 全模型一次训练

从单层 VTK 开始，随机初始化一个 HashGrid，训练 75,000 步。无需已有权重、生成网格或后缘轨迹。显式指定 `optimized_v3`。未指定版本时保留原有 V2 默认值。进入已安装依赖的环境后运行

```bash
cd server_run_package
python run_case.py --case f6_fixed --variant optimized_v3 --seed 42 --device cuda --output runs/f6_fixed_joint_v3 && \
python probe_directions.py --output runs/f6_fixed_joint_v3
```

第一条 Python 命令完成全局训练、网格生成和绘图。第二条只检查之前选定的 17 个后缘顶点。输出路径相对本包的上一级目录。旧结果保持独立。下载纯代码包时沿用原有的 `inputs/`。可先运行 `python optimized_v3/test_fan.py` 检查损失和梯度。

### 训练方法

- `optimized_v3/fan_geometry.py` 在输入几何上配对两条凸棱，寻找穿过薄壁的短边链，要求侧棱方向沿链有序展开、截面等宽且沿展向连续。排除距长凹棱不超过设计总步长的顶点。识别依赖网格的规则性，阈值是本轮试验设置。没有匹配截面时不施加后缘损失。没有将复查脚本里的 17 个点号写入训练。
- V2 的四个全局损失保留，额外增加 `0.05 × Fan_Loss`。每步抽取最多 16 个完整截面，使用同一个 HashGrid 重新计算各层混合方向，按设计步长累积位移。将累计位移投影到局部截面，兼顾内部列的等角目标和相邻列转角的大小与正负。角度用单位向量及正余弦表示，次序反转会被惩罚。
- 每 250 步及首尾，当前网络使用真实壁面距离虚拟推进 25 层，更新采样位置、距离和端点参考。两端参考来自本次网络的累计方向，各自限于输入端点角的 ±20% 总输入展开角内。后缘损失不直接向端点反传。HashGrid 全局共享，因此端点和其它区域仍可能受影响，需在正式结果中复查。
- 采样轨迹、距离和端点参考停止梯度，当前方向及其累计量参与反向传播。全程共用一个优化器，一次反向传播。生成脚本、方向混合函数、HashGrid 结构和单元质量计算与 V2 相同。没有局部再训练、权重拼接、推断时改方向或替换单元。
- 发现原 V2 的侧棱近壁采样比例被角度上限覆盖，导致部分域内点被外推。V3 单独保存两者，保证采样限制在输入侧棱内。原 V2 文件保留用于复现。因此与原 V2 的差异同时包含此修复。

### 同条件对照与验收

可选消融使用下列命令。只关闭后缘损失，保留采样修复和独立监测。若只安排一轮正式训练，先运行上面的 `optimized_v3` 命令。

```bash
python run_case.py --case f6_fixed --variant optimized_v3 --no-fan --seed 42 --device cuda --output runs/f6_fixed_joint_control
```

在 `hash/fan_check.csv` 对比 `median_cv`、`p95_cv` 和 `nonpositive_gaps`。CV 为每个截面有符号角间隔的标准差除以均值绝对值。CV 越小角度越均匀，但还需要检查总展开角、非正间隔、交界单元质量和翼面是否出现凹陷。最后一步各截面角间隔保存为 `hash/fan_angles_deg.csv`，对应的壁面点编号和投影轴保存在 `hash/fan_groups.npz`。虚拟轨迹仅用于训练和诊断，正式生成的 VTK 是几何质量评价依据。

按上述 V3 检测规则在 `f6_fixed` 的 158 个截面上复查 12 月 14 日的原 V2 正式生成网格，角间隔 CV 中位数为 1.7844，P95 为 2.0587，共 1,264 个间隔中有 507 个非正。此统计只用作事后对照，训练不读取这些结果。非正间隔是投影方向次序的指标，与三棱柱的反转判据不同。

## V2 服务器训练

使用 Python 3.10 或 3.11，安装与服务器驱动兼容的 CUDA 版 PyTorch 以及 `requirements.txt` 中的依赖。服务器已有上一版环境时无需新增依赖。完整包解压后运行以下命令。使用纯代码包时请先确保同名的 `inputs/f6_fixed.vtk` 已就位。正式运行需要新的空输出目录。

```bash
cd server_run_package
python run_case.py --case f6_fixed --variant optimized_v2 --device cuda --seed 42 --output runs/f6_fixed_opt_v2
python probe_directions.py --output runs/f6_fixed_opt_v2
```

第一条 Python 命令训练 75,000 步，随后生成 25 层并出图。第二条命令追踪 17 个后缘顶点，可在仅完成训练时执行。想先检查环境或显存可用下列独立目录。短训的指标仅适合检查流程。

```bash
python test_domain.py
python run_case.py --case f6_fixed --variant optimized_v2 --stage train --steps 100 --device cuda --output runs/f6_v2_smoke
```

## 版本与复现

| --variant | 训练代码 | 用途 |
| --- | --- | --- |
| `optimized_v9` | `optimized_v9/` | V8 方法，优化及生成均为 20 层 |
| `optimized_v8` | `optimized_v8/` | 15 层，固定采样位置并统一优化列的监督方向 |
| `optimized_v7` | `optimized_v7/` | 15 层凹角参考方向优化 |
| `optimized_v6` | `optimized_v6/` | 凹角与凸角自适应，关闭两项后缘损失 |
| `optimized_v5` | `optimized_v5/` | 在 V4 基础上引入凹角自适应参考方向 |
| `optimized_v4` | `optimized_v4/` | 后缘等角与累计位移联合训练 |
| `optimized_v3` | `optimized_v3/` | 后缘等角联合训练 |
| `optimized_v2` | 包根目录 | 上一轮，HashGrid 默认版本 |
| `optimized_v1` | `optimized_v1/` | 上轮固定域内点版本，兼容旧名称 `optimized` |
| `baseline` | `baseline/` | 初始服务器版，支持 MLP |

旧命令显式写 `--variant optimized` 仍会运行 V1。对已有结果运行 generate 或 plot 时，省略版本可自动读取 run.json，早期缺少版本字段的结果按 baseline 处理。若已保存 V1 结果，无需重复训练。需重训时使用

```bash
python run_case.py --case f6_fixed --variant optimized_v1 --device cuda --seed 42 --output runs/f6_fixed_opt_v1_repeat
```

各版共用命令行和绘图入口。V1、V2 的推进和质量评估文件逐字节相同。两版保留归一化首层厚度 0.00005、增长率 1.15、25 层、相同的混合公式和单位方向输出。未添加反转损失、邻接方向损失、缩步或推进平滑。同步其他源码时需保留独立版本。

## V2 训练变化

1. 每步有放回均匀抽取 4,096 条 WEDGE 侧棱。重复抽到同一侧棱时独立采样。设壁面点为 w、外端点为 e，域内点为 w + s(e − w)。一半从 [0,1) 均匀抽取 s，另一半把上限缩为 min(1, 设计总步长 / 侧棱长度)，使样本更多落在预计生成范围。该范围以侧棱长度估计，实际推进轨迹可能偏离侧棱。平滑损失与方向损失使用同一批新点。
2. 域内方向损失取 mean(权重 × (1 − cos(混合向量, 输入侧棱方向)))。非特征顶点权重为 1，沿用外边界 15° 判据标记的特征顶点权重为 0.1，以减弱对后缘偏转的约束。侧棱是参考方向，中间层没有逐层真值。总损失为 外边界 + 0.1 × 内边界 + 0.05 × 平滑 + 0.25 × 域内方向。各权重是首轮试验设置。
3. 训练预处理会对每条侧棱按 16 段计算到最近壁面三角形的距离，端点复用已有值。每步插值距离再计算混合系数，代替逐点 CPU 搜索。启动时会显示 15 次预处理进度，并在独立检查点报告网络项与法向项模长比的插值绝对误差。外端监督、独立检查与生成仍查询真实最近距离。

调整包根目录 `config.py` 中的 `Training` 可做消融。`LAMBDA_DOMAIN_DIR=0` 只保留动态采样平滑项，跳过距离表。`LAMBDA_SMOOTH=0` 保留域内方向项，训练时跳过六邻点前向。两者都为 0 时跳过域内训练和域内检查。`--steps` 指实际优化步数，仅用于 train 和 all。

## 复查局部凹陷

- `hash/loss_log.csv` 增加 `Domain_Dir_Loss`，含特征点权重，未乘总体系数 0.25。
- `hash/domain_check.csv` 每 1,000 步及最后一步，用固定独立随机种子 314159 抽取的 4,096 个点检查方向。这批点不参与反向传播。`smooth_all` 是全检查集平滑损失，在三行重复显示。`median_deg`、`p95_deg` 和 `backward` 按 all、nonfeature、feature 分组，分别表示相对侧棱的夹角中位数、95 分位数和相对起始法向点积为负的点数。V2 的 `hash/pinn_solution_3d.vtk` 保存这些检查点，V1 保存固定训练点。
- 按上述默认设置复算 f6_fixed 的 V1 正式权重，检查点中 147 / 4096 个朝内，其中非特征区域 25 / 1763 个。全检查集平滑损失约 0.09069。不同输入、采样比例或层厚配置不可套用这一参考值。
- 朝内点数与网格反转单元数含义不同。最终仍要对照生成的 `mesh_quality_summary.json`、`inverted_cells.npy`、第 16 至 25 层截面与后缘偏转。V1 全网格反转 577,343 / 5,324,800 个，第 25 层反转 78,219 / 212,992 个。

## V1、V2 共用的边界监督

- HashGrid 输出在训练和生成中统一归一化。平滑损失取单位方向和其六个轴向邻点均值之间的分量均方差。系数 0.05 与旧版带步长分母的拉普拉斯损失数值不可直接比较。
- 外边界和内边界余弦损失权重从 0.001、1 调为 1、0.1。原版固定采样 500 个外表面点。新版按单层 WEDGE 配对检查内外顶点一一对应，直接监督侧棱方向。内壁每步均匀抽取至多一万个顶点，V1 的域内点从若干层的法向偏移点中按特征加权抽取，最多一万个，每步最多使用 4096 个。
- 训练外端点和逐层推进顶点都使用起始壁面顶点的法向。距离单独计算到最近壁面三角形的距离。混合向量为 `0.1 * n_source + (1 - exp(-45 * d)) * unit_net`，推进前归一化。首层 d 为零，方向沿起始法向。每个壁面顶点只有一个推进方向，未实现同一顶点扇形分叉。
- 设 N 为配对后不重复的外顶点数。每步样本数为 `min(N, 16384, max(1024, ceil(N / 8)))`。能全取时使用全部顶点，否则至多 25% 名额额外抽取特征顶点，其余按随机排列依次取完所有顶点，尾批从排列开头补足。特征点允许同时出现在两组。特征判据为侧棱与壁面法向夹角超过 15°，或邻接顶点间的壁面法向或侧棱方向夹角超过 15°。特征区域也可能包括后缘以外的位置。

| 算例 | 外顶点数 | 每步样本数 | 其中额外特征样本 | 全覆盖所需步数 |
| --- | ---: | ---: | ---: | ---: |
| rabbit | 568 | 568 | 0 | 1 |
| pl002 | 42,619 | 5,328 | 1,332 | 11 |
| pl001 | 59,831 | 7,479 | 1,869 | 11 |
| f6、f6_fixed、f6_oldmethod | 106,498 | 13,313 | 3,328 | 11 |

## 如何看后缘偏转

训练日志记录全部外顶点和特征点的夹角中位数、P95。它们是训练输入上的拟合误差。打开 `hash/boundary_conditions_3d.vtk`，选取 `region=1` 的外表面，用 `outer_error_deg` 看局部误差，用 `min_error_deg` 看混合公式本身导致的误差下界。当 `f_over_hybrid` 小于 1 时，最大偏转角是该比值的反正弦。几何文件保留原始顶点编号和侧棱方向。

生成后查看 `layer_direction.csv` 中各层的网络相对强度和相对引导侧棱的夹角。中间层没有逐层真值，这些夹角仅用来观察偏转趋势。结合后缘截面、`mesh_quality_summary.json` 和反转标记对比，不能仅依据总损失判断改进。

## 复查 F6 后缘截面

优化版训练完成后，可先独立追踪 `f6_fixed` 的 17 个壁面顶点。无需完整生成网格。脚本读取该次配置快照，使用相同的方向、层厚和增长率，按默认设置不做缩步或平滑。

```bash
python probe_directions.py --output runs/f6_fixed_opt_v2
```

`probe_directions.csv` 记录输入外端误差、每步与输入侧棱和壁面法向的夹角、累计位移与侧棱的夹角。重跑会更新该文件。其他输入请用 `--ids` 后跟空格分隔的原始 VTK 壁面点编号，从 0 开始。只追踪点，无法据此判断单元是否反转。默认 25 层累计步长约为 0.01064，这个截面的引导侧棱长度约为 0.0206，两者均为归一化长度。

## 运行和输出

`--stage check` 只确认文件齐全。默认使用 HashGrid，可以用 `--model mlp` 切换。`--device auto` 自动选 GPU 或 CPU，`--device cpu` 可强制用 CPU。`--device cuda` 在 PyTorch 无法访问 GPU 时会报错。入口保留服务器设置的 `CUDA_VISIBLE_DEVICES`。

默认在与 `server_run_package/` 同级的 `runs/` 下建立独立目录。例如 `--output runs/f6_trial` 会写入同级 `runs/` 下的 `f6_trial/`。`--output` 的相对路径始终以运行包的上一级目录为准。也可以指定包外的绝对路径。

训练阶段保存并使用 `config_snapshot.py`，同时写入 `train.log`、逐迭代的 `hash/loss_log.csv`、模型权重和归一化几何。MLP 的训练产物写入 `old/`。损失 CSV 每 100 次迭代落盘，训练正常结束时也会保存末尾不足 100 次的记录。`run.json` 在训练产物齐全后记录算例和模型类型。

生成阶段使用该次训练的配置快照与权重，写入 `generate.log`、网格 VTK、逐单元质量数组和 `mesh_quality_summary.json`。质量汇总包含棱柱总数、翻转数，以及各数值指标的最小值、均值、最大值和非有限值计数。

出图脚本 `drawloss.py` 和 `drawhistograms.py` 在生成结束后自动运行，直接使用本次运行保存的 CSV 和 NPY。基础出图会写入 `loss_convergence.pdf`、`mesh_quality_histogram.html`、`mesh_quality_stats.csv` 和 `plot.log`，质量 HTML 使用预先分箱后的计数。扩展质量数组齐全时还会写入 `mesh_quality_extended.html` 和 `mesh_quality_extended_stats.csv`。

对已有结果单独重新出图时，运行 `python run_case.py --case f6 --stage plot --output runs/f6_trial`。此阶段需要运行包内的 `run_case.py`、`drawloss.py`、`drawhistograms.py` 和对应版本的 `prism_quality.py`，以及结果目录中的 `run.json`、`hash/loss_log.csv`、`ortho_qualities.npy` 和 `skewnesses.npy`。绘图依赖可用 `python -m pip install numpy pandas matplotlib plotly` 安装。若原运行使用 MLP，重画时传入 `--model mlp`，损失文件路径为 `old/loss_log.csv`。

新生成结果逐单元保存正交质量、等角歪斜率、带符号缩放雅可比、最小面角、九棱最长/最短比、底面最长边/平均法向厚度比，以及反转标记。对应文件分别为 `ortho_qualities.npy`、`skewnesses.npy`、`scaled_jacobians.npy`、`minimum_angles_deg.npy`、`edge_aspect_ratios.npy`、`boundary_layer_aspect_ratios.npy` 和 `inverted_cells.npy`。缩放雅可比在六个顶点和中心采样，等边直棱柱为 1；负值标记反转，零值属于退化。高边界层纵横比本身不表示反转。

以下示例把训练和生成拆开，便于使用已在服务器完成的训练结果。

```bash
python run_case.py --case f6 --device cuda --stage train --output runs/f6_trial
python run_case.py --case f6 --device cuda --stage generate --output runs/f6_trial
```
