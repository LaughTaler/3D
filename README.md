# 边界层网格项目迁移包

整理日期：2026-11-30。本包用于跨电脑迁移现有代码、投稿三个模型及实验记录。原算法和原数据保留原内容，新增恢复、检查和隔离运行入口。独立二维代码按用户决定跳过，仅保留现有二维几何。

## 先恢复再运行

代码在 GitHub 仓库中；大文件 ZIP 上传到同一仓库的 Releases。`git clone` 不会自动下载 Release 附件。将所有需要的 ZIP 下载到本目录旁的 `release_assets`，目录如下：

`repository` 是本地整理包的目录名；上传它的内容后，GitHub 网页根目录应直接有 `tools/` 和 `manifests/`。clone 后的目录可以叫 `3DCode`，下文在 `repository` 中执行的命令，都应改为在实际代码仓库根目录执行。`python tools/restore_assets.py` 是运行命令，没有名为“python tools”的文件夹。只下载 Release 数据 ZIP 不包含代码工具和清单。

```text
migration/
  repository/           ← 此目录作为 Git 仓库
    README.md
    tools/
    manifests/
    hash/Ablation_new/newinput/  ← 配置、Excel、小型日志已在仓库
  release_assets/        ← 从 Release 下载的原名 ZIP
```

在 `repository` 中执行，恢复工具只使用 Python 标准库，无需先安装训练环境：

```powershell
python tools/restore_assets.py --list
python tools/restore_assets.py --assets ../release_assets
python tools/restore_assets.py --verify
```

默认只恢复 `core`，包含三个模型表面和单层输入、主实验全部网络权重、归一化几何、结果网格、质量数组与普通日志。需完整带走本次所选的全部资料时：

```powershell
python tools/restore_assets.py --all --assets ../release_assets
python tools/restore_assets.py --all --verify
```

ZIP 使用 SHA256 去重和分块存放，**不要只手工解压 ZIP 后直接运行算法**，应由上述脚本按清单还原原路径。重复文件恢复后各自存在，内容保持一致。工具先校验 ZIP，再恢复文件；已有同内容文件跳过，已有不同内容文件拒绝覆盖。重复执行可继续完成恢复。

恢复后的占用按原文件大小计算，压缩包也要占空间；精确大小见迁移统计中的 `restored_bytes`。恢复工具会预检查目标盘剩余空间，空间不足时可先只恢复 `core`。

## 哪些包需要下载

| 组名和 ZIP 前缀 | 内容 | 使用场景 |
| --- | --- | --- |
| `core` | 三个模型、全部主实验结构/方向损失/平滑损失/兔子层数对照，权重、数组和结果；当前源代码及参考快照 | 最小迁移，默认恢复 |
| `optional_current` | 当前根目录与 7 月后续实验、纯法向结果、ALM 输出及旧前处理示例输入 | 继续最近的探索 |
| `optional_exploratory` | 同一轮 `newinput/pl002`、`inner` 调参与相应输入 | 保留调参记录 |
| `optional_visualizations` | `newinput` 原有交互 HTML 与 `photo` 图形 | 需要原图或原交互页面 |
| `optional_paper` | 投稿 PDF、审稿上下文之外的论文图片/可编辑稿件候选 | 修改论文 |
| `optional_alm` | TiGER 的 Release DLL、编译头文件和库、桥接 DLL | 在 Windows x64 使用 ALM 扩展 |

可指定多个组，例如 `python tools/restore_assets.py --groups core,optional_paper`。如果所选文件与其他组共享内容，`--list` 会列出实际需要的其他前缀 ZIP，以该列表为准。各组文件数和精确大小见 [迁移统计](manifests/bundle_summary.json)。

小型 Excel、配置、日志及源文件直接保存在仓库中，包含可选组的小文件；分组主要控制大文件恢复。

## 三个模型和最终数据

| 论文编号 | 模型 | 原始三角表面 | 实际单层训练输入 |
| --- | --- | --- | --- |
| model1 | pl001 | `finalvtk/Plane001_update_cf_rmbox.pls.vtk` | `pl001_xit.vtk` |
| model2 | pl002 | `finalvtk/plane002_cf_rmbox.pls.vtk` | `e24.vtk` |
| model3 | rabbit | `bunny.o.vtk` | `latest_r.vtk` |

pl001/pl002 单层内壁坐标与对应表面实测匹配。rabbit 使用面的原始坐标乘 30 与单层内壁匹配，连接关系相同；原文件含未使用顶点。

最终汇总表是 [data.xlsx](hash/Ablation_new/newinput/data.xlsx)，更新前备份也保留。主结果在 `hash/Ablation_new/newinput/{structure,angleloss,smoothloss}`；同轮调参、原图和 HTML 也全部分组保留，Excel 临时锁文件除外。

`ortho_qualities.npy`、`skewnesses.npy` 是逐棱柱质量数据；`.vtk` 是生成结果；`.pth`、`.npz`、同目录 `config.py` 应配套使用。更详细的论文表格对应关系和已确认错误见 [已有数据核查](IJNMF_数据定位与零新增实验修稿核查.md) 与 [本次迁移审计](docs/MIGRATION_AUDIT.md)。

更新后的生成脚本另外保存五个逐单元数组：`scaled_jacobians.npy`（六个顶点和中心采样的最小带符号缩放雅可比，等边直棱柱为 1，负值表示局部反转）、`minimum_angles_deg.npy`（五个面的最小内角，单位度）、`edge_aspect_ratios.npy`（九条棱的最长/最短边长，即长宽比）、`boundary_layer_aspect_ratios.npy`（底面最长边/三条生长棱的平均法向厚度，即边界层纵横比）和 `inverted_cells.npy`（有负雅可比的单元布尔标记）。厚度或棱长为零时比例记为无穷大；零雅可比属于退化，反转计数只包含负值。所有数组与 VTK 棱柱单元顺序一致。边界层单元的高纵横比是预期特性，不能单凭该比值判定无效。

在结果目录执行 `python /路径/到/drawhistograms.py`（需安装可选依赖 Plotly），除了原有两指标 CSV/HTML，还会在五个新数组齐全时输出 `mesh_quality_extended_stats.csv` 和 `mesh_quality_extended.html`。旧实验只有两项数组时仍可绘制原图；可用 `python /路径/到/backfill_prism_quality.py /路径/到/pinn_prism_mesh_3d.vtk --output-dir /路径/到/结果目录` 从既有 VTK 回算新指标，无需重新训练或生成。回算前会核对已有质量数组与 VTK 单元数。

## 代码和环境

核心训练/生成代码为根目录 `config.py`、`utils.py`、`train_model_3d.py`、`generate_mesh_3d.py`。HashGrid/MLP 共用代码。单层预处理保存了 `vtk/preprocess.py`、`finalvtk/preprocess_normalized.py`、`finalvtk/meshlib_offset_projection_wedge.py` 及上级目录另一个 MeshLib 版本。纯法向多层对照与 ALM 扩展也保留。

原文件中存在本机绝对路径；使用下面的包装入口可明确指定输入并隔离输出。原有绘图脚本的底部路径仍需按目标实验目录调整。

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
# 如需 MeshLib、作图或额外碰撞后端，再选择安装 requirements-optional.txt 中的包。
```

这两份依赖清单根据导入语句整理，**不是原实验的精确版本锁**。导出解释器未安装 torch 等训练依赖，不能视作原训练环境；其盘点保存在 `manifests/export_environment.json`。目标 GPU 的 torch/CUDA 构建需匹配目标机器；CPU 可用于检查和小规模运行。

仅检查文件，不启动训练，也不需要 torch：

```powershell
python tools/run_case.py --case pl002 --variant hashgrid
python tools/run_case.py --case rabbit --variant mlp
```

使用保存的配置、权重和几何进行新生成，结果写到全新 `runs` 子目录：

```powershell
python tools/run_case.py --case pl002 --variant hashgrid --action generate --device cpu
# 新训练会采用存档配置中的参数，可能耗时很长；不会覆盖归档。
python tools/run_case.py --case pl002 --variant hashgrid --action train --device cuda
```

单层前处理示例，厚度是归一化坐标单位，参数是此次新运行的选择：

```powershell
python tools/preprocess_layer.py --method normalized --input finalvtk/Plane001_update_cf_rmbox.pls.vtk --output-dir runs/preprocess_pl001 --thickness 0.003
```

`--method normal` 或 `meshlib` 的厚度使用原输入单位。MeshLib 入口保留该算法的碰撞收缩等默认项，仅重定位路径及指定厚度。不能由这些示例反推投稿当时的预处理参数。

## GitHub 上传与另一台电脑下载

1. 仅将 `repository` 作为新的 Git 仓库，不沿用父目录旧仓库及其 `.gitignore`。本包自己的 `.gitignore` 保留小型数据表，并阻止恢复后的大文件被误提交；`.gitattributes` 禁止自动换行转换，以保持原文件校验值。
2. 上传代码仓库后创建一个 Release，例如标签 `migration-20261130`，将所需 ZIP 附件原名上传。完整迁移请上传 `release_assets` 中所有 ZIP。每包小于 90 MiB，失败时只需重传该包。
3. 另一台电脑 clone 仓库，再从 Releases 下载 ZIP，放到上文目录结构中，用恢复脚本恢复。网页提供的仓库 Source code ZIP 不包含单独上传的 Release 附件。
4. 如安装了 GitHub CLI，可在 clone 后运行 `gh release download migration-20261130 -R OWNER/REPO -p '*.zip' -D ../release_assets`，然后执行恢复命令。

首次上传代码可在 `repository` 中使用以下命令，将地址替换为自己先建好的空仓库；也可用 GitHub Desktop 添加该目录：

```powershell
git init
git add .
git commit -m "Archive boundary layer project for migration"
git branch -M main
git remote add origin https://github.com/OWNER/REPO.git
git push -u origin main
```

GitHub 普通 Git 单文件超过 100 MiB 会被阻止，超过 50 MiB 会警告；网页仓库上传单文件限 25 MiB、每批最多 100 个文件；单次 Git push 限 2 GiB。ZIP 并不豁免这些限制。本包采用代码进 Git、ZIP 作 Release 附件：Release 每个附件须小于 2 GiB。

上述限制按 2026-11-30 查阅的官方文档：[大文件限制](https://docs.github.com/en/repositories/working-with-files/managing-large-files/about-large-files-on-github)、[网页上传](https://docs.github.com/en/repositories/working-with-files/managing-files/adding-a-file-to-a-repository)、[仓库限制](https://docs.github.com/en/repositories/creating-and-managing-repositories/repository-limits)、[Releases](https://docs.github.com/en/repositories/releasing-projects-on-github/about-releases)。

地理距离本身不会造成大小限制；两端连接 GitHub 的稳定性影响传输。校验清单可以发现遗漏或损坏，不需要依赖两台电脑直接联网。训练环境依赖包仍需在目标电脑安装，本包不是完全离线环境镜像。

## 验收范围与限制

`python tools/verify_bundle.py --assets ../release_assets` 在不解压全部数据的情况下，验证所有内联文件、ZIP、分块重组后的原始数据及 Python 语法。实际导出验收结果见 `manifests/validation.json`。

当前源码和 `snapshots/git_HEAD` 都不是已证明的投稿冻结版本，归档配置与训练日志也有历史差异。迁移保全现有记录，不能承诺逐数值复现论文。当前工作区没有定位到 Fluent 求解文件及气动力原始曲线；论文源目录也只是候选。相关缺口、统计矛盾及排除范围见迁移审计。
