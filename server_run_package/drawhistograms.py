# plot_plotly.py
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import csv
from pathlib import Path

from prism_quality import METRIC_FILES

def save_and_print_quality_distribution(ortho_qualities, skewnesses, csv_filename="mesh_quality_stats.csv"):
    """
    按 0.1 为区间统计正交质量和歪斜率的分布情况（数量与百分比），
    并在控制台打印的同时保存至 CSV 文件中。
    """
    print(f"\n--- 网格质量数据分布统计 (区间步长: 0.1) ---")
    
    # 获取总单元数，用于计算百分比
    total_oq = len(ortho_qualities)
    total_sk = len(skewnesses)
    if total_oq != total_sk:
        raise ValueError("正交质量和歪斜率数组的单元数不一致。")
    
    # 定义区间边界：[0.0, 0.1, 0.2, ..., 1.0]
    bins = np.arange(0.0, 1.1, 0.1)
    
    # 使用 numpy.histogram 进行快速区间统计
    oq_counts, _ = np.histogram(ortho_qualities, bins=bins)
    sk_counts, _ = np.histogram(skewnesses, bins=bins)
    
    # 打开 CSV 文件准备写入
    with open(csv_filename, mode='w', newline='', encoding='utf-8') as csv_file:
        writer = csv.writer(csv_file)
        
        # 写入 CSV 表头
        writer.writerow(["Range", "Ortho_Quality_Count", "Ortho_Quality_Percent", "Skewness_Count", "Skewness_Percent"])
        
        # 打印控制台表头
        print(f"{'区间 (Range)':<15} | {'正交质量 (Ortho Quality)':<28} | {'歪斜率 (Skewness)':<28}")
        print("-" * 78)
        
        # 遍历并计算每个区间的数据量与百分比
        for i in range(len(oq_counts)):
            # 格式化区间字符串
            if i == len(oq_counts) - 1:
                range_str = f"[{bins[i]:.1f}, {bins[i+1]:.1f}]"
            else:
                range_str = f"[{bins[i]:.1f}, {bins[i+1]:.1f})"
            
            # 提取当前区间的数量
            count_oq = oq_counts[i]
            count_sk = sk_counts[i]
            
            # 计算百分比 (避免除以 0 的情况)
            pct_oq = (count_oq / total_oq) * 100 if total_oq > 0 else 0.0
            pct_sk = (count_sk / total_sk) * 100 if total_sk > 0 else 0.0
            
            # 将数据写入 CSV
            writer.writerow([
                range_str, 
                count_oq, 
                f"{pct_oq:.2f}%", 
                count_sk, 
                f"{pct_sk:.2f}%"
            ])
            
            # 在控制台打印格式化输出
            oq_display = f"{count_oq} ({pct_oq:>5.2f}%)"
            sk_display = f"{count_sk} ({pct_sk:>5.2f}%)"
            print(f"{range_str:<15} | {oq_display:<28} | {sk_display:<28}")
            
        print("-" * 78)
        print(f"✅ 统计数据已成功保存至: {csv_filename}\n")
def plot_quality_with_plotly(ortho_qualities, skewnesses, save_path="mesh_quality.html"):
    print(f"--- 正在使用 Plotly 生成网格质量分布直方图 ---")
    
    # 创建 1行2列 的子图
    fig = make_subplots(
        rows=1, cols=2, 
        subplot_titles=(
            "Orthogonal Quality Distribution<br>(Higher is better, Ideal = 1.0)", 
            "Equiangle Skewness Distribution<br>(Lower is better, Ideal = 0.0)"
        )
    )
    
    # ---------- 图1：正交质量 ----------
    bin_edges = np.linspace(0, 1, 51)
    bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2
    fig.add_trace(
        go.Bar(x=bin_centers, y=np.histogram(ortho_qualities, bins=bin_edges)[0],
               marker_color='skyblue', name='Ortho Quality', opacity=0.75),
        row=1, col=1
    )
    # 添加平均值辅助线
    mean_oq = np.mean(ortho_qualities)
    fig.add_vline(x=mean_oq, line_dash="dash", line_color="red", line_width=2, row=1, col=1)
    fig.add_annotation(x=mean_oq, y=0.95, yref="paper", text=f"Mean: {mean_oq:.3f}", showarrow=False, font=dict(color="red"), row=1, col=1)

    # ---------- 图2：歪斜率 ----------
    fig.add_trace(
        go.Bar(x=bin_centers, y=np.histogram(skewnesses, bins=bin_edges)[0],
               marker_color='lightcoral', name='Skewness', opacity=0.75),
        row=1, col=2
    )
    # 添加平均值辅助线
    mean_sk = np.mean(skewnesses)
    fig.add_vline(x=mean_sk, line_dash="dash", line_color="darkred", line_width=2, row=1, col=2)
    fig.add_annotation(x=mean_sk, y=0.95, yref="paper", text=f"Mean: {mean_sk:.3f}", showarrow=False, font=dict(color="darkred"), row=1, col=2)

    # ---------- 更新布局 ----------
    fig.update_layout(
        title_text="Mesh Quality Distribution",
        showlegend=False,
        bargap=0.05, # 柱子之间的间距
        width=1200,  # 图像宽度
        height=600   # 图像高度
    )
    
    # 设置坐标轴范围
    fig.update_xaxes(title_text="Orthogonal Quality", range=[-0.05, 1.05], row=1, col=1)
    fig.update_yaxes(title_text="Number of Elements", row=1, col=1)
    fig.update_xaxes(title_text="Equiangle Skewness", range=[-0.05, 1.05], row=1, col=2)
    fig.update_yaxes(title_text="Number of Elements", row=1, col=2)

    # 导出为 HTML
    fig.write_html(save_path)
    print(f"  - 成功！请使用网页浏览器（Chrome/Edge等）双击打开: {save_path}")


def save_extended_quality_summary(metrics, filename="mesh_quality_extended_stats.csv"):
    """One row per metric; all counts refer to the same set of prism cells."""
    cell_count = len(metrics["orthogonal_quality"])
    if any(len(values) != cell_count for values in metrics.values()):
        raise ValueError("质量数组的单元数不一致，无法汇总。")
    with open(filename, "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["Metric", "Cell_Count", "Finite_Count", "Min", "Max", "Mean", "Median", "Nonfinite_Count", "Inverted_Count"])
        for name, values in metrics.items():
            values = np.asarray(values)
            if name == "inverted":
                writer.writerow([name, cell_count, cell_count,
                                 int(np.min(values)) if cell_count else "",
                                 int(np.max(values)) if cell_count else "",
                                 float(np.mean(values)) if cell_count else "", "",
                                 0, int(np.count_nonzero(values))])
                print(f"反转单元: {np.count_nonzero(values)} / {cell_count}")
                continue
            finite = values[np.isfinite(values)]
            writer.writerow([name, cell_count, len(finite),
                             float(np.min(finite)) if len(finite) else "",
                             float(np.max(finite)) if len(finite) else "",
                             float(np.mean(finite)) if len(finite) else "",
                             float(np.median(finite)) if len(finite) else "",
                             cell_count - len(finite), ""])


def plot_extended_quality(metrics, save_path="mesh_quality_extended.html"):
    """Plot all old and new metrics; ratios use a logarithmic x-axis."""
    names = ["orthogonal_quality", "skewness", "scaled_jacobian",
             "minimum_angle_deg", "edge_aspect_ratio",
             "boundary_layer_aspect_ratio", "inverted"]
    titles = ["Orthogonal Quality (higher is better)",
              "Equiangle Skewness (lower is better)",
              "Signed Scaled Jacobian (higher is better)",
              "Minimum Face Angle (degrees)",
              "Edge Aspect Ratio (longest / shortest)",
              "Boundary Layer Aspect Ratio (in-plane / thickness)",
              "Inverted Cells (negative sampled Jacobian)"]
    fig = make_subplots(rows=4, cols=2, subplot_titles=titles)
    for index, name in enumerate(names):
        row, col = divmod(index, 2)
        row += 1
        col += 1
        values = np.asarray(metrics[name])
        if name == "inverted":
            counts = [int(np.count_nonzero(~values)), int(np.count_nonzero(values))]
            fig.add_trace(go.Bar(x=["Non-inverted (incl. degenerate)", "Inverted"], y=counts,
                                 marker_color=["seagreen", "firebrick"]), row=row, col=col)
        else:
            finite = values[np.isfinite(values)]
            if name.endswith("aspect_ratio"):
                finite = finite[finite > 0]
                finite = np.log10(finite)
                fig.update_xaxes(title_text="log10(ratio)", row=row, col=col)
            if len(finite):
                counts, edges = np.histogram(finite, bins=50)
                centers = (edges[:-1] + edges[1:]) / 2
                fig.add_trace(go.Bar(x=centers, y=counts, name=name), row=row, col=col)
        fig.update_yaxes(title_text="Number of cells", row=row, col=col)
    fig.update_layout(title_text="Prism Mesh Quality", showlegend=False,
                      height=1500, width=1250, bargap=0.05)
    fig.write_html(save_path)
    print(f"扩展质量图已保存至: {save_path}")

if __name__ == "__main__":
    try:
        print("正在加载 .npy 数据文件...")
        oq_data = np.load("ortho_qualities.npy")
        sk_data = np.load("skewnesses.npy")

        save_and_print_quality_distribution(oq_data, sk_data, "mesh_quality_stats.csv")
        
        plot_quality_with_plotly(oq_data, sk_data, "mesh_quality_histogram.html")
        if all(Path(filename).exists() for filename in METRIC_FILES.values()):
            metrics = {"orthogonal_quality": oq_data, "skewness": sk_data}
            metrics.update({name: np.load(filename) for name, filename in METRIC_FILES.items()})
            save_extended_quality_summary(metrics)
            plot_extended_quality(metrics)
        else:
            print("未找到完整的扩展质量数组；仅绘制已有指标。请用更新后的生成脚本重新生成网格。")
    except FileNotFoundError:
        print("未找到数据文件！请确保你已经运行了网格生成脚本并保存了 ortho_qualities.npy 和 skewnesses.npy。")

# # 加载数据
# data = np.load("E:/ProjectCode/codePY/mesh_model_train/3d/hash/Ablation/smoothstep/missile/w3/ortho_qualities.npy")

# # 查看基本统计信息
# print(f"数据形状: {data.shape}")
# print(f"数据类型: {data.dtype}")
# print(f"最小值: {np.min(data)}")
# print(f"最大值: {np.max(data)}")
# print(f"平均值: {np.mean(data)}")
# print(f"标准差: {np.std(data)}")
# print(f"中位数: {np.median(data)}")
