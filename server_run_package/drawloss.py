import argparse
from pathlib import Path

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker

def plot_loss_convergence_clean(
    csv_path, 
    epoch_col, 
    loss_columns_dict, 
    output_path="loss_convergence_clean.pdf", 
    title="Training Convergence",
    use_log_scale=True,
    spike_threshold=None,  # [新增] 超过此值的 Loss 将被视为极端值剔除
    y_max_limit=None       # [新增] 强制设置 Y 轴的最高显示上限
):
    print(f"正在读取数据: {csv_path} ...")
    try:
        df = pd.read_csv(csv_path)
    except Exception as e:
        print(f"读取 CSV 失败: {e}")
        return

    plt.rcParams.update({
        'font.family': 'serif',
        'font.sans-serif': ['Times New Roman'],
        'axes.labelsize': 14,
        'axes.titlesize': 16,
        'legend.fontsize': 12,
        'xtick.labelsize': 12,
        'ytick.labelsize': 12,
        'figure.figsize': (8, 6),
        'figure.dpi': 300
    })

    fig, ax = plt.subplots()
    colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd']
    line_styles = ['-', '--', '-.', ':']

    max_epoch = df[epoch_col].max()
    log_epsilon = 1e-12

    for i, (col_name, display_label) in enumerate(loss_columns_dict.items()):
        color = colors[i % len(colors)]
        linestyle = line_styles[i % len(line_styles)]
        
        # ==========================================
        # [新增] 极端值处理逻辑
        # ==========================================
        original_data = df[col_name].copy()
        plot_data = original_data.copy()
        
        if spike_threshold is not None:
            # 将大于阈值的极端值替换为 NaN
            # 在 Matplotlib 中，NaN 不会被绘制，曲线会在这里断开
            # 如果你想让曲线连上，可以加上 .interpolate() 
            plot_data = plot_data.where(plot_data <= spike_threshold, np.nan)
            
            # 可选：线性插值填补那个被挖掉的洞，让曲线保持连续
            plot_data = plot_data.interpolate(method='linear')

        if use_log_scale:
            # Old plotting behavior for rollback:
            # plot_data = plot_data
            # Keep the original CSV unchanged. This only prevents log-scale
            # plots from dropping zero/negative values caused by round-off.
            plot_data = plot_data.mask(plot_data <= 0, log_epsilon)
        
        # 寻找最后一个非 NaN 的有效值进行标注
        valid_data = plot_data.dropna()
        if len(valid_data) == 0:
            continue
            
        last_idx = valid_data.index[-1]
        last_x = df[epoch_col].iloc[last_idx]
        last_y = valid_data.iloc[-1]
        original_last_y = original_data.iloc[last_idx]

        # 绘制主曲线
        ax.plot(
            df[epoch_col], 
            plot_data,
            label=display_label, 
            color=color, 
            linestyle=linestyle, 
            linewidth=2.0,
            alpha=0.85
        )

        # 标注收敛点
        ax.scatter(last_x, last_y, color=color, s=40, zorder=5)
        # Old label behavior for rollback:
        # text_label = f"{last_y:.4g}"
        if original_last_y <= 0:
            text_label = f"~0 ({original_last_y:.1e})"
        else:
            text_label = f"{original_last_y:.4g}"
        ax.annotate(
            text_label, 
            xy=(last_x, last_y),           
            xytext=(8, 0),                 
            textcoords="offset points",    
            va='center',                   
            ha='left',                     
            color=color,                   
            fontsize=11,
            fontweight='bold',             
            zorder=6
        )

    ax.set_xlabel('Epochs')
    ax.set_ylabel('Loss Value')
    ax.set_title(title)

    ax.set_xlim(left=0, right=max_epoch * 1.15)

    # ==========================================
    # [新增] Y 轴上限强制截断
    # ==========================================
    if y_max_limit is not None:
        # bottom=None 意味着下限依然由 matplotlib 自动根据数据推断
        ax.set_ylim(bottom=None, top=y_max_limit)

    if use_log_scale:
        ax.set_yscale('log')
        ax.yaxis.set_major_formatter(ticker.LogFormatterSciNotation())

    ax.grid(True, which="both", ls="--", linewidth=0.5, alpha=0.5)
    ax.legend(loc='upper right', frameon=True, shadow=False, edgecolor='black')

    plt.tight_layout()
    plt.savefig(output_path, bbox_inches='tight')
    plt.close()
    
    print(f"✅ 绘图完成！图表已保存至: {output_path}")
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Plot training losses from a run CSV.")
    parser.add_argument("csv_path", type=Path)
    parser.add_argument("--output", type=Path, default=Path("loss_convergence.pdf"))
    args = parser.parse_args()
    columns = pd.read_csv(args.csv_path, nrows=0).columns
    labels = {
        "Total_Loss": "Total Loss",
        "BC_Outer_Loss": "Outer Boundary Loss",
        "BC_Inner_Loss": "Inner Boundary Loss",
        "Smooth_Loss": "Smooth Loss",
        "Domain_Dir_Loss": "Interior Direction Loss",
        "Fan_Loss": "Fan Distribution Loss",
        "Progress_Loss": "Fan Progress Loss",
    }
    selected = {name: label for name, label in labels.items() if name in columns}
    if "Epoch" not in columns or "Total_Loss" not in selected:
        parser.error("The CSV must contain Epoch and Total_Loss columns.")
    plot_loss_convergence_clean(args.csv_path, "Epoch", selected,
                                output_path=args.output)
