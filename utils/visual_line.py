#!/usr/bin/env python3
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path

def draw_score_line_chart():
    # 提取你提供的数据
    # K = [2, 6, 9, 13, 16, 20, 23, 27, 31, 34, 38, 41, 45, 49, 52, 56, 59, 63, 66, 70]
    # scores = [
    #     1.981427164897, 5.620824790624, 5.878921703897, 6.054113063781,
    #     6.000653236368, 5.979419034887, 5.883792880386, 5.804691995445,
    #     5.736830805314, 5.657410183800, 5.580336582877, 5.585201272666,
    #     5.537537342487, 5.350183098562, 5.342032472779, 5.298874391214,
    #     5.231744096176, 5.173235679299, 5.196503708067, 5.059083032932
    # ]

    K = [2, 7, 12, 17, 23, 28, 33, 38, 43, 48, 54, 59, 64, 69, 74, 79, 85, 90, 95, 100]
    scores = [
        0.851598884411, 4.684081947329, 5.227300615772, 5.364367803320,
        5.320104612873, 5.176758786114, 5.117614622446, 5.067924979080,
        5.060677498872, 4.904800215523, 4.864276986227, 4.804809433545,
        4.746907730956, 4.715194536157, 4.648432122835, 4.620345778915,
        4.560983090045, 4.509421676886, 4.465691449428, 4.425219618621
    ]

    # K = [2, 7, 13, 18, 23, 28, 34, 39, 44, 49, 55, 60, 65, 70, 76, 81, 86, 91, 97, 102]
    # scores = [
    #     1.668114019737, 6.011892919938, 6.296238492107, 6.313032696099,
    #     6.283891942420, 6.235044829285, 6.203921623938, 6.140459318095,
    #     6.007549964217, 5.965186994284, 5.837722547437, 5.765154829913,
    #     5.737474953109, 5.665206085415, 5.593252744288, 5.549931300078,
    #     5.504738209535, 5.453030766533, 5.433059513366, 5.377365540940
    # ]

    # 沿用顶会配色方案
    main_color = "#0284C7"
    fill_color = "#E0F2FE"

    # 找到最大值对应的 K
    max_score = max(scores)
    max_k = K[scores.index(max_score)]

    # 创建画布 (采用常用的宽屏比例)
    fig, ax = plt.subplots(figsize=(10, 4), constrained_layout=True)

    # 在最大值处绘制较细的红色虚线
    ax.axvline(x=max_k, color='red', linestyle='--', linewidth=1.2, zorder=2)

    # 绘制折线与数据点
    ax.plot(
        K, scores,
        color=main_color,
        linewidth=2.5,
        marker="o",
        markersize=6,
        markerfacecolor=fill_color,
        markeredgewidth=1.5,
        zorder=3
    )

    # 设置字体大小
    title_size = 18
    axis_label_size = 15
    tick_label_size = 12

    # 设置标题和标签
    # ax.set_title("Score Evaluation across Different K Values", fontsize=title_size, pad=15)
    ax.set_xlabel("K", fontsize=axis_label_size)
    ax.set_ylabel(r"$(1 - \mathcal{J}) \log \mathcal{R}$", fontsize=axis_label_size)

    # 设置X轴和Y轴刻度细节
    ax.set_xticks(K)  # 让X轴精确显示我们给定的K值
    ax.set_xticklabels(K, fontsize=tick_label_size, rotation=0) 
    ax.tick_params(axis="y", labelsize=tick_label_size)

    # 打开背景网格线 (仅线条下方)
    ax.grid(axis="both", linestyle="--", alpha=0.35, zorder=1)
    ax.set_axisbelow(True)

    # 调整坐标轴范围让图表更舒展
    ax.set_xlim(min(K) - 2, max(K) + 2)
    ax.set_ylim(min(scores) * 0.8, max(scores) * 1.05) # 底部留出 20% 余量，顶部留出 5% 余量

    # 导出高清图表 (恢复你的原路径)
    output_png = Path("/mnt/project_eai/wct/RoboDataSelection/outputs/visual_k/score_vs_k.png")
    output_png.parent.mkdir(parents=True, exist_ok=True)
    output_pdf = Path("/mnt/project_eai/wct/RoboDataSelection/outputs/visual_k/score_vs_k.pdf")

    fig.savefig(output_png, dpi=300, bbox_inches="tight")
    fig.savefig(output_pdf, bbox_inches="tight")
    plt.close(fig)
    
    print(f"✅ 图表已生成！")
    print(f"PNG 保存路径: {output_png.resolve()}")
    print(f"PDF 保存路径: {output_pdf.resolve()}")

if __name__ == "__main__":
    draw_score_line_chart()