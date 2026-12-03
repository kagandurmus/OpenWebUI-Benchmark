import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch

# Clean publication-style defaults
plt.rcParams['font.sans-serif'] = 'DejaVu Sans'
plt.rcParams['axes.edgecolor'] = '#333333'
plt.rcParams['axes.linewidth'] = 0.8

models = [
    'gpt-oss-120b',
    'granite-4.2-8b',
    'gemma-4-26B-A4B-it',
    'Muse-Glimmer-30B',
    'Qwen3.8-27B',
    'Nvidia-Nemotron-3-Super-120B'
]

colors = [
    '#66b298',  # Teal
    '#e5906e',  # Coral
    '#8ea0c1',  # Slate Blue
    '#e78ac3',  # Orchid Pink
    '#8b54d8',  # Purple
    '#a6d854',  # Lime Green
]

metrics = [
    {
        'title': '(a) Highest Accuracy',
        'ylabel': 'Accuracy (%)',
        'values': [91.70, 83.30, 91.70, 88.90, 97.20, 88.90],
        'ylim': (0, 112)
    },
    {
        'title': '(b) Lowest Accuracy',
        'ylabel': 'Accuracy (%)',
        'values': [83.30, 80.60, 91.70, 86.10, 94.40, 83.30],
        'ylim': (0, 112)
    },
    {
        'title': '(c) Median TTFT',
        'ylabel': 'Time-to-First-Token (s)',
        'values': [1.39, 0.47, 0.41, 12.80, 1.19, 0.546],
        'ylim': (0, 15.0)
    },
    {
        'title': '(d) Decode Rate',
        'ylabel': 'Decode Rate (tokens/s)',
        'values': [253.20, 163.11, 228.28, 169.43, 66.73, 136.11],
        'ylim': (0, 295)
    }
]

# IMPORTANT: Do NOT pass dpi=300 here—keep default screen DPI for plt.show()
fig, axes = plt.subplots(2, 2, figsize=(13, 8.5))
fig.patch.set_facecolor('white')

fig.suptitle(
    'LLM Benchmark Comparison',
    fontsize=15,
    fontweight='bold',
    y=0.96,
    color='#1a1a1a'
)

x = np.arange(len(models))
axes = axes.flatten()

for ax, metric in zip(axes, metrics):
    ax.set_facecolor('white')
    ax.yaxis.grid(True, linestyle='--', linewidth=0.7, alpha=0.5, color='#bdbdbd', zorder=0)
    ax.set_axisbelow(True)

    bars = ax.bar(
        x,
        metric['values'],
        color=colors,
        edgecolor='#222222',
        linewidth=0.8,
        width=0.66,
        zorder=3
    )

    # Clean scientific framing: hide top and right borders
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.spines['left'].set_color('#555555')
    ax.spines['bottom'].set_color('#555555')

    ax.set_title(metric['title'], fontsize=12, fontweight='semibold', pad=10, color='#1a1a1a', loc='left')
    ax.set_ylabel(metric['ylabel'], fontsize=10.5, color='#333333', labelpad=8)
    ax.set_ylim(metric['ylim'])

    # Hide x-axis ticks and labels cleanly
    ax.set_xticks([])
    ax.tick_params(axis='x', bottom=False, labelbottom=False)
    ax.tick_params(axis='y', labelsize=9.5, colors='#333333', length=4, width=0.8)

    # Value labels above bars
    y_max = metric['ylim'][1]
    for bar in bars:
        height = bar.get_height()
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            height + (y_max * 0.02),
            f'{height:.2f}',
            ha='center',
            va='bottom',
            fontsize=9.5,
            color='#1a1a1a'
        )

# Explicit spacing so subplots, title, and legend never collide
fig.subplots_adjust(
    left=0.07,
    right=0.97,
    top=0.88,
    bottom=0.14,
    wspace=0.22,
    hspace=0.28
)

legend_handles = [
    Patch(facecolor=color, edgecolor='#222222', linewidth=0.8, label=model)
    for model, color in zip(models, colors)
]

fig.legend(
    handles=legend_handles,
    loc='lower center',
    bbox_to_anchor=(0.52, 0.02),
    ncol=3,
    frameon=False,
    fontsize=10.5,
    columnspacing=2.2,
    handlelength=1.4,
    handleheight=1.0,
    handletextpad=0.6
)

# High-resolution export happens here only
plt.savefig('extended_benchmark_comparison.png', dpi=300, bbox_inches='tight', pad_inches=0.25)
plt.show()
