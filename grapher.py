import matplotlib.pyplot as plt
import numpy as np

# Set overall style to match the original plot
plt.rcParams['font.sans-serif'] = 'DejaVu Sans'
plt.rcParams['axes.edgecolor'] = '#cccccc'
plt.rcParams['axes.linewidth'] = 0.8

# Models and extended Set2 color palette (original 3 + 2 new colors)
models = [
    'gpt-oss-120b',
    'granite-4.2-8b',
    'gemma-4-26B-A4B-it',
    'Muse-Glimmer-30B',
    'Qwen3.8-27B'
]

colors = [
    '#66b298',  # Teal (gpt-oss-120b)
    '#e5906e',  # Orange/Salmon (granite-4.2-8b)
    '#8ea0c1',  # Slate Blue (gemma-4-26B-A4B-it)
    '#e78ac3',  # Orchid Pink (Muse-Glimmer-30B)
    '#a6d854'   # Lime Green (Qwen3.8-27B)
]

# Benchmark metrics data
metrics = [
    {
        'title': 'Highest Accuracy',
        'ylabel': 'Accuracy (%)',
        'values': [91.70, 83.30, 91.70, 88.90, 97.20], # 32/36 = 88.9%, 35/36 = 97.2%
        'ylim': (0, 108)
    },
    {
        'title': 'Lowest Accuracy',
        'ylabel': 'Accuracy (%)',
        'values': [83.30, 80.60, 91.70, 86.10, 94.40], # 31/36 = 86.1%, 34/36 = 94.4%
        'ylim': (0, 108)
    },
    {
        'title': 'Median TTFT (s)',
        'ylabel': 'Time-to-First-Token (s)',
        'values': [1.39, 0.47, 0.41, 12.80, 1.19],     # 12.800s and 1.186s
        'ylim': (0, 14.5)
    },
    {
        'title': 'Decode Rate (tok/s)',
        'ylabel': 'Decode Rate (tokens /s)',
        'values': [253.20, 163.11, 228.28, 169.43, 66.73],
        'ylim': (0, 285)
    }
]

# Create 2x2 subplot figure (slightly wider to fit 5 bars cleanly)
fig, axes = plt.subplots(2, 2, figsize=(16, 10), dpi=300)
fig.suptitle(
    f"Benchmark Comparison: {', '.join(models)}",
    fontsize=16,
    y=0.98,
    color='#222222'
)

axes = axes.flatten()

for ax, metric in zip(axes, metrics):
    # Enable horizontal grid lines behind bars
    ax.yaxis.grid(True, linestyle='-', alpha=0.5, color='#cccccc', zorder=0)
    ax.set_axisbelow(True)
    
    # Plot bars
    bars = ax.bar(
        models,
        metric['values'],
        color=colors,
        edgecolor='#111111',
        linewidth=1.0,
        width=0.72,
        zorder=3
    )
    
    # Titles and labels
    ax.set_title(metric['title'], fontsize=13, pad=10, color='#222222')
    ax.set_ylabel(metric['ylabel'], fontsize=11, color='#222222')
    ax.set_ylim(metric['ylim'])
    
    # Format tick labels
    ax.tick_params(axis='x', labelsize=10, length=0, pad=6)
    ax.tick_params(axis='y', labelsize=10, length=0, pad=6)
    
    # Add exact values on top of each bar
    y_max = metric['ylim'][1]
    for bar in bars:
        height = bar.get_height()
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            height + (y_max * 0.02),
            f'{height:.2f}',
            ha='center',
            va='bottom',
            fontsize=10.5,
            color='#111111'
        )

plt.tight_layout(rect=[0, 0, 1, 0.95], pad=2.0)
plt.savefig('extended_benchmark_comparison.png', dpi=300)
plt.show()