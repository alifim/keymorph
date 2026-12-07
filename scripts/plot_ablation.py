import matplotlib.pyplot as plt
import numpy as np

# --- 1. Data Setup ---
# X-axis categorical labels
x_labels = ['Affine', 'TPS(0)', 'TPS(10⁻²)', 'TPS(0.1)', 'TPS(1)', 'TPS(10)', 'TPS(100)']
x_pos = np.arange(len(x_labels))

# Experiment Data (Extracted directly from your tables)
# Note: Exp 1 and Exp 2 data were identical in the tables, so their lines will overlap. 
# We will make Exp 2 dashed so both are visible.

experiments = {
    'Exp 1: Baseline': {
        'dice': [0.714, 0.703, 0.629, 0.738, 0.736, 0.736, 0.736],
        'hd': [54.80, 55.98, 55.50, 54.46, 54.53, 54.57, 54.57],
        'color': '#1f77b4', 'marker': 'o', 'linestyle': '-'
    },
    'Exp 2: Spatial Aug': {
        'dice': [0.714, 0.703, 0.629, 0.738, 0.736, 0.736, 0.736],
        'hd': [54.80, 55.98, 55.50, 54.46, 54.53, 54.57, 54.57],
        'color': '#ff7f0e', 'marker': 'x', 'linestyle': '--' 
    },
    'Exp 3: Intensity Aug': {
        'dice': [0.781, 0.765, 0.657, 0.819, 0.820, 0.820, 0.820],
        'hd': [55.43, 56.94, 59.38, 54.72, 54.70, 54.70, 54.70],
        'color': '#2ca02c', 'marker': '^', 'linestyle': '-'
    },
    'Exp 4: Disp. Loss (λ=0.5)': {
        'dice': [0.710, 0.701, 0.593, 0.740, 0.737, 0.737, 0.737],
        'hd': [54.83, 55.33, 62.74, 54.65, 54.66, 54.66, 54.66],
        'color': '#d62728', 'marker': 's', 'linestyle': '-'
    },
    'Exp 5: Disp. Loss (λ=50)': {
        'dice': [0.686, 0.690, 0.191, 0.739, 0.736, 0.735, 0.735],
        'hd': [55.75, 57.56, 98.16, 54.51, 54.65, 54.67, 54.67],
        'color': '#9467bd', 'marker': 'D', 'linestyle': '-'
    }
}

# --- 2. Plotting Setup ---
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.5))

# Plot Dice Scores
for name, data in experiments.items():
    ax1.plot(x_pos, data['dice'], label=name, color=data['color'], 
             marker=data['marker'], linestyle=data['linestyle'], markersize=7, linewidth=2)

ax1.set_title('A. Structural Overlap (Dice Score)', fontsize=14, fontweight='bold', pad=10)
ax1.set_ylabel('Dice Score (↑)', fontsize=12)
ax1.set_xticks(x_pos)
ax1.set_xticklabels(x_labels, rotation=45, ha='right')
ax1.set_ylim([0.15, 0.9])
ax1.grid(True, linestyle='--', alpha=0.6)

# Plot Hausdorff Distances
for name, data in experiments.items():
    ax2.plot(x_pos, data['hd'], label=name, color=data['color'], 
             marker=data['marker'], linestyle=data['linestyle'], markersize=7, linewidth=2)

ax2.set_title('B. Boundary Error (Hausdorff Distance)', fontsize=14, fontweight='bold', pad=10)
ax2.set_ylabel('Hausdorff Distance [mm] (↓)', fontsize=12)
ax2.set_xticks(x_pos)
ax2.set_xticklabels(x_labels, rotation=45, ha='right')
ax2.set_ylim([45, 105])
ax2.grid(True, linestyle='--', alpha=0.6)

# Add a single shared legend at the bottom
handles, labels = ax1.get_legend_handles_labels()
fig.legend(handles, labels, loc='lower center', ncol=5, bbox_to_anchor=(0.5, -0.1), fontsize=11, frameon=False)

plt.tight_layout()

# --- 3. Save Figure ---
output_path = 'ablation_line_graph.png'
plt.savefig(output_path, dpi=300, bbox_inches='tight')
print(f"Graph saved successfully to {output_path}")