import numpy as np
import matplotlib.pyplot as plt

# 1. Load the Coordinates (shape: 64, 3)
baseline_kpts = np.load('/midtier/sablab/scratch/alm4065/keymorph/experiments/evaluate_ADNI/__eval__eval_ADNI_numlevels5_keypoints64_batch1_lr3e-6_lossdice_transformtps_uniform/eval/unimodal/0_fixed_moving/points_f_0-fixed.npy')
dispersion_05_kpts = np.load('/midtier/sablab/scratch/alm4065/keymorph/experiments/evaluate_ADNI/__eval__eval_ADNI_numlevels5_keypoints64_batch1_lr3e-6_lossdice+dispersion_transformtps_uniform/eval/unimodal/0_fixed_moving/points_f_0-fixed.npy')     # Your λ=0.5 data
dispersion_50_kpts = np.load('/midtier/sablab/scratch/alm4065/keymorph/experiments/evaluate_ADNI/__eval__eval_ADNI_lambda_dispersion50_numlevels5_keypoints64_batch1_lr3e-6_lossdice+dispersion_transformtps_uniform/eval/unimodal/0_fixed_moving/points_f_0-fixed.npy')  # Your λ=50 data (update filename)

# 2. Load the Weights (shape: 64,)
baseline_weights = np.load('/midtier/sablab/scratch/alm4065/keymorph/experiments/evaluate_ADNI/__eval__eval_ADNI_numlevels5_keypoints64_batch1_lr3e-6_lossdice_transformtps_uniform/eval/unimodal/0_fixed_moving/points_weights_0-fixed-moving-rot0-tps_0.1.npy')
dispersion_05_weights = np.load('/midtier/sablab/scratch/alm4065/keymorph/experiments/evaluate_ADNI/__eval__eval_ADNI_numlevels5_keypoints64_batch1_lr3e-6_lossdice+dispersion_transformtps_uniform/eval/unimodal/0_fixed_moving/points_weights_0-fixed-moving-rot0-tps_0.1.npy')      # Your λ=0.5 data
dispersion_50_weights = np.load('/midtier/sablab/scratch/alm4065/keymorph/experiments/evaluate_ADNI/__eval__eval_ADNI_lambda_dispersion50_numlevels5_keypoints64_batch1_lr3e-6_lossdice+dispersion_transformtps_uniform/eval/unimodal/0_fixed_moving/points_weights_0-fixed-moving-rot0-tps_0.1.npy')   # Your λ=50 data (update filename)

size_multiplier = 1000 

# 3. Calculate Global Bounding Box across ALL THREE datasets
# Concatenate arrays to easily find absolute min/max
all_x = np.concatenate([baseline_kpts[:, 2], dispersion_05_kpts[:, 2], dispersion_50_kpts[:, 2]])
all_y = np.concatenate([baseline_kpts[:, 1], dispersion_05_kpts[:, 1], dispersion_50_kpts[:, 1]])
all_z = np.concatenate([baseline_kpts[:, 0], dispersion_05_kpts[:, 0], dispersion_50_kpts[:, 0]])

pad_x = (all_x.max() - all_x.min()) * 0.1
pad_y = (all_y.max() - all_y.min()) * 0.1
pad_z = (all_z.max() - all_z.min()) * 0.1

xlims = [all_x.min() - pad_x, all_x.max() + pad_x]
ylims = [all_y.min() - pad_y, all_y.max() + pad_y]
zlims = [all_z.min() - pad_z, all_z.max() + pad_z]

# 4. Set up the Figure (Widened to 22 inches to fit 3 plots)
fig = plt.figure(figsize=(22, 7))
SCATTER_SIZE = 50  # Base size for scatter points


# --- Plot 1: Baseline ---
ax1 = fig.add_subplot(131, projection='3d')
sc1 = ax1.scatter(baseline_kpts[:, 2], baseline_kpts[:, 1], baseline_kpts[:, 0], 
                  c=baseline_weights, cmap='viridis', 
                  s=SCATTER_SIZE, 
                  alpha=0.8, edgecolors='w', linewidth=0.5)

ax1.set_title('Baseline RKM', fontsize=16, pad=15)
fig.colorbar(sc1, ax=ax1, shrink=0.5, pad=0.1, label='Keypoint Weight')


# --- Plot 2: Lambda = 0.5 ---
ax2 = fig.add_subplot(132, projection='3d')
sc2 = ax2.scatter(dispersion_05_kpts[:, 2], dispersion_05_kpts[:, 1], dispersion_05_kpts[:, 0], 
                  c=dispersion_05_weights, cmap='viridis', 
                  s=SCATTER_SIZE, 
                  alpha=0.8, edgecolors='w', linewidth=0.5)

ax2.set_title('Enhanced RKM (λ = 0.5)', fontsize=16, pad=15)
fig.colorbar(sc2, ax=ax2, shrink=0.5, pad=0.1, label='Keypoint Weight')


# --- Plot 3: Lambda = 50 ---
ax3 = fig.add_subplot(133, projection='3d')
sc3 = ax3.scatter(dispersion_50_kpts[:, 2], dispersion_50_kpts[:, 1], dispersion_50_kpts[:, 0], 
                  c=dispersion_50_weights, cmap='viridis', 
                  s=SCATTER_SIZE, 
                  alpha=0.8, edgecolors='w', linewidth=0.5)

ax3.set_title('Aggressive Dispersion (λ = 50)', fontsize=16, pad=15)
fig.colorbar(sc3, ax=ax3, shrink=0.5, pad=0.1, label='Keypoint Weight')


# --- Apply Formatting to ALL Axes ---
for ax in [ax1, ax2, ax3]:
    ax.set_xlim(xlims)
    ax.set_ylim(ylims)
    ax.set_zlim(zlims)
    
    # Increased labelpad to push text away from the tick marks
    ax.set_xlabel('X Coordinate', labelpad=12)
    ax.set_ylabel('Y Coordinate', labelpad=12)
    ax.set_zlabel('Z Coordinate', labelpad=15) 
    
    ax.view_init(elev=20, azim=45)

# Use subplots_adjust instead of tight_layout to strictly enforce horizontal spacing
plt.subplots_adjust(wspace=0.15)

# Save the figure
output_filename = 'rkm_keypoints_3way_comparison.png'
plt.savefig(output_filename, dpi=300, bbox_inches='tight', transparent=False)
print(f"Figure successfully saved to '{output_filename}'")