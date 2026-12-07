import numpy as np
from scipy.spatial import cKDTree, ConvexHull

def compute_dispersion_metrics(kpts):
    # 1. Mean Nearest Neighbor Distance (MNND)
    # k=2 because the nearest neighbor to a point is always itself (distance 0)
    tree = cKDTree(kpts)
    distances, _ = tree.query(kpts, k=2) 
    mnnd = np.mean(distances[:, 1])
    
    # 2. Convex Hull Volume
    try:
        hull = ConvexHull(kpts)
        vol = hull.volume
    except Exception:
        vol = 0.0 # Fallback in case points are perfectly coplanar
        
    # 3. Total Spatial Variance
    spatial_variance = np.sum(np.var(kpts, axis=0))
    
    return mnnd, vol, spatial_variance

# Load your data
baseline_kpts = np.load('/midtier/sablab/scratch/alm4065/keymorph/experiments/evaluate_ADNI/__eval__eval_ADNI_numlevels5_keypoints64_batch1_lr3e-6_lossdice_transformtps_uniform/eval/unimodal/0_fixed_moving/points_f_0-fixed.npy')
dispersion_05_kpts = np.load('/midtier/sablab/scratch/alm4065/keymorph/experiments/evaluate_ADNI/__eval__eval_ADNI_numlevels5_keypoints64_batch1_lr3e-6_lossdice+dispersion_transformtps_uniform/eval/unimodal/0_fixed_moving/points_f_0-fixed.npy')     # Your λ=0.5 data
dispersion_50_kpts = np.load('/midtier/sablab/scratch/alm4065/keymorph/experiments/evaluate_ADNI/__eval__eval_ADNI_lambda_dispersion50_numlevels5_keypoints64_batch1_lr3e-6_lossdice+dispersion_transformtps_uniform/eval/unimodal/0_fixed_moving/points_f_0-fixed.npy')  # Your λ=50 data (update filename)

datasets = {
    "Baseline": baseline_kpts,
    "Enhanced (λ=0.5)": dispersion_05_kpts,
    "Aggressive (λ=50)": dispersion_50_kpts
}

print(f"{'Model':<20} | {'MNND (↑)':<10} | {'Hull Volume (↑)':<18} | {'Variance (↑)'}")
print("-" * 65)

for name, kpts in datasets.items():
    mnnd, vol, var = compute_dispersion_metrics(kpts)
    print(f"{name:<20} | {mnnd:<10.4f} | {vol:<18.4f} | {var:.4f}")