import torchio as tio
import numpy as np
import warnings

# 1. Define the exact path to the problematic file
file_path = "/midtier/sablab/scratch/mch4003/01_four_organs/1100440718_STG_20231027_AX_FIESTA_COMPOSED/img.nii.gz"

print("=== Testing TorchIO / SimpleITK Behavior ===")

try:
    # 2. Load the image using TorchIO directly (no transforms yet)
    subject = tio.Subject(
        img=tio.ScalarImage(file_path)
    )
    raw_shape = subject['img'].shape
    print(f"1. Raw Image Shape (No Transforms): {raw_shape}")
    print(f"   Raw Voxel Count: {np.prod(raw_shape):,}")

    # 3. Apply ONLY the ToCanonical transform
    print("\nApplying tio.ToCanonical()... Watch for ITK warnings!")
    canonical_transform = tio.ToCanonical()
    
    # We catch warnings to highlight the ITK panic
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        
        # This is where the squish happens!
        subject_canonical = canonical_transform(subject)
        
        for warning in w:
            print(f"   [Caught Warning]: {warning.message}")

    canonical_shape = subject_canonical['img'].shape
    print(f"\n2. Shape AFTER ToCanonical: {canonical_shape}")
    print(f"   New Voxel Count: {np.prod(canonical_shape):,}")

    # 4. Final Diagnosis Check
    # We ignore index 0 because that is the TorchIO channel dimension
    if 1 in canonical_shape[1:]: 
        print("\n🚨 DIAGNOSIS CONFIRMED: ToCanonical just squashed your 3D volume into a 2D slice!")
    else:
        print("\n✅ DIAGNOSIS INCORRECT: The volume remained 3D. The squish is happening somewhere else.")

except Exception as e:
    print(f"\n❌ Script failed to execute: {e}")