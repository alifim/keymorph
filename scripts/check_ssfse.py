import nibabel as nib
import torchio as tio
import warnings

# The exact file from your latest crash log
# file_path = "/midtier/sablab/scratch/mch4003/01_four_organs/1100440718_STG_20231027_AX_SSFSE_COMPOSED/img.nii.gz"
file_path = "/midtier/sablab/scratch/mch4003/01_four_organs/1100440718_STG_20231027_Cor_T2_SSFSE_BH/img.nii.gz"

# print(f"=== Investigating: AX_SSFSE_COMPOSED ===\n")


try:
    # 1. Check the raw file exactly as it exists on your hard drive
    img = nib.load(file_path)
    print(f"1. RAW NIBABEL SHAPE: {img.shape}")

    # 2. Check how TorchIO and ITK process it
    print("\n2. Passing through TorchIO and ToCanonical...")
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        
        subject = tio.Subject(img=tio.ScalarImage(file_path))
        canonical = tio.ToCanonical()(subject)
        
        for warning in w:
            if "unexpected scales" in str(warning.message):
                print(f"   [ITK Warning Caught]: unexpected scales in sform")
            
    print(f"\n3. FINAL TORCHIO SHAPE: {canonical['img'].shape}")

except Exception as e:
    print(f"Failed to load file: {e}")