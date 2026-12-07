import pandas as pd
import nibabel as nib
import os
from tqdm import tqdm

def find_problematic_files(csv_path):
    print(f"Loading CSV from: {csv_path}")
    
    # 1. Read the CSV
    df = pd.read_csv(csv_path)
    
    # 2 & 3. Extract 'fixed_img_path' and remove duplicates
    if 'fixed_img_path' not in df.columns:
        raise ValueError("Column 'fixed_img_path' not found in the CSV!")
        
    unique_fixed_files = df['fixed_img_path'].dropna().unique()
    total_files = len(unique_fixed_files)
    
    print(f"Found {total_files} unique fixed images to scan.\n")
    
    # 4. Iterate and check for problematic files (< 16 slices in any spatial dimension)
    problematic_files = []
    missing_files = []
    
    # Using tqdm for a nice progress bar
    for file_path in tqdm(unique_fixed_files, desc="Scanning files"):
        if not os.path.exists(file_path):
            missing_files.append(file_path)
            continue
            
        try:
            # nib.load reads the header without loading the massive image array into RAM
            img = nib.load(file_path)
            shape = img.shape
            
            # NIfTI shapes are usually (X, Y, Z). We check the first 3 spatial dimensions.
            spatial_shape = shape[:3]
            
            # Check if any dimension is less than 16
            if any(d < 16 for d in spatial_shape):
                problematic_files.append({
                    "path": file_path,
                    "shape": spatial_shape
                })
        except Exception as e:
            print(f"\nError reading {file_path}: {e}")

    # --- Print Results ---
    num_problematic = len(problematic_files)
    percentage = (num_problematic / total_files) * 100 if total_files > 0 else 0
    
    print("\n" + "="*50)
    print(" SCAN COMPLETE ")
    print("="*50)
    print(f"Total Unique Files Scanned : {total_files}")
    print(f"Problematic Files Found    : {num_problematic}")
    print(f"Percentage of Dataset      : {percentage:.2f}%")
    
    if missing_files:
        print(f"Missing/Unreadable Files   : {len(missing_files)}")
    
    if num_problematic > 0:
        print("\n--- List of Problematic Files ---")
        for item in problematic_files:
            print(f"Shape {item['shape']} | {item['path']}")

if __name__ == "__main__":
    csv_location = "/midtier/sablab/scratch/alm4065/preprocess_for_transmorph/new_data_pairs.csv"
    find_problematic_files(csv_location)