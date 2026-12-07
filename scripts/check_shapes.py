import torch
import numpy as np
import torchio as tio
import glob

# Import your actual data loaders and transforms
from hyperparameters import get_train_transform
from dataset.utils import KeyMorphDataset 

class DummyDataset(KeyMorphDataset):
    """A minimal wrapper to test your new get_train_val_loaders function."""
    def __init__(self, mri_dir):
        # Using recursive glob so it finds .nii.gz files no matter how deep they are
        files = glob.glob(f"{mri_dir}/**/*.nii.gz", recursive=True)[:20] 
        
        # Safety check!
        if len(files) == 0:
            raise ValueError(f"🚨 No .nii.gz files found in {mri_dir}! Check the path.")
            
        print(f"Found {len(files)} files to test with...")
        
        # TorchIO expects Subject objects, so we wrap them
        subjects_list = [tio.Subject(img=tio.ScalarImage(f)) for f in files]
        self.subjects = {"mri": subjects_list}

    def get_subjects(self, train):
        return self.subjects

def run_diagnostic():
    print("=== STARTING DATALOADER DIAGNOSTIC ===\n")
    
    # 1. Load your exact transform pipeline
    try:
        transform = get_train_transform("baseline") 
        print(f"Loaded Transform Pipeline:\n{transform}\n")
    except Exception as e:
        print(f"Could not load transform: {e}")
        return

    # 2. Initialize dataset (Point this to your Abdominal dataset path)
    dataset = DummyDataset("/midtier/sablab/scratch/mch4003/01_four_organs")
    
    # 3. Get the train loader using your NEW utils.py logic
    # Note: get_train_val_loaders returns a tuple, so we unpack it
    train_loader, val_loader = dataset.get_train_val_loaders(
        batch_size=1, 
        num_workers=0, 
        mix_modalities=False, 
        train_transform=transform,
        val_transform=transform,
        val_ratio=0.1
    )

    print("Hunting for suspicious tensor shapes...\n")
    
    for step, (fixed, moving) in enumerate(train_loader):
        img_f = fixed["img"][tio.DATA]
        img_m = moving["img"][tio.DATA]
        
        path_f = fixed['img']['path'][0]
        path_m = moving['img']['path'][0]

        print(f"Step {step}:")
        print(f"  Fixed Shape:  {img_f.shape} | Path: {path_f.split('/')[-2]}")
        print(f"  Moving Shape: {img_m.shape} | Path: {path_m.split('/')[-2]}")

        # Check if the Dataloader is outputting a depth of 1
        if 1 in img_f.shape[2:] or 1 in img_m.shape[2:]:
            print("\n🚨 CAUGHT IT! The DATALOADER is outputting a 2D slice.")
            print(f"Look at this specific file: {path_f if 1 in img_f.shape[2:] else path_m}")
            return
            
        # Check if the Dataloader is outputting exactly 64
        if 64 in img_f.shape[2:] or 64 in img_m.shape[2:]:
            print("\n🚨 CAUGHT IT! The DATALOADER is resizing to 64.")
            
        if step >= 15:
            print("\n✅ DATALOADER IS CLEAR: All images are 3D volumes.")
            print("If the crash is (64, 64, 1), the Neural Network or Alignment function is squashing it!")
            break

if __name__ == "__main__":
    run_diagnostic()