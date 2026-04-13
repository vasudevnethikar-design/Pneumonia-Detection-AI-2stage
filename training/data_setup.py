import os

def create_structure():
    """
    Creates the folder structure for the 2-stage Pneumonia Detection project.
    """
    base_dir = 'dataset'
    
    # Stage 1: X-Ray Classification
    stage1_dirs = [
        'stage1/train/chest_xray',
        'stage1/train/other_xray',
        'stage1/train/non_xray',
        'stage1/val/chest_xray',
        'stage1/val/other_xray',
        'stage1/val/non_xray'
    ]
    
    # Stage 2: Pneumonia Detection
    stage2_dirs = [
        'stage2/train/normal',
        'stage2/train/pneumonia',
        'stage2/val/normal',
        'stage2/val/pneumonia'
    ]
    
    for d in stage1_dirs + stage2_dirs:
        path = os.path.join(base_dir, d)
        os.makedirs(path, exist_ok=True)
        print(f"Created: {path}")

if __name__ == "__main__":
    create_structure()
    print("\nDataset structure created successfully.")
    print("Please populate the folders with your images.")
