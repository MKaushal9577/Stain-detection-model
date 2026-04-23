import os
import torch
from torch.utils.data import Dataset
from torchvision import transforms
from PIL import Image

class StainMaskDataset(Dataset):
    def __init__(self, root_dir):
        self.samples = []
        
        self.img_tf = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ])

        self.mask_tf = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor()
        ])

        print(f"--- Scanning Dataset Structure ---")

        for label in range(6):
            level_folder = os.path.join(root_dir, f"level_{label}")
            img_dir = os.path.join(level_folder, "images")
            mask_dir = os.path.join(level_folder, "masks")

            if not os.path.exists(img_dir) or not os.path.exists(mask_dir):
                print(f"⚠️ Skipping level_{label}: 'images' or 'masks' subfolder missing.")
                continue

            # Loop through images in the image subfolder
            for f in os.listdir(img_dir):
                if f.lower().endswith((".jpg", ".jpeg", ".png")):
                    img_path = os.path.join(img_dir, f)
                    
                    # Assuming the mask has the same filename as the image
                    # (Or has '_mask' added, let's try to find both)
                    base, ext = os.path.splitext(f)
                    
                    # Check for filename.jpg or filename_mask.jpg in the masks folder
                    possible_mask_names = [f, f"{base}_mask{ext}", f"{base}_mask.jpg"]
                    
                    mask_path = None
                    for m_name in possible_mask_names:
                        temp_mask = os.path.join(mask_dir, m_name)
                        if os.path.exists(temp_mask):
                            mask_path = temp_mask
                            break
                    
                    if mask_path:
                        self.samples.append((img_path, mask_path, label))
                    else:
                        # Print only first few errors to diagnose
                        if len(self.samples) < 3:
                             print(f"⚠️ Level {label}: Found image {f} but no matching mask in {mask_dir}")

        print(f"✅ Successfully loaded {len(self.samples)} samples across 6 levels.")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_path, mask_path, label = self.samples[idx]
        
        img = Image.open(img_path).convert("RGB")
        mask = Image.open(mask_path).convert("L")

        img = self.img_tf(img)
        mask = self.mask_tf(mask)
        mask = (mask > 0.5).float() 

        # 4-channel input: [R, G, B, Mask]
        x = torch.cat([img * mask, mask], dim=0)
        return x, label