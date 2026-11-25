import os
import shutil
import random

DOWNLOADS_DIR = r"C:\Users\Lenovo\Downloads"

# Exact matching sub-folder names in your extracted Downloads
TARGET_CLASSES = {
    "Banana_Healthy": ["healthy"],
    "Banana_Sigatoka": ["sigatoka"],
    "Paddy_Healthy": ["Healthy"],
    "Paddy_Blast": ["Leaf Blast", "Leaf_Blast"],
    "Coconut_Healthy": ["Healthy", "Healthy_Leaves"],
    "Coconut_Bud_Rot": ["Bud_Rot", "Bud Rot"]
}

TOTAL_PER_CLASS = 100  # 80 train + 20 val
TRAIN_SPLIT = 0.8

def find_all_images(folder_names, crop_keyword):
    matched_imgs = []
    for root, dirs, files in os.walk(DOWNLOADS_DIR):
        if crop_keyword.lower() not in root.lower():
            continue
        folder_base = os.path.basename(root)
        if any(folder_base.lower() == fn.lower() for fn in folder_names):
            for f in files:
                if f.lower().endswith(('.jpg', '.jpeg', '.png')):
                    matched_imgs.append(os.path.join(root, f))
    return matched_imgs

CROP_KEYWORDS = {
    "Banana_Healthy": "banana",
    "Banana_Sigatoka": "banana",
    "Paddy_Healthy": "rice",
    "Paddy_Blast": "rice",
    "Coconut_Healthy": "coconut",
    "Coconut_Bud_Rot": "coconut"
}

for class_name, folder_names in TARGET_CLASSES.items():
    os.makedirs(os.path.join("dataset", "train", class_name), exist_ok=True)
    os.makedirs(os.path.join("dataset", "val", class_name), exist_ok=True)

    images = find_all_images(folder_names, CROP_KEYWORDS[class_name])
    if not images:
        print(f"[WARNING] No images found for {class_name}! Check extracted folder names.")
        continue

    random.shuffle(images)
    selected = images[:TOTAL_PER_CLASS]
    split_idx = int(len(selected) * TRAIN_SPLIT)

    train_imgs = selected[:split_idx]
    val_imgs = selected[split_idx:]

    for idx, img_path in enumerate(train_imgs):
        ext = os.path.splitext(img_path)[1]
        shutil.copy(img_path, os.path.join("dataset", "train", class_name, f"{class_name}_train_{idx}{ext}"))

    for idx, img_path in enumerate(val_imgs):
        ext = os.path.splitext(img_path)[1]
        shutil.copy(img_path, os.path.join("dataset", "val", class_name, f"{class_name}_val_{idx}{ext}"))

    print(f"[OK] {class_name}: {len(train_imgs)} train, {len(val_imgs)} val copied!")

print("\nDataset preparation complete!")