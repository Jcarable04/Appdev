import os
from kaggle.api.kaggle_api_extended import KaggleApi
import shutil

# -----------------------------
# Paths
# -----------------------------
dataset_name = "varpit94/disaster-images-dataset"
download_dir = "static/damage_images"

os.makedirs(download_dir, exist_ok=True)

# -----------------------------
# Authenticate Kaggle API
# -----------------------------
api = KaggleApi()
api.authenticate()

# -----------------------------
# Download and unzip dataset
# -----------------------------
print("Downloading dataset...")
api.dataset_download_files(dataset_name, path=download_dir, unzip=True)
print("Download complete!")

# Optional: rename images sequentially
images = [f for f in os.listdir(download_dir) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
images.sort()
for i, img in enumerate(images, start=1):
    ext = os.path.splitext(img)[1]
    new_name = f"damage_{i:03d}{ext}"
    os.rename(os.path.join(download_dir, img), os.path.join(download_dir, new_name))

print(f"Renamed {len(images)} images in {download_dir}")