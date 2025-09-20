import os
import pickle
import gzip
import numpy as np
import torch
from tqdm import tqdm
from resnest.resnest import ResNeStClassifier
from torch.cuda.amp import autocast

# ==== Paths ====
BASE_PATH = "/Home/Users/jbassil/WORK/Writer Identification/new_code_removed_1_sample_SIFT_only/new_results"
RESNEST_PATH = os.path.join(BASE_PATH, "resnest")
patchesFilesPath = "/Home/Users/jbassil/WORK/Writer Identification/old_code_removed_1_sample/original_results/Features"
output_path = os.path.join(BASE_PATH, "CNN-Features-Resnest")
os.makedirs(output_path, exist_ok=True)

# ==== Parameters ====
batch_size = 4096  # Adjust if OOM
max_files = 900
num_classes = 5000

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"✅ Using device: {device}")

# ==== Load mean image ====
mean_image_path = os.path.join(RESNEST_PATH, "mean_image.dump")
if not os.path.exists(mean_image_path):
    raise FileNotFoundError(f"❌ Mean image not found at: {mean_image_path}")

with open(mean_image_path, "rb") as f:
    mean_image = pickle.load(f)
mean_image = torch.from_numpy(mean_image).unsqueeze(0).unsqueeze(0).to(device)  # (1, 1, 32, 32)

# ==== Load model ====
model = ResNeStClassifier(num_classes=num_classes).to(device)
checkpoint_path = os.path.join(RESNEST_PATH, "best_model.pth")

if os.path.exists(checkpoint_path):
    model.load_state_dict(torch.load(checkpoint_path, map_location=device))
    print(f"✅ Loaded model checkpoint from {checkpoint_path}")
else:
    raise RuntimeError(f"❌ No checkpoint found at {checkpoint_path}")

model.eval()

# ==== Process patch files ====
files = [f for f in os.listdir(patchesFilesPath) if f.endswith('.pklz') and os.path.isfile(os.path.join(patchesFilesPath, f))]
total_files = min(len(files), max_files)

for i, fileName in enumerate(files[:max_files]):
    out_file = os.path.join(output_path, fileName)

    # === Skip already processed files ===
    if os.path.exists(out_file):
        print(f"[{i+1}/{total_files}] ⏭️ Skipping {fileName} (already processed).")
        continue

    print(f"[{i+1}/{total_files}] 🚀 Processing {fileName}")

    file_path = os.path.join(patchesFilesPath, fileName)
    try:
        with gzip.open(file_path, 'rb') as f:
            data = pickle.load(f)
        patches = data.get("patches", None)
    except Exception as e:
        print(f"⚠️ Skipping {fileName} - failed to load or parse: {e}")
        continue

    if patches is None or len(patches) == 0:
        print(f"⚠️ Skipping {fileName} - 'patches' missing or empty.")
        continue

    x = np.expand_dims(np.asarray(patches, dtype=np.float32), axis=1)  # (N, 1, 32, 32)
    x_tensor = torch.from_numpy(x).pin_memory().to(device, non_blocking=True)
    x_tensor -= mean_image  # normalize

    n_total = x_tensor.shape[0]
    n_batches = int(np.ceil(n_total / batch_size))

    # Determine feature dimension
    with torch.no_grad(), autocast():
        _, features = model(x_tensor[:min(batch_size, n_total)])
        feature_dim = features.shape[1]

    all_features = np.zeros((n_total, feature_dim), dtype=np.float32)

    with torch.no_grad():
        for batch_idx in range(n_batches):
            start = batch_idx * batch_size
            end = min((batch_idx + 1) * batch_size, n_total)
            batch = x_tensor[start:end]

            with autocast():
                _, batch_features = model(batch)
            all_features[start:end, :] = batch_features.cpu().numpy()

    # Save to .pklz
    with gzip.open(out_file, 'wb') as f:
        pickle.dump({'features': all_features}, f, protocol=pickle.HIGHEST_PROTOCOL)

    print(f"[{i+1}/{total_files}] ✅ Saved features to {out_file}")

print("\n🎉 All .pklz patch files processed and CNN features saved!")
