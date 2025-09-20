import cv2
import numpy as np
import pandas as pd
import sys
from os import listdir, makedirs
from os.path import isfile, join
import gzip
import pickle
from sklearn.decomposition import IncrementalPCA
from joblib import dump

# ==== CONFIG ====
imagesPath = "/Home/Users/jbassil/WORK/Writer Identification/Icdar_dataset/wi_comp_19_validation/"
outputPath = "/Home/Users/jbassil/WORK/Writer Identification/old_code_removed_1_sample/original_results/Features/"
pca_model_path = "/Home/Users/jbassil/WORK/Writer Identification/old_code_removed_1_sample/original_results/model.pca"
output_csv = "all_training_images.csv"
batch_size = 100000  # descriptors per partial_fit batch

makedirs(outputPath, exist_ok=True)

# ==== STEP 1: LOAD ALL IMAGES ====
valid_extensions = ('.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff')
images = [f for f in listdir(imagesPath)
          if isfile(join(imagesPath, f)) and f.lower().endswith(valid_extensions)]

# Extract WriterID from filename (before first underscore)
records = [(img, img.split('_')[0]) for img in images]
df = pd.DataFrame(records, columns=["filename", "label"])

# Filter: Keep only writers with more than 1 sample
writer_counts = df['label'].value_counts()
valid_writers = writer_counts[writer_counts > 1].index.tolist()
df = df[df['label'].isin(valid_writers)].reset_index(drop=True)

df.to_csv(output_csv, index=False)

print(f"\nUsing {len(df)} images from {df['label'].nunique()} writers (with >1 sample)")
print(f"Saved CSV to: {output_csv}\n")

# ==== STEP 2: FEATURE EXTRACTION + INCREMENTAL PCA FIT ====
data = {}
numDescriptors = []
allDescriptors = []

total_descriptors_collected = 0

try:
    sift = cv2.xfeatures2d.SIFT_create()
except:
    print("SIFT not available. Make sure opencv-contrib-python is installed.")
    sys.exit(1)

ipca = IncrementalPCA(n_components=32)

descriptor_batches = []
current_batch = []
current_batch_size = 0

print("Extracting SIFT features and collecting descriptors:\n")

for idx, row in df.iterrows():
    imageFileName = row["filename"]
    imageFilePath = join(imagesPath, imageFileName)
    imageName = imageFileName[:-4]

    data[imageName] = {}
    image = cv2.imread(imageFilePath, cv2.IMREAD_GRAYSCALE)
    if image is None:
        print(f"[{idx+1}/{len(df)}] {imageName}: Could not read image, skipping.")
        numDescriptors.append(0)
        continue

    h, w = image.shape
    h -= 1
    w -= 1

    kps, descs = sift.detectAndCompute(image, None)
    if descs is None or len(kps) == 0:
        print(f"[{idx+1}/{len(df)}] {imageName}: No keypoints detected, skipping.")
        numDescriptors.append(0)
        continue

    patches = []
    valid_descs = []
    for kp, desc in zip(kps, descs):
        x, y = int(kp.pt[0]), int(kp.pt[1])
        if x < 16 or y < 16 or x + 16 > w or y + 16 > h:
            continue
        patch = image[y-16:y+16, x-16:x+16]
        patches.append(patch)
        valid_descs.append(desc)

    data[imageName]["patches"] = patches
    numDescriptors.append(len(valid_descs))

    print(f"[{idx+1}/{len(df)}] {imageName}: kps={len(kps)}, kept={len(valid_descs)}")

    if valid_descs:
        allDescriptors.extend(valid_descs)
        total_descriptors_collected += len(valid_descs)

print(f"\nTotal descriptors collected: {total_descriptors_collected}")

# ==== STEP 3: INCREMENTAL PCA FIT ====
print("\nFitting Incremental PCA:\n")

for i in range(0, len(allDescriptors), batch_size):
    batch = np.array(allDescriptors[i:i+batch_size], dtype=np.float32)
    ipca.partial_fit(batch)
    print(f"  → Fitted partial PCA on batch {i//batch_size+1} with {len(batch)} descriptors")

# Save PCA model
dump(ipca, pca_model_path)
print(f"\n✅ PCA model saved to: {pca_model_path}\n")

# ==== STEP 4: PCA TRANSFORMATION (batch or all at once) ====
print("Transforming all descriptors:\n")
allDescriptors_32 = []
for i in range(0, len(allDescriptors), batch_size):
    batch = np.array(allDescriptors[i:i+batch_size], dtype=np.float32)
    transformed_batch = ipca.transform(batch)
    allDescriptors_32.extend(transformed_batch)
    print(f"  → Transformed batch {i//batch_size+1} with {len(batch)} descriptors")

# ==== STEP 5: REASSIGN DESCRIPTORS BACK TO IMAGES ====
print("\nReassigning transformed descriptors to images:\n")
n = 0
for idx, row in df.iterrows():
    imageName = row["filename"][:-4]
    count = numDescriptors[idx]
    if count > 0:
        data[imageName]["descs"] = allDescriptors_32[n:n+count]
        n += count
    else:
        data[imageName]["descs"] = []
    print(f"[{idx+1}/{len(df)}] {imageName}: Assigned {count} descriptors")

# ==== STEP 6: SAVE FEATURES ====
print("\nSaving extracted features:\n")
for idx, row in df.iterrows():
    imageName = row["filename"][:-4]
    outputPathFile = join(outputPath, f"{imageName}.pklz")
    with gzip.open(outputPathFile, 'wb') as f:
        pickle.dump(data[imageName], f, protocol=pickle.HIGHEST_PROTOCOL)
    print(f"[{idx+1}/{len(df)}] Saved features for {imageName}")

print("\n✅ Feature extraction and PCA completed successfully!")