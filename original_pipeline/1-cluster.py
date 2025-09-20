import cv2
import numpy as np
import sys
from os import listdir
from os.path import isfile, join
import gzip
import pickle
from sklearn.cluster import MiniBatchKMeans
from joblib import dump

# ==== CONFIG ====
featuresPath = "/Home/Users/jbassil/WORK/Writer Identification/old_code_removed_1_sample/original_results/Features"
kmeans_model_path = "/Home/Users/jbassil/WORK/Writer Identification/old_code_removed_1_sample/original_results/model.kmeans"

n_clusters = 5000      # Same as original script
init_size = 15000      # Same initialization size
batch_size = 1000      # Helps control memory use internally
chunk_size = 10000     # Max descriptors per .partial_fit()

# ==== SETUP ====
features = [f for f in listdir(featuresPath) if isfile(join(featuresPath, f))]

kmeans = MiniBatchKMeans(
    n_clusters=n_clusters,
    init_size=init_size,
    batch_size=batch_size,
    random_state=None  # Match original randomness
)

total_desc_used = 0

print("🔄 Starting MiniBatchKMeans with partial_fit...\n")

for idx, featureFileName in enumerate(features):
    featureFilePath = join(featuresPath, featureFileName)
    print(f"[{idx+1}/{len(features)}] Processing {featureFileName}...")

    try:
        with gzip.open(featureFilePath, 'rb') as f:
            data = pickle.load(f)

            if "descs" in data and len(data["descs"]) > 0:
                descs = np.array(data["descs"], dtype=np.float32)

                # Split into chunks to avoid memory issues
                for i in range(0, len(descs), chunk_size):
                    chunk = descs[i:i + chunk_size]
                    if len(chunk) > 0:
                        kmeans.partial_fit(chunk)
                        total_desc_used += len(chunk)
            else:
                print("  → No descriptors, skipping.")

    except Exception as e:
        print(f"  → Error reading {featureFileName}: {str(e)}")

print(f"\n✅ Finished clustering. Total descriptors used: {total_desc_used}")

# ==== SAVE MODEL ====
dump(kmeans, kmeans_model_path, compress=3)
print(f"✅ KMeans model saved to: {kmeans_model_path}")