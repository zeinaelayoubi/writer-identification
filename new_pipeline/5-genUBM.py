import os
import numpy as np
import random
import gzip
import pickle
from os import listdir, makedirs
from os.path import isfile, join
from sklearn.cluster import MiniBatchKMeans
from joblib import dump
from tqdm import tqdm

# ==== Configuration ====
featuresPath = "/Home/Users/jbassil/WORK/Writer Identification/new_code_removed_1_sample_SIFT_only/new_results/CNN-Features-Resnest/"
ubmPath = "/Home/Users/jbassil/WORK/Writer Identification/new_code_removed_1_sample_SIFT_only/new_results/UBM/"
nFiles = 900
maxDesc = 990000
maxDescPerFile = maxDesc // nFiles  # 1100 per file

makedirs(ubmPath, exist_ok=True)

features = [f for f in listdir(featuresPath) if isfile(join(featuresPath, f)) and f.endswith('.pklz')]

for codebook in tqdm(range(5), desc="Processing codebooks"):
    descriptors_ = []
    ndx = 0
    no_new = False
    visited_files = {}

    random.shuffle(features)

    with tqdm(total=maxDesc, desc=f"Collecting descriptors for codebook {codebook}") as pbar:
        while ndx < maxDesc and not no_new:
            for i, featureFileName in enumerate(features[:nFiles]):
                file_path = join(featuresPath, featureFileName)
                try:
                    with gzip.open(file_path, 'rb') as f:
                        content = pickle.load(f)
                        data = content.get('features', None)
                except Exception as e:
                    print(f"❌ Error loading {featureFileName}: {str(e)}")
                    continue

                if data is None or len(data) == 0:
                    print(f"⚠️ Skipping {featureFileName} (empty or missing 'features')")
                    continue

                indices = np.random.choice(len(data), min(len(data), maxDescPerFile), replace=False)

                if featureFileName in visited_files:
                    v_ind = visited_files[featureFileName]
                    indices = indices[~np.in1d(indices, v_ind)]

                    if len(indices) == 0:
                        print(f"⚠️ No new indices in {featureFileName}, skipping further use.")
                        no_new = True
                        break

                    visited_files[featureFileName] = np.concatenate([v_ind, indices])
                else:
                    visited_files[featureFileName] = indices

                selected = data[indices]
                descriptors_.extend(selected)

                ndx += len(selected)
                pbar.update(len(selected))

                if ndx >= maxDesc:
                    break

    if len(descriptors_) == 0:
        print(f"⚠️ No descriptors collected for codebook {codebook}, skipping clustering.")
        continue

    descriptors_ = np.array(descriptors_, dtype=np.float32)
    print(f"✅ Collected {descriptors_.shape[0]} descriptors for codebook {codebook}")
    print("🔄 Running MiniBatchKMeans...")

    # ⚠️ Match original parameters exactly
    kmeans = MiniBatchKMeans(n_clusters=100)
    kmeans.fit(descriptors_)

    output_path = join(ubmPath, f"{codebook}.mini-kmeans")
    dump(kmeans, output_path, compress=3)
    print(f"✅ Saved UBM model to {output_path}")

    del visited_files
    del descriptors_

print("\n✅ All UBM codebooks generated successfully!")
