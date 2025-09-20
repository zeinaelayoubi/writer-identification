import cv2
import numpy as np
import sys
from os import listdir
from os.path import isfile, join
import gzip, pickle, random
from sklearn import cluster
from joblib import dump, load

# Set path to feature files
featuresPath = "/Home/Users/jbassil/WORK/Writer Identification/old_code_removed_1_sample/original_results/Features/"
features = [f for f in listdir(featuresPath) if isfile(join(featuresPath, f))]

# Set consistent number of files and descriptors
nFiles = 900  # Adjust based on dataset
maxDesc = 990000
maxDescPerFile = int(maxDesc / nFiles)

# Load KMeans model
kmeans = load('/Home/Users/jbassil/WORK/Writer Identification/old_code_removed_1_sample/original_results/model.kmeans')
means = kmeans.cluster_centers_

# Initialize output arrays
patches_ = np.zeros((maxDesc, 32, 32), dtype=np.float32)
labels_ = np.zeros((maxDesc, 1), dtype=np.float32)

ndx = 0
no_new = False
visited_files = {}

while ndx < maxDesc:
    for (i, featureFileName) in zip(range(nFiles), features[:nFiles]):
        print(f"{i+1}/{nFiles} Processing: {featureFileName}")
        file_path = join(featuresPath, featureFileName)

        try:
            with gzip.open(file_path, 'rb') as f:
                data = pickle.load(f)
        except Exception as e:
            print(f"❌ Error loading {featureFileName}: {e}")
            continue

        try:
            data["patches"] = np.reshape(data["patches"], (-1, 1024))
        except Exception as e:
            print(f"⚠️ Warning: Could not reshape patches in {featureFileName}: {e}")
            continue

        try:
            if len(data["descs"]) == 0:
                print(f"⚠️ Warning: No descriptors in {featureFileName}")
                continue
        except Exception as e:
            print(f"⚠️ Warning: Error accessing descs in {featureFileName}: {e}")
            continue

        indices = np.random.choice(len(data["descs"]), min(len(data["descs"]), maxDescPerFile), replace=False)

        if featureFileName in visited_files:
            v_ind = visited_files[featureFileName]
            indices = indices[~np.in1d(indices, v_ind)]
            if len(indices) == 0:
                print("🛑 No new indices: breaking early")
                no_new = True
                break
            visited_files[featureFileName] = np.concatenate([v_ind, indices])
        else:
            visited_files[featureFileName] = indices

        file_descs = np.array(data["descs"])[indices]
        file_patches = np.array(data["patches"])[indices]

        matcher = cv2.BFMatcher(cv2.NORM_L2)
        matches = matcher.knnMatch(file_descs.astype(np.float32), means.astype(np.float32), k=2)

        for e, m in enumerate(matches):
            if m[0].distance / m[1].distance <= 0.9:
                patches_[ndx] = np.reshape(file_patches[e], (-1, 32, 32))
                labels_[ndx, 0] = m[0].trainIdx
                ndx += 1
                if ndx >= maxDesc:
                    break

        if ndx >= maxDesc:
            break

        print(f"✅ Collected {ndx} descriptors so far.")

    if no_new:
        break

# Final adjustment if stopped early
patches_ = patches_[:ndx]
labels_ = labels_[:ndx]

print("Final Shapes:")
print("Patches:", patches_.shape)
print("Labels:", labels_.shape)

# Save output
outputPath = "/Home/Users/jbassil/WORK/Writer Identification/old_code_removed_1_sample/original_results/cnnData.pklz"
dump({"patches": patches_, "labels": labels_}, outputPath, compress=9)
print("💾 Saved data using joblib at:", outputPath)
