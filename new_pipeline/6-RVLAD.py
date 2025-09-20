import os
import numpy as np
import gzip, pickle
from os import listdir, makedirs
from os.path import isfile, join
from sklearn import preprocessing
from joblib import dump, load
import cv2
from tqdm import tqdm  # Import tqdm

# ==== RVLAD functions ====

def getAssignment(means, data):
    center_idx_ = []
    matcher = cv2.BFMatcher(cv2.NORM_L2)
    matches = matcher.knnMatch(data.astype(np.float32), means.astype(np.float32), k=1)

    for m in matches:
        center_idx_.append(m[0].trainIdx)

    center_idx = np.array(center_idx_)
    assignment = np.zeros((len(data), len(means)))
    for i in range(len(data)):
        assignment[i, center_idx[i]] = 1
    return assignment, center_idx

def rVladHard(data, means, center_idx, components, normalize):
    feature_dim = data.shape[1]
    residuals = np.zeros((components, feature_dim), dtype=np.float32)

    for i, idx in enumerate(center_idx):
        residual = data[i] - means[idx]  # compute residual
        residuals[idx] += residual       # accumulate residual

    uk = residuals.reshape(1, -1)
    return uk

def encodeRVLAD(means, data, normalize=['ssr', 'l2g2']):
    posteriors, center_idx = getAssignment(means, data)
    enc = rVladHard(data, means, center_idx, means.shape[0], normalize)
    
    # Apply normalization (SSR + L2)
    enc = np.sign(enc) * np.sqrt(np.abs(enc))
    enc = preprocessing.normalize(enc, norm='l2', copy=True)
    
    return enc

# ==== Configurations ====
UBMPath = "/Home/Users/jbassil/WORK/Writer Identification/new_code_removed_1_sample_SIFT_only/new_results/UBM/"
featuresPath = "/Home/Users/jbassil/WORK/Writer Identification/new_code_removed_1_sample_SIFT_only/new_results/CNN-Features-Resnest/"

ubms = [f for f in sorted(listdir(UBMPath)) if isfile(join(UBMPath, f)) and f.endswith('.mini-kmeans')]
features = [f for f in listdir(featuresPath) if isfile(join(featuresPath, f)) and f.endswith('.pklz')]

# ==== Process each UBM ====
for (i, ubm) in tqdm(enumerate(ubms), total=len(ubms), desc="Processing UBM Files"):
    ubmFile = join(UBMPath, f"{i}.mini-kmeans")
    outPath = join(UBMPath, f"{i}_gdesc/")
    os.makedirs(outPath, exist_ok=True)

    kmeans = load(ubmFile)
    means = kmeans.cluster_centers_

    for localDescFile in tqdm(features, desc="Processing Feature Files", leave=False):
        try:
            with gzip.open(join(featuresPath, localDescFile), 'rb') as f:
                content = pickle.load(f)
                data = content.get('features', None)
        except Exception as e:
            print(f"⚠️ Error reading {localDescFile}: {e}")
            continue

        if data is None or data.shape[0] == 0:
            print(f"⚠️ Skipping {localDescFile} - no valid features.")
            continue

        enc = encodeRVLAD(means, data, normalize=['ssr', 'l2g2'])

        del data

        dump(enc, join(outPath, localDescFile))
