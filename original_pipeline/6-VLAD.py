import os
import numpy as np
import gzip, pickle
from os import listdir, makedirs
from os.path import isfile, join
from sklearn import preprocessing
from joblib import dump, load
import cv2
from tqdm import tqdm  # Import tqdm

# ==== VLAD functions ====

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
    return assignment

def vladHard(data, means, assignments, components, normalize):
    def encode(k):
        possible = data[assignments[:, k] > 0]
        clustermass = len(possible)
        if clustermass > 0:
            agg = np.sum(possible, axis=0)
            uk_ = agg - clustermass * means[k]
        else:
            uk_ = np.zeros(data.shape[1], dtype=data.dtype)
        return uk_
    uk = list(map(encode, range(components)))
    uk = np.reshape(uk, [1, -1])
    return uk

def encodeVLAD(means, data, normalize=['ssr', 'l2g2']):
    posteriors = getAssignment(means, data)
    enc = vladHard(data, means, posteriors, means.shape[0], normalize)
    # POWER (SSR) norm then L2 norm
    encNorm = np.sign(enc) * np.sqrt(np.abs(enc))
    encNorm = preprocessing.normalize(encNorm, norm='l2', copy=True)
    return encNorm

# ==== Configurations ====
UBMPath = "/Home/Users/jbassil/WORK/Writer Identification/old_code_removed_1_sample/original_results/UBM/"
featuresPath = "/Home/Users/jbassil/WORK/Writer Identification/old_code_removed_1_sample/original_results/CNN-Features/"

ubms = [f for f in sorted(listdir(UBMPath)) if isfile(join(UBMPath, f))][:]
features = [f for f in listdir(featuresPath) if isfile(join(featuresPath, f))][:]

# ==== Process each UBM ====
for (i, ubm) in tqdm(enumerate(ubms), total=len(ubms), desc="Processing UBM Files"):
    ubmFile = UBMPath + str(i) + '.mini-kmeans'
    outPath = UBMPath + str(i) + "_gdesc/"
    os.makedirs(outPath, exist_ok=True)  # ✅ Only create the output directory

    kmeans = load(ubmFile)
    means = kmeans.cluster_centers_

    for localDescFile in tqdm(features, desc="Processing Feature Files", leave=False):
        # Print progress bar without showing the filenames
        f = gzip.open(featuresPath + localDescFile, 'rb')
        data = np.array(pickle.load(f))
        f.close()

        enc = encodeVLAD(means, data, normalize=['ssr', 'l2g2'])

        del data

        dump(enc, outPath + localDescFile)
