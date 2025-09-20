import numpy as np
from os import listdir
from os.path import isfile, join
from joblib import load
from natsort import natsorted
import scipy.spatial.distance as spdistance
from tqdm import tqdm

# Paths
GlobalDescsPath = "/Home/Users/jbassil/WORK/Writer Identification/old_code_removed_1_sample/original_results/UBM/concat/"
GlobalDescsPathTest = GlobalDescsPath  

# Output CSV
output_csv = "/Home/Users/jbassil/WORK/Writer Identification/old_code_removed_1_sample/original_results/old_train_removed_1_sample.csv"

# Load and sort descriptor filenames
globalDescsFiles = [f for f in natsorted(listdir(GlobalDescsPath)) if f.endswith(".pklz")]
globalDescsFilesTest = [f for f in natsorted(listdir(GlobalDescsPathTest)) if f.endswith(".pklz")]

print(f"🔎 Comparing {len(globalDescsFiles)} x {len(globalDescsFilesTest)} PCA descriptors...")

with open(output_csv, "w") as f:
    for fname1 in tqdm(globalDescsFiles, desc="Computing distances"):
        gd1 = load(join(GlobalDescsPath, fname1))
        base1 = fname1.rsplit(".", 1)[0]
        f.write(f"{base1}")

        for fname2 in globalDescsFilesTest:
            gd2 = load(join(GlobalDescsPathTest, fname2))
            dist = spdistance.cosine(gd1, gd2)
            f.write(f",{dist:.6f}")

        f.write("\n")

print(f"\n✅ Evaluation complete! CSV saved to: {output_csv}")
