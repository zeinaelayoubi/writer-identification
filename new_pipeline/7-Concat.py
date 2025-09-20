import numpy as np
from os import listdir, makedirs
from os.path import isfile, join
from joblib import dump, load
from rpca import RegularizedPCA

UBMPath = "/Home/Users/jbassil/WORK/Writer Identification/new_code_removed_1_sample_SIFT_only/new_results/UBM"
featuresPath = "/Home/Users/jbassil/WORK/Writer Identification/new_code_removed_1_sample_SIFT_only/new_results/CNN-Features-Resnest"
outPath = join(UBMPath, "concat")
pca_model_path = "/Home/Users/jbassil/WORK/Writer Identification/new_code_removed_1_sample_SIFT_only/new_results/concat-model.pca"

# Create output directory
makedirs(outPath, exist_ok=True)

# List all UBM files dynamically (same as original)
ubms = [f for f in sorted(listdir(UBMPath)) if isfile(join(UBMPath, f))]

# List all features (same as original)
features = [f for f in listdir(featuresPath) if isfile(join(featuresPath, f))]

globalDescs = []

for localDescFile in features:

    #print(localDescFile)

    data = []

    # Loop over all UBM files to load descriptors
    for i, ubm in zip(range(len(ubms)), ubms):
        gDescFile = join(UBMPath, f"{i}_gdesc", localDescFile)

        desc = load(gDescFile)
        desc = np.reshape(desc, [-1])
        data.extend(desc)

    data = np.reshape(data, [1, -1])

    globalDescs.extend(data)
    print(np.shape(globalDescs))

rpca = RegularizedPCA(len(features), whiten=True, regularization=0.001, start_component=0)
rpca = rpca.fit(globalDescs)

dump(rpca, pca_model_path)

globalDescs_trans = rpca.transform(globalDescs)
print(np.shape(globalDescs_trans))

for i, localDescFile in zip(range(len(features)), features):

    outFile = join(outPath, localDescFile)

    print(outFile)

    dump(globalDescs_trans[i], outFile)
