import os
import numpy as np
from joblib import load
import h5py
from sklearn.model_selection import train_test_split

# Settings
src_file = '/Home/Users/jbassil/WORK/Writer Identification/old_code_removed_1_sample/original_results/cnnData.pklz'
train_file = '/Home/Users/jbassil/WORK/Writer Identification/old_code_removed_1_sample/original_results/resnet/train.h5'
val_file = '/Home/Users/jbassil/WORK/Writer Identification/old_code_removed_1_sample/original_results/resnet/val.h5'
val_ratio = 0.2  # 20% validation

# Load all data batch-wise
x_all, y_all = [], []
with open(src_file, 'rb') as f:
    while True:
        try:
            batch = load(f)
            x_all.append(batch["patches"])
            y_all.append(batch["labels"])
        except EOFError:
            break

# Combine all batches
x = np.concatenate(x_all, axis=0)
y = np.concatenate(y_all, axis=0)
del x_all, y_all

# Split with stratification
x_train, x_val, y_train, y_val = train_test_split(
    x, y, test_size=val_ratio, stratify=y, random_state=42
)

def save_to_hdf5(filename, x_data, y_data):
    with h5py.File(filename, 'w') as hf:
        hf.create_dataset('patches', data=x_data, compression='gzip', chunks=True)
        hf.create_dataset('labels', data=y_data, compression='gzip', chunks=True)

# Save to HDF5
save_to_hdf5(train_file, x_train, y_train)
del x_train, y_train

save_to_hdf5(val_file, x_val, y_val)
del x_val, y_val
