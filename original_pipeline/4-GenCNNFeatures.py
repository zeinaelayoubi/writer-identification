import os
import numpy as np
import gzip, pickle
import tensorflow as tf
from resnet.resnet import ResNetModel

gpus = tf.config.experimental.list_physical_devices('GPU')
if gpus:
    try:
        for gpu in gpus:
            tf.config.experimental.set_memory_growth(gpu, True)
        print("Enabled memory growth on GPUs")
    except RuntimeError as e:
        print(e)


# ==== Parameters ====
batch_size = 512
max_files = 900

# ==== Paths ====
RESNET_PATH = "/Home/Users/jbassil/WORK/Writer Identification/old_code_removed_1_sample/original_results/resnet"
CHECKPOINT_PATH = os.path.join(RESNET_PATH, 'checkpoints')
MEAN_IMAGE_PATH = os.path.join(RESNET_PATH, 'mean_image.npy')

patches_path = "/Home/Users/jbassil/WORK/Writer Identification/old_code_removed_1_sample/original_results/Features"
output_path = "/Home/Users/jbassil/WORK/Writer Identification/old_code_removed_1_sample/original_results/CNN-Features"

# ==== Load mean image ====
mean_image = np.load(MEAN_IMAGE_PATH).astype(np.uint8)

# ==== Prepare file list ====
files = [f for f in os.listdir(patches_path) if os.path.isfile(os.path.join(patches_path, f))]
files = sorted(files)[:max_files]

# ==== Build model ====
model = ResNetModel(depth=20, input_shape=(32, 32, 1))

# ==== Load checkpoint ====
ckpt = tf.train.latest_checkpoint(CHECKPOINT_PATH)
if ckpt:
    print(f"✅ Loaded checkpoint: {ckpt}")
    
else:
    print("❌ No checkpoint found in:", CHECKPOINT_PATH)
    exit(1)

# ==== Feature extractor ====
feature_extractor = tf.keras.Model(inputs=model.input, outputs=model.outputs[-1])

print("✅ Starting feature extraction...")

# ==== Process patches ====
for i, filename in enumerate(files):
    output_file = os.path.join(output_path, filename)

    if os.path.exists(output_file):
        print(f"{i+1}/{max_files} {filename} — already processed, skipping.")
        continue

    print(f"{i+1}/{max_files} {filename} — processing...")

    try:
        # Load data
        with gzip.open(os.path.join(patches_path, filename), 'rb') as f:
            data = pickle.load(f)

        x = np.expand_dims(data["patches"], axis=-1).astype(np.uint8)
        x = x - mean_image

        # Process in batches
        n = len(x)
        descriptors = []
        for b in range(0, n, batch_size):
            batch = x[b:b+batch_size]
            desc = feature_extractor.predict(batch, verbose=0)
            descriptors.extend(desc.tolist())

        # Save immediately
        with gzip.open(output_file, 'wb') as f:
            pickle.dump(descriptors, f, protocol=pickle.HIGHEST_PROTOCOL)

        print(f"✅ Saved features to: {output_file}")

    except Exception as e:
        print(f"❌ Error processing {filename}: {e}")

print("🎉 All done!")
