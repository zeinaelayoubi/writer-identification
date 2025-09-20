import os
import time
import random
import h5py
import numpy as np
import tensorflow as tf
from datetime import datetime
from resnet import ResNetModel  

def LOG(msg, end="\n"):
    print(f"{datetime.now()}: {msg}", end=end)
    if 'log_fh' in globals() and log_fh:
        log_fh.write(f"{datetime.now()}: {msg}{end}")
        log_fh.flush()

def load_h5_metadata(file_path):
    with h5py.File(file_path, "r") as f:
        return f["patches"].shape[0]

def load_h5_batch(file_path, start, end, mean_image=None):
    with h5py.File(file_path, "r") as f:
        x = f["patches"][start:end]
        y = f["labels"][start:end]
        y = np.expand_dims(y, axis=-1)
    x = np.expand_dims(x, axis=-1).astype(np.float32)
    if mean_image is not None:
        x -= mean_image
    return x, y

def compute_mean_image(file_path, total_samples, batch_size):
    LOG("Computing mean image ...")
    mean_sum = np.zeros((32, 32), dtype=np.float64)
    for i in range(0, total_samples, batch_size):
        x_batch, _ = load_h5_batch(file_path, i, min(i + batch_size, total_samples))
        mean_sum += np.sum(x_batch.squeeze(axis=-1), axis=0)
    mean_image = (mean_sum / total_samples).astype(np.float32)
    mean_image = np.expand_dims(mean_image, axis=(0, 3))  # shape: (1, 32, 32, 1)
    LOG("Mean image computed.")
    return mean_image

class CustomSchedule(tf.keras.optimizers.schedules.LearningRateSchedule):
    def __init__(self):
        super().__init__()
        self.init_lr = 0.1

    def __call__(self, step):
        return tf.cond(
            step < 32000,
            lambda: self.init_lr,
            lambda: tf.cond(step < 50000,
                            lambda: self.init_lr / 10.0,
                            lambda: self.init_lr / 100.0))

if __name__ == "__main__":
    log_path = "train.log"
    with open(log_path, "a") as lf:
        global log_fh
        log_fh = lf

        # Paths
        output_dir = "/Home/Users/jbassil/WORK/Writer Identification/old_code_removed_1_sample/original_results/resnet"
        train_path = os.path.join(output_dir, "train.h5")
        val_path = os.path.join(output_dir, "val.h5")
        
        os.makedirs(output_dir, exist_ok=True)

        mean_image_path = os.path.join(output_dir, "mean_image.npy")
        checkpoint_dir = os.path.join(output_dir, "checkpoints")
        os.makedirs(checkpoint_dir, exist_ok=True)

        batch_size = 1000
        starting_epoch = 0
        bestValAcc = 0.0
        patience = 20
        wait = 0

        # Metadata
        nTrn = load_h5_metadata(train_path)
        nVal = load_h5_metadata(val_path)

        # Load or compute mean image
        if os.path.exists(mean_image_path):
            mean_image = np.load(mean_image_path)
            LOG(f"Loaded existing mean image from {mean_image_path}")
        else:
            mean_image = compute_mean_image(train_path, nTrn, batch_size)
            np.save(mean_image_path, mean_image)
            LOG(f"Mean image computed and saved to {mean_image_path}")

        # Define model
        input_shape = (32, 32, 1)
        model = ResNetModel(depth=20, input_shape=input_shape)

        loss_fn = tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True)
        step = tf.Variable(0, trainable=False)
        lr_schedule = CustomSchedule()
        optimizer = tf.keras.optimizers.SGD(learning_rate=lr_schedule, momentum=0.9)

        train_acc_metric = tf.keras.metrics.SparseCategoricalAccuracy()
        val_acc_metric = tf.keras.metrics.SparseCategoricalAccuracy()

        ckpt = tf.train.Checkpoint(step=step, optimizer=optimizer, model=model)
        manager = tf.train.CheckpointManager(ckpt, checkpoint_dir, max_to_keep=3)

        if manager.latest_checkpoint:
            ckpt.restore(manager.latest_checkpoint).expect_partial()
            LOG(f"Restored from {manager.latest_checkpoint}")
        else:
            LOG("Starting from scratch")

        LOG("Starting training ...")

        for epoch in range(starting_epoch, 1000):
            batch_list = list(range(0, nTrn, batch_size))
            random.shuffle(batch_list)
            LOG(f"Epoch {epoch}")

            start_time = time.time()
            total_loss = 0.0

            for start in batch_list:
                end = min(start + batch_size, nTrn)
                x_batch, y_batch = load_h5_batch(train_path, start, end, mean_image)

                with tf.GradientTape() as tape:
                    logits, features = model(x_batch, training=True)
                    loss = loss_fn(y_batch, logits)
                grads = tape.gradient(loss, model.trainable_variables)
                optimizer.apply_gradients(zip(grads, model.trainable_variables))

                step.assign_add(1)
                total_loss += loss.numpy() * x_batch.shape[0]
                train_acc_metric.update_state(y_batch, logits)

            train_acc = train_acc_metric.result().numpy() * 100
            train_acc_metric.reset_states()
            train_loss = total_loss / nTrn
            duration = time.time() - start_time

            LOG(f"[Train]: Acc = {train_acc:.2f}%, Loss = {train_loss:.4f}, {nTrn / duration:.1f} samples/sec")

            # Validation
            val_acc_metric.reset_states()
            for i in range(0, nVal, batch_size):
                x_batch, y_batch = load_h5_batch(val_path, i, min(i + batch_size, nVal), mean_image)
                logits, features = model(x_batch, training=False)
                val_acc_metric.update_state(y_batch, logits)
            val_acc = val_acc_metric.result().numpy() * 100
            LOG(f"[Validation]: Acc = {val_acc:.2f}%")

            if val_acc > bestValAcc:
                bestValAcc = val_acc
                wait = 0
                saved_path = manager.save()
                LOG(f"New best model at epoch {epoch} ({val_acc:.2f}%). Saved checkpoint to {saved_path}")
            else:
                wait += 1
                LOG(f"No improvement. Patience counter: {wait}/{patience}")

            if wait >= patience:
                LOG("Early stopping triggered due to no improvement.")
                break
