import os
import time
import random
import pickle
import h5py
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from resnest import ResNeStClassifier

def LOG(msg, end="\n"):
    print(f"{time.strftime('%Y-%m-%d %H:%M:%S')}: {msg}", end=end)
    if 'log_fh' in globals() and log_fh:
        log_fh.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')}: {msg}{end}")
        log_fh.flush()

def load_h5_metadata(file_path):
    with h5py.File(file_path, "r") as f:
        return f["patches"].shape[0]

def load_h5_batch(file_path, start, end):
    with h5py.File(file_path, "r") as f:
        x = f["patches"][start:end]
        y = f["labels"][start:end]
    x = np.expand_dims(x, axis=1).astype(np.float32)  # (B, 1, H, W)
    x_tensor = torch.from_numpy(x)
    y_tensor = torch.from_numpy(y).long()

    # Fix: ensure y_tensor is 1D
    if y_tensor.ndim > 1:
        y_tensor = y_tensor.squeeze(-1)

    return x_tensor, y_tensor

def compute_mean_image(file_path, total_samples, batch_size, cache_path):
    if os.path.exists(cache_path):
        LOG(f"Loading mean image from {cache_path}")
        with open(cache_path, "rb") as f:
            mean_image = pickle.load(f)
        return mean_image
    LOG("Computing mean image ...")
    mean_sum = np.zeros((32, 32), dtype=np.float64)
    for i in range(0, total_samples, batch_size):
        x_batch, _ = load_h5_batch(file_path, i, min(i + batch_size, total_samples))
        mean_sum += x_batch.numpy().squeeze(axis=1).sum(axis=0)
    mean_image = (mean_sum / total_samples).astype(np.float32)
    with open(cache_path, "wb") as f:
        pickle.dump(mean_image, f)
    LOG(f"Mean image computed and saved to {cache_path}")
    return mean_image

if __name__ == "__main__":
    log_path = "/Home/Users/jbassil/WORK/Writer Identification/new_code_removed_1_sample_SIFT_only/resnest/train.log"
    with open(log_path, "a") as lf:
        global log_fh
        log_fh = lf

        base_path = "/Home/Users/jbassil/WORK/Writer Identification/new_code_removed_1_sample_SIFT_only/new_results"
        train_path = "/Home/Users/jbassil/WORK/Writer Identification/old_code_removed_1_sample/original_results/resnet/train.h5"
        val_path = "/Home/Users/jbassil/WORK/Writer Identification/old_code_removed_1_sample/original_results/resnet/val.h5"
        output_dir = os.path.join(base_path, "resnest")
        os.makedirs(output_dir, exist_ok=True)

        mean_image_cache_path = os.path.join(output_dir, "mean_image.dump")
        best_model_path = os.path.join(output_dir, "best_model.pth")

        batch_size = 256
        num_classes = 5000
        patience = 20

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        LOG(f"Using device: {device}")

        LOG("Loading metadata...")
        nTrn = load_h5_metadata(train_path)
        nVal = load_h5_metadata(val_path)
        LOG(f"Training samples: {nTrn}, Validation samples: {nVal}")
        
       

        # Load or compute mean image
        mean_image = compute_mean_image(train_path, nTrn, batch_size, mean_image_cache_path)
        mean_image_tensor = torch.from_numpy(mean_image).unsqueeze(0).unsqueeze(0).to(device)

        LOG("Initializing model...")
        model = ResNeStClassifier(num_classes=num_classes).to(device)
        criterion = nn.CrossEntropyLoss()
        optimizer = optim.SGD(model.parameters(), lr=0.1, momentum=0.9)
        scheduler = optim.lr_scheduler.MultiStepLR(optimizer, milestones=[40, 60], gamma=0.1)

        # Resume support
        best_val_acc = 0.0
        wait = 0
        start_epoch = 0
        if os.path.exists(best_model_path):
            LOG("Loading checkpoint...")
            checkpoint = torch.load(best_model_path, map_location=device)
            model.load_state_dict(checkpoint)
            LOG("Checkpoint loaded.")

        LOG("Starting training loop...")
        for epoch in range(start_epoch, 1000):
            LOG(f"\n=== Epoch {epoch} ===")
            model.train()
            batch_indices = list(range(0, nTrn, batch_size))
            random.shuffle(batch_indices)

            total_loss = 0.0
            correct = 0
            total = 0
            start_time = time.time()

            for start_idx in batch_indices:
                end_idx = min(start_idx + batch_size, nTrn)
                x_batch, y_batch = load_h5_batch(train_path, start_idx, end_idx)
                x_batch, y_batch = x_batch.to(device), y_batch.to(device)

                x_batch = x_batch - mean_image_tensor

                optimizer.zero_grad()
                logits, _ = model(x_batch)
                loss = criterion(logits, y_batch)
                loss.backward()
                optimizer.step()

                total_loss += loss.item() * x_batch.size(0)
                _, predicted = torch.max(logits, 1)
                correct += (predicted == y_batch).sum().item()
                total += y_batch.size(0)

            train_acc = 100 * correct / total
            train_loss = total_loss / total
            duration = time.time() - start_time
            LOG(f"[Train] Epoch {epoch}: Acc = {train_acc:.2f}%, Loss = {train_loss:.4f}, {total / duration:.1f} samples/sec")

            LOG("Starting validation...")
            model.eval()
            val_correct = 0
            val_total = 0
            with torch.no_grad():
                for i in range(0, nVal, batch_size):
                    x_val, y_val = load_h5_batch(val_path, i, min(i + batch_size, nVal))
                    x_val, y_val = x_val.to(device), y_val.to(device)
                    x_val = x_val - mean_image_tensor
                    logits, _ = model(x_val)
                    _, predicted = torch.max(logits, 1)
                    val_correct += (predicted == y_val).sum().item()
                    val_total += y_val.size(0)

            val_acc = 100 * val_correct / val_total
            LOG(f"[Validation] Epoch {epoch}: Acc = {val_acc:.2f}%")

            if val_acc > best_val_acc:
                best_val_acc = val_acc
                wait = 0
                torch.save(model.state_dict(), best_model_path)
                LOG(f"New best model saved with accuracy {val_acc:.2f}%")
            else:
                wait += 1
                LOG(f"No improvement. Patience: {wait}/{patience}")

            if wait >= patience:
                LOG("Early stopping triggered.")
                break

            scheduler.step()
