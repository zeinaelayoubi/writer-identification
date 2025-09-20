import numpy as np
import pandas as pd
import os
from sklearn.metrics import average_precision_score
from sklearn.preprocessing import label_binarize

def load_eval_csv(csv_path):
    print("[🔍] Loading evaluation CSV from:", csv_path)
    df = pd.read_csv(csv_path, header=None)
    sample_names = df.iloc[:, 0].values
    distance_matrix = df.iloc[:, 1:].values.astype(np.float32)
    print("[✅] Loaded %d samples." % len(sample_names))
    return sample_names, distance_matrix

def extract_writer_ids(sample_names):
    print("[🔍] Extracting writer IDs...")
    writer_ids = [str(name).split('_')[0] for name in sample_names]
    print("[✅] Found %d unique writer IDs." % len(set(writer_ids)))
    return writer_ids

def get_predictions(distance_matrix, sample_names):
    print("[🔍] Predicting nearest neighbors...")
    preds = []
    for i in range(len(distance_matrix)):
        distances = np.copy(distance_matrix[i])
        distances[i] = np.inf  # Ignore self
        min_index = np.argmin(distances)
        preds.append(sample_names[min_index])
    print("[✅] Finished predicting.")
    return preds

def compute_accuracy(y_true, y_pred):
    correct = sum([yt == yp for yt, yp in zip(y_true, y_pred)])
    total = len(y_true)
    wrong = total - correct
    accuracy = correct / total if total > 0 else 0.0
    return accuracy, correct, wrong

# === CONFIG ===
eval_csv_path = "/Home/Users/jbassil/WORK/Writer Identification/new_code_removed_1_sample_SIFT_only/new_results/new_train_removed_1_sample_SIFT_only.csv"
output_dir = "/Home/Users/jbassil/WORK/Writer Identification/new_code_removed_1_sample_SIFT_only/new_results/new_evaluation_outputs"
if not os.path.exists(output_dir):
    os.makedirs(output_dir)

# === PIPELINE ===
sample_names, distance_matrix = load_eval_csv(eval_csv_path)
ground_truth_labels = extract_writer_ids(sample_names)

# Save ground truth
gt_df = pd.DataFrame({'filename': sample_names, 'writer_id': ground_truth_labels})
gt_csv_path = os.path.join(output_dir, "new_ground_truth_labels.csv")
gt_df.to_csv(gt_csv_path, index=False)
print("[💾] Ground truth saved to:", gt_csv_path)

# Predict
predicted_labels = extract_writer_ids(get_predictions(distance_matrix, sample_names))

# Compute accuracy
accuracy, correct, wrong = compute_accuracy(ground_truth_labels, predicted_labels)

# === mAP Calculation ===
print("[🔍] Calculating mAP...")
classes = sorted(set(ground_truth_labels))
class_to_idx = {cls: idx for idx, cls in enumerate(classes)}

# Binarize labels
y_true_bin = label_binarize([class_to_idx[y] for y in ground_truth_labels], classes=range(len(classes)))
y_scores = np.zeros_like(y_true_bin)

for i in range(len(distance_matrix)):
    distances = np.copy(distance_matrix[i])
    distances[i] = np.inf  # Ignore self
    ranked_indices = np.argsort(distances)
    ranked_writer_ids = [ground_truth_labels[j] for j in ranked_indices]
    for rank, writer in enumerate(ranked_writer_ids):
        class_idx = class_to_idx[writer]
        # Assign inverse-rank score (higher rank → higher score)
        y_scores[i, class_idx] = max(y_scores[i, class_idx], 1.0 / (rank + 1))

mAP = average_precision_score(y_true_bin, y_scores, average='macro')
print(f"[✅] mAP: {mAP:.4f}")

# Print results
print("\n✅ Evaluation Results:")
print(f"  Total samples: {len(ground_truth_labels)}")
print(f"  Correct predictions: {correct}")
print(f"  Wrong predictions: {wrong}")
print(f"  Accuracy: {accuracy:.4f}")
print(f"  mAP: {mAP:.4f}")

# Save results
results_df = pd.DataFrame({
    'filename': sample_names,
    'ground_truth_writer': ground_truth_labels,
    'predicted_writer': predicted_labels,
    'correct': [gt == pred for gt, pred in zip(ground_truth_labels, predicted_labels)]
})
pred_csv_path = os.path.join(output_dir, "new_train_eval_predictions.csv")
results_df.to_csv(pred_csv_path, index=False)
print("[💾] Predictions saved to:", pred_csv_path)

# Save accuracy as CSV
acc_csv_path = os.path.join(output_dir, "new_train_accuracy.csv")
acc_df = pd.DataFrame([{
    'accuracy': accuracy,
    'correct_predictions': correct,
    'wrong_predictions': wrong,
    'total_samples': len(ground_truth_labels),
    'mAP': mAP
}])
acc_df.to_csv(acc_csv_path, index=False)
print("[💾] Accuracy summary saved to:", acc_csv_path)
