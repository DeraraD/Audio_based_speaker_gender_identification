import torch
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, confusion_matrix, roc_auc_score, roc_curve, classification_report
)
from torch import nn, optim
from torch.utils.data import Dataset, DataLoader
from torch.utils.tensorboard import SummaryWriter
import seaborn as sns
import matplotlib.pyplot as plt
import joblib
from imblearn.over_sampling import RandomOverSampler
from tqdm import tqdm
import json
import os
from scipy.spatial.distance import mahalanobis
from scipy.stats import chi2
from collections import Counter

# ---------------------- CONFIG ----------------------
BATCH_SIZE = 64
EPOCHS = 100
LR = 1e-3
PATIENCE = 10  # early stopping patience
SAVE_PATH = "logs/mlp_ecapa_amharic_mahal.pt"
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ------------------ TensorBoard Writer ------------------
log_dir = "logs/mlp_ecapa_amharic_mahal"
os.makedirs(log_dir, exist_ok=True)
writer = SummaryWriter(log_dir=log_dir)

# ------------------ CSV LOG FILES ------------------
metrics_csv = os.path.join(log_dir, "training_validation_metrics.csv")
roc_csv = os.path.join(log_dir, "roc_auc_logs.csv")
cm_csv = os.path.join(log_dir, "confusion_matrices.csv")

# Initialize CSV headers if not exist
if not os.path.exists(metrics_csv):
    import csv
    with open(metrics_csv, "w", newline="") as f:
        writer_csv = csv.writer(f)
        writer_csv.writerow([
            "epoch",
            "train_loss", "val_loss",
            "train_acc", "val_acc",
            "train_prec", "val_prec",
            "train_rec", "val_rec",
            "train_f1", "val_f1",
            "train_roc", "val_roc"
        ])

if not os.path.exists(roc_csv):
    with open(roc_csv, "w", newline="") as f:
        writer_csv = csv.writer(f)
        writer_csv.writerow(["epoch", "split", "fpr", "tpr", "auc"])

if not os.path.exists(cm_csv):
    with open(cm_csv, "w", newline="") as f:
        writer_csv = csv.writer(f)
        writer_csv.writerow(["epoch", "split", "tn", "fp", "fn", "tp"])

# Load label encoder
label_encoder = joblib.load("label_encoder_afaan_oromo.pkl")
print("Type:", type(label_encoder))
print("Classes:", label_encoder.classes_)
print("Class → Value mapping:")
for idx, cls in enumerate(label_encoder.classes_):
    print(f"{cls} → {idx}")

# Load embeddings
embedding_df = pd.read_csv("embedding_df.csv")


def plot_roc_curve(y_true, y_prob, title="ROC Curve"):
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    auc = roc_auc_score(y_true, y_prob)
    fig, ax = plt.subplots()
    ax.plot(fpr, tpr, color="blue", lw=2, label=f"AUC = {auc:.5f}")
    ax.plot([0, 1], [0, 1], color="red", lw=2, linestyle="--", label="Random Guess")
    ax.set_xlabel("False Positive Rate (1 - Specificity)")
    ax.set_ylabel("True Positive Rate (Recall)")
    ax.set_title(title)
    ax.legend(loc="lower right")
    ax.grid(True)
    return fig


def remove_outliers_mahalanobis(df, label_col="label", z_thresh=0.999, save_path="Outlier_cleaned_amharic_embeddings.csv"):
    embedding_cols = [c for c in df.columns if c != label_col]
    cleaned_parts = []

    for label in df[label_col].unique():
        class_data = df[df[label_col] == label]
        X = class_data[embedding_cols].values
        mean_vec = np.mean(X, axis=0)
        cov_matrix = np.cov(X, rowvar=False)
        cov_inv = np.linalg.pinv(cov_matrix)
        dists = np.array([mahalanobis(x, mean_vec, cov_inv) for x in X])
        dof = X.shape[1]
        cutoff = np.sqrt(chi2.ppf(z_thresh, dof))
        mask = dists < cutoff
        removed = np.sum(~mask)
        print(f"Class {label}: removed {removed} outliers / {len(X)} samples")
        cleaned_parts.append(class_data[mask])

    cleaned_df = pd.concat(cleaned_parts, ignore_index=True)
    cleaned_df.to_csv(save_path, index=False)
    print(f"✅ Cleaned dataset saved to: {save_path}")
    print(f"Remaining samples after outlier removal: {len(cleaned_df)}")

    return cleaned_df



# ---------------- Data Preparation ----------------
embedding_df_clean = remove_outliers_mahalanobis(embedding_df)
print(f"Original dataset: {embedding_df.shape[0]} samples")
print(f"Cleaned dataset: {embedding_df_clean.shape[0]} samples")
# Show original class counts
print("🔹 Original class distribution:")
class_counts_before = Counter(embedding_df_clean["label"])
for label, count in class_counts_before.items():
    print(f"   {label}: {count} samples")

X = embedding_df_clean.drop(columns=["label"]).values
y = embedding_df_clean["label"].values

ros = RandomOverSampler(random_state=42)
X_bal, y_bal = ros.fit_resample(X, y)
print(f"Balanced dataset after oversampling: {X_bal.shape[0]} samples")

# Show class counts after oversampling
print("\n✅ Balanced class distribution after oversampling:")
class_counts_after = Counter(y_bal)
for label, count in class_counts_after.items():
    print(f"   {label}: {count} samples")

# 1. Load embeddings
# embedding_df = pd.read_csv("embedding_df.csv")

# X = embedding_df.drop(columns=["label"]).values
# y = embedding_df["label"].values

print(f"\n📊 Total balanced dataset size: {X_bal.shape[0]} samples")

X_train, X_temp, y_train, y_temp = train_test_split(
    X_bal, y_bal, stratify=y_bal, test_size=0.30, random_state=42
)
X_val, X_test, y_val, y_test = train_test_split(
    X_temp, y_temp, stratify=y_temp, test_size=0.50, random_state=42
)

# ---------------- Dataset ----------------
class EmbeddingDataset(Dataset):
    def __init__(self, X, y):
        self.X = torch.tensor(X, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.long)
    def __len__(self):
        return len(self.X)
    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]

train_loader = DataLoader(EmbeddingDataset(X_train, y_train), batch_size=BATCH_SIZE, shuffle=True)
val_loader = DataLoader(EmbeddingDataset(X_val, y_val), batch_size=BATCH_SIZE)
test_loader = DataLoader(EmbeddingDataset(X_test, y_test), batch_size=BATCH_SIZE)

# ---------------- MLP ----------------
class MLPClassifier(nn.Module):
    def __init__(self, input_dim, hidden_dim=256, num_classes=2):
        super().__init__()
        self.model = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(hidden_dim, num_classes)
        )
    def forward(self, x):
        return self.model(x)

model = MLPClassifier(input_dim=X.shape[1]).to(device)
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=LR)

dummy_input = torch.randn(1, X.shape[1]).to(device)
writer.add_graph(model, dummy_input)

# ---------------- Training Loop ----------------
print("🚀 Training MLP with Early Stopping...")
global_step = 0
best_val_loss = float("inf")
patience_counter = 0

for epoch in range(EPOCHS):
    # Training
    model.train()
    total_loss = 0
    all_train_preds, all_train_labels, all_train_probs = [], [], []
    for X_batch, y_batch in tqdm(train_loader, desc=f"Epoch {epoch+1}/{EPOCHS} - Training", leave=False):
        X_batch, y_batch = X_batch.to(device), y_batch.to(device)
        optimizer.zero_grad()
        outputs = model(X_batch)
        loss = criterion(outputs, y_batch)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
        probs = torch.softmax(outputs, dim=1)[:, 1].detach().cpu().numpy()
        preds = torch.argmax(outputs, dim=1).cpu().numpy()
        all_train_preds.extend(preds)
        all_train_labels.extend(y_batch.cpu().numpy())
        all_train_probs.extend(probs)
        writer.add_scalar("Loss/Train_Batch", loss.item(), global_step)
        global_step += 1

    avg_train_loss = total_loss / len(train_loader)
    train_acc = accuracy_score(all_train_labels, all_train_preds)
    train_prec = precision_score(all_train_labels, all_train_preds)
    train_rec = recall_score(all_train_labels, all_train_preds)
    train_f1 = f1_score(all_train_labels, all_train_preds)
    train_roc = roc_auc_score(all_train_labels, all_train_preds)

    # Validation
    model.eval()
    val_loss, val_preds, val_labels, val_probs = 0, [], [], []
    total_samples = 0
    with torch.no_grad():
        for X_batch, y_batch in tqdm(val_loader, desc=f"Epoch {epoch+1}/{EPOCHS} - Validation", leave=False):
            X_batch, y_batch = X_batch.to(device), y_batch.to(device)
            outputs = model(X_batch)
            loss = criterion(outputs, y_batch)
            val_loss += loss.item() * X_batch.size(0)
            total_samples += X_batch.size(0)
            preds = torch.argmax(outputs, dim=1).cpu().numpy()
            probs = torch.softmax(outputs, dim=1)[:, 1].cpu().numpy()
            val_preds.extend(preds)
            val_labels.extend(y_batch.cpu().numpy())
            val_probs.extend(probs)

    avg_val_loss = val_loss / total_samples
    val_acc = accuracy_score(val_labels, val_preds)
    val_prec = precision_score(val_labels, val_preds)
    val_rec = recall_score(val_labels, val_preds)
    val_f1 = f1_score(val_labels, val_preds)
    val_roc = roc_auc_score(val_labels, val_preds)

    # TensorBoard logging
    writer.add_scalar("Loss/Train_Epoch", avg_train_loss, epoch)
    writer.add_scalar("Loss/Val_Epoch", avg_val_loss, epoch)
    writer.add_scalar("Metrics/Train_Accuracy", train_acc, epoch)
    writer.add_scalar("Metrics/Val_Accuracy", val_acc, epoch)
    writer.add_scalar("Metrics/Train_F1", train_f1, epoch)
    writer.add_scalar("Metrics/Val_F1", val_f1, epoch)
    writer.add_scalar("Metrics/Train_ROC_AUC", train_roc, epoch)
    writer.add_scalar("Metrics/Val_ROC_AUC", val_roc, epoch)

    # ---------- CSV LOGGING ----------
    import csv
    with open(metrics_csv, "a", newline="") as f:
        writer_csv = csv.writer(f)
        writer_csv.writerow([
            epoch + 1,
            avg_train_loss, avg_val_loss,
            train_acc, val_acc,
            train_prec, val_prec,
            train_rec, val_rec,
            train_f1, val_f1,
            train_roc, val_roc
        ])

    fpr_train, tpr_train, _ = roc_curve(all_train_labels, all_train_probs)
    fpr_val, tpr_val, _ = roc_curve(val_labels, val_probs)
    with open(roc_csv, "a", newline="") as f:
        writer_csv = csv.writer(f)
        writer_csv.writerow([epoch + 1, "train", json.dumps(fpr_train.tolist()), json.dumps(tpr_train.tolist()), train_roc])
        writer_csv.writerow([epoch + 1, "val", json.dumps(fpr_val.tolist()), json.dumps(tpr_val.tolist()), val_roc])

    tn_tr, fp_tr, fn_tr, tp_tr = confusion_matrix(all_train_labels, all_train_preds).ravel()
    tn_val, fp_val, fn_val, tp_val = confusion_matrix(val_labels, val_preds).ravel()
    with open(cm_csv, "a", newline="") as f:
        writer_csv = csv.writer(f)
        writer_csv.writerow([epoch + 1, "train", tn_tr, fp_tr, fn_tr, tp_tr])
        writer_csv.writerow([epoch + 1, "val", tn_val, fp_val, fn_val, tp_val])

    # ---------- Early Stopping ----------
    print(f"Epoch {epoch+1}: TrainLoss={avg_train_loss:.4f}, ValLoss={avg_val_loss:.4f}, "
          f"TrainAcc={train_acc:.4f}, ValAcc={val_acc:.4f}, TrainF1={train_f1:.4f}, ValF1={val_f1:.4f}")
    if avg_val_loss < best_val_loss:
        best_val_loss = avg_val_loss
        patience_counter = 0
        torch.save(model.state_dict(), SAVE_PATH)
        print(f"✅ New best model saved at epoch {epoch+1}")
    else:
        patience_counter += 1
        if patience_counter >= PATIENCE:
            print("⏹ Early stopping triggered!")
            break

# ---------------- Test Evaluation ----------------
print("🔎 Loading best model for test evaluation...")
model.load_state_dict(torch.load(SAVE_PATH))
model.eval()

all_preds, all_labels, all_probs = [], [], []
test_loss = 0
with torch.no_grad():
    for X_batch, y_batch in tqdm(test_loader, desc="Testing", leave=False):
        X_batch, y_batch = X_batch.to(device), y_batch.to(device)
        outputs = model(X_batch)
        loss = criterion(outputs, y_batch)
        test_loss += loss.item() * X_batch.size(0)
        preds = torch.argmax(outputs, dim=1).cpu().numpy()
        probs = torch.softmax(outputs, dim=1)[:, 1].cpu().numpy()
        all_preds.extend(preds)
        all_labels.extend(y_batch.cpu().numpy())
        all_probs.extend(probs)

avg_test_loss = test_loss / len(test_loader.dataset)
acc = accuracy_score(all_labels, all_preds)
prec = precision_score(all_labels, all_preds)
rec = recall_score(all_labels, all_preds)
f1 = f1_score(all_labels, all_preds)
roc = roc_auc_score(all_labels, all_preds)

print(f"🎯 Test Results: Loss={avg_test_loss:.4f}, Acc={acc:.4f}, Prec={prec:.4f}, "
      f"Recall={rec:.4f}, F1={f1:.4f}, ROC_AUC={roc:.4f}")
print(classification_report(all_labels, all_preds, target_names=label_encoder.classes_))
writer.add_scalar("Loss/Test", avg_test_loss, EPOCHS+1)
writer.add_scalar("Metrics/Test_Accuracy", acc, EPOCHS+1)
writer.add_scalar("Metrics/Test_F1", f1, EPOCHS+1)
writer.add_scalar("Metrics/Test_ROC_AUC", roc, EPOCHS+1)
writer.flush()
