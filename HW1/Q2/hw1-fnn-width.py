# QUESTION 2 -> Exercise 2
# GROUP 2


#!/usr/bin/env python3
import os
import importlib.util
import torch
from torch.utils.data import DataLoader
import torch.nn as nn
import matplotlib
from matplotlib import pyplot as plt
import pandas as pd
import sys
sys.path.append(os.path.abspath(".."))
import utils

matplotlib.use("Agg")

spec = importlib.util.spec_from_file_location("hw1_ffn_module", "hw1-ffn.py")
hw1_ffn = importlib.util.module_from_spec(spec)
spec.loader.exec_module(hw1_ffn)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(BASE_DIR, "width_results")
os.makedirs(OUT_DIR, exist_ok=True)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# hyperparameters
OPTIMIZER = "adam"
ACTIVATION = "tanh"
BATCH_SIZE = 64
EPOCHS = 30
LR_LIST = [0.0005, 0.001, 0.005, 0.01]
WIDTHS = [16, 32, 64, 128, 256]
DROPOUT_VAL = 0.3
L2_VAL = 1e-4

data = utils.load_dataset("../emnist-letters.npz")


def train_width(data, width, lr, dropout, l2, optimizer_name=OPTIMIZER, activation=ACTIVATION):
    dataset = utils.ClassificationDataset(data)
    train_loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True,
                              generator=torch.Generator().manual_seed(42))

    train_X, train_y = dataset.X.to(DEVICE), dataset.y.to(DEVICE)
    dev_X, dev_y = dataset.dev_X.to(DEVICE), dataset.dev_y.to(DEVICE)
    test_X, test_y = dataset.test_X.to(DEVICE), dataset.test_y.to(DEVICE)

    n_classes = torch.unique(dataset.y).shape[0]
    n_feats = dataset.X.shape[1]

    model = hw1_ffn.FeedforwardNetwork(
        n_classes=n_classes,
        n_features=n_feats,
        hidden_size=width,
        layers=1,
        activation_type=activation,
        dropout=dropout
    ).to(DEVICE)

    optim_cls = {"adam": torch.optim.Adam, "sgd": torch.optim.SGD}[optimizer_name]
    optimizer = optim_cls(model.parameters(), lr=lr, weight_decay=l2)
    criterion = nn.CrossEntropyLoss()

    best_val_acc = 0.0
    best_val_epoch = 0

    train_curve = []          
    val_curve = []            
    val_loss_curve = []       
    train_acc_curve = []      

    for ep in range(1, EPOCHS + 1):
        model.train()
        total_loss = 0.0
        batches = 0

        for X_batch, y_batch in train_loader:
            X_batch, y_batch = X_batch.to(DEVICE), y_batch.to(DEVICE)
            loss = hw1_ffn.train_batch(X_batch, y_batch, model, optimizer, criterion)
            total_loss += loss
            batches += 1

        avg_train_loss = total_loss / max(1, batches)
        train_curve.append(avg_train_loss)

        
        model.eval()
        train_loss_eval, train_acc = hw1_ffn.evaluate(model, train_X, train_y, criterion)
        val_loss_eval, val_acc = hw1_ffn.evaluate(model, dev_X, dev_y, criterion)

        val_curve.append(val_acc)
        val_loss_curve.append(val_loss_eval)
        train_acc_curve.append(train_acc)

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_val_epoch = ep

    _, final_train_acc = hw1_ffn.evaluate(model, train_X, train_y, criterion)
    _, final_val_acc = hw1_ffn.evaluate(model, dev_X, dev_y, criterion)
    _, test_acc = hw1_ffn.evaluate(model, test_X, test_y, criterion)

    return {
        "width": width,
        "lr": lr,
        "dropout": dropout,
        "l2": l2,
        "optimizer": optimizer_name,
        "activation": activation,
        "best_val_acc": best_val_acc,
        "best_val_epoch": best_val_epoch,
        "final_train_acc": final_train_acc,
        "final_val_acc": final_val_acc,
        "test_acc": test_acc,
        "train_curve": train_curve,
        "val_curve": val_curve,
        "val_loss_curve": val_loss_curve,
        "train_acc_curve": train_acc_curve
    }


# grid search
all_results = []
for width in WIDTHS:
    for lr in LR_LIST:
        for dropout in [0.0, DROPOUT_VAL]:
            for l2 in [0.0, L2_VAL]:
                print(f"Width={width} | Learning Rate={lr} | Dropout={dropout} | l2={l2}")
                res = train_width(data, width, lr, dropout, l2)
                all_results.append(res)

csv_rows = []
for r in all_results:
    row = {k: r[k] for k in r if k not in ("train_curve", "val_curve", "val_loss_curve", "train_acc_curve")}
    csv_rows.append(row)

df = pd.DataFrame(csv_rows)
df.to_csv(os.path.join(OUT_DIR, "grid_results.csv"), index=False)
print("Saved grid results to:", os.path.join(OUT_DIR, "grid_results.csv"))

best_per_width = df.loc[df.groupby("width")["best_val_acc"].idxmax()]
best_per_width.to_csv(os.path.join(OUT_DIR, "best_per_width.csv"), index=False)
print("Saved best-per-width to:", os.path.join(OUT_DIR, "best_per_width.csv"))


# Best model
best_idx = df["best_val_acc"].idxmax()
best_row = df.loc[best_idx]
print("\nBest width:")
print(best_row)

best_config = all_results[best_idx]
best_train_curve = best_config["train_curve"]
best_val_curve = best_config["val_curve"]
best_val_loss_curve = best_config["val_loss_curve"]
best_train_acc_curve = best_config["train_acc_curve"]

pd.DataFrame({
    "epoch": list(range(1, len(best_train_curve)+1)),
    "train_loss": best_train_curve,
    "val_loss": best_val_loss_curve,
    "train_acc": best_train_acc_curve,
    "val_acc": best_val_curve
}).to_csv(os.path.join(OUT_DIR, "best_model_curves.csv"), index=False)


epochs_range = list(range(1, EPOCHS + 1))

# Plot Loss (2.b)
hw1_ffn.plot(epochs_range, {"Train Loss": best_config["train_curve"], "Val Loss": best_config["val_loss_curve"]},
     filename=os.path.join(OUT_DIR, "best_model_loss.pdf"))

# Plot Accuracy (2.b)
hw1_ffn.plot(epochs_range, {"Train Acc": best_config["train_acc_curve"], "Val Acc": best_config["val_curve"]},
     filename=os.path.join(OUT_DIR, "best_model_accuracy.pdf"))

#Plot train acc vs width (2.c)
plt.figure()
plt.plot(best_per_width["width"], best_per_width["final_train_acc"])
plt.xlabel("Hidden Layer Width")
plt.ylabel("Final Training Accuracy")
plt.title("Final Training Accuracy vs Width")
plt.savefig(os.path.join(OUT_DIR, "final_train_acc_vs_width.pdf"))



