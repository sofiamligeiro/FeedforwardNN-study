# QUESTION 2 -> Exercise 3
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
OUT_DIR = os.path.join(BASE_DIR, "depth_results")
os.makedirs(OUT_DIR, exist_ok=True)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# best hyperparameters obtained for width=32
OPTIMIZER = "adam"
ACTIVATION = "tanh"
WIDTH = 32
LR = 0.001
DROPOUT = 0.0
L2 = 0.0001
BATCH_SIZE = 64
EPOCHS = 30
DEPTHS = [1, 3, 5, 7, 9]

data = utils.load_dataset("../emnist-letters.npz")


def train_depth(data, layers):
    dataset = utils.ClassificationDataset(data)
    train_loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True)

    train_X, train_y = dataset.X.to(DEVICE), dataset.y.to(DEVICE)
    dev_X, dev_y = dataset.dev_X.to(DEVICE), dataset.dev_y.to(DEVICE)
    test_X, test_y = dataset.test_X.to(DEVICE), dataset.test_y.to(DEVICE)

    n_classes = torch.unique(dataset.y).shape[0]
    n_feats = dataset.X.shape[1]

    model = hw1_ffn.FeedforwardNetwork(
        n_classes=n_classes,
        n_features=n_feats,
        hidden_size=WIDTH,
        layers=layers,
        activation_type=ACTIVATION,
        dropout=DROPOUT
    ).to(DEVICE)

    optimizer_cls = {"adam": torch.optim.Adam, "sgd": torch.optim.SGD}[OPTIMIZER]
    optimizer = optimizer_cls(model.parameters(), lr=LR, weight_decay=L2)
    criterion = nn.CrossEntropyLoss()

    best_val_acc = 0
    best_val_epoch = 0
    train_loss_curve = []
    val_loss_curve = []
    train_acc_curve = []
    val_acc_curve = []


    for ep in range(1, EPOCHS + 1):
        model.train()
        total_loss = 0
        batches = 0

        for X_batch, y_batch in train_loader:
            X_batch, y_batch = X_batch.to(DEVICE), y_batch.to(DEVICE)
            loss = hw1_ffn.train_batch(X_batch, y_batch, model, optimizer, criterion)
            total_loss += loss
            batches += 1

        avg_train_loss = total_loss / batches
        train_loss_curve.append(avg_train_loss)

        model.eval()

        val_loss, val_acc = hw1_ffn.evaluate(model, dev_X, dev_y, criterion)
        train_loss, train_acc = hw1_ffn.evaluate(model, train_X, train_y, criterion)

        val_loss_curve.append(val_loss)
        val_acc_curve.append(val_acc)
        train_acc_curve.append(train_acc)

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_val_epoch = ep


    _, final_train_acc = hw1_ffn.evaluate(model, train_X, train_y, criterion)
    _, final_val_acc = hw1_ffn.evaluate(model, dev_X, dev_y, criterion)
    _, test_acc = hw1_ffn.evaluate(model, test_X, test_y, criterion)

    return {
        "layers": layers,
        "best_val_acc": best_val_acc,
        "best_val_epoch": best_val_epoch,
        "final_train_acc": final_train_acc,
        "final_val_acc": final_val_acc,
        "test_acc": test_acc,
        "train_loss_curve": train_loss_curve,
        "val_loss_curve": val_loss_curve,
        "train_acc_curve": train_acc_curve,
        "val_acc_curve": val_acc_curve
    }


results = []
for L in DEPTHS:
    print(f"Training model with depth L={L}")
    res = train_depth(data, L)
    results.append(res)

df = pd.DataFrame(results)
df.to_csv(os.path.join(OUT_DIR, "depth_results.csv"), index=False)


# best model 
best_row = df.loc[df["best_val_acc"].idxmax()]
best_L = int(best_row["layers"])

print("\nBest depth:", best_L)
print(best_row)

best_res = next(r for r in results if r["layers"] == best_L)

epochs_range = list(range(1, EPOCHS + 1))

# Plot Loss (3.b)
hw1_ffn.plot(
    epochs_range,
    {"Train Loss": best_res["train_loss_curve"], "Val Loss": best_res["val_loss_curve"]},
    filename=os.path.join(OUT_DIR, f"loss_curves_L{best_L}.pdf")
)

# Plot Accuracy (3.b)
hw1_ffn.plot(
    epochs_range,
    {"Train Acc": best_res["train_acc_curve"], "Val Acc": best_res["val_acc_curve"]},
    filename=os.path.join(OUT_DIR, f"accuracy_curves_L{best_L}.pdf")
)

#Plot train acc vs depth (3.c)
plt.figure()
plt.plot(df["layers"], df["final_train_acc"], marker="o")
plt.xlabel("Depth")
plt.ylabel("Final Training Accuracy")
plt.title("Training Accuracy vs Depth")
plt.savefig(os.path.join(OUT_DIR, "train_acc_vs_depth.pdf"))

print("\nAll results saved in depth_results")
