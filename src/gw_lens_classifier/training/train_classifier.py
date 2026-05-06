from __future__ import annotations

from pathlib import Path
import csv
import time
import random
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.metrics import accuracy_score, roc_auc_score

from gw_lens_classifier.data import build_dataloaders
from gw_lens_classifier.models.pi_resnet import PIResNetPairClassifier


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def train_epoch(model, dataloader, criterion, optimizer, device, grad_clip: float | None = 1.0):
    model.train()
    running_loss = 0.0
    all_preds, all_labels = [], []
    for inputs, labels in dataloader:
        inputs, labels = inputs.to(device), labels.to(device).float()
        optimizer.zero_grad()
        logits = model(inputs).squeeze(1)
        loss = criterion(logits, labels)
        loss.backward()
        if grad_clip is not None:
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=grad_clip)
        optimizer.step()
        running_loss += loss.item() * inputs.size(0)
        probs = torch.sigmoid(logits).detach().cpu().numpy()
        preds = (probs > 0.5).astype(int)
        all_preds.extend(preds)
        all_labels.extend(labels.cpu().numpy())
    return running_loss / len(dataloader.dataset), accuracy_score(all_labels, all_preds)


def eval_epoch(model, dataloader, criterion, device):
    model.eval()
    running_loss = 0.0
    all_preds, all_labels, all_probs = [], [], []
    with torch.no_grad():
        for inputs, labels in dataloader:
            inputs, labels = inputs.to(device), labels.to(device).float()
            logits = model(inputs).squeeze(1)
            loss = criterion(logits, labels)
            running_loss += loss.item() * inputs.size(0)
            probs = torch.sigmoid(logits).cpu().numpy()
            preds = (probs > 0.5).astype(int)
            all_probs.extend(probs)
            all_preds.extend(preds)
            all_labels.extend(labels.cpu().numpy())
    auc = roc_auc_score(all_labels, all_probs) if len(set(all_labels)) > 1 else float("nan")
    return running_loss / len(dataloader.dataset), accuracy_score(all_labels, all_preds), auc


def run_training(config: dict) -> Path:
    seed = int(config.get("seed", 42))
    set_seed(seed)

    output_dir = Path(config.get("output", {}).get("run_dir", "runs/classifier"))
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "checkpoints").mkdir(exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[train] device={device}")

    dataloaders, n_samples = build_dataloaders(config)
    print(f"[train] n_lensed_events={n_samples}")

    model_cfg = config.get("model", {})
    model = PIResNetPairClassifier(
        d_model=int(model_cfg.get("d_model", 256)),
        width_scale=float(model_cfg.get("width_scale", 4.0)),
        use_snake=bool(model_cfg.get("use_snake", False)),
        use_se=bool(model_cfg.get("use_se", True)),
        use_physics_fusion=bool(model_cfg.get("use_physics_fusion", True)),
        dropout_rate=float(model_cfg.get("dropout_rate", 0.3)),
    ).to(device)

    train_cfg = config.get("training", {})
    criterion = nn.BCEWithLogitsLoss()
    optimizer = optim.AdamW(
        model.parameters(),
        lr=float(train_cfg.get("lr", 1e-4)),
        weight_decay=float(train_cfg.get("weight_decay", 1e-4)),
    )
    epochs = int(train_cfg.get("epochs", 300))
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-6)
    grad_clip = train_cfg.get("grad_clip", 1.0)

    metrics_path = output_dir / "metrics.csv"
    best_val_acc = 0.0
    best_val_auc = -float("inf")
    best_model_path = output_dir / "checkpoints" / "best_model.pt"
    start = time.time()

    with open(metrics_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["epoch", "train_loss", "train_acc", "val_loss", "val_acc", "val_auc", "lr"])
        writer.writeheader()
        for epoch in range(1, epochs + 1):
            tr_loss, tr_acc = train_epoch(model, dataloaders["train"], criterion, optimizer, device, grad_clip)
            va_loss, va_acc, va_auc = eval_epoch(model, dataloaders["val"], criterion, device)
            scheduler.step()

            row = {
                "epoch": epoch,
                "train_loss": tr_loss,
                "train_acc": tr_acc,
                "val_loss": va_loss,
                "val_acc": va_acc,
                "val_auc": va_auc,
                "lr": scheduler.get_last_lr()[0],
            }
            writer.writerow(row)
            f.flush()

            save_metric = config.get("training", {}).get("save_metric", "val_acc")
            improved = (va_auc > best_val_auc) if save_metric == "val_auc" else (va_acc > best_val_acc)
            if improved:
                best_val_acc = max(best_val_acc, va_acc)
                best_val_auc = max(best_val_auc, va_auc)
                torch.save({"model_state_dict": model.state_dict(), "config": config, "epoch": epoch}, best_model_path)

            print(f"Ep {epoch:03d}: TrLoss={tr_loss:.4f} Acc={tr_acc:.4f} | ValLoss={va_loss:.4f} Acc={va_acc:.4f} AUC={va_auc:.4f}")

    elapsed_min = (time.time() - start) / 60
    print(f"[train] done in {elapsed_min:.1f} min. best checkpoint: {best_model_path}")

    # Final test with the best checkpoint.
    ckpt = torch.load(best_model_path, map_location=device)
    model.load_state_dict(ckpt["model_state_dict"])
    test_loss, test_acc, test_auc = eval_epoch(model, dataloaders["test"], criterion, device)
    with open(output_dir / "test_results.txt", "w", encoding="utf-8") as f:
        f.write(f"test_loss={test_loss:.6f}\n")
        f.write(f"test_acc={test_acc:.6f}\n")
        f.write(f"test_auc={test_auc:.6f}\n")
    print(f"[test] loss={test_loss:.4f} acc={test_acc:.4f} auc={test_auc:.4f}")
    return best_model_path
