from __future__ import annotations

from pathlib import Path
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, roc_auc_score, classification_report


def evaluate(model, dataloader, device, output_dir="outputs"):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    model.eval()
    labels_all, preds_all, scores_all = [], [], []
    with torch.no_grad():
        for images, labels in dataloader:
            images = images.to(device)
            outputs = model(images)
            probs = nn.functional.softmax(outputs, dim=1)[:, 1]
            preds = torch.argmax(outputs, dim=1)
            labels_all.extend(labels.numpy())
            preds_all.extend(preds.cpu().numpy())
            scores_all.extend(probs.cpu().numpy())
    acc = accuracy_score(labels_all, preds_all)
    auc = roc_auc_score(labels_all, scores_all)
    report = classification_report(labels_all, preds_all)
    (output_dir / "classification_report.txt").write_text(f"acc={acc:.6f}\nauc={auc:.6f}\n\n{report}\n", encoding="utf-8")
    print(f"[SEMD test] acc={acc:.4f} auc={auc:.4f}")
    return {"acc": acc, "auc": auc}
