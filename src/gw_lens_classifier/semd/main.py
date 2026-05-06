from __future__ import annotations

from pathlib import Path
import torch
from torch.utils.data import DataLoader

from gw_lens_classifier.semd.dataset import load_data, LensedDataset, get_train_transforms, get_val_transforms
from gw_lens_classifier.semd.model import get_deit_tiny_distilled_enhanced
from gw_lens_classifier.semd.train import train
from gw_lens_classifier.semd.evaluate import evaluate
from gw_lens_classifier.semd.utils import set_seed


def run_semd(config: dict):
    set_seed(int(config.get("seed", 42)))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    img_root = Path(config["images"]["root"])
    data_dirs = {"lensed": str(img_root / "lensed"), "unlensed": str(img_root / "unlensed")}
    splits = load_data(data_dirs, split_ratios=(0.75, 0.125, 0.125), random_seed=int(config.get("seed", 42)))
    image_size = int(config.get("images", {}).get("image_size", 224))
    train_transform = get_train_transforms(image_size)
    val_transform = get_val_transforms(image_size)

    training = config.get("training", {})
    dataloaders = {}
    for phase in ["train", "val", "test"]:
        paths, labels = splits[phase]
        ds = LensedDataset(paths, labels, transform=train_transform if phase == "train" else val_transform)
        dataloaders[phase] = DataLoader(
            ds,
            batch_size=int(training.get("batch_size", 32)),
            shuffle=(phase == "train"),
            num_workers=int(training.get("num_workers", 4)),
            pin_memory=True,
        )

    model_cfg = config.get("model", {})
    model = get_deit_tiny_distilled_enhanced(
        num_classes=2,
        pretrained=bool(model_cfg.get("pretrained", True)),
        hidden_dim=int(model_cfg.get("hidden_dim", 512)),
        dropout_rate=float(model_cfg.get("dropout_rate", 0.5)),
        freeze_backbone=bool(model_cfg.get("freeze_backbone", False)),
    ).to(device)

    model_name = config.get("experiment_name", "semd_model")
    best_model_path = train(
        model,
        {"train": dataloaders["train"], "val": dataloaders["val"]},
        device,
        num_epochs=int(training.get("epochs", 50)),
        learning_rate=float(training.get("lr", 1e-4)),
        checkpoint_dir=config.get("output", {}).get("checkpoint_dir", "checkpoints"),
        model_name=model_name,
    )
    model.load_state_dict(torch.load(best_model_path, map_location=device))
    return evaluate(model, dataloaders["test"], device, output_dir=config.get("output", {}).get("output_dir", f"outputs/{model_name}"))
