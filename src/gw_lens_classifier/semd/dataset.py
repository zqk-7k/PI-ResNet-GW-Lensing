from __future__ import annotations

from pathlib import Path
import random
from PIL import Image
import torch
from torch.utils.data import Dataset
from torchvision import transforms

IMG_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


def _list_images(path: str | Path) -> list[Path]:
    path = Path(path)
    return sorted([p for p in path.rglob("*") if p.suffix.lower() in IMG_EXTS])


def _split_class(paths: list[Path], ratios=(0.75, 0.125, 0.125), seed: int = 42):
    rng = random.Random(seed)
    items = list(paths)
    rng.shuffle(items)
    n = len(items)
    n_train = int(n * ratios[0])
    n_val = int(n * ratios[1])
    return items[:n_train], items[n_train:n_train + n_val], items[n_train + n_val:]


def load_data(data_dirs: dict[str, str], split_ratios=(0.75, 0.125, 0.125), random_seed: int = 42):
    lensed = _list_images(data_dirs["lensed"])
    unlensed = _list_images(data_dirs["unlensed"])
    if not lensed or not unlensed:
        raise FileNotFoundError(f"No images found. lensed={data_dirs['lensed']} unlensed={data_dirs['unlensed']}")

    l_tr, l_va, l_te = _split_class(lensed, split_ratios, random_seed)
    u_tr, u_va, u_te = _split_class(unlensed, split_ratios, random_seed + 1)

    def merge(pos, neg):
        paths = [str(p) for p in pos] + [str(p) for p in neg]
        labels = [1] * len(pos) + [0] * len(neg)
        pairs = list(zip(paths, labels))
        random.Random(random_seed).shuffle(pairs)
        paths, labels = zip(*pairs)
        return list(paths), list(labels)

    return {
        "train": merge(l_tr, u_tr),
        "val": merge(l_va, u_va),
        "test": merge(l_te, u_te),
    }


class LensedDataset(Dataset):
    def __init__(self, paths: list[str], labels: list[int], transform=None):
        self.paths = paths
        self.labels = labels
        self.transform = transform

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        img = Image.open(self.paths[idx]).convert("RGB")
        if self.transform is not None:
            img = self.transform(img)
        return img, torch.tensor(self.labels[idx], dtype=torch.long)


def get_train_transforms(image_size: int = 224):
    return transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.RandomResizedCrop(image_size, scale=(0.95, 1.0)),
        transforms.ToTensor(),
        transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
    ])


def get_val_transforms(image_size: int = 224):
    return transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
    ])
