from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader


@dataclass
class PairDatasetConfig:
    target_len: int = 8192
    stride: int = 2
    normalize: bool = True
    aug_prob: float = 0.5
    aug_flip: bool = True
    aug_independent_roll: bool = True
    aug_roll_max: int = 256
    neg_diff_event: float = 0.7
    neg_noise: float = 0.3
    seed: int = 42


def pad_or_trim(x: np.ndarray, target_len: int, stride: int) -> np.ndarray:
    """Flatten a strain sample, take the final target_len values, then downsample."""
    x = np.asarray(x).flatten().astype(np.float32)
    n = x.shape[0]
    if n >= target_len:
        y = x[-target_len:]
    else:
        y = np.pad(x, (target_len - n, 0), mode="constant")
    if stride > 1:
        y = y[::stride]
    return y.astype(np.float32)


def load_npy_data(path: str, limit: int | None = None, mmap: bool = True) -> np.ndarray:
    print(f"[data] loading {path}")
    data = np.load(path, mmap_mode="r" if mmap else None)
    if limit is not None:
        data = data[:limit]
    return data


def shift_signal_zeros(x: np.ndarray, shift: int) -> np.ndarray:
    """Physical shift with zero padding, not circular rolling."""
    if shift == 0:
        return x
    y = np.zeros_like(x)
    if shift > 0:
        y[shift:] = x[:-shift]
    else:
        y[:shift] = x[-shift:]
    return y


def apply_augmentations(c1: np.ndarray, c2: np.ndarray, cfg: PairDatasetConfig) -> tuple[np.ndarray, np.ndarray]:
    c1 = c1.copy()
    c2 = c2.copy()

    if cfg.aug_flip:
        if c1[np.argmax(np.abs(c1))] < 0:
            c1 *= -1
        if c2[np.argmax(np.abs(c2))] < 0:
            c2 *= -1

    if np.random.rand() > cfg.aug_prob:
        return c1, c2

    if cfg.aug_roll_max > 0:
        shift1 = np.random.randint(-cfg.aug_roll_max, cfg.aug_roll_max)
        shift2 = np.random.randint(-cfg.aug_roll_max, cfg.aug_roll_max) if cfg.aug_independent_roll else shift1
        c1 = shift_signal_zeros(c1, shift1)
        c2 = shift_signal_zeros(c2, shift2)
    return c1, c2


class GWClassifierDataset(Dataset):
    """Pairwise dataset for lensed-GW verification.

    Positive pairs use matching lensed images. Negative pairs are sampled from
    mismatched lensed events or from the unlensed/noise pool.
    """

    def __init__(
        self,
        lensed_1: np.ndarray,
        lensed_2: np.ndarray,
        unlensed: np.ndarray,
        indices: Sequence[int],
        cfg: PairDatasetConfig,
        mode: str = "train",
    ) -> None:
        self.l1 = lensed_1
        self.l2 = lensed_2
        self.unl = unlensed
        self.indices = np.asarray(indices)
        self.cfg = cfg
        self.mode = mode

        total = cfg.neg_diff_event + cfg.neg_noise
        self.p_diff = cfg.neg_diff_event / total
        if mode != "train":
            self.fixed_pairs = self._generate_fixed_pairs()

    def _generate_fixed_pairs(self) -> list[dict]:
        pairs: list[dict] = []
        rng = np.random.RandomState(self.cfg.seed)
        for idx in self.indices:
            pairs.append({"type": "pos", "idx1": int(idx), "idx2": int(idx), "src2": "l2"})
            if rng.rand() < self.p_diff:
                rand_idx = int(rng.choice(self.indices))
                while rand_idx == idx:
                    rand_idx = int(rng.choice(self.indices))
                pairs.append({"type": "neg", "idx1": int(idx), "idx2": rand_idx, "src2": "l2"})
            else:
                rand_unl = int(rng.randint(0, len(self.unl)))
                pairs.append({"type": "neg", "idx1": int(idx), "idx2": rand_unl, "src2": "unl"})
        return pairs

    def __len__(self) -> int:
        return len(self.indices) * 2 if self.mode == "train" else len(self.fixed_pairs)

    def __getitem__(self, item: int):
        if self.mode == "train":
            real_idx = int(self.indices[item // 2])
            if item % 2 == 0:
                c1 = self.l1[real_idx]
                c2 = self.l2[real_idx]
                label = 1.0
            else:
                c1 = self.l1[real_idx]
                label = 0.0
                if np.random.rand() < self.p_diff:
                    rand_idx = int(np.random.choice(self.indices))
                    while rand_idx == real_idx:
                        rand_idx = int(np.random.choice(self.indices))
                    c2 = self.l2[rand_idx]
                else:
                    c2 = self.unl[np.random.randint(0, len(self.unl))]
        else:
            pair_info = self.fixed_pairs[item]
            c1 = self.l1[pair_info["idx1"]]
            c2 = self.l2[pair_info["idx2"]] if pair_info["src2"] == "l2" else self.unl[pair_info["idx2"]]
            label = 1.0 if pair_info["type"] == "pos" else 0.0

        c1 = pad_or_trim(c1, self.cfg.target_len, self.cfg.stride)
        c2 = pad_or_trim(c2, self.cfg.target_len, self.cfg.stride)

        if self.mode == "train":
            c1, c2 = apply_augmentations(c1, c2, self.cfg)

        if self.cfg.normalize:
            c1 = (c1 - c1.mean()) / (c1.std() + 1e-8)
            c2 = (c2 - c2.mean()) / (c2.std() + 1e-8)

        input_tensor = np.stack([c1, c2], axis=0).astype(np.float32)
        return torch.from_numpy(input_tensor), torch.tensor(label, dtype=torch.float32)


def make_pair_config(config: dict) -> PairDatasetConfig:
    pp = config.get("preprocess", {})
    aug = config.get("augmentation", {})
    neg = config.get("negative_sampling", {})
    return PairDatasetConfig(
        target_len=int(pp.get("target_len", 8192)),
        stride=int(pp.get("stride", 2)),
        normalize=bool(pp.get("normalize", True)),
        aug_prob=float(aug.get("prob", 0.5)),
        aug_flip=bool(aug.get("flip_peak", True)),
        aug_independent_roll=bool(aug.get("independent_roll", True)),
        aug_roll_max=int(aug.get("roll_max", 256)),
        neg_diff_event=float(neg.get("diff_event", 0.7)),
        neg_noise=float(neg.get("noise", 0.3)),
        seed=int(config.get("seed", 42)),
    )


def build_dataloaders(config: dict) -> tuple[dict[str, DataLoader], int]:
    data_cfg = config["data"]
    pair_cfg = make_pair_config(config)
    l1 = load_npy_data(data_cfg["lensed_1"])
    l2 = load_npy_data(data_cfg["lensed_2"])
    unl = load_npy_data(data_cfg["unlensed"])

    n_samples = len(l1)
    rng = np.random.RandomState(int(config.get("seed", 42)))
    indices = rng.permutation(n_samples)

    split = data_cfg.get("split", {"train": 0.8, "val": 0.1, "test": 0.1})
    n_train = int(n_samples * split.get("train", 0.8))
    n_val = int(n_samples * split.get("val", 0.1))

    train_idx = indices[:n_train]
    val_idx = indices[n_train:n_train + n_val]
    test_idx = indices[n_train + n_val:]

    datasets = {
        "train": GWClassifierDataset(l1, l2, unl, train_idx, pair_cfg, mode="train"),
        "val": GWClassifierDataset(l1, l2, unl, val_idx, pair_cfg, mode="val"),
        "test": GWClassifierDataset(l1, l2, unl, test_idx, pair_cfg, mode="test"),
    }
    tr = config.get("training", {})
    batch_size = int(tr.get("batch_size", 64))
    num_workers = int(tr.get("num_workers", 4))
    loaders = {
        phase: DataLoader(
            ds,
            batch_size=batch_size,
            shuffle=(phase == "train"),
            num_workers=num_workers,
            pin_memory=True,
        )
        for phase, ds in datasets.items()
    }
    return loaders, n_samples
