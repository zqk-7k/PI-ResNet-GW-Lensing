#!/usr/bin/env python
from __future__ import annotations

import argparse
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import stft

from gw_lens_classifier.utils.config import load_config, apply_overrides
from gw_lens_classifier.data import pad_or_trim


def make_spectrogram(x, fs=4096):
    f, t, z = stft(x, fs=fs, nperseg=256, noverlap=192)
    return np.log1p(np.abs(z))


def save_pair_image(x1, x2, out_path: Path, fs: int, target_len: int = 8192, stride: int = 2):
    x1 = pad_or_trim(x1, target_len, stride)
    x2 = pad_or_trim(x2, target_len, stride)
    s1 = make_spectrogram(x1, fs=fs)
    s2 = make_spectrogram(x2, fs=fs)
    fig, axes = plt.subplots(2, 1, figsize=(3.2, 3.2), dpi=100)
    for ax, s in zip(axes, [s1, s2]):
        ax.imshow(s, aspect="auto", origin="lower", cmap="viridis")
        ax.axis("off")
    plt.subplots_adjust(left=0, right=1, bottom=0, top=1, hspace=0.02)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight", pad_inches=0)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Create two-panel spectrogram images for SEMD baseline")
    parser.add_argument("--config", required=True)
    parser.add_argument("overrides", nargs="*")
    args = parser.parse_args()
    cfg = apply_overrides(load_config(args.config), args.overrides)

    arrays = cfg["arrays"]
    img_cfg = cfg.get("images", {})
    fs = int(img_cfg.get("sample_rate", 4096))
    max_pairs = int(img_cfg.get("max_pairs", 20000))
    image_root = Path(img_cfg["root"])

    l1 = np.load(arrays["lensed_1"], mmap_mode="r")
    l2 = np.load(arrays["lensed_2"], mmap_mode="r")
    unl = np.load(arrays["unlensed"], mmap_mode="r")
    n = min(len(l1), len(l2), max_pairs)
    rng = np.random.RandomState(int(cfg.get("seed", 42)))

    print(f"[preprocess] writing {n} positive and {n} negative images to {image_root}")
    for i in range(n):
        save_pair_image(l1[i], l2[i], image_root / "lensed" / f"pos_{i:06d}.png", fs)
        if rng.rand() < 0.5:
            j = int(rng.randint(0, len(l2)))
            while j == i:
                j = int(rng.randint(0, len(l2)))
            neg2 = l2[j]
        else:
            neg2 = unl[int(rng.randint(0, len(unl)))]
        save_pair_image(l1[i], neg2, image_root / "unlensed" / f"neg_{i:06d}.png", fs)


if __name__ == "__main__":
    main()
