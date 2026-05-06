from __future__ import annotations

import torch
import torch.nn as nn


class Snake(nn.Module):
    """Snake activation retained for ablation only."""

    def __init__(self, in_features: int | None = None, alpha: float = 1.0):
        super().__init__()
        self.alpha = nn.Parameter(torch.tensor(alpha, dtype=torch.float32))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        alpha = self.alpha
        return x + (1.0 / (alpha + 1e-9)) * torch.pow(torch.sin(alpha * x), 2)


class SEBlock1D(nn.Module):
    def __init__(self, channels: int, reduction: int = 4):
        super().__init__()
        hidden = max(channels // reduction, 1)
        self.fc = nn.Sequential(
            nn.Linear(channels, hidden, bias=False),
            nn.ReLU(),
            nn.Linear(hidden, channels, bias=False),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, _ = x.size()
        y = x.mean(dim=2)
        y = self.fc(y).view(b, c, 1)
        return x * y


class ResidualBlock1D(nn.Module):
    def __init__(self, dim: int, kernel_size: int = 15, alpha: float = 1.0, use_snake: bool = False, use_se: bool = True):
        super().__init__()
        pad = kernel_size // 2
        activation_layer = Snake(dim, alpha) if use_snake else nn.ReLU()
        se_layer = SEBlock1D(dim) if use_se else nn.Identity()
        self.conv = nn.Sequential(
            nn.Conv1d(dim, dim, kernel_size=kernel_size, padding=pad),
            nn.BatchNorm1d(dim),
            activation_layer,
            nn.Conv1d(dim, dim, kernel_size=kernel_size, padding=pad),
            nn.BatchNorm1d(dim),
            se_layer,
        )
        self.act = Snake(dim, alpha) if use_snake else nn.ReLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(x + self.conv(x))


class PIResNetPairClassifier(nn.Module):
    """1D Siamese PI-ResNet for lensed-GW pair classification.

    Physics-Fusion uses [f1 * f2, |f1 - f2|], matching the Hadamard-product
    and absolute-difference fusion used in the manuscript.
    """

    def __init__(
        self,
        d_model: int = 256,
        width_scale: float = 4.0,
        use_snake: bool = False,
        use_se: bool = True,
        use_physics_fusion: bool = True,
        dropout_rate: float = 0.3,
    ) -> None:
        super().__init__()
        self.use_physics_fusion = use_physics_fusion
        base = int(32 * width_scale)

        def get_act(dim: int):
            return Snake(dim) if use_snake else nn.ReLU()

        self.stem = nn.Sequential(
            nn.Conv1d(1, base, kernel_size=15, stride=2, padding=7),
            nn.BatchNorm1d(base),
            get_act(base),
            nn.MaxPool1d(kernel_size=3, stride=2, padding=1),
        )
        self.stage1 = nn.Sequential(
            ResidualBlock1D(base, kernel_size=15, use_snake=use_snake, use_se=use_se),
            ResidualBlock1D(base, kernel_size=15, use_snake=use_snake, use_se=use_se),
            nn.Conv1d(base, base * 2, kernel_size=11, stride=2, padding=5),
            nn.BatchNorm1d(base * 2),
            get_act(base * 2),
            ResidualBlock1D(base * 2, kernel_size=11, use_snake=use_snake, use_se=use_se),
        )
        self.stage2 = nn.Sequential(
            ResidualBlock1D(base * 2, kernel_size=11, use_snake=use_snake, use_se=use_se),
            ResidualBlock1D(base * 2, kernel_size=11, use_snake=use_snake, use_se=use_se),
            nn.Conv1d(base * 2, base * 4, kernel_size=9, stride=2, padding=4),
            nn.BatchNorm1d(base * 4),
            get_act(base * 4),
            ResidualBlock1D(base * 4, kernel_size=9, use_snake=use_snake, use_se=use_se),
        )
        self.stage3 = nn.Sequential(
            nn.Conv1d(base * 4, base * 8, kernel_size=9, stride=2, padding=4),
            nn.BatchNorm1d(base * 8),
            get_act(base * 8),
            ResidualBlock1D(base * 8, kernel_size=7, use_snake=use_snake, use_se=use_se),
        )

        self.avg_pool = nn.AdaptiveAvgPool1d(1)
        self.max_pool = nn.AdaptiveMaxPool1d(1)
        final_ch = base * 8 * 2
        combined_ch = final_ch * 2
        self.head = nn.Sequential(
            nn.Linear(combined_ch, d_model),
            get_act(d_model),
            nn.Dropout(dropout_rate),
            nn.Linear(d_model, 1),
        )

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        out = self.stage3(self.stage2(self.stage1(self.stem(x))))
        return torch.cat([self.avg_pool(out).squeeze(-1), self.max_pool(out).squeeze(-1)], dim=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x1 = x[:, 0:1, :]
        x2 = x[:, 1:2, :]
        f1 = self.encode(x1)
        f2 = self.encode(x2)
        if self.use_physics_fusion:
            combined = torch.cat([f1 * f2, torch.abs(f1 - f2)], dim=1)
        else:
            combined = torch.cat([f1, f2], dim=1)
        return self.head(combined)


# Backward-compatible name from legacy scripts.
BinaryPeriodicResNet1D_Ablation = PIResNetPairClassifier
