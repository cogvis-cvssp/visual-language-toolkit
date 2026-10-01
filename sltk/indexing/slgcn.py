"""SL-GCN encoder (Jiang et al., "Skeleton Aware Multi-modal Sign Language
Recognition", CVPRW 2021) for the 50-joint IPN input.

Ported from the ``ipn`` package (index-model repo). Parameter and buffer names
match the training code, so the released weights load with ``strict=True``.
The training-only DropBlock regularisers of the original are omitted; they are
the identity at inference.
"""

from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn as nn

from sltk.indexing.graph import NUM_JOINTS, adjacency


def conv_init(conv: nn.Module) -> None:
    nn.init.kaiming_normal_(conv.weight, mode="fan_out")  # type: ignore[arg-type]
    nn.init.constant_(conv.bias, 0)  # type: ignore[arg-type]


def bn_init(bn: nn.Module, scale: float) -> None:
    nn.init.constant_(bn.weight, scale)  # type: ignore[arg-type]
    nn.init.constant_(bn.bias, 0)  # type: ignore[arg-type]


class unit_tcn(nn.Module):
    """Temporal convolution + batch norm."""

    def __init__(
        self, in_channels: int, out_channels: int, kernel_size: int = 9, stride: int = 1
    ) -> None:
        super().__init__()
        pad = (kernel_size - 1) // 2
        self.conv = nn.Conv2d(
            in_channels, out_channels, (kernel_size, 1), padding=(pad, 0), stride=(stride, 1)
        )
        self.bn = nn.BatchNorm2d(out_channels)
        conv_init(self.conv)
        bn_init(self.bn, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.bn(self.conv(x))


class unit_gcn(nn.Module):
    """Decoupled graph convolution with a learnable adjacency per channel group."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        A: np.ndarray,
        groups: int,
        num_point: int,
        num_subset: int = 3,
    ) -> None:
        super().__init__()
        self.out_channels = out_channels
        self.num_point = num_point
        self.groups = groups
        self.num_subset = num_subset
        self.DecoupleA = nn.Parameter(
            torch.tensor(A.reshape(3, 1, num_point, num_point), dtype=torch.float32).repeat(
                1, groups, 1, 1
            )
        )
        if in_channels != out_channels:
            self.down = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, 1), nn.BatchNorm2d(out_channels)
            )
        else:
            self.down = lambda x: x  # type: ignore[assignment]
        self.bn0 = nn.BatchNorm2d(out_channels * num_subset)
        self.bn = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU()

        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                conv_init(m)
            elif isinstance(m, nn.BatchNorm2d):
                bn_init(m, 1)
        bn_init(self.bn, 1e-6)

        self.Linear_weight = nn.Parameter(torch.zeros(in_channels, out_channels * num_subset))
        nn.init.normal_(self.Linear_weight, 0, math.sqrt(0.5 / (out_channels * num_subset)))
        self.Linear_bias = nn.Parameter(torch.full((1, out_channels * num_subset, 1, 1), 1e-6))
        self.register_buffer("eyes", torch.eye(num_point).repeat(out_channels, 1, 1))

    def norm(self, A: torch.Tensor) -> torch.Tensor:
        """Column-normalise each channel's adjacency."""
        b, c, h, w = A.size()
        A = A.view(c, self.num_point, self.num_point)
        D = (torch.sum(A, 1).view(c, 1, self.num_point) + 0.001) ** (-1)
        return torch.bmm(A, self.eyes * D).view(b, c, h, w)  # type: ignore[operator]

    def forward(self, x0: torch.Tensor) -> torch.Tensor:
        learn_A = self.DecoupleA.repeat(1, self.out_channels // self.groups, 1, 1)
        norm_A = torch.cat([self.norm(learn_A[i : i + 1]) for i in range(3)], 0)

        x = torch.einsum("nctw,cd->ndtw", (x0, self.Linear_weight)).contiguous() + self.Linear_bias
        x = self.bn0(x)
        n, kc, t, v = x.size()
        x = x.view(n, self.num_subset, kc // self.num_subset, t, v)
        x = torch.einsum("nkctv,kcvw->nctw", (x, norm_A))
        x = self.bn(x)
        x += self.down(x0)
        return self.relu(x)


class TCN_GCN_unit(nn.Module):
    """Graph conv, spatial/temporal/channel attention, temporal conv, residual."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        A: np.ndarray,
        groups: int,
        num_point: int,
        stride: int = 1,
        residual: bool = True,
    ) -> None:
        super().__init__()
        self.gcn1 = unit_gcn(in_channels, out_channels, A, groups, num_point)
        self.tcn1 = unit_tcn(out_channels, out_channels, stride=stride)
        self.relu = nn.ReLU()
        # Unused at inference (fed DropBlock in training); kept because it is part of the saved weights.
        self.register_buffer("A", torch.tensor(A.sum(axis=0), dtype=torch.float32))

        if not residual:
            self.residual = lambda x: 0
        elif in_channels == out_channels and stride == 1:
            self.residual = lambda x: x
        else:
            self.residual = unit_tcn(in_channels, out_channels, kernel_size=1, stride=stride)

        self.sigmoid = nn.Sigmoid()
        self.conv_ta = nn.Conv1d(out_channels, 1, 9, padding=4)  # temporal attention
        nn.init.constant_(self.conv_ta.weight, 0)
        nn.init.constant_(self.conv_ta.bias, 0)  # type: ignore[arg-type]
        ker_jpt = num_point - 1 if not num_point % 2 else num_point
        self.conv_sa = nn.Conv1d(
            out_channels, 1, ker_jpt, padding=(ker_jpt - 1) // 2
        )  # spatial attention
        nn.init.xavier_normal_(self.conv_sa.weight)
        nn.init.constant_(self.conv_sa.bias, 0)  # type: ignore[arg-type]
        self.fc1c = nn.Linear(out_channels, out_channels // 2)  # channel attention
        self.fc2c = nn.Linear(out_channels // 2, out_channels)
        nn.init.kaiming_normal_(self.fc1c.weight)
        nn.init.constant_(self.fc1c.bias, 0)
        nn.init.constant_(self.fc2c.weight, 0)
        nn.init.constant_(self.fc2c.bias, 0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.gcn1(x)
        y = y * self.sigmoid(self.conv_sa(y.mean(-2))).unsqueeze(-2) + y
        y = y * self.sigmoid(self.conv_ta(y.mean(-1))).unsqueeze(-1) + y
        se = self.sigmoid(self.fc2c(self.relu(self.fc1c(y.mean(-1).mean(-1)))))
        y = y * se.unsqueeze(-1).unsqueeze(-1) + y
        return self.relu(self.tcn1(y) + self.residual(x))


class SLGCN(nn.Module):
    """``(N, 3, T, V, 1)`` poses -> ``(N, 256)`` features, pooled over time and joints."""

    def __init__(self, num_point: int = NUM_JOINTS, groups: int = 8, in_channels: int = 3) -> None:
        super().__init__()
        A = adjacency()
        self.data_bn = nn.BatchNorm1d(in_channels * num_point)
        channels = [
            (in_channels, 64, 1),
            (64, 64, 1),
            (64, 64, 1),
            (64, 64, 1),
            (64, 128, 2),
            (128, 128, 1),
            (128, 128, 1),
            (128, 256, 2),
            (256, 256, 1),
            (256, 256, 1),
        ]
        for i, (c_in, c_out, stride) in enumerate(channels, 1):
            setattr(
                self,
                f"l{i}",
                TCN_GCN_unit(c_in, c_out, A, groups, num_point, stride=stride, residual=i > 1),
            )
        self.num_layers = len(channels)
        bn_init(self.data_bn, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        N, C, T, V, M = x.size()
        x = x.permute(0, 4, 3, 1, 2).contiguous().view(N, M * V * C, T)
        x = self.data_bn(x)
        x = x.view(N, M, V, C, T).permute(0, 1, 3, 4, 2).contiguous().view(N * M, C, T, V)
        for i in range(1, self.num_layers + 1):
            x = getattr(self, f"l{i}")(x)
        return x.reshape(N, M, x.size(1), -1).mean(3).mean(1)
