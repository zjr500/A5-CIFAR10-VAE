import random

import numpy as np
import torch
import matplotlib.pyplot as plt

from config import SEED


def set_seed(seed=SEED):
    """固定随机种子，提高实验可复现性。"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def plot_losses(history, save_path):
    """绘制总损失、重建损失和 KL 散度损失曲线。"""

    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei"]
    plt.rcParams["axes.unicode_minus"] = False

    epochs = [row["epoch"] for row in history]

    loss_items = [
        ("total", "总损失"),
        ("recon", "重建损失"),
        ("kl", "KL 散度损失")
    ]

    fig, axes = plt.subplots(1, 3, figsize=(15, 4))

    for ax, (key, title) in zip(axes, loss_items):

        ax.plot(
            epochs,
            [row[f"train_{key}"] for row in history],
            label="训练集",
            linewidth=1.5
        )

        ax.plot(
            epochs,
            [row[f"val_{key}"] for row in history],
            label="验证集",
            linewidth=1.5
        )

        ax.set_title(title)
        ax.set_xlabel("训练轮次")
        ax.set_ylabel("损失值")
        ax.legend()
        ax.grid(alpha=0.25)

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close(fig)