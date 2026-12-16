import torch
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms

import matplotlib.pyplot as plt

from config import (
    DATA_DIR,
    RESULT_DIR,
    SEED,
    NUM_WORKERS,
    BATCH_SIZE,
    VAL_SIZE,
    CLASS_NAMES,
    DEVICE,
)


def get_dataloaders():
    # 将像素值从 [0, 255] 转换为 [0, 1]
    transform = transforms.ToTensor()

    # 下载 CIFAR-10
    full_train_dataset = datasets.CIFAR10(
        root=DATA_DIR,
        train=True,
        download=True,
        transform=transform
    )

    test_dataset = datasets.CIFAR10(
        root=DATA_DIR,
        train=False,
        download=True,
        transform=transform
    )

    # 划分训练集与验证集
    train_size = len(full_train_dataset) - VAL_SIZE

    train_dataset, val_dataset = random_split(
        full_train_dataset,
        [train_size, VAL_SIZE],
        generator=torch.Generator().manual_seed(SEED)
    )

    # DataLoader 公共参数
    loader_kwargs = {
        "batch_size": BATCH_SIZE,
        "num_workers": NUM_WORKERS,
        "pin_memory": DEVICE.type == "cuda",
        "persistent_workers": NUM_WORKERS > 0
    }

    train_loader = DataLoader(
        train_dataset,
        shuffle=True,
        generator=torch.Generator().manual_seed(SEED),
        **loader_kwargs
    )

    val_loader = DataLoader(
        val_dataset,
        shuffle=False,
        **loader_kwargs
    )

    test_loader = DataLoader(
        test_dataset,
        shuffle=False,
        **loader_kwargs
    )

    return train_loader, val_loader, test_loader


def visualize_samples(dataset):
    """可视化每个类别的6张真实图像。"""

    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei"]
    plt.rcParams["axes.unicode_minus"] = False

    fig, axes = plt.subplots(10, 6, figsize=(8, 12))
    counts = [0] * 10

    for image, label in dataset:
        if counts[label] >= 6:
            continue

        col = counts[label]
        ax = axes[label, col]

        ax.imshow(image.permute(1, 2, 0).numpy())
        ax.set_xticks([])
        ax.set_yticks([])

        if col == 0:
            ax.set_ylabel(
                CLASS_NAMES[label],
                rotation=0,
                labelpad=25
            )

        counts[label] += 1

        if all(count == 6 for count in counts):
            break

    fig.suptitle("CIFAR-10 数据集样本", fontsize=16)
    plt.tight_layout()

    RESULT_DIR.mkdir(parents=True, exist_ok=True)

    plt.savefig(
        RESULT_DIR / "cifar10_samples.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.show()
    plt.close(fig)


if __name__ == "__main__":
    train_loader, val_loader, test_loader = get_dataloaders()

    print(f"训练集：{len(train_loader.dataset)} 张")
    print(f"验证集：{len(val_loader.dataset)} 张")
    print(f"测试集：{len(test_loader.dataset)} 张")

    images, labels = next(iter(train_loader))

    print(f"图像张量形状：{images.shape}")
    print(f"标签张量形状：{labels.shape}")
    print(f"像素值范围：[{images.min():.4f}, {images.max():.4f}]")

    visualize_samples(train_loader.dataset)