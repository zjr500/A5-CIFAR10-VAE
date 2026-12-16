import csv

import torch
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from torchvision.utils import make_grid

from config import (
    DEVICE,
    SEED,
    NUM_CLASSES,
    CLASS_NAMES,
    CHECKPOINT_DIR,
    RESULT_DIR
)

from models.vae import ConvVAE
from models.cvae import ConvCVAE
from dataset import get_dataloaders
from utils import set_seed


# 绘图配置
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei"]
plt.rcParams["axes.unicode_minus"] = False

SAVE_DIR = RESULT_DIR / "comparison"
SAVE_DIR.mkdir(parents=True, exist_ok=True)


def load_model(model_type):
    """加载验证集损失最小的模型。"""

    checkpoint = torch.load(
        CHECKPOINT_DIR / model_type / "best.pt",
        map_location=DEVICE,
        weights_only=True
    )

    latent_dim = checkpoint["latent_dim"]

    if model_type == "vae":
        model = ConvVAE(latent_dim)
    else:
        model = ConvCVAE(latent_dim)

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model = model.to(DEVICE)
    model.eval()

    print(
        f"{model_type.upper()} 加载成功："
        f"第 {checkpoint['epoch']} 轮"
    )

    return model


def save_figure(fig, filename):
    """保存实验图像。"""

    fig.tight_layout()

    fig.savefig(
        SAVE_DIR / filename,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)

    print(f"已保存：{filename}")


def show_grid(ax, images, nrow, title, labels=None):
    """以网格形式显示图像。"""

    grid = make_grid(
        images.detach().cpu().clamp(0, 1),
        nrow=nrow,
        padding=2,
        pad_value=1
    )

    ax.imshow(
        grid.permute(1, 2, 0).numpy(),
        interpolation="nearest"
    )

    ax.set_title(title)
    ax.axis("off")

    if labels is not None:

        for i, label in enumerate(labels):
            ax.text(
                -5,
                18 + i * 34,
                label,
                ha="right",
                va="center",
                fontsize=10
            )


# 实验1：损失曲线对比
def compare_losses():

    histories = {}

    for name in ["vae", "cvae"]:

        with open(
            RESULT_DIR / name / "losses.csv",
            encoding="utf-8-sig"
        ) as f:

            histories[name] = list(
                csv.DictReader(f)
            )

    items = [
        ("val_total", "验证集总损失"),
        ("val_recon", "验证集重建损失"),
        ("val_kl", "验证集 KL 散度损失")
    ]

    fig, axes = plt.subplots(
        1, 3, figsize=(15, 4)
    )

    for ax, (key, title) in zip(axes, items):

        for name, history in histories.items():

            epochs = [
                int(row["epoch"])
                for row in history
            ]

            values = [
                float(row[key])
                for row in history
            ]

            ax.plot(
                epochs,
                values,
                label=name.upper(),
                linewidth=1.5
            )

        ax.set_title(title)
        ax.set_xlabel("训练轮次")
        ax.set_ylabel("损失值")
        ax.legend()
        ax.grid(alpha=0.25)

    save_figure(fig, "01_loss_comparison.png")


# 实验2：随机图像生成
@torch.no_grad()
def compare_generation(vae, cvae):

    # 两个模型使用相同的随机潜变量
    z = torch.randn(
        80, vae.latent_dim,
        device=DEVICE
    )

    labels = torch.arange(
        NUM_CLASSES,
        device=DEVICE
    ).repeat_interleave(8)

    vae_images = vae.decode(z)
    cvae_images = cvae.decode(z, labels)

    fig, axes = plt.subplots(
        1, 2, figsize=(12, 8)
    )

    show_grid(
        axes[0],
        vae_images,
        8,
        "VAE 随机生成"
    )

    show_grid(
        axes[1],
        cvae_images,
        8,
        "CVAE 条件生成",
        CLASS_NAMES
    )

    save_figure(
        fig, "02_generation_comparison.png"
    )


def get_test_samples(test_dataset):
    """从测试集中选取每个类别的第一张图像。"""

    samples = {}

    for image, label in test_dataset:

        if label not in samples:
            samples[label] = image

        if len(samples) == NUM_CLASSES:
            break

    images = torch.stack([
        samples[i]
        for i in range(NUM_CLASSES)
    ]).to(DEVICE)

    labels = torch.arange(
        NUM_CLASSES,
        device=DEVICE
    )

    return images, labels


# 实验3：图像重建对比
@torch.no_grad()
def compare_reconstruction(
    vae, cvae, test_dataset
):

    images, labels = get_test_samples(
        test_dataset
    )

    # 使用后验均值进行确定性重建
    vae_mu, _ = vae.encode(images)

    cvae_mu, _ = cvae.encode(
        images, labels
    )

    vae_recon = vae.decode(vae_mu)

    cvae_recon = cvae.decode(
        cvae_mu, labels
    )

    fig, axes = plt.subplots(
        3, 10, figsize=(15, 5)
    )

    rows = [
        (images, "原始图像"),
        (vae_recon, "VAE 重建"),
        (cvae_recon, "CVAE 重建")
    ]

    for i, (batch, row_name) in enumerate(rows):

        for j in range(NUM_CLASSES):

            ax = axes[i, j]

            ax.imshow(
                batch[j].cpu()
                .permute(1, 2, 0)
                .clamp(0, 1).numpy()
            )

            ax.set_xticks([])
            ax.set_yticks([])

            if i == 0:
                ax.set_title(CLASS_NAMES[j])

            if j == 0:
                ax.set_ylabel(row_name)

    save_figure(
        fig, "03_reconstruction_comparison.png"
    )


# 实验4：条件控制
@torch.no_grad()
def condition_control(cvae):

    # 固定8个潜变量
    base_z = torch.randn(
        8, cvae.latent_dim,
        device=DEVICE
    )

    # 每个类别使用完全相同的潜变量
    z = base_z.repeat(NUM_CLASSES, 1)

    labels = torch.arange(
        NUM_CLASSES,
        device=DEVICE
    ).repeat_interleave(8)

    generated = cvae.decode(z, labels)

    fig, ax = plt.subplots(
        figsize=(8, 10)
    )

    show_grid(
        ax,
        generated,
        8,
        "固定潜变量下的条件生成结果",
        CLASS_NAMES
    )

    save_figure(
        fig, "04_condition_control.png"
    )


# 实验5：潜空间插值
@torch.no_grad()
def latent_interpolation(vae, cvae):

    # 两个模型使用相同的潜空间端点
    z_start = torch.randn(
        1, vae.latent_dim,
        device=DEVICE
    )

    z_end = torch.randn(
        1, vae.latent_dim,
        device=DEVICE
    )

    alpha = torch.linspace(
        0, 1, 11,
        device=DEVICE
    ).unsqueeze(1)

    # 线性插值
    z = (1 - alpha) * z_start + alpha * z_end

    vae_images = vae.decode(z)

    # CVAE 固定类别为汽车
    labels = torch.full(
        (11,), 1,
        dtype=torch.long,
        device=DEVICE
    )

    cvae_images = cvae.decode(z, labels)

    fig, axes = plt.subplots(
        2, 11, figsize=(16, 3.8)
    )

    rows = [
        (vae_images, "VAE"),
        (cvae_images, "CVAE（汽车）")
    ]

    for i, (images, name) in enumerate(rows):

        for j in range(11):

            ax = axes[i, j]

            ax.imshow(
                images[j].cpu()
                .permute(1, 2, 0)
                .clamp(0, 1).numpy()
            )

            ax.set_xticks([])
            ax.set_yticks([])

            if i == 0:
                ax.set_title(f"{j / 10:.1f}")

            if j == 0:
                ax.set_ylabel(name)

    fig.suptitle("潜空间线性插值")

    save_figure(
        fig, "05_latent_interpolation.png"
    )


if __name__ == "__main__":

    set_seed(SEED)

    vae = load_model("vae")
    cvae = load_model("cvae")

    _, _, test_loader = get_dataloaders()

    compare_losses()

    compare_generation(vae, cvae)

    compare_reconstruction(
        vae, cvae, test_loader.dataset
    )

    condition_control(cvae)

    latent_interpolation(vae, cvae)

    print("=" * 50)
    print("可视化实验全部完成")
    print(f"结果保存目录：{SAVE_DIR}")