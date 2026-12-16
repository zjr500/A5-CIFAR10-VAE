import csv

import torch
from tqdm import tqdm
from torchmetrics.image.fid import FrechetInceptionDistance

from config import (
    DEVICE,
    SEED,
    NUM_CLASSES,
    CLASS_NAMES,
    NUM_GENERATED_IMAGES,
    CHECKPOINT_DIR,
    RESULT_DIR
)

from models.cvae_improved import ImprovedCVAE
from dataset import get_dataloaders
from evaluate import evaluate_reconstruction
from train_classifier import build_classifier
from visualize import load_model, show_grid, save_figure
from utils import set_seed

import matplotlib.pyplot as plt


SAVE_DIR = RESULT_DIR / "comparison"
FID_BATCH_SIZE = 64


def load_improved_model():
    """加载改进 CVAE 的最优模型。"""

    checkpoint = torch.load(
        CHECKPOINT_DIR / "cvae_improved" / "best.pt",
        map_location=DEVICE,
        weights_only=True
    )

    model = ImprovedCVAE(
        latent_dim=checkpoint["latent_dim"]
    ).to(DEVICE)

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model.eval()

    print(
        f"改进 CVAE 加载成功："
        f"第 {checkpoint['epoch']} 轮"
    )

    return model


def load_classifier():
    """加载已经训练好的独立分类器。"""

    classifier = build_classifier().to(DEVICE)

    checkpoint = torch.load(
        CHECKPOINT_DIR / "classifier" / "best.pt",
        map_location=DEVICE,
        weights_only=True
    )

    classifier.load_state_dict(
        checkpoint["model_state_dict"]
    )

    classifier.eval()

    return classifier


@torch.no_grad()
def evaluate_generation(model, classifier, test_loader):
    """评价生成质量与类别一致率。"""

    fid = FrechetInceptionDistance(
        feature=2048,
        normalize=True
    ).to(DEVICE)

    # 提取真实测试集图像特征
    for images, _ in tqdm(
        test_loader,
        desc="提取真实图像特征"
    ):

        for batch in images.split(FID_BATCH_SIZE):

            fid.update(
                batch.to(DEVICE),
                real=True
            )

    # 沿用原实验的随机潜变量
    generator = torch.Generator().manual_seed(SEED)

    z_all = torch.randn(
        NUM_GENERATED_IMAGES,
        model.latent_dim,
        generator=generator
    )

    labels_all = (
        torch.arange(NUM_GENERATED_IMAGES)
        % NUM_CLASSES
    )

    confusion = torch.zeros(
        NUM_CLASSES,
        NUM_CLASSES,
        dtype=torch.long
    )

    # 同时计算 FID 和类别一致率
    for start in tqdm(
        range(
            0,
            NUM_GENERATED_IMAGES,
            FID_BATCH_SIZE
        ),
        desc="改进 CVAE 生成评价"
    ):

        end = start + FID_BATCH_SIZE

        z = z_all[start:end].to(DEVICE)
        labels = labels_all[start:end].to(DEVICE)

        generated = model.decode(z, labels)

        # FID
        fid.update(
            generated.clamp(0, 1),
            real=False
        )

        # 类别一致率
        predictions = classifier(
            generated
        ).argmax(dim=1).cpu()

        indices = (
            labels.cpu() * NUM_CLASSES
            + predictions
        )

        confusion += torch.bincount(
            indices,
            minlength=NUM_CLASSES ** 2
        ).reshape(NUM_CLASSES, NUM_CLASSES)

    fid_score = fid.compute().item()

    class_accuracy = (
        confusion.diag()
        / confusion.sum(dim=1)
    )

    overall_accuracy = (
        confusion.diag().sum()
        / confusion.sum()
    ).item()

    return (
        fid_score,
        overall_accuracy,
        class_accuracy,
        confusion
    )


@torch.no_grad()
def compare_conditions(improved):
    """对比原始与改进 CVAE 的条件生成效果。"""

    cvae = load_model("cvae")

    generator = torch.Generator().manual_seed(SEED)

    base_z = torch.randn(
        8,
        improved.latent_dim,
        generator=generator
    )

    z = base_z.repeat(
        NUM_CLASSES, 1
    ).to(DEVICE)

    labels = torch.arange(
        NUM_CLASSES,
        device=DEVICE
    ).repeat_interleave(8)

    original_images = cvae.decode(z, labels)

    improved_images = improved.decode(z, labels)

    fig, axes = plt.subplots(
        1, 2, figsize=(13, 9)
    )

    show_grid(
        axes[0],
        original_images,
        8,
        "原始 CVAE",
        CLASS_NAMES
    )

    show_grid(
        axes[1],
        improved_images,
        8,
        "改进 CVAE",
        CLASS_NAMES
    )

    save_figure(
        fig,
        "06_improved_condition_comparison.png"
    )


def save_results(
    metrics,
    class_accuracy,
    confusion
):
    """保存改进实验评价结果。"""

    SAVE_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    # 综合评价指标
    with open(
        SAVE_DIR / "improved_metrics.csv",
        "w",
        newline="",
        encoding="utf-8-sig"
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=list(metrics.keys())
        )

        writer.writeheader()
        writer.writerow(metrics)

    # 各类别一致率
    with open(
        SAVE_DIR / "improved_condition_accuracy.csv",
        "w",
        newline="",
        encoding="utf-8-sig"
    ) as f:

        writer = csv.writer(f)

        writer.writerow([
            "类别",
            "类别一致率(%)"
        ])

        for i, name in enumerate(CLASS_NAMES):

            writer.writerow([
                name,
                class_accuracy[i].item() * 100
            ])

        writer.writerow([
            "总体",
            metrics["condition_accuracy"]
        ])

    # 混淆矩阵
    with open(
        SAVE_DIR / "improved_confusion_matrix.csv",
        "w",
        newline="",
        encoding="utf-8-sig"
    ) as f:

        writer = csv.writer(f)

        writer.writerow([
            "指定类别/预测类别"
        ] + CLASS_NAMES)

        for i, name in enumerate(CLASS_NAMES):

            writer.writerow(
                [name] + confusion[i].tolist()
            )


if __name__ == "__main__":

    set_seed(SEED)

    model = load_improved_model()

    classifier = load_classifier()

    _, _, test_loader = get_dataloaders()

    # 重建质量评价
    metrics = evaluate_reconstruction(
        model,
        test_loader,
        conditional=True
    )

    # 生成质量与类别一致率评价
    fid, accuracy, class_accuracy, confusion = (
        evaluate_generation(
            model,
            classifier,
            test_loader
        )
    )

    metrics["fid"] = fid
    metrics["condition_accuracy"] = accuracy * 100

    print("=" * 60)

    print(f"MSE：{metrics['mse']:.6f}")
    print(f"PSNR：{metrics['psnr']:.4f} dB")
    print(f"SSIM：{metrics['ssim']:.4f}")
    print(f"FID：{fid:.4f}")
    print(f"总体类别一致率：{accuracy * 100:.2f}%")

    print("=" * 60)

    for i, name in enumerate(CLASS_NAMES):

        print(
            f"{name}："
            f"{class_accuracy[i].item() * 100:.2f}%"
        )

    save_results(
        metrics,
        class_accuracy,
        confusion
    )

    # 条件生成图像对比
    compare_conditions(model)

    print("=" * 60)
    print("改进模型评价完成")