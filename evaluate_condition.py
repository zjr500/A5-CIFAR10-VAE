import csv

import torch
from tqdm import tqdm

from config import (
    DEVICE,
    SEED,
    NUM_CLASSES,
    CLASS_NAMES,
    NUM_GENERATED_IMAGES,
    CHECKPOINT_DIR,
    RESULT_DIR
)

from visualize import load_model
from train_classifier import build_classifier
from utils import set_seed


@torch.no_grad()
def evaluate_condition():

    set_seed(SEED)

    # 加载生成模型
    vae = load_model("vae")
    cvae = load_model("cvae")

    # 加载独立分类器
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

    # 固定随机潜变量
    generator = torch.Generator().manual_seed(SEED)

    z_all = torch.randn(
        NUM_GENERATED_IMAGES,
        vae.latent_dim,
        generator=generator
    )

    # 均衡生成10个类别
    labels_all = (
        torch.arange(NUM_GENERATED_IMAGES)
        % NUM_CLASSES
    )

    # 统计 VAE 预测类别分布
    vae_counts = torch.zeros(
        NUM_CLASSES, dtype=torch.long
    )

    # 统计 CVAE 混淆矩阵
    confusion = torch.zeros(
        NUM_CLASSES,
        NUM_CLASSES,
        dtype=torch.long
    )

    batch_size = 128

    for start in tqdm(
        range(0, NUM_GENERATED_IMAGES, batch_size),
        desc="类别评价"
    ):

        end = start + batch_size

        z = z_all[start:end].to(DEVICE)
        labels = labels_all[start:end].to(DEVICE)

        # VAE 无条件生成
        vae_images = vae.decode(z)

        vae_preds = classifier(
            vae_images
        ).argmax(dim=1).cpu()

        vae_counts += torch.bincount(
            vae_preds,
            minlength=NUM_CLASSES
        )

        # CVAE 条件生成
        cvae_images = cvae.decode(z, labels)

        cvae_preds = classifier(
            cvae_images
        ).argmax(dim=1).cpu()

        indices = (
            labels.cpu() * NUM_CLASSES + cvae_preds
        )

        confusion += torch.bincount(
            indices,
            minlength=NUM_CLASSES ** 2
        ).reshape(NUM_CLASSES, NUM_CLASSES)

    # 计算各类别一致率
    class_accuracy = (
        confusion.diag() / confusion.sum(dim=1)
    )

    # 计算总体类别一致率
    overall_accuracy = (
        confusion.diag().sum() / confusion.sum()
    ).item()

    print("=" * 60)

    print(
        f"CVAE 总体类别一致率："
        f"{overall_accuracy * 100:.2f}%"
    )

    print("=" * 60)

    save_dir = RESULT_DIR / "comparison"
    save_dir.mkdir(parents=True, exist_ok=True)

    # 保存各类别评价结果
    with open(
        save_dir / "condition_accuracy.csv",
        "w",
        newline="",
        encoding="utf-8-sig"
    ) as f:

        writer = csv.writer(f)

        writer.writerow([
            "类别",
            "VAE预测类别数量",
            "VAE预测类别占比(%)",
            "CVAE类别一致率(%)"
        ])

        for i, name in enumerate(CLASS_NAMES):

            ratio = (
                vae_counts[i].item()
                / NUM_GENERATED_IMAGES * 100
            )

            accuracy = class_accuracy[i].item() * 100

            print(
                f"{name} | "
                f"VAE类别占比：{ratio:.2f}% | "
                f"CVAE类别一致率：{accuracy:.2f}%"
            )

            writer.writerow([
                name,
                vae_counts[i].item(),
                ratio,
                accuracy
            ])

        writer.writerow([
            "总体",
            NUM_GENERATED_IMAGES,
            100.0,
            overall_accuracy * 100
        ])

    # 保存混淆矩阵
    with open(
        save_dir / "confusion_matrix.csv",
        "w",
        newline="",
        encoding="utf-8-sig"
    ) as f:

        writer = csv.writer(f)
        writer.writerow(["指定类别/预测类别"] + CLASS_NAMES)

        for i, name in enumerate(CLASS_NAMES):
            writer.writerow(
                [name] + confusion[i].tolist()
            )

    print("=" * 60)
    print("类别评价完成")


if __name__ == "__main__":
    evaluate_condition()