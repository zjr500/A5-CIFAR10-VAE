import csv

import torch
from tqdm import tqdm

from torchmetrics.image.fid import FrechetInceptionDistance
from torchmetrics.functional.image import (
    structural_similarity_index_measure
)

from config import (
    DEVICE,
    SEED,
    NUM_CLASSES,
    NUM_GENERATED_IMAGES,
    RESULT_DIR
)

from dataset import get_dataloaders
from visualize import load_model
from utils import set_seed


SAVE_DIR = RESULT_DIR / "comparison"
SAVE_DIR.mkdir(parents=True, exist_ok=True)

FID_BATCH_SIZE = 64


@torch.no_grad()
def evaluate_reconstruction(model, test_loader, conditional):
    """在完整测试集上评价图像重建质量。"""

    model.eval()

    mse_sum = 0.0
    psnr_sum = 0.0
    ssim_sum = 0.0
    num_samples = 0

    for images, labels in tqdm(
        test_loader,
        desc="重建质量评价"
    ):

        images = images.to(DEVICE)
        labels = labels.to(DEVICE)

        # 使用后验均值进行确定性重建
        if conditional:
            mu, _ = model.encode(images, labels)
            recon = model.decode(mu, labels)
        else:
            mu, _ = model.encode(images)
            recon = model.decode(mu)

        # 逐张图像计算 MSE
        mse = (
            (images - recon).pow(2)
            .flatten(1)
            .mean(dim=1)
        )

        # 逐张图像计算 PSNR
        psnr = -10 * torch.log10(
            mse.clamp_min(1e-12)
        )

        # 逐张图像计算 SSIM
        ssim = structural_similarity_index_measure(
            recon,
            images,
            data_range=1.0,
            reduction="none"
        )

        mse_sum += mse.sum().item()
        psnr_sum += psnr.sum().item()
        ssim_sum += ssim.sum().item()

        num_samples += images.size(0)

    return {
        "mse": mse_sum / num_samples,
        "psnr": psnr_sum / num_samples,
        "ssim": ssim_sum / num_samples
    }


@torch.no_grad()
def evaluate_fid(vae, cvae, test_loader):
    """比较随机生成图像与真实图像的特征分布。"""

    fid = FrechetInceptionDistance(
        feature=2048,
        normalize=True,
        reset_real_features=False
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

    # 两个模型使用相同的随机潜变量
    generator = torch.Generator().manual_seed(SEED)

    z_all = torch.randn(
        NUM_GENERATED_IMAGES,
        vae.latent_dim,
        generator=generator
    )

    # CVAE 均衡生成各类别图像
    labels_all = (
        torch.arange(NUM_GENERATED_IMAGES)
        % NUM_CLASSES
    )

    scores = {}

    for name, model in [
        ("vae", vae),
        ("cvae", cvae)
    ]:

        model.eval()

        # 清除生成图像特征，保留真实图像特征
        fid.reset()

        for start in tqdm(
            range(
                0,
                NUM_GENERATED_IMAGES,
                FID_BATCH_SIZE
            ),
            desc=f"{name.upper()} FID 评价"
        ):

            end = start + FID_BATCH_SIZE

            z = z_all[start:end].to(DEVICE)

            if name == "cvae":

                labels = labels_all[start:end].to(DEVICE)
                generated = model.decode(z, labels)

            else:

                generated = model.decode(z)

            fid.update(
                generated.clamp(0, 1),
                real=False
            )

        scores[name] = fid.compute().item()

        print(
            f"{name.upper()} FID："
            f"{scores[name]:.4f}"
        )

    return scores


def save_metrics(results):
    """保存定量评价结果。"""

    save_path = SAVE_DIR / "metrics.csv"

    with open(
        save_path,
        "w",
        newline="",
        encoding="utf-8-sig"
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=[
                "model",
                "mse",
                "psnr",
                "ssim",
                "fid"
            ]
        )

        writer.writeheader()
        writer.writerows(results)

    print(f"评价结果已保存：{save_path}")


if __name__ == "__main__":

    set_seed(SEED)

    vae = load_model("vae")
    cvae = load_model("cvae")

    _, _, test_loader = get_dataloaders()

    # 重建质量评价
    vae_metrics = evaluate_reconstruction(
        vae,
        test_loader,
        conditional=False
    )

    cvae_metrics = evaluate_reconstruction(
        cvae,
        test_loader,
        conditional=True
    )

    print("VAE 重建评价：", vae_metrics)
    print("CVAE 重建评价：", cvae_metrics)

    # 随机生成质量评价
    fid_scores = evaluate_fid(
        vae,
        cvae,
        test_loader
    )

    results = [
        {
            "model": "VAE",
            **vae_metrics,
            "fid": fid_scores["vae"]
        },
        {
            "model": "CVAE",
            **cvae_metrics,
            "fid": fid_scores["cvae"]
        }
    ]

    print("=" * 60)

    for row in results:

        print(
            f"{row['model']} | "
            f"MSE: {row['mse']:.6f} | "
            f"PSNR: {row['psnr']:.4f} dB | "
            f"SSIM: {row['ssim']:.4f} | "
            f"FID: {row['fid']:.4f}"
        )

    save_metrics(results)

    print("定量评价完成")