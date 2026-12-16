import argparse
import csv
import time

import torch
from torch.optim import Adam
from torchvision.utils import save_image
from tqdm import tqdm

from config import (
    DEVICE,
    SEED,
    EPOCHS,
    LEARNING_RATE,
    LATENT_DIM,
    NUM_CLASSES,
    BETA,
    CHECKPOINT_DIR,
    RESULT_DIR
)

from dataset import get_dataloaders
from models.vae import ConvVAE
from models.cvae import ConvCVAE
from models.cvae_improved import ImprovedCVAE
from losses import vae_loss
from utils import set_seed, plot_losses


# 支持的模型
MODELS = {
    "vae": ConvVAE,
    "cvae": ConvCVAE,
    "cvae_improved": ImprovedCVAE
}


def run_epoch(
    model, loader, optimizer, scaler,
    training, conditional
):
    """完成一轮训练或验证。"""

    model.train(training)

    total_sum = 0.0
    recon_sum = 0.0
    kl_sum = 0.0
    num_samples = 0

    use_amp = DEVICE.type == "cuda"

    progress = tqdm(
        loader,
        desc="训练" if training else "验证",
        leave=False,
        dynamic_ncols=True
    )

    with torch.set_grad_enabled(training):

        for images, labels in progress:

            images = images.to(
                DEVICE, non_blocking=True
            )

            if conditional:
                labels = labels.to(
                    DEVICE, non_blocking=True
                )

            batch_size = images.size(0)

            if training:
                optimizer.zero_grad(set_to_none=True)

            # 混合精度前向传播
            with torch.amp.autocast(
                device_type=DEVICE.type,
                enabled=use_amp
            ):
                if conditional:
                    recon, mu, logvar = model(
                        images, labels
                    )
                else:
                    recon, mu, logvar = model(images)

            # FP32 损失计算
            loss, recon_loss, kl_loss = vae_loss(
                recon, images, mu, logvar
            )

            if not torch.isfinite(loss):
                raise RuntimeError("检测到非有限损失")

            if training:
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()

            total_sum += loss.item() * batch_size
            recon_sum += recon_loss.item() * batch_size
            kl_sum += kl_loss.item() * batch_size

            num_samples += batch_size

            progress.set_postfix(
                loss=f"{total_sum / num_samples:.3f}",
                recon=f"{recon_sum / num_samples:.3f}",
                kl=f"{kl_sum / num_samples:.3f}"
            )

    return {
        "total": total_sum / num_samples,
        "recon": recon_sum / num_samples,
        "kl": kl_sum / num_samples
    }


@torch.no_grad()
def save_generated_images(
    model, fixed_z, fixed_labels, epoch, save_dir
):
    """保存不同训练阶段的生成图像。"""

    model.eval()

    if fixed_labels is None:
        generated = model.decode(fixed_z)
    else:
        generated = model.decode(
            fixed_z, fixed_labels
        )

    save_image(
        generated.cpu(),
        save_dir / f"epoch_{epoch:03d}.png",
        nrow=8
    )


def save_history(history, save_path):
    """保存训练与验证损失。"""

    with open(
        save_path, "w", newline="", encoding="utf-8-sig"
    ) as f:

        writer = csv.DictWriter(
            f, fieldnames=list(history[0].keys())
        )

        writer.writeheader()
        writer.writerows(history)


def train(model_type, epochs, run_name):

    set_seed(SEED)

    conditional = model_type != "vae"

    # 创建结果目录
    checkpoint_dir = CHECKPOINT_DIR / run_name
    result_dir = RESULT_DIR / run_name
    sample_dir = result_dir / "samples"

    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    sample_dir.mkdir(parents=True, exist_ok=True)

    # 加载数据集
    train_loader, val_loader, _ = get_dataloaders()

    # 初始化指定模型
    model = MODELS[model_type]().to(DEVICE)

    optimizer = Adam(
        model.parameters(),
        lr=LEARNING_RATE
    )

    use_amp = DEVICE.type == "cuda"

    scaler = torch.amp.GradScaler(
        "cuda", enabled=use_amp
    )

    # 固定潜变量
    fixed_generator = torch.Generator().manual_seed(SEED)

    if conditional:

        base_z = torch.randn(
            8,
            LATENT_DIM,
            generator=fixed_generator
        )

        fixed_z = base_z.repeat(
            NUM_CLASSES, 1
        ).to(DEVICE)

        fixed_labels = torch.arange(
            NUM_CLASSES,
            device=DEVICE
        ).repeat_interleave(8)

    else:

        fixed_z = torch.randn(
            64,
            LATENT_DIM,
            generator=fixed_generator
        ).to(DEVICE)

        fixed_labels = None

    history = []
    best_val_loss = float("inf")
    best_epoch = 0

    num_params = sum(
        p.numel()
        for p in model.parameters()
        if p.requires_grad
    )

    print("=" * 60)
    print(f"模型：{model_type.upper()}")
    print(f"运行设备：{DEVICE}")
    print(f"混合精度训练：{use_amp}")
    print(f"训练轮次：{epochs}")
    print(f"学习率：{LEARNING_RATE}")
    print(f"潜空间维度：{LATENT_DIM}")
    print(f"KL 散度权重：{BETA}")
    print(f"可训练参数量：{num_params:,}")

    if use_amp:
        print(f"GPU：{torch.cuda.get_device_name(0)}")

    print("=" * 60)

    start_time = time.perf_counter()

    # 保存训练前生成结果
    save_generated_images(
        model, fixed_z, fixed_labels,
        0, sample_dir
    )

    for epoch in range(1, epochs + 1):

        epoch_start = time.perf_counter()

        # 训练
        train_metrics = run_epoch(
            model,
            train_loader,
            optimizer,
            scaler,
            training=True,
            conditional=conditional
        )

        # 验证
        val_metrics = run_epoch(
            model,
            val_loader,
            optimizer,
            scaler,
            training=False,
            conditional=conditional
        )

        elapsed = time.perf_counter() - epoch_start

        # 记录损失
        record = {
            "epoch": epoch,
            "train_total": train_metrics["total"],
            "train_recon": train_metrics["recon"],
            "train_kl": train_metrics["kl"],
            "val_total": val_metrics["total"],
            "val_recon": val_metrics["recon"],
            "val_kl": val_metrics["kl"],
            "time_seconds": elapsed
        }

        history.append(record)

        save_history(
            history, result_dir / "losses.csv"
        )

        # 保存模型权重及训练状态
        checkpoint = {
            "epoch": epoch,
            "model_type": model_type,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scaler_state_dict": scaler.state_dict(),
            "latent_dim": LATENT_DIM,
            "beta": BETA,
            "val_loss": val_metrics["total"]
        }

        torch.save(
            checkpoint, checkpoint_dir / "last.pt"
        )

        # 保存验证集损失最小的模型
        if val_metrics["total"] < best_val_loss:

            best_val_loss = val_metrics["total"]
            best_epoch = epoch

            torch.save(
                checkpoint, checkpoint_dir / "best.pt"
            )

        # 定期保存生成图像
        if epoch == 1 or epoch % 10 == 0 or epoch == epochs:

            save_generated_images(
                model, fixed_z, fixed_labels,
                epoch, sample_dir
            )

        print(
            f"Epoch [{epoch:03d}/{epochs:03d}] | "
            f"训练损失：{train_metrics['total']:.4f} | "
            f"验证损失：{val_metrics['total']:.4f} | "
            f"重建损失：{train_metrics['recon']:.4f} | "
            f"KL：{train_metrics['kl']:.4f} | "
            f"耗时：{elapsed:.1f}s"
        )

    # 绘制损失曲线
    plot_losses(
        history, result_dir / "loss_curves.png"
    )

    total_time = time.perf_counter() - start_time

    print("=" * 60)
    print("训练完成")
    print(f"最优模型轮次：{best_epoch}")
    print(f"最优验证损失：{best_val_loss:.4f}")
    print(f"总耗时：{total_time / 60:.2f} 分钟")
    print(f"模型保存目录：{checkpoint_dir}")
    print(f"实验结果目录：{result_dir}")


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--model",
        choices=list(MODELS.keys()),
        default="vae"
    )

    parser.add_argument(
        "--epochs",
        type=int,
        default=EPOCHS
    )

    parser.add_argument(
        "--run-name",
        type=str,
        default=None
    )

    args = parser.parse_args()

    run_name = args.run_name or args.model

    train(args.model, args.epochs, run_name)