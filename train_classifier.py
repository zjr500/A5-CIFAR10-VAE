import torch
import torch.nn as nn

from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torchvision.models import resnet18
from tqdm import tqdm

from config import (
    DEVICE,
    SEED,
    NUM_CLASSES,
    CHECKPOINT_DIR
)

from dataset import get_dataloaders
from utils import set_seed


CLASSIFIER_EPOCHS = 30
CLASSIFIER_LR = 1e-3


def build_classifier():
    """构建适用于 CIFAR-10 的 ResNet-18。"""

    model = resnet18(
        weights=None,
        num_classes=NUM_CLASSES
    )

    # 适配 32×32 图像
    model.conv1 = nn.Conv2d(
        3, 64,
        kernel_size=3,
        stride=1,
        padding=1,
        bias=False
    )

    model.maxpool = nn.Identity()

    return model


def run_epoch(
    model, loader, criterion,
    optimizer, scaler, training
):
    """执行一轮分类器训练或评价。"""

    model.train(training)

    loss_sum = 0.0
    correct = 0
    total = 0

    use_amp = DEVICE.type == "cuda"

    progress = tqdm(
        loader,
        desc="训练" if training else "评价",
        leave=False,
        dynamic_ncols=True
    )

    with torch.set_grad_enabled(training):

        for images, labels in progress:

            images = images.to(
                DEVICE, non_blocking=True
            )

            labels = labels.to(
                DEVICE, non_blocking=True
            )

            if training:
                optimizer.zero_grad(set_to_none=True)

            with torch.amp.autocast(
                device_type=DEVICE.type,
                enabled=use_amp
            ):
                logits = model(images)
                loss = criterion(logits, labels)

            if training:
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()

            predictions = logits.argmax(dim=1)

            correct += (
                predictions == labels
            ).sum().item()

            total += labels.size(0)

            loss_sum += (
                loss.item() * labels.size(0)
            )

            progress.set_postfix(
                loss=f"{loss_sum / total:.4f}",
                acc=f"{100 * correct / total:.2f}%"
            )

    return loss_sum / total, correct / total


def train_classifier():

    set_seed(SEED)

    train_loader, val_loader, test_loader = (
        get_dataloaders()
    )

    model = build_classifier().to(DEVICE)

    criterion = nn.CrossEntropyLoss()

    optimizer = AdamW(
        model.parameters(),
        lr=CLASSIFIER_LR,
        weight_decay=1e-4
    )

    scheduler = CosineAnnealingLR(
        optimizer,
        T_max=CLASSIFIER_EPOCHS
    )

    scaler = torch.amp.GradScaler(
        "cuda",
        enabled=DEVICE.type == "cuda"
    )

    save_dir = CHECKPOINT_DIR / "classifier"
    save_dir.mkdir(parents=True, exist_ok=True)

    save_path = save_dir / "best.pt"

    best_val_acc = -1.0

    print("=" * 60)
    print("分类器：ResNet-18")
    print(f"运行设备：{DEVICE}")
    print(f"训练轮次：{CLASSIFIER_EPOCHS}")
    print("=" * 60)

    for epoch in range(1, CLASSIFIER_EPOCHS + 1):

        train_loss, train_acc = run_epoch(
            model,
            train_loader,
            criterion,
            optimizer,
            scaler,
            training=True
        )

        val_loss, val_acc = run_epoch(
            model,
            val_loader,
            criterion,
            optimizer,
            scaler,
            training=False
        )

        scheduler.step()

        if val_acc > best_val_acc:

            best_val_acc = val_acc

            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "val_acc": val_acc
                },
                save_path
            )

        print(
            f"Epoch [{epoch:02d}/{CLASSIFIER_EPOCHS}] | "
            f"训练损失：{train_loss:.4f} | "
            f"训练准确率：{train_acc * 100:.2f}% | "
            f"验证损失：{val_loss:.4f} | "
            f"验证准确率：{val_acc * 100:.2f}%"
        )

    # 加载最优分类器
    checkpoint = torch.load(
        save_path,
        map_location=DEVICE,
        weights_only=True
    )

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    # 在独立测试集上评价分类器
    test_loss, test_acc = run_epoch(
        model,
        test_loader,
        criterion,
        optimizer,
        scaler,
        training=False
    )

    print("=" * 60)
    print("分类器训练完成")
    print(f"最优模型轮次：{checkpoint['epoch']}")
    print(f"最优验证准确率：{best_val_acc * 100:.2f}%")
    print(f"测试集准确率：{test_acc * 100:.2f}%")
    print(f"模型保存位置：{save_path}")


if __name__ == "__main__":
    train_classifier()