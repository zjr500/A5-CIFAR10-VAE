import torch
import torch.nn.functional as F

from config import BETA, DEVICE


def vae_loss(recon, x, mu, logvar, beta=BETA):
    """
    计算 VAE 损失。

    返回：
        total_loss: 总损失
        recon_loss: 重建损失
        kl_loss: KL 散度损失
    """

    batch_size = x.size(0)

    # 使用 FP32 计算损失，避免混合精度下的数值溢出
    recon = recon.float()
    x = x.float()
    mu = mu.float()
    logvar = logvar.float()

    # 重建损失：像素维度求和，批次维度取平均
    recon_loss = F.mse_loss(
        recon, x, reduction="sum"
    ) / batch_size

    # KL 散度：潜变量维度求和，批次维度取平均
    kl_loss = -0.5 * torch.sum(
        1 + logvar - mu.pow(2) - logvar.exp()
    ) / batch_size

    # 总损失
    total_loss = recon_loss + beta * kl_loss

    return total_loss, recon_loss, kl_loss


if __name__ == "__main__":
    from models.vae import ConvVAE

    model = ConvVAE().to(DEVICE)

    x = torch.rand(8, 3, 32, 32, device=DEVICE)

    recon, mu, logvar = model(x)

    total_loss, recon_loss, kl_loss = vae_loss(
        recon, x, mu, logvar
    )

    print(f"总损失：{total_loss.item():.4f}")
    print(f"重建损失：{recon_loss.item():.4f}")
    print(f"KL 散度损失：{kl_loss.item():.4f}")

    # 测试反向传播
    total_loss.backward()

    assert all(
        p.grad is not None
        and torch.isfinite(p.grad).all()
        for p in model.parameters()
        if p.requires_grad
    )

    print("反向传播测试通过")

    # 理论零损失测试
    zeros = torch.zeros_like(mu)

    zero_loss, _, _ = vae_loss(
        x, x, zeros, zeros
    )

    assert torch.isclose(
        zero_loss, torch.zeros_like(zero_loss)
    )

    print("零损失测试通过")