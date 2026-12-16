import torch
import torch.nn as nn

from config import LATENT_DIM, IMAGE_CHANNELS, DEVICE


class ConvVAE(nn.Module):

    def __init__(self, latent_dim=LATENT_DIM):
        super().__init__()

        self.latent_dim = latent_dim

        # 编码器
        self.encoder = nn.Sequential(
            # 3 × 32 × 32 -> 64 × 16 × 16
            nn.Conv2d(IMAGE_CHANNELS, 64, 4, 2, 1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),

            # 64 × 16 × 16 -> 128 × 8 × 8
            nn.Conv2d(64, 128, 4, 2, 1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),

            # 128 × 8 × 8 -> 256 × 4 × 4
            nn.Conv2d(128, 256, 4, 2, 1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),

            nn.Flatten()
        )

        # 潜变量分布的均值和对数方差
        self.fc_mu = nn.Linear(256 * 4 * 4, latent_dim)
        self.fc_logvar = nn.Linear(256 * 4 * 4, latent_dim)

        # 将潜变量映射至解码器输入空间
        self.fc_decode = nn.Linear(latent_dim, 256 * 4 * 4)

        # 解码器
        self.decoder = nn.Sequential(
            nn.Unflatten(1, (256, 4, 4)),

            # 256 × 4 × 4 -> 128 × 8 × 8
            nn.ConvTranspose2d(256, 128, 4, 2, 1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),

            # 128 × 8 × 8 -> 64 × 16 × 16
            nn.ConvTranspose2d(128, 64, 4, 2, 1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),

            # 64 × 16 × 16 -> 3 × 32 × 32
            nn.ConvTranspose2d(64, IMAGE_CHANNELS, 4, 2, 1),
            nn.Sigmoid()
        )

    def encode(self, x):
        """编码：计算潜变量分布参数。"""
        h = self.encoder(x)
        mu = self.fc_mu(h)
        logvar = self.fc_logvar(h)

        return mu, logvar

    def reparameterize(self, mu, logvar):
        """重参数化：从潜变量分布中采样。"""
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)

        return mu + std * eps

    def decode(self, z):
        """解码：将潜变量转换为图像。"""
        h = self.fc_decode(z)

        return self.decoder(h)

    def forward(self, x):
        """前向传播。"""
        mu, logvar = self.encode(x)
        z = self.reparameterize(mu, logvar)
        recon = self.decode(z)

        return recon, mu, logvar

    @torch.no_grad()
    def sample(self, num_samples):
        """从标准正态分布采样，生成新的图像。"""
        device = next(self.parameters()).device

        z = torch.randn(
            num_samples,
            self.latent_dim,
            device=device
        )

        return self.decode(z)


# 测试模型
if __name__ == "__main__":

    model = ConvVAE().to(DEVICE)
    model.eval()

    x = torch.rand(8, 3, 32, 32, device=DEVICE)

    with torch.no_grad():
        recon, mu, logvar = model(x)
        generated = model.sample(16)

    print("运行设备：", DEVICE)
    print("输入图像形状：", x.shape)
    print("重建图像形状：", recon.shape)
    print("均值形状：", mu.shape)
    print("对数方差形状：", logvar.shape)
    print("生成图像形状：", generated.shape)

    num_params = sum(
        p.numel() for p in model.parameters()
        if p.requires_grad
    )

    print(f"可训练参数量：{num_params:,}")