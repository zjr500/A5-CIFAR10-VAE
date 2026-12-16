import torch
import torch.nn as nn
import torch.nn.functional as F

from config import LATENT_DIM, NUM_CLASSES, DEVICE
from models.vae import ConvVAE


class ConvCVAE(ConvVAE):

    def __init__(
        self,
        latent_dim=LATENT_DIM,
        num_classes=NUM_CLASSES
    ):
        super().__init__(latent_dim=latent_dim)

        self.num_classes = num_classes

        # 编码特征与类别条件拼接
        self.fc_mu = nn.Linear(
            256 * 4 * 4 + num_classes,
            latent_dim
        )

        self.fc_logvar = nn.Linear(
            256 * 4 * 4 + num_classes,
            latent_dim
        )

        # 潜变量与类别条件拼接
        self.fc_decode = nn.Linear(
            latent_dim + num_classes,
            256 * 4 * 4
        )

    def encode(self, x, labels):
        """条件编码。"""

        h = self.encoder(x)

        # 类别标签转换为 One-hot 向量
        y = F.one_hot(
            labels,
            num_classes=self.num_classes
        ).to(dtype=h.dtype)

        # 拼接图像特征与类别条件
        h = torch.cat([h, y], dim=1)

        mu = self.fc_mu(h)
        logvar = self.fc_logvar(h)

        return mu, logvar

    def decode(self, z, labels):
        """条件解码。"""

        y = F.one_hot(
            labels,
            num_classes=self.num_classes
        ).to(dtype=z.dtype)

        # 拼接潜变量与类别条件
        z = torch.cat([z, y], dim=1)

        h = self.fc_decode(z)

        return self.decoder(h)

    def forward(self, x, labels):
        """前向传播。"""

        mu, logvar = self.encode(x, labels)

        z = self.reparameterize(mu, logvar)

        recon = self.decode(z, labels)

        return recon, mu, logvar

    @torch.no_grad()
    def sample(self, labels):
        """根据指定类别生成新的图像。"""

        device = next(self.parameters()).device

        labels = labels.to(
            device=device,
            dtype=torch.long
        )

        z = torch.randn(
            labels.size(0),
            self.latent_dim,
            device=device
        )

        return self.decode(z, labels)


if __name__ == "__main__":

    model = ConvCVAE().to(DEVICE)
    model.eval()

    x = torch.rand(
        8, 3, 32, 32,
        device=DEVICE
    )

    labels = torch.randint(
        0, NUM_CLASSES, (8,),
        device=DEVICE
    )

    # 每个类别生成8张图像
    sample_labels = torch.arange(
        NUM_CLASSES,
        device=DEVICE
    ).repeat_interleave(8)

    with torch.no_grad():

        recon, mu, logvar = model(x, labels)

        generated = model.sample(sample_labels)

    print("运行设备：", DEVICE)
    print("输入图像形状：", x.shape)
    print("类别标签形状：", labels.shape)
    print("重建图像形状：", recon.shape)
    print("均值形状：", mu.shape)
    print("对数方差形状：", logvar.shape)
    print("生成图像形状：", generated.shape)

    num_params = sum(
        p.numel()
        for p in model.parameters()
        if p.requires_grad
    )

    print(f"可训练参数量：{num_params:,}")