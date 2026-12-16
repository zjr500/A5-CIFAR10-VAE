import torch
import torch.nn as nn
import torch.nn.functional as F

from config import LATENT_DIM, NUM_CLASSES, DEVICE
from models.cvae import ConvCVAE


class ImprovedCVAE(ConvCVAE):

    def __init__(
        self,
        latent_dim=LATENT_DIM,
        num_classes=NUM_CLASSES
    ):
        super().__init__(latent_dim, num_classes)

        # 128通道特征的类别调制参数
        self.condition_128 = nn.Linear(
            num_classes, 128 * 2
        )

        # 64通道特征的类别调制参数
        self.condition_64 = nn.Linear(
            num_classes, 64 * 2
        )

        # 初始化为恒等调制，保证初始数值稳定
        for layer in [
            self.condition_128,
            self.condition_64
        ]:
            nn.init.zeros_(layer.weight)
            nn.init.zeros_(layer.bias)

    def modulate(self, h, y, condition_layer):
        """根据类别条件调制图像特征。"""

        params = condition_layer(y)

        gamma, delta = params.chunk(2, dim=1)

        gamma = gamma[:, :, None, None]
        delta = delta[:, :, None, None]

        return (1 + gamma) * h + delta

    def decode(self, z, labels):
        """多层类别条件解码。"""

        y = F.one_hot(
            labels,
            num_classes=self.num_classes
        ).to(dtype=z.dtype)

        # 解码器入口的类别条件
        h = torch.cat([z, y], dim=1)
        h = self.fc_decode(h)

        # 恢复空间维度
        h = self.decoder[0](h)

        # 第一层转置卷积
        h = self.decoder[1](h)
        h = self.decoder[2](h)

        # 128通道类别特征调制
        h = self.modulate(
            h, y, self.condition_128
        )

        h = self.decoder[3](h)

        # 第二层转置卷积
        h = self.decoder[4](h)
        h = self.decoder[5](h)

        # 64通道类别特征调制
        h = self.modulate(
            h, y, self.condition_64
        )

        h = self.decoder[6](h)

        # 输出图像
        h = self.decoder[7](h)
        h = self.decoder[8](h)

        return h


if __name__ == "__main__":

    model = ImprovedCVAE().to(DEVICE)
    model.eval()

    x = torch.rand(
        8, 3, 32, 32,
        device=DEVICE
    )

    labels = torch.randint(
        0, NUM_CLASSES, (8,),
        device=DEVICE
    )

    sample_labels = torch.arange(
        NUM_CLASSES,
        device=DEVICE
    ).repeat_interleave(8)

    with torch.no_grad():

        recon, mu, logvar = model(x, labels)

        generated = model.sample(sample_labels)

    print("运行设备：", DEVICE)
    print("输入图像形状：", x.shape)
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