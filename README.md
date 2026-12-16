# CIFAR-10 图像生成实验：VAE 与 CVAE

神经网络与机器学习课程作业 A5（生成模型）。基于 PyTorch 实现卷积变分自编码器（VAE）、条件变分自编码器（CVAE），并通过多层类别特征调制改进 CVAE 的条件注入方式。

## 1. 项目结构

```text
A5-CIFAR10-VAE/
├── models/
│   ├── vae.py                 # 卷积 VAE
│   ├── cvae.py                # 条件 VAE
│   └── cvae_improved.py       # 多层类别特征调制 CVAE
├── config.py                  # 路径、超参数与随机种子
├── dataset.py                 # CIFAR-10 加载、划分与可视化
├── losses.py                  # 重建损失与 KL 散度
├── utils.py                   # 随机种子与损失曲线
├── train.py                   # 三种生成模型的统一训练入口
├── visualize.py               # VAE 与 CVAE 的定性对比
├── evaluate.py                # MSE、PSNR、SSIM、FID 评价
├── train_classifier.py        # 独立 ResNet-18 分类器训练
├── evaluate_condition.py      # 类别一致率与类别分布评价
├── evaluate_improved.py       # 改进 CVAE 的综合评价
├── requirements.txt
├── .gitignore
└── README.md
```

## 2. 环境配置

原实验环境：Windows、Python 3.10.20、PyTorch 2.5.1+cu121、NVIDIA GeForce RTX 4060 Laptop GPU（8 GB），使用 CUDA 与 AMP 混合精度训练。

在终端执行：

```bash
git clone https://github.com/zjr500/A5-CIFAR10-VAE.git
cd A5-CIFAR10-VAE
conda create -n image_generation python=3.10.20 -y
conda activate image_generation
```

安装 CUDA 12.1 版 PyTorch（需兼容的 NVIDIA 驱动）：

```bash
python -m pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu121
python -m pip install -r requirements.txt
```

无 NVIDIA GPU 时，将第一条安装命令的索引地址改为 `https://download.pytorch.org/whl/cpu`。代码会自动选择 CUDA 或 CPU，但 CPU 训练耗时较长。绘图使用 Microsoft YaHei 字体；非 Windows 环境如出现中文缺字，可将绘图字体替换为本机已安装的中文字体。

`requirements.txt` 固定 PyTorch、torchvision 和 torchmetrics 的版本，其余依赖列出兼容版本范围，并非原环境的完整锁定清单。

## 3. 实验设置

| 参数 | 设置 |
| --- | --- |
| 数据集 | CIFAR-10（32×32 RGB，10 类） |
| 训练集 / 验证集 / 测试集 | 45,000 / 5,000 / 10,000 |
| 随机种子 | 42 |
| 潜空间维度 | 128 |
| Batch size | 128 |
| 训练轮次 | 100 |
| 优化器 | Adam |
| 学习率 | 0.001 |
| 损失函数 | MSE 重建损失 + KL 散度（β = 1） |
| 随机生成样本数 | 每个模型 10,000 张 |

三个生成模型采用相同的训练、验证和测试数据划分及主要训练超参数，按最小验证损失选择最优权重。

## 4. 运行方式

在项目根目录执行以下命令。首次运行时自动下载 CIFAR-10 至 `data/`；已有数据可直接复用。

### 4.1 数据集检查（可选）

```bash
python dataset.py
```

### 4.2 模型训练

```bash
python train.py --model vae --epochs 100
python train.py --model cvae --epochs 100
python train.py --model cvae_improved --epochs 100
```

三个模型的权重与结果分别保存。默认实验名与模型名相同；重复使用同一实验名会覆盖对应结果。需要保留额外试验时，可通过 `--run-name` 指定新名称（默认评价脚本仍读取上述默认目录）。

### 4.3 基础实验评价

完成 VAE 和 CVAE 的训练后执行：

```bash
python visualize.py
python evaluate.py
```

生成损失曲线对比、随机生成、图像重建、条件控制与潜空间插值图，并计算 MSE、PSNR、SSIM、FID。首次计算 FID 时自动下载预训练 Inception 权重。

### 4.4 类别一致率评价

```bash
python train_classifier.py
python evaluate_condition.py
```

独立 ResNet-18 分类器仅在真实训练集上训练 30 轮，按验证准确率选择最优模型，并在真实测试集上报告准确率。类别一致率衡量分类器预测类别与 CVAE 指定类别的一致程度；VAE 仅统计预测类别分布。

### 4.5 改进模型评价

完成改进 CVAE 和独立分类器训练后执行：

```bash
python evaluate_improved.py
```

复用已有评价方法，对改进 CVAE 计算重建指标、FID、类别一致率，并输出改进前后的条件生成图像对比。

## 5. 输出文件

以下目录在运行时生成，不纳入 Git 版本管理。

```text
data/                           # CIFAR-10
checkpoints/
├── vae/                        # best.pt、last.pt
├── cvae/
├── cvae_improved/
└── classifier/                 # best.pt
results/
├── cifar10_samples.png          # 可选数据集检查
├── vae/                        # losses.csv、loss_curves.png、samples/
├── cvae/
├── cvae_improved/
└── comparison/
    ├── 01_loss_comparison.png
    ├── 02_generation_comparison.png
    ├── 03_reconstruction_comparison.png
    ├── 04_condition_control.png
    ├── 05_latent_interpolation.png
    ├── 06_improved_condition_comparison.png
    ├── metrics.csv
    ├── condition_accuracy.csv
    ├── confusion_matrix.csv
    ├── improved_metrics.csv
    ├── improved_condition_accuracy.csv
    └── improved_confusion_matrix.csv
```

仓库仅包含源代码和运行说明，不包含数据集、模型权重、实验结果或缓存。若已有本地权重和损失记录，将其放回对应目录即可直接运行评价脚本，无需重新训练。不同硬件和软件环境可能产生小幅数值差异。
