from pathlib import Path
import torch

# 路径配置
ROOT_DIR = Path(__file__).resolve().parent
DATA_DIR = ROOT_DIR / "data"
CHECKPOINT_DIR = ROOT_DIR / "checkpoints"
RESULT_DIR = ROOT_DIR / "results"

# 实验环境
SEED = 42
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
NUM_WORKERS = 4

# 数据集参数
IMAGE_SIZE = 32
IMAGE_CHANNELS = 3
NUM_CLASSES = 10
VAL_SIZE = 5000

CLASS_NAMES = [
    "飞机", "汽车", "鸟", "猫", "鹿",
    "狗", "青蛙", "马", "船", "卡车"
]

# 模型参数
LATENT_DIM = 128

# 训练参数
BATCH_SIZE = 128
EPOCHS = 100
LEARNING_RATE = 1e-3
BETA = 1.0

# 实验评价参数
NUM_GENERATED_IMAGES = 10000