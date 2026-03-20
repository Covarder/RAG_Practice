import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
REPORT_DIR = os.path.join(BASE_DIR, "reports")

# === 基础路径配置 ===
BASE_MODEL = "BAAI/bge-m3"
RAW_DATA_FILE = os.path.join(DATA_DIR, "fl_triplets_all.jsonl")
TRAIN_FILE = os.path.join(DATA_DIR, "train.jsonl")
DEV_FILE = os.path.join(DATA_DIR, "dev.jsonl")
TEST_FILE = os.path.join(DATA_DIR, "test.jsonl")
OUTPUT_PATH = os.path.join(BASE_DIR, "fine_tuned_fl_final")
EXPERIMENT_RESULT_JSON = os.path.join(REPORT_DIR, "quick_experiment_results.json")
EXPERIMENT_RESULT_MD = os.path.join(REPORT_DIR, "EXPERIMENT_REPORT.md")

# === 训练超参数 ===
# 显存优化: RTX 4070 (12G) 推荐 Batch=4
# 如果显存更小，改为 2；如果更大，改为 8
BATCH_SIZE = 4
MAX_SEQ_LENGTH = 512    # FL论文通常较长，保留较长上下文
NUM_EPOCHS = 3
LEARNING_RATE = 2e-4    # LoRA/DoRA 需要比全量微调更大的学习率

# === 创新点 1: DoRA 配置 ===
# DoRA (Weight-Decomposed LoRA) 比普通 LoRA 收敛更快、性能更强
USE_DORA = True
LORA_R = 16            # 秩
LORA_ALPHA = 32        # 缩放系数
LORA_DROPOUT = 0.05
TARGET_MODULES = ["query", "key", "value", "dense"] # 针对 Transformer 注意力层微调

# === 创新点 2: 梯度缓存 (Gradient Cache) ===
# 物理显存只能跑 Batch=4，但对比学习需要大 Batch。
# 使用 Cache 机制欺骗模型，让它通过累积梯度以为自己在跑 Batch=64。
# 这直接决定了"文本表示优化"的效果上限。
LOGICAL_BATCH_SIZE = 64

# === 数据与实验辅助参数 ===
DATA_REPEATS = 40
RANDOM_SEED = 42

