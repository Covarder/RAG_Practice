# FineTune/model_helper.py
from sentence_transformers import SentenceTransformer, losses
from peft import LoraConfig, TaskType, get_peft_model
import FineTune.Tune_config as config


def load_base_model():
    """加载基座模型并设置上下文长度"""
    print(f"正在加载基座模型: {config.BASE_MODEL} ...")
    model = SentenceTransformer(config.BASE_MODEL)
    model.max_seq_length = config.MAX_SEQ_LENGTH
    return model

def apply_dora_adapters(model):
    """
    注入 DoRA (Decomposed Low-Rank Adaptation) 适配器
    这是使模型适配联邦学习领域的关键步骤。
    """
    print(f"正在注入 DoRA 适配器 (Rank={config.LORA_R})...")

    peft_config = LoraConfig(
        task_type=TaskType.FEATURE_EXTRACTION,
        r=config.LORA_R,
        lora_alpha=config.LORA_ALPHA,
        lora_dropout=config.LORA_DROPOUT,
        bias="none",
        target_modules=config.TARGET_MODULES,
        use_dora=config.USE_DORA  # 核心创新点
    )

    # 获取底层 Transformers 模型并注入
    # model[0] 是 Transformer 本体
    model._first_module().auto_model = get_peft_model(
        model._first_module().auto_model,
        peft_config
    )

    print("--- 可训练参数统计 ---")
    model._first_module().auto_model.print_trainable_parameters()
    print("----------------------")

    return model


def get_innovative_loss(model):
    """
    构建损失函数：仅使用 Cached Loss
    CachedLoss: 解决 4070 显存不足导致的对比负例过少问题。
    """
    # 定义基础对比损失，使用梯度缓存技术
    # mini_batch_size 是物理显存限制 (4)
    # 实际优化的效果等同于 LOGICAL_BATCH_SIZE (64)
    train_loss = losses.CachedMultipleNegativesRankingLoss(
        model=model,
        mini_batch_size=config.BATCH_SIZE
    )

    # 稍微调高 scale 可以增加区分度 (类似 Softmax 温度系数)
    train_loss.scale = 20.0

    print(f"已构建损失函数: CachedMultipleNegativesRankingLoss (Batch={config.LOGICAL_BATCH_SIZE})")
    return train_loss