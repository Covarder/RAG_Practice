# FineTune/train.py
import os
from datasets import Dataset
from sentence_transformers import SentenceTransformerTrainer, SentenceTransformerTrainingArguments
from sentence_transformers.training_args import BatchSamplers

# 导入我们可以拆分出的模块
import FineTune.Tune_config as config
from FineTune.data_utils import ensure_dataset, load_train_data
from FineTune.model_helper import apply_dora_adapters, get_innovative_loss, load_base_model

def convert_to_hf_dataset(examples):
    """将 data_utils 的 InputExample 转换为 HuggingFace Dataset"""
    data_list = []
    for ex in examples:
        item = {
            "anchor": ex.texts[0],
            "positive": ex.texts[1]
        }
        # 如果存在负例，则加入
        if len(ex.texts) > 2:
            item["negative"] = ex.texts[2]
        data_list.append(item)
    return Dataset.from_list(data_list)

def main():
    # 1. 准备数据（不存在则自动生成）
    os.makedirs(config.DATA_DIR, exist_ok=True)
    splits = ensure_dataset(
        all_data_path=config.RAW_DATA_FILE,
        split_dir=config.DATA_DIR,
        repeats=config.DATA_REPEATS,
        seed=config.RANDOM_SEED,
    )
    train_file = splits["train"]

    # 2. 准备模型 (包含 DoRA 注入)
    model = load_base_model()
    model = apply_dora_adapters(model)

    # 3. 准备数据
    print("正在加载并转换数据...")
    raw_examples = load_train_data(train_file)
    train_dataset = convert_to_hf_dataset(raw_examples)
    print(f"数据加载完成，共 {len(train_dataset)} 条样本。")

    # 4. 准备损失函数 (包含 Matryoshka + Cached 创新)
    train_loss = get_innovative_loss(model)

    # 5. 设置训练参数
    # 注意：这里 per_device_train_batch_size 设置为逻辑大小 (64)
    # 因为我们使用了 CachedLoss，它会在内部处理物理显存 (4) 的限制
    args = SentenceTransformerTrainingArguments(
        output_dir=config.OUTPUT_PATH,
        num_train_epochs=config.NUM_EPOCHS,
        per_device_train_batch_size=config.LOGICAL_BATCH_SIZE,
        learning_rate=config.LEARNING_RATE,
        warmup_ratio=0.1,
        fp16=True,      # 开启混合精度加速
        bf16=False,
        batch_sampler=BatchSamplers.NO_DUPLICATES, # 必须：避免同一 Batch 出现重复数据
        save_strategy="epoch",
        logging_steps=10,
        report_to="none"
    )

    # 6. 初始化 Trainer
    trainer = SentenceTransformerTrainer(
        model=model,
        args=args,
        train_dataset=train_dataset,
        loss=train_loss,
    )

    # 7. 开始训练
    print("\n🚀 开始联邦学习领域专属微调 (DoRA + MRL)...")
    try:
        trainer.train()
    except Exception as e:
        print(f"\n❌ 训练过程中发生错误: {e}")
        print("如果是显存不足 (OOM)，请在 config.py 中调小 BATCH_SIZE。")
        return

    # 8. 保存最终模型
    print(f"\n✅ 训练完成！正在保存至: {os.path.abspath(config.OUTPUT_PATH)}")
    # SentenceTransformers 会自动合并 LoRA 权重，方便直接使用
    model.save(config.OUTPUT_PATH)
    print("提示：在 RAG 系统中，您现在可以加载此路径作为 embedding_model_path。")

if __name__ == "__main__":
    main()