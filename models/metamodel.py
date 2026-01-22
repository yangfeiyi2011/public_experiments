import torch
import higher
from transformers import AutoTokenizer, AutoModelForSequenceClassification, AdamW
from datasets import load_dataset

# 使用 BERT 基础模型
model_name = "bert-base-uncased"
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForSequenceClassification.from_pretrained(model_name, num_labels=2)

# 假设有多个任务数据集（这里只用一个数据集模拟多个任务）
datasets = {
    "finance": load_dataset("ag_news", split="train[:1%]").shuffle().select(range(100)),
    "healthcare": load_dataset("ag_news", split="train[1%:2%]").shuffle().select(range(100)),
    "ecommerce": load_dataset("ag_news", split="train[2%:3%]").shuffle().select(range(100)),
}


# 数据预处理函数
def preprocess_data(batch):
    return tokenizer(batch['text'], truncation=True, padding=True, max_length=128)


# 对每个任务数据集进行预处理
for key in datasets:
    datasets[key] = datasets[key].map(preprocess_data, batched=True)

# 模拟 MAML 训练过程
meta_lr = 1e-5  # 元学习率
task_lr = 1e-3  # 任务学习率
inner_steps = 5  # 内循环步数

meta_optimizer = AdamW(model.parameters(), lr=meta_lr)

# Meta-Training阶段
for epoch in range(3):
    print(f"\nMeta-epoch {epoch + 1}")

    # 在每个任务中执行内循环优化
    for task_name, task_data in datasets.items():
        print(f"  Training on task: {task_name}")

        # 从任务数据集中抽取一个批次
        batch = task_data[:16]
        inputs = {k: torch.tensor(batch[k]) for k in ['input_ids', 'attention_mask']}
        labels = torch.tensor(batch['label'])

        # 在内循环中使用 higher 库进行模型参数的暂时更新
        with higher.innerloop_ctx(model, AdamW(model.parameters(), lr=task_lr)) as (meta_model, diffopt):
            for _ in range(inner_steps):
                outputs = meta_model(**inputs, labels=labels)
                loss = outputs.loss
                diffopt.step(loss)

            # 外循环计算任务损失
            meta_outputs = meta_model(**inputs, labels=labels)
            meta_loss = meta_outputs.loss
            meta_loss.backward()

        # 清空 GPU 缓存
        torch.cuda.empty_cache()

    # 使用累积的梯度更新原始模型
    meta_optimizer.step()
    meta_optimizer.zero_grad()

# Meta-Testing阶段：测试模型在新任务上的快速适应性
test_task_data = load_dataset("ag_news", split="train[3%:3.1%]").map(preprocess_data, batched=True)
test_batch = test_task_data[:16]
test_inputs = {k: torch.tensor(test_batch[k]) for k in ['input_ids', 'attention_mask']}
test_labels = torch.tensor(test_batch['label'])

# 微调模型测试新任务
with torch.no_grad():
    outputs = model(**test_inputs, labels=test_labels)
    print("Test Loss:", outputs.loss.item())