import numpy as np
import evaluate
from typing import Any, cast
from datasets import load_dataset
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    TrainingArguments,
    Trainer,
)

MODEL_ID = "distilbert-base-uncased"
REPO_NAME = "gova1/distilbert-banking-intents"

# 1. Load your local CSV splits
dataset = load_dataset("csv", data_files={
    "train": "train.csv",
    "validation": "val.csv",
    "test": "test.csv"
})

labels = sorted(list(set(dataset["train"]["label"])))
label2id = {l: i for i, l in enumerate(labels)}
id2label = {i: l for i, l in enumerate(labels)}

tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)

def preprocess(batch):
    tokens = tokenizer(batch["text"], truncation=True, padding="max_length", max_length=128)
    tokens["labels"] = [label2id[l] for l in batch["label"]]
    return tokens

tokenized_ds = dataset.map(preprocess, batched=True, remove_columns=dataset["train"].column_names)


# 2. Initialize model
model = AutoModelForSequenceClassification.from_pretrained(
    MODEL_ID, num_labels=len(labels), id2label=id2label, label2id=label2id
)

# 3. Metrics
accuracy_metric = evaluate.load("accuracy")
f1_metric = evaluate.load("f1")

def compute_metrics(eval_pred):
    logits, refs = eval_pred
    predictions = np.argmax(logits, axis=-1)
    return {
        "accuracy": cast(Any, accuracy_metric.compute(predictions=predictions, references=refs))["accuracy"],
        "f1": cast(Any, f1_metric.compute(predictions=predictions, references=refs, average="weighted"))["f1"],
    }

# 4. Training settings
training_args = TrainingArguments(
    output_dir="./results",
    eval_strategy="epoch",
    save_strategy="epoch",
    learning_rate=2e-5,
    per_device_train_batch_size=16,
    num_train_epochs=3,
    weight_decay=0.01,
    load_best_model_at_end=True,
    push_to_hub=True,
    hub_model_id=REPO_NAME,
)

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=tokenized_ds["train"],
    eval_dataset=tokenized_ds["validation"],
    processing_class=tokenizer,
    compute_metrics=compute_metrics,
)

# 5. Train, evaluate on unseen test set, and upload to Hugging Face
trainer.train()
test_results = trainer.evaluate(eval_dataset=cast(Any, tokenized_ds["test"]))
print("\n=== FINAL TEST RESULTS ===")
print(test_results)

trainer.push_to_hub()
print(f"\nModel uploaded to: https://huggingface.co{REPO_NAME}")
