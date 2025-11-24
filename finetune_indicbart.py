# finetune_indicbart.py
import os
import math
import torch
from datasets import load_dataset, DatasetDict
from transformers import (
    AutoTokenizer, AutoModelForSeq2SeqLM,
    DataCollatorForSeq2Seq, Seq2SeqTrainingArguments, Seq2SeqTrainer
)
import evaluate
import json

# ---------- Config ----------
MODEL_NAME = "ai4bharat/IndicBART"
PREPARED_DIR = "prepared_data"
TRAIN_FILE = os.path.join(PREPARED_DIR, "train.jsonl")
VAL_FILE = os.path.join(PREPARED_DIR, "validation.jsonl")
TEST_FILE = os.path.join(PREPARED_DIR, "test.jsonl")

OUTPUT_DIR = "indicbart_finetuned"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# token length settings (same as earlier plan)
MAX_INPUT_LENGTH = 1024
MAX_TARGET_LENGTH = 128

# generation length mapping (frontend keywords)
LENGTH_MAP = {
    "short": {"min_length": 8, "max_length": 24},
    "medium": {"min_length": 24, "max_length": 64},
    "long": {"min_length": 64, "max_length": 128},
}

# Training hyperparams (tune for your GPU)
# --- Replace existing TRAINING_ARGS with this block ---
TRAINING_ARGS = {
    "output_dir": OUTPUT_DIR,
    "eval_strategy": "epoch",            # was 'evaluation_strategy'
    "save_strategy": "epoch",
    "logging_strategy": "steps",
    "logging_steps": 50,
    "per_device_train_batch_size": 4,    # lower for CPU or small GPU
    "per_device_eval_batch_size": 4,
    "predict_with_generate": True,
    "num_train_epochs": 3,
    "learning_rate": 2e-5,
    "weight_decay": 0.01,
    "save_total_limit": 3,
    "fp16": torch.cuda.is_available(),   # use fp16 if GPU available
    "push_to_hub": False,
    "load_best_model_at_end": True,
    "metric_for_best_model": "rougeL",
    "greater_is_better": True,
    "seed": 42,
}


# ---------- Load prepared data (JSONL) ----------
data_files = {}
if os.path.exists(TRAIN_FILE):
    data_files["train"] = TRAIN_FILE
if os.path.exists(VAL_FILE):
    data_files["validation"] = VAL_FILE
if os.path.exists(TEST_FILE):
    data_files["test"] = TEST_FILE

if not data_files:
    raise SystemExit("No prepared data files found in prepared_data/. Run Step 3 first.")

print("Loading dataset from files:", data_files)
dataset = load_dataset("json", data_files=data_files)

# If train/val/test single-file small sets, ensure keys exist
if "train" not in dataset:
    dataset = DatasetDict(dataset)

print(dataset)

# ---------- Load tokenizer & model ----------
print("Loading tokenizer and model:", MODEL_NAME)
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, use_fast=False)
model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_NAME)

# Ensure control tokens are in tokenizer and resize model embeddings
control_tokens = ["<len_short>", "<len_medium>", "<len_long>"]
added = tokenizer.add_tokens(control_tokens)
if added > 0:
    model.resize_token_embeddings(len(tokenizer))
    print(f"Added {added} control tokens and resized model embeddings.")

# Put model on device
device = "cuda" if torch.cuda.is_available() else "cpu"
model = model.to(device)
print("Using device:", device)

# ---------- Tokenization function ----------
def preprocess_function(examples):
    # input_text field was created in Step 3 as control_token + article
    inputs = examples.get("input_text") or examples.get("article")
    targets = examples.get("summary")
    # some datasets may pass lists; handle both
    if isinstance(inputs, str):
        batch_inputs = [inputs]
        batch_targets = [targets]
    else:
        batch_inputs = inputs
        batch_targets = targets

    model_inputs = tokenizer(batch_inputs, max_length=MAX_INPUT_LENGTH, truncation=True, padding="max_length")
    # setup labels
    with tokenizer.as_target_tokenizer():
        labels = tokenizer(batch_targets, max_length=MAX_TARGET_LENGTH, truncation=True, padding="max_length")
    # replace pad token id's in labels with -100 so loss ignores padding tokens
    label_ids = labels["input_ids"]
    label_ids = [[(lid if lid != tokenizer.pad_token_id else -100) for lid in seq] for seq in label_ids]

    model_inputs["labels"] = label_ids
    return model_inputs

# Map the dataset (use batched mapping)
tokenized = dataset.map(preprocess_function, batched=True, remove_columns=dataset["train"].column_names)

# ---------- Data collator ----------
data_collator = DataCollatorForSeq2Seq(tokenizer, model=model)

# ---------- Metrics ----------
rouge = evaluate.load("rouge")

def compute_metrics(eval_pred):
    predictions, labels = eval_pred
    # decode
    decoded_preds = tokenizer.batch_decode(predictions, skip_special_tokens=True)
    decoded_labels = []
    for lab in labels:
        lab = [ (t if t != -100 else tokenizer.pad_token_id) for t in lab ]
        decoded_labels.append(tokenizer.decode(lab, skip_special_tokens=True))
    result = rouge.compute(predictions=decoded_preds, references=decoded_labels, use_stemmer=True)
    # rouge returns dict with rouge1, rouge2, rougeL, etc.
    # return rougeL and rouge1, rouge2
    result = {k: round(v * 100, 4) for k, v in result.items()}
    # add gen length stats
    result["gen_len"] = float(sum(len(pred.split()) for pred in decoded_preds) / (len(decoded_preds) or 1))
    return result

# ---------- TrainingArguments & Trainer ----------
training_args = Seq2SeqTrainingArguments(**TRAINING_ARGS)

trainer = Seq2SeqTrainer(
    model=model,
    args=training_args,
    train_dataset=tokenized["train"] if "train" in tokenized else None,
    eval_dataset=tokenized["validation"] if "validation" in tokenized else None,
    tokenizer=tokenizer,
    data_collator=data_collator,
    compute_metrics=compute_metrics
)

# ---------- Start training (or run one epoch for a sanity check) ----------
print("Starting training...")
trainer.train()

# Save model & tokenizer
print("Training complete. Saving model to", OUTPUT_DIR)
trainer.save_model(OUTPUT_DIR)
tokenizer.save_pretrained(OUTPUT_DIR)

# Optionally evaluate on test set
if "test" in tokenized:
    print("Running evaluation on test set...")
    metrics = trainer.evaluate(eval_dataset=tokenized["test"])
    print("Test metrics:", metrics)

print("Step 4 complete (training finished).")
