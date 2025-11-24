# train_finetune_indicbart.py
"""
Fine-tune ai4bharat/IndicBART on tokenized_ds.

Usage:
    python train_finetune_indicbart.py
"""

import os
import torch
from datasets import load_from_disk
from transformers import (
    AutoTokenizer, AutoModelForSeq2SeqLM,
    DataCollatorForSeq2Seq, Seq2SeqTrainingArguments, Seq2SeqTrainer
)
import evaluate

# --------- CONFIG ----------
MODEL_NAME = "ai4bharat/IndicBART"
TOKENIZED_DIR = "tokenized_ds"
OUTPUT_DIR = "indicbart_finetuned_v2"

# Training hyperparameters - adjust based on GPU/CPU
USE_CUDA = torch.cuda.is_available()

if USE_CUDA:
    PER_DEVICE_TRAIN_BATCH_SIZE = 4   # try 8 if GPU has >=24GB
    PER_DEVICE_EVAL_BATCH_SIZE = 4
    FP16 = True
else:
    PER_DEVICE_TRAIN_BATCH_SIZE = 1
    PER_DEVICE_EVAL_BATCH_SIZE = 1
    FP16 = False

GRADIENT_ACCUMULATION_STEPS = 4   # effective batch = batch_size * grad_accum
NUM_EPOCHS = 3
LEARNING_RATE = 2e-5
SAVE_TOTAL_LIMIT = 5

# generation length mapping is used only for eval generation (Trainer uses predict_with_generate)
GEN_MAX_LENGTH = 128
GEN_MIN_LENGTH = 8

# --------- Load dataset & tokenizer/model ----------
print("Loading tokenized dataset from:", TOKENIZED_DIR)
dataset = load_from_disk(TOKENIZED_DIR)

print("Loading tokenizer & model:", MODEL_NAME)
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, use_fast=False)
model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_NAME)

# If tokenizer was expanded during tokenization, resize model embeddings
added_tokens = 0
for t in ["<len_short>", "<len_medium>", "<len_long>"]:
    if t not in tokenizer.get_vocab():
        tokenizer.add_tokens([t])
        added_tokens += 1
# If tokenizer changed, make sure we resized earlier; but check and resize if needed:
if added_tokens > 0:
    model.resize_token_embeddings(len(tokenizer))
    print(f"Added {added_tokens} tokens and resized embeddings.")

device = "cuda" if USE_CUDA else "cpu"
model = model.to(device)
print("Using device:", device)

# Data collator auto pads labels and inputs.
data_collator = DataCollatorForSeq2Seq(tokenizer, model=model)

# Metrics (requires rouge-score, nltk)
rouge = evaluate.load("rouge")

def compute_metrics(eval_pred):
    preds, labels = eval_pred
    if isinstance(preds, tuple):
        preds = preds[0]
    decoded_preds = tokenizer.batch_decode(preds, skip_special_tokens=True)
    # replace -100 in labels as pad_token_id
    labels = [[(l if l != -100 else tokenizer.pad_token_id) for l in ex] for ex in labels]
    decoded_labels = tokenizer.batch_decode(labels, skip_special_tokens=True)
    result = rouge.compute(predictions=decoded_preds, references=decoded_labels, use_stemmer=True)
    # format results
    result = {k: round(v * 100, 4) for k, v in result.items()}
    # add gen_len
    result["gen_len"] = float(sum(len(p.split()) for p in decoded_preds)/ (len(decoded_preds) or 1))
    return result

# Training args compatible with transformers 4.57 (use eval_strategy)
training_args = Seq2SeqTrainingArguments(
    output_dir=OUTPUT_DIR,
    eval_strategy="epoch",
    save_strategy="epoch",
    logging_strategy="steps",
    logging_steps=200,
    per_device_train_batch_size=PER_DEVICE_TRAIN_BATCH_SIZE,
    per_device_eval_batch_size=PER_DEVICE_EVAL_BATCH_SIZE,
    gradient_accumulation_steps=GRADIENT_ACCUMULATION_STEPS,
    predict_with_generate=True,
    generation_max_length=GEN_MAX_LENGTH,
    generation_num_beams=4,
    num_train_epochs=NUM_EPOCHS,
    learning_rate=LEARNING_RATE,
    weight_decay=0.01,
    save_total_limit=SAVE_TOTAL_LIMIT,
    fp16=FP16,
    load_best_model_at_end=True,
    metric_for_best_model="rougeL",
    greater_is_better=True,
    seed=42,
)

trainer = Seq2SeqTrainer(
    model=model,
    args=training_args,
    train_dataset=dataset["train"] if "train" in dataset else None,
    eval_dataset=dataset["validation"] if "validation" in dataset else None,
    tokenizer=tokenizer,
    data_collator=data_collator,
    compute_metrics=compute_metrics,
)

# Optional: resume from checkpoint if folder exists
last_ckpt = None
if os.path.isdir(OUTPUT_DIR):
    checkpoints = [os.path.join(OUTPUT_DIR, d) for d in os.listdir(OUTPUT_DIR)]
    checkpoints = [p for p in checkpoints if os.path.isdir(p)]
    if checkpoints:
        # pick latest modified
        last_ckpt = max(checkpoints, key=os.path.getmtime)
        print("Found checkpoint to resume:", last_ckpt)

print("Starting training ...")
trainer.train(resume_from_checkpoint=last_ckpt)

print("Saving final model to", OUTPUT_DIR)
trainer.save_model(OUTPUT_DIR)
tokenizer.save_pretrained(OUTPUT_DIR)

# Final evaluation on test set if present
if "test" in dataset:
    print("Evaluating on test set...")
    metrics = trainer.evaluate(eval_dataset=dataset["test"])
    print("Test metrics:", metrics)

print("Training finished.")
