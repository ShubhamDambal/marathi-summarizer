# tokenize_prepare_dataset.py
"""
Tokenize prepared_data/*.jsonl into a HuggingFace Dataset and save tokenized dataset to disk.
Run:
    python tokenize_prepare_dataset.py
Outputs:
    tokenized_ds/   (HuggingFace dataset saved to disk)
"""

import os
from datasets import load_dataset, DatasetDict
from transformers import AutoTokenizer
import json

MODEL_NAME = "ai4bharat/IndicBART"
PREPARED_DIR = "prepared_data"
TOKENIZED_DIR = "tokenized_ds"
os.makedirs(TOKENIZED_DIR, exist_ok=True)

# Tokenization lengths - adjust if articles are longer
MAX_INPUT_LENGTH = 1024
MAX_TARGET_LENGTH = 150  # adjust according to 'long' length needs

print("Loading raw json files from prepared_data/")
data_files = {}
for split, fname in [("train", "train.jsonl"), ("validation", "validation.jsonl"), ("test", "test.jsonl")]:
    p = os.path.join(PREPARED_DIR, fname)
    if os.path.exists(p):
        data_files[split] = p
    else:
        print(f"Warning: {p} not found, skipping.")

dataset = load_dataset("json", data_files=data_files)
print("Raw dataset loaded:", dataset)

print("Loading tokenizer:", MODEL_NAME)
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, use_fast=False)

# ensure control tokens are present
control_tokens = ["<len_short>", "<len_medium>", "<len_long>"]
added = tokenizer.add_tokens(control_tokens)
if added > 0:
    print(f"Added {added} control tokens to tokenizer. IMPORTANT: you must resize model embeddings before training.")

# tokenization mapping function
def preprocess(examples):
    # examples contains lists of strings
    inputs = examples.get("input_text") or examples.get("article")
    targets = examples.get("summary")
    # tokenization
    model_inputs = tokenizer(inputs, max_length=MAX_INPUT_LENGTH, truncation=True)
    # tokenize targets
    with tokenizer.as_target_tokenizer():
        labels = tokenizer(targets, max_length=MAX_TARGET_LENGTH, truncation=True)
    model_inputs["labels"] = labels["input_ids"]
    return model_inputs

print("Tokenizing dataset (this may take a while)...")
tokenized = dataset.map(preprocess, batched=True, remove_columns=dataset["train"].column_names)

print("Saving tokenized dataset to disk:", TOKENIZED_DIR)
tokenized.save_to_disk(TOKENIZED_DIR)
print("Saved. You can now train using the tokenized dataset directory.")
