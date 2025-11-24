# prepare_datasets_label_lengths.py  (UPDATED)
"""
Step 3 (fixed): Load Marathi summarization datasets if available, label each example with
'short'/'medium'/'long', and save prepared datasets for training.
This version handles very small collections gracefully.
Run:
    python prepare_datasets_label_lengths.py
"""

from datasets import load_dataset
import re
import os
import json
from pathlib import Path
from sklearn.model_selection import train_test_split
import random

# ---------- CONFIG ----------
OUT_DIR = "prepared_data"
Path(OUT_DIR).mkdir(parents=True, exist_ok=True)

# length thresholds (in summary tokens) -- you can adjust after experiments
SHORT_MAX = 20     # <= 20 words -> short
MEDIUM_MAX = 60    # 21..60 -> medium
# longer than MEDIUM_MAX -> long

# If a dataset has non-Marathi examples, we attempt to filter by script (Devanagari) using regex
DEVANAGARI_RE = re.compile(r'[\u0900-\u097F]')  # Devanagari block

# ---------- TEXT CLEANING helpers ----------
def clean_text(s: str) -> str:
    if s is None:
        return ""
    s = s.strip()
    s = re.sub(r'\s+', ' ', s)
    return s

def is_marathi(s: str) -> bool:
    return bool(DEVANAGARI_RE.search(s))

def label_length_by_summary(summary: str) -> str:
    wcount = len(summary.split())
    if wcount <= SHORT_MAX:
        return "short"
    if wcount <= MEDIUM_MAX:
        return "medium"
    return "long"

# ---------- dataset loading ----------
all_examples = []

# 1) Try loading L3Cube-MahaSum if available on Hugging Face
try:
    print("Trying to load 'l3cube_mahasum' from datasets...")
    ds = load_dataset("l3cube_mahasum", split="train")
    print("Loaded l3cube_mahasum with", len(ds), "examples")
    for ex in ds:
        article = ex.get('article') or ex.get('text') or ex.get('document') or ex.get('source') or ""
        summary = ex.get('summary') or ex.get('highlights') or ex.get('target') or ""
        article = clean_text(article)
        summary = clean_text(summary)
        if not article or not summary:
            continue
        if not is_marathi(article) and not is_marathi(summary):
            continue
        label = label_length_by_summary(summary)
        all_examples.append({"article": article, "summary": summary, "length": label})
except Exception as e:
    print("Could not load l3cube_mahasum from datasets (it may not be available). Exception:", str(e))

# 2) Try loading XLSum (marathi subset) if available
try:
    print("Trying to load xlsum (all languages) and filter for 'mr' ...")
    xls = load_dataset("xlsum", split="train")
    print("Loaded xlsum with", len(xls), "examples (global)")
    for ex in xls:
        lang = ex.get('language') or ex.get('lang') or ""
        if str(lang).lower() not in ("mr", "marathi"):
            continue
        article = clean_text(ex.get('document') or ex.get('article') or "")
        summary = clean_text(ex.get('summary') or "")
        if not article or not summary:
            continue
        if not is_marathi(article) and not is_marathi(summary):
            continue
        label = label_length_by_summary(summary)
        all_examples.append({"article": article, "summary": summary, "length": label})
except Exception as e:
    print("Could not load xlsum or filter it. Exception:", str(e))

# 3) If nothing loaded from HF datasets, create small synthetic examples (for testing)
if len(all_examples) == 0:
    print("No external datasets found. Creating a few synthetic examples for testing.")
    examples = [
        {"article": "पुण्यात नवीन उद्यान उघडले. लोकांना येथे येण्यास आवडते.", "summary": "पुण्यात नवीन उद्यान उघडले.", "length": "short"},
        {"article": "शहरात सार्वजनिक वाहतुकीचे नवे नियम लागू झाले. प्रवाशांच्या सुविधेसाठी बस-वेगवेगळ्या मार्गांवर जास्त सुविधा दिल्या जात आहेत.", "summary": "शहरात सार्वजनिक वाहतुकीसाठी नव्या नियम व सुविधा लागू.", "length": "medium"},
        {"article": "राज्यात आर्थिक योजना जाहीर करण्यात आल्या आहेत. या योजनेमुळे रोजगार निर्मिती, पायाभूत सुविधा, शिक्षण व आरोग्य क्षेत्रातील सुधारणा होण्याची अपेक्षा आहे. विविध भागातील शेतकरी व लघुउद्योगांना मदत मिळेल.", "summary": "राज्यात विविध क्षेत्रांसाठी विस्तृत आर्थिक योजना जाहीर; रोजगार, शिक्षण आणि आरोग्य सुधारण्याची अपेक्षा.", "length": "long"},
    ]
    all_examples.extend(examples)

print("Total examples collected:", len(all_examples))

# ---------- create train/val/test splits ----------
n = len(all_examples)

def safe_split(examples):
    # If dataset is very small, create deterministic splits:
    # ensure at least 1 example in train, val, test if possible
    if n < 5:
        random.seed(42)
        shuffled = examples.copy()
        random.shuffle(shuffled)
        if n == 1:
            return shuffled, [], []
        if n == 2:
            return shuffled[:1], shuffled[1:2], []
        if n == 3:
            return shuffled[:1], shuffled[1:2], shuffled[2:3]
        if n == 4:
            return shuffled[:2], [shuffled[2]], [shuffled[3]]
    else:
        # try stratified split first, but fallback to non-stratified if stratify fails
        articles = [e["article"] for e in examples]
        lengths = [e["length"] for e in examples]
        try:
            train_idx, rest_idx = train_test_split(range(len(articles)), test_size=0.2, random_state=42, stratify=lengths)
            rest_articles = [articles[i] for i in rest_idx]
            rest_lengths = [lengths[i] for i in rest_idx]
            # split rest into val/test
            val_idx_rel, test_idx_rel = train_test_split(range(len(rest_articles)), test_size=0.5, random_state=42, stratify=rest_lengths)
            train = [examples[i] for i in train_idx]
            val = [rest_articles[i] for i in val_idx_rel]
            test = [rest_articles[i] for i in test_idx_rel]
            return train, val, test
        except Exception as e:
            # fallback: non-stratified split
            print("Stratified split failed; falling back to non-stratified split. Exception:", str(e))
            random.seed(42)
            shuffled = examples.copy()
            random.shuffle(shuffled)
            t = int(0.8 * n)
            v = int(0.5 * (n - t))
            train = shuffled[:t]
            val = shuffled[t:t+v]
            test = shuffled[t+v:]
            return train, val, test

# call safe_split
train, validation, test = safe_split(all_examples)

print("Train:", len(train), "Val:", len(validation), "Test:", len(test))

# ---------- Optionally: prepend control token to article now
def prepend_token(ex):
    token_map = {"short": "<len_short>", "medium": "<len_medium>", "long": "<len_long>"}
    ex["input_text"] = token_map[ex["length"]] + " " + ex["article"]
    return ex

train = [prepend_token(x) for x in train]
validation = [prepend_token(x) for x in validation]
test = [prepend_token(x) for x in test]

# ---------- Save datasets to JSONL files ----------
def save_jsonl(list_of_dicts, filename):
    path = os.path.join(OUT_DIR, filename)
    with open(path, "w", encoding="utf-8") as f:
        for ex in list_of_dicts:
            f.write(json.dumps(ex, ensure_ascii=False) + "\n")
    print("Saved", len(list_of_dicts), "examples to", path)

save_jsonl(train, "train.jsonl")
save_jsonl(validation, "validation.jsonl")
save_jsonl(test, "test.jsonl")
save_jsonl(train[:10], "train_sample10.jsonl")

print("Step 3 complete. Prepared data in directory:", OUT_DIR)
print("Each example has fields: article, summary, length, input_text (article prefixed with control token)")
