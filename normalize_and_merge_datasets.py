# normalize_and_merge_datasets.py
"""
Usage:
1. Place your datasets like:
   short_dataset/
       train.json   (or .jsonl)
       val.json
       test.json
   medlong_dataset/
       train.json   (or .jsonl)
       val.json
       test.json

2. Run:
   python normalize_and_merge_datasets.py

Output:
 prepared_data/
   train.jsonl
   validation.jsonl
   test.jsonl
Each JSON line: {"id":..., "article":..., "summary":..., "length":..., "input_text":...}
"""

import os
import json
import random
from pathlib import Path

# ========== CONFIG ==========
SHORT_DS_DIR = "short_dataset"       # folder containing short dataset files (train.json ...)
MEDLONG_DS_DIR = "medlong_dataset"   # folder containing medium+long dataset
OUT_DIR = "prepared_data"            # result folder
Path(OUT_DIR).mkdir(parents=True, exist_ok=True)

# thresholds to infer length from summary word count (you can tweak)
SHORT_MAX = 20
MEDIUM_MAX = 60

# Utility functions to read either JSONL or JSON array file
def read_json_lines_or_array(file_path):
    file_path = Path(file_path)
    if not file_path.exists():
        return []
    text = file_path.read_text(encoding="utf-8").strip()
    if not text:
        return []
    if text[0] == '[':
        # JSON array
        arr = json.loads(text)
        return arr
    # otherwise assume JSONL: one JSON per line
    lines = []
    for line in text.splitlines():
        if not line.strip():
            continue
        try:
            lines.append(json.loads(line))
        except Exception as e:
            # try to be forgiving (strip trailing commas etc.)
            line2 = line.rstrip(', \t\n')
            lines.append(json.loads(line2))
    return lines

def normalize_short_record(rec):
    # expected fields: id, url, title, summary, text
    article_parts = []
    # use title if present
    title = rec.get("title") or rec.get("headline") or ""
    body = rec.get("text") or rec.get("article") or rec.get("body") or ""
    if title:
        article_parts.append(title.strip())
    if body:
        article_parts.append(body.strip())
    article = "\n".join([p for p in article_parts if p])
    summary = rec.get("summary") or rec.get("highlights") or rec.get("short_summary") or ""
    # id
    _id = rec.get("id") or rec.get("uid") or rec.get("url") or None
    return {"id": _id, "article": article.strip(), "summary": summary.strip()}

def normalize_medlong_record(rec):
    # expected fields: text, summary
    article = rec.get("text") or rec.get("article") or rec.get("document") or ""
    summary = rec.get("summary") or rec.get("highlights") or rec.get("target") or ""
    _id = rec.get("id") or rec.get("uid") or None
    return {"id": _id, "article": article.strip(), "summary": summary.strip()}

def infer_length_from_summary(summary):
    wc = len(summary.split())
    if wc <= SHORT_MAX:
        return "short"
    if wc <= MEDIUM_MAX:
        return "medium"
    return "long"

def process_split(short_file, medlong_file):
    examples = []
    # read short dataset split
    if short_file and os.path.exists(short_file):
        recs = read_json_lines_or_array(short_file)
        for r in recs:
            nr = normalize_short_record(r)
            if not nr["article"] or not nr["summary"]:
                continue
            nr["length"] = "short"
            examples.append(nr)
    # read medlong dataset split
    if medlong_file and os.path.exists(medlong_file):
        recs = read_json_lines_or_array(medlong_file)
        for r in recs:
            nr = normalize_medlong_record(r)
            if not nr["article"] or not nr["summary"]:
                continue
            # infer label
            nr["length"] = infer_length_from_summary(nr["summary"])
            examples.append(nr)
    return examples

def prepend_control_token(ex):
    token_map = {"short": "<len_short>", "medium": "<len_medium>", "long": "<len_long>"}
    t = ex["length"]
    ex["input_text"] = token_map.get(t, "<len_medium>") + " " + ex["article"]
    return ex

def write_jsonl(list_of_dicts, outpath):
    with open(outpath, "w", encoding="utf-8") as fw:
        for d in list_of_dicts:
            fw.write(json.dumps(d, ensure_ascii=False) + "\n")

def main():
    random.seed(42)

    splits = ["train", "val", "test", "validation"]
    # allow both val.json or validation.json
    def split_file(dirpath, split):
        p1 = os.path.join(dirpath, f"{split}.json")
        p2 = os.path.join(dirpath, f"{split}.jsonl")
        # accept 'validation' name too
        if split == "val":
            p_alt = os.path.join(dirpath, "validation.json")
            p_alt2 = os.path.join(dirpath, "validation.jsonl")
            for p in (p1, p2, p_alt, p_alt2):
                if os.path.exists(p):
                    return p
        for p in (p1, p2):
            if os.path.exists(p):
                return p
        return None

    short_dir = SHORT_DS_DIR
    medlong_dir = MEDLONG_DS_DIR

    combined = {"train": [], "validation": [], "test": []}

    # Process TRAIN
    train_short = split_file(short_dir, "train")
    train_medlong = split_file(medlong_dir, "train")
    train_examples = process_split(train_short, train_medlong)
    print("Found train examples:", len(train_examples))

    # Process VALIDATION
    val_short = split_file(short_dir, "val")
    val_medlong = split_file(medlong_dir, "val")
    val_examples = process_split(val_short, val_medlong)
    print("Found validation examples:", len(val_examples))

    # Process TEST
    test_short = split_file(short_dir, "test")
    test_medlong = split_file(medlong_dir, "test")
    test_examples = process_split(test_short, test_medlong)
    print("Found test examples:", len(test_examples))

    # If validation files missing but you have large train, create split from train
    if len(val_examples) == 0 and len(train_examples) > 1000:
        # create 90/5/5 split
        random.shuffle(train_examples)
        n = len(train_examples)
        n_val = max(1, int(0.05 * n))
        n_test = max(1, int(0.05 * n))
        val_examples = train_examples[:n_val]
        test_examples = train_examples[n_val:n_val+n_test]
        train_examples = train_examples[n_val+n_val:]
        print("Auto-split: new train/val/test sizes:", len(train_examples), len(val_examples), len(test_examples))

    # If any split is empty, we still proceed (script will save what's present)
    # Normalize each example and prepend control token
    train_examples = [prepend_control_token(e) for e in train_examples]
    val_examples = [prepend_control_token(e) for e in val_examples]
    test_examples = [prepend_control_token(e) for e in test_examples]

    # save
    write_jsonl(train_examples, os.path.join(OUT_DIR, "train.jsonl"))
    write_jsonl(val_examples, os.path.join(OUT_DIR, "validation.jsonl"))
    write_jsonl(test_examples, os.path.join(OUT_DIR, "test.jsonl"))

    print("Saved prepared_data/train.jsonl (examples):", len(train_examples))
    print("Saved prepared_data/validation.jsonl (examples):", len(val_examples))
    print("Saved prepared_data/test.jsonl (examples):", len(test_examples))

if __name__ == "__main__":
    main()
