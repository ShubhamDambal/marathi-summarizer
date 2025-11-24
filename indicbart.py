# indicbart_debug_fixed.py
import os
import torch
import traceback
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

def main():
    # Print which file is being run (helps ensure you're executing the intended script)
    print("Running file:", os.path.abspath(__file__))

    model_name = "ai4bharat/IndicBART"

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("device:", device)

    # 1) Load tokenizer and model
    tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=False)
    model = AutoModelForSeq2SeqLM.from_pretrained(model_name)
    model = model.to(device)

    # 2) Add control tokens for length and resize embeddings (if needed)
    length_tokens = ["<len_short>", "<len_medium>", "<len_long>"]
    num_added = tokenizer.add_tokens(length_tokens)
    if num_added > 0:
        model.resize_token_embeddings(len(tokenizer))
    print(f"Added {num_added} new tokens (if >0). Vocab size now: {len(tokenizer)}")

    # 3) Example Marathi text (you can replace this)
    marathi_text = (
        "पुण्यात एका मोठ्या उद्यानाचे उद्घाटन झाले. या उद्यानात विविध प्रकारच्या फुलं व झाडं आहेत. "
        "लोकांना निसर्गाचा आनंद घेण्यासाठी व आरामासाठी येथे येण्यास प्रोत्साहित केले आहे. "
        "शहरातील प्रदूषण कमी करण्यासाठी हे उद्यान महत्त्वाचे आहे."
    )

    # Map frontend keyword to length token and generation params
    length_keyword = "short"  # change to "medium" or "long" to test
    length_token_map = {
        "short": "<len_short>",
        "medium": "<len_medium>",
        "long": "<len_long>"
    }
    gen_length_map = {
        "short": {"min_length": 8, "max_length": 24},
        "medium": {"min_length": 24, "max_length": 64},
        "long": {"min_length": 64, "max_length": 128},
    }

    assert length_keyword in length_token_map, "length must be short/medium/long"

    # 4) Prepare input_text and tokenized tensors (do NOT call .to(device) on the whole BatchEncoding)
    input_text = length_token_map[length_keyword] + " " + marathi_text
    inputs = tokenizer(input_text, return_tensors="pt", truncation=True, max_length=1024)

    # DEBUG: show what keys tokenizer returned
    print("Tokenizer output keys before sanitizing:", list(inputs.keys()))

    # Remove token_type_ids if present (this is the source of the ValueError)
    if "token_type_ids" in inputs:
        print("Found token_type_ids in tokenizer output — removing it before generation.")
        inputs.pop("token_type_ids")

    # DEBUG: confirm keys after removal
    print("Tokenizer output keys after sanitizing:", list(inputs.keys()))

    # Move tensors explicitly to device
    input_ids = inputs["input_ids"].to(device)
    attention_mask = inputs.get("attention_mask")
    if attention_mask is not None:
        attention_mask = attention_mask.to(device)

    # 5) Generation parameters (tweak later as needed)
    gen_kwargs = {
        "num_beams": 4,
        "no_repeat_ngram_size": 3,
        "early_stopping": True,
        "length_penalty": 1.0,
        **gen_length_map[length_keyword],
    }

    # 6) Generate (safe call with try/except)
    try:
        with torch.no_grad():
            # IMPORTANT: pass only input_ids and attention_mask (no **inputs)
            outputs = model.generate(
                input_ids=input_ids,
                attention_mask=attention_mask,
                **gen_kwargs
            )

        summary = tokenizer.decode(outputs[0], skip_special_tokens=True, clean_up_tokenization_spaces=True)

        print("\n=== INPUT ===")
        print(marathi_text)
        print("\n=== GENERATED SUMMARY (length =", length_keyword, ") ===")
        print(summary)

    except Exception:
        print("Error while generating summary:")
        traceback.print_exc()

if __name__ == "__main__":
    main()
