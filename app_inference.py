# app_inference.py   run at :  //http://127.0.0.1:8000/docs
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
import torch

MODEL_DIR = "indicbart_finetuned"  # folder you saved in Step 4 (or use "ai4bharat/IndicBART" for base model)

# ------------- Config: length mappings (frontend keywords exact) -------------
LENGTH_TOKEN_MAP = {
    "short": "<len_short>",
    "medium": "<len_medium>",
    "long": "<len_long>",
}

GEN_LENGTH_MAP = {
    "short": {"min_length": 8, "max_length": 24},
    "medium": {"min_length": 24, "max_length": 64},
    "long": {"min_length": 64, "max_length": 128},
}

# Generation defaults
GEN_DEFAULTS = {
    "num_beams": 4,
    "no_repeat_ngram_size": 3,
    "length_penalty": 1.0,
    "early_stopping": True,
    "do_sample": False,
}

# ------------- Load model & tokenizer -------------
device = "cuda" if torch.cuda.is_available() else "cpu"

try:
    tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR, use_fast=False)
    model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_DIR)
except Exception as e:
    # fallback to model hub
    print("Could not load local fine-tuned model. Falling back to ai4bharat/IndicBART from HF hub.")
    tokenizer = AutoTokenizer.from_pretrained("ai4bharat/IndicBART", use_fast=False)
    model = AutoModelForSeq2SeqLM.from_pretrained("ai4bharat/IndicBART")

# make sure special tokens exist (if you added them during training)
for t in ["<len_short>", "<len_medium>", "<len_long>"]:
    if t not in tokenizer.get_vocab():
        tokenizer.add_tokens([t])
        model.resize_token_embeddings(len(tokenizer))

model = model.to(device)
model.eval()

# ------------- API schema -------------
class SummarizeRequest(BaseModel):
    text: str
    length: str  # must be 'short'|'medium'|'long'

class SummarizeResponse(BaseModel):
    summary: str
    length: str
    gen_tokens: int

app = FastAPI(title="Marathi Summarizer (IndicBART)")

@app.post("/summarize", response_model=SummarizeResponse)
def summarize(req: SummarizeRequest):
    text = req.text
    length = req.length
    if not text or not isinstance(text, str):
        raise HTTPException(status_code=400, detail="`text` must be a non-empty string.")
    if length not in LENGTH_TOKEN_MAP:
        raise HTTPException(status_code=400, detail="`length` must be one of: short, medium, long")

    input_text = LENGTH_TOKEN_MAP[length] + " " + text
    # Tokenize (explicit tensors)
    inputs = tokenizer(input_text, return_tensors="pt", truncation=True, max_length=1024)
    # remove token_type_ids if present
    if "token_type_ids" in inputs:
        inputs.pop("token_type_ids")
    input_ids = inputs["input_ids"].to(device)
    attention_mask = inputs.get("attention_mask")
    if attention_mask is not None:
        attention_mask = attention_mask.to(device)

    gen_kwargs = GEN_DEFAULTS.copy()
    gen_kwargs.update(GEN_LENGTH_MAP[length])

    with torch.no_grad():
        outputs = model.generate(
            input_ids=input_ids,
            attention_mask=attention_mask,
            **gen_kwargs
        )

    summary = tokenizer.decode(outputs[0], skip_special_tokens=True, clean_up_tokenization_spaces=True)
    return SummarizeResponse(summary=summary, length=length, gen_tokens=int(outputs.shape[-1]))

