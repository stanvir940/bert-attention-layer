# Bangla-T5
# You can fine‑tune mt5-small or a Bangla‑specific T5 if available.

from transformers import T5ForConditionalGeneration, T5Tokenizer

def load_summarizer(model_name="google/mt5-small"):
    tokenizer = T5Tokenizer.from_pretrained(model_name)
    model = T5ForConditionalGeneration.from_pretrained(model_name)
    return model, tokenizer