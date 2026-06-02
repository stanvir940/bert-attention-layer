import re

def split_into_sentences(text):
    # Simple English/Bangla splitter; adjust for Bangla if needed
    sentences = re.split(r'(?<=[.!?।])\s+', text)
    sentences = [s.strip() for s in sentences if s.strip()]
    return sentences