import torch
from torch.nn.functional import normalize
import torch.nn.functional as F
from transformers import T5ForConditionalGeneration, T5Tokenizer


def get_article_embedding(text, tokenizer, model, device, max_len=256):
    encoding = tokenizer(
        text,
        truncation=True,
        padding="max_length",
        max_length=max_len,
        return_tensors="pt"
    )
    input_ids = encoding["input_ids"].to(device)
    attention_mask = encoding["attention_mask"].to(device)

    model.eval()
    with torch.no_grad():
        outputs = model.bert(
            input_ids=input_ids,
            attention_mask=attention_mask,
            return_dict=True
        )
        cls_emb = outputs.pooler_output  # [1, 768]
    return cls_emb



def get_sentence_embeddings(sentences, tokenizer, model, device, max_len=128):
    """
    Return: sentence_embeddings: [num_sentences, hidden_dim]
    """
    model.eval()
    all_embeddings = []

    for sent in sentences:
        encoding = tokenizer(
            sent,
            truncation=True,
            padding="max_length",
            max_length=max_len,
            return_tensors="pt"
        )
        input_ids = encoding["input_ids"].to(device)
        attention_mask = encoding["attention_mask"].to(device)

        with torch.no_grad():
            outputs = model.bert(
                input_ids=input_ids,
                attention_mask=attention_mask,
                return_dict=True
            )
            last_hidden = outputs.last_hidden_state  # [1, seq_len, 768]

            # Mean pooling over non-padded tokens
            mask = attention_mask.unsqueeze(-1)  # [1, seq_len, 1]
            sum_embeddings = (last_hidden * mask).sum(dim=1)  # [1, 768]
            token_counts = mask.sum(dim=1)                    # [1, 1]
            sent_emb = sum_embeddings / (token_counts + 1e-9)  # [1, 768]

        all_embeddings.append(sent_emb)

    sentence_embeddings = torch.cat(all_embeddings, dim=0)  # [num_sentences, 768]
    return sentence_embeddings



def extractive_summarize(text, tokenizer, model, device, num_sentences=2):
    sentences = split_into_sentences(text)
    if len(sentences) <= num_sentences:
        return " ".join(sentences)

    sent_emb = get_sentence_embeddings(sentences, tokenizer, model, device)
    article_emb = get_article_embedding(text, tokenizer, model, device)

    # Cosine similarity between each sentence and article [CLS]
    sent_emb_norm = normalize(sent_emb, p=2, dim=1)
    article_emb_norm = normalize(article_emb, p=2, dim=1)

    scores = (sent_emb_norm @ article_emb_norm.T).squeeze(-1)  # [num_sentences]

    # Get top-k indices
    top_indices = torch.topk(scores, num_sentences).indices.tolist()
    top_sentences = [sentences[i] for i in top_indices]

    # Optionally, keep original order
    summary = " ".join([sentences[i] for i in sorted(top_indices)])
    return summary




def abstractive_summarize(text, summarizer, tokenizer, device, max_length=512, min_length=30, num_beams=4):
    input_text = "summarize: " + text
    inputs = tokenizer(
        input_text,
        return_tensors="pt",
        truncation=True,
        max_length=max_length
    ).to(device)

    summarizer.eval()
    with torch.no_grad():
        output_ids = summarizer.generate(
            **inputs,
            max_length=min_length + 128,
            min_length=min_length,
            num_beams=num_beams,
            early_stopping=True
        )

    summary = tokenizer.decode(output_ids[0], skip_special_tokens=True)
    return summary