from datasets import load_dataset
import torch
from torch.utils.data import Dataset
from transformers import BertTokenizer

class AGNewsDataset(Dataset):
    def __init__(self, split="train", max_len=256):
        self.dataset = load_dataset("ag_news")[split]
        self.tokenizer = BertTokenizer.from_pretrained("bert-base-uncased")
        self.max_len = max_len

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        item = self.dataset[idx]
        text = item["title"] + " " + item["content"]
        label = item["label"]  # 0–3

        encoding = self.tokenizer(
            text,
            truncation=True,
            padding="max_length",
            max_length=self.max_len,
            return_tensors="pt"
        )

        return {
            "input_ids": encoding["input_ids"].squeeze(0),
            "attention_mask": encoding["attention_mask"].squeeze(0),
            "labels": torch.tensor(label, dtype=torch.long)
        }