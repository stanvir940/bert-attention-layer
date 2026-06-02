import os
import pandas as pd
import torch
from torch.utils.data import Dataset
from transformers import AutoTokenizer

class BanglaNewsDataset(Dataset):
    """Load Bangla news dataset with multiple CSV files per category."""

    def __init__(self, data_dir, tokenizer, max_len=256, split="train", train_ratio=0.8, sample_limit=None):
        """
        Args:
            data_dir: Path to directory containing category folders
            tokenizer: Tokenizer instance
            max_len: Maximum sequence length
            split: "train" or "val"
            train_ratio: Ratio of training data (0.8 = 80% train, 20% val)
            sample_limit: Maximum samples per category (for quick testing)
        """
        self.tokenizer = tokenizer
        self.max_len = max_len

        # Get class directories
        classes = sorted([d for d in os.listdir(data_dir) if os.path.isdir(os.path.join(data_dir, d))])
        self.class_to_label = {c: i for i, c in enumerate(classes)}
        self.label_to_class = {i: c for c, i in self.class_to_label.items()}

        texts, labels = [], []
        for class_name in classes:
            class_dir = os.path.join(data_dir, class_name)
            label = self.class_to_label[class_name]
            
            # Load all CSV files in the category
            csv_files = [f for f in os.listdir(class_dir) if f.endswith('.csv')]
            
            for csv_file in sorted(csv_files):
                csv_path = os.path.join(class_dir, csv_file)
                try:
                    df = pd.read_csv(csv_path, encoding='utf-8')
                    # Try to find text column (usually first column with text content)
                    for col in df.columns:
                        if pd.api.types.is_string_dtype(df[col]):
                            for text in df[col].dropna():
                                if isinstance(text, str) and len(text.strip()) > 0:
                                    texts.append(text.strip())
                                    labels.append(label)
                                    if sample_limit and len([l for l in labels if l == label]) >= sample_limit:
                                        break
                            if sample_limit and len([l for l in labels if l == label]) >= sample_limit:
                                break
                except Exception as e:
                    print(f"Error loading {csv_path}: {e}")
                    continue

        # Train/val split
        n = len(texts)
        if n == 0:
            raise ValueError(f"No texts loaded from {data_dir}")
        
        indices = list(range(n))
        split_idx = int(train_ratio * n)
        
        if split == "train":
            indices = indices[:split_idx]
        else:
            indices = indices[split_idx:]

        self.texts = [texts[i] for i in indices]
        self.labels = [labels[i] for i in indices]

        print(f"Loaded {len(self.texts)} {split} samples from Bangla news dataset")

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        text = self.texts[idx]
        label = self.labels[idx]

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