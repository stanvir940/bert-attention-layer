#!/usr/bin/env python3
"""
Simple training script for fine-tuning pretrained BERT-based classification models.
Supports baseline BERT and BERT + custom attention layer architectures.
Trains on AG News or Bangla News datasets.
"""

import os
import sys
import random
import torch
import argparse
from collections import Counter
from torch.utils.data import DataLoader, Subset
from torch.optim import AdamW
from transformers import BertTokenizer
from tqdm import tqdm

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.datasets.ag_news_dataset import AGNewsDataset
from src.datasets.bangla_news_dataset import BanglaNewsDataset
from src.models.bert_baseline import BERTBaselineClassifier
from src.models.bert_plus_attention import BERTPlusAttentionClassifier


def get_dataset_labels(dataset):
    base = dataset.dataset if isinstance(dataset, Subset) else dataset
    if hasattr(base, "labels"):
        labels = base.labels
        if isinstance(dataset, Subset):
            return [labels[i] for i in dataset.indices]
        return labels
    if hasattr(base, "dataset"):
        return list(base.dataset["label"])
    raise ValueError("Unable to extract labels from dataset")


def print_dataset_label_stats(dataset, name="Dataset"):
    labels = get_dataset_labels(dataset)
    counts = Counter(labels)
    print(f"{name} unique labels: {sorted(counts)}")
    print(f"{name} class counts: {dict(counts)}")
    return counts


def sample_dataset_per_class(dataset, samples_per_class, dataset_name="dataset"):
    labels = list(get_dataset_labels(dataset))
    label_counts = Counter(labels)
    print(f"{dataset_name} class counts before sampling: {dict(label_counts)}")

    if any(count < samples_per_class for count in label_counts.values()):
        raise ValueError(
            f"Requested {samples_per_class} samples per class, but some classes have fewer examples: {dict(label_counts)}"
        )

    indices_by_class = {}
    for idx, label in enumerate(labels):
        indices_by_class.setdefault(label, []).append(idx)

    sampled_indices = []
    for label, indices in indices_by_class.items():
        sampled_indices.extend(random.sample(indices, samples_per_class))

    random.shuffle(sampled_indices)
    sampled_dataset = Subset(dataset, sampled_indices)
    sampled_counts = Counter([labels[idx] for idx in sampled_indices])
    print(f"{dataset_name} class counts after sampling: {dict(sampled_counts)}")
    return sampled_dataset


def train_epoch(model, train_loader, optimizer, device):
    """Train for one epoch."""
    model.train()
    total_loss = 0
    
    for batch_idx, batch in enumerate(tqdm(train_loader, desc="Training")):
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        labels = batch["labels"].to(device)
        
        outputs = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            labels=labels
        )
        loss = outputs["loss"]
        
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        
        total_loss += loss.item()
    
    return total_loss / len(train_loader)


def evaluate(model, val_loader, device):
    """Evaluate model on validation set."""
    model.eval()
    correct = 0
    total = 0
    total_loss = 0
    
    with torch.no_grad():
        for batch in tqdm(val_loader, desc="Evaluating"):
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)
            
            outputs = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                labels=labels
            )
            logits = outputs["logits"]
            loss = outputs["loss"]
            
            total_loss += loss.item()
            preds = torch.argmax(logits, dim=1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)
    
    accuracy = correct / total
    avg_loss = total_loss / len(val_loader)
    return accuracy, avg_loss


def main():
    parser = argparse.ArgumentParser(description="Train BERT classification models")
    parser.add_argument("--dataset", choices=["ag_news", "bangla_news"], 
                       default="bangla_news", help="Dataset to train on")
    parser.add_argument("--model", choices=["baseline", "bert_plus_attention"], 
                       default="bert_plus_attention", help="Model architecture")
    parser.add_argument("--epochs", type=int, default=3, help="Number of training epochs")
    parser.add_argument("--batch_size", type=int, default=32, help="Batch size")
    parser.add_argument("--lr", type=float, default=2e-5, help="Learning rate")
    parser.add_argument("--max_len", type=int, default=128, help="Max sequence length")
    parser.add_argument("--device", choices=["auto", "cuda", "mps", "cpu"], default="auto",
                       help="Device to use: auto, cuda, mps, or cpu")
    parser.add_argument("--samples_per_class", type=int, default=None,
                       help="Sample the same number of examples per class for balanced training/validation")
    
    args = parser.parse_args()
    
    # Set device
    mps_available = getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available()
    if args.device == "auto":
        if torch.cuda.is_available():
            device = "cuda"
        elif mps_available:
            device = "mps"
        else:
            device = "cpu"
    elif args.device == "cuda":
        device = "cuda" if torch.cuda.is_available() else ("mps" if mps_available else "cpu")
    elif args.device == "mps":
        device = "mps" if mps_available else "cpu"
    else:
        device = "cpu"

    print(f"Using device: {device}")
    if args.device != device:
        print(f"Requested device '{args.device}' unavailable, falling back to '{device}'.")
    
    # Initialize tokenizer
    tokenizer = BertTokenizer.from_pretrained("bert-base-multilingual-cased")
    
    print(f"\n{'='*60}")
    print(f"Training Configuration:")
    print(f"  Dataset: {args.dataset}")
    print(f"  Model: {args.model}")
    print(f"  Epochs: {args.epochs}")
    print(f"  Batch Size: {args.batch_size}")
    print(f"  Learning Rate: {args.lr}")
    print(f"  Max Length: {args.max_len}")
    print(f"{'='*60}\n")
    
    # Load dataset
    if args.dataset == "ag_news":
        print("Loading AG News dataset...")
        
        train_dataset = AGNewsDataset(
            split="train",
            max_len=args.max_len
        )
        val_dataset = AGNewsDataset(
            split="test",
            max_len=args.max_len
        )
    else:  # bangla_news
        print("Loading Bangla News dataset...")
        
        train_dataset = BanglaNewsDataset(
            data_dir="data/bangla_news/bangla_news_5class",
            tokenizer=tokenizer,
            max_len=args.max_len,
            split="train"
        )
        val_dataset = BanglaNewsDataset(
            data_dir="data/bangla_news/bangla_news_5class",
            tokenizer=tokenizer,
            max_len=args.max_len,
            split="val"
        )
        print(f"Bangla class_to_label mapping: {train_dataset.class_to_label}")

    print_dataset_label_stats(train_dataset, name="Training before sampling")
    print_dataset_label_stats(val_dataset, name="Validation before sampling")

    if args.samples_per_class is not None:
        print(f"Sampling {args.samples_per_class} examples per class for balanced datasets...")
        train_dataset = sample_dataset_per_class(train_dataset, args.samples_per_class, dataset_name="Training")
        val_dataset = sample_dataset_per_class(val_dataset, args.samples_per_class, dataset_name="Validation")
        print_dataset_label_stats(train_dataset, name="Training after sampling")
        print_dataset_label_stats(val_dataset, name="Validation after sampling")

    # Determine actual number of classes
    train_labels = get_dataset_labels(train_dataset)
    val_labels = get_dataset_labels(val_dataset)
    actual_labels = sorted(set(train_labels) | set(val_labels))
    num_classes = len(actual_labels)
    print(f"Actual labels seen across train/validation: {actual_labels}")
    print(f"Actual number of classes: {num_classes}\n")

    # Create data loaders
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size)
    
    print(f"Training samples: {len(train_dataset)}")
    print(f"Validation samples: {len(val_dataset)}")
    print(f"Number of classes: {num_classes}\n")
    
    # Initialize model
    if args.model == "baseline":
        model = BERTBaselineClassifier(num_classes=num_classes)
        print("Using BERT Baseline model")
    else:  # bert_plus_attention
        model = BERTPlusAttentionClassifier(num_classes=num_classes)
        print("Using BERT + Attention model")
    
    model.to(device)
    
    # Setup training
    optimizer = AdamW(model.parameters(), lr=args.lr)
    
    print(f"\nStarting training for {args.epochs} epochs...\n")
    
    best_accuracy = 0
    for epoch in range(args.epochs):
        print(f"\n--- Epoch {epoch+1}/{args.epochs} ---")
        
        # Train
        train_loss = train_epoch(model, train_loader, optimizer, device)
        print(f"Train Loss: {train_loss:.4f}")
        
        # Validate
        val_accuracy, val_loss = evaluate(model, val_loader, device)
        print(f"Val Loss: {val_loss:.4f}")
        print(f"Val Accuracy: {val_accuracy:.4f}")
        
        # Save best model
        if val_accuracy > best_accuracy:
            best_accuracy = val_accuracy
            output_dir = "outputs/models"
            os.makedirs(output_dir, exist_ok=True)
            model_path = os.path.join(output_dir, f"{args.model}_{args.dataset}.pth")
            torch.save(model.state_dict(), model_path)
            print(f"✓ Best model saved to {model_path}")
    
    print(f"\n{'='*60}")
    print(f"Training completed!")
    print(f"Best validation accuracy: {best_accuracy:.4f}")
    print(f"{'='*60}\n")


if __name__ == "__main__":
    main()
