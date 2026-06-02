#!/usr/bin/env python3
"""
Simple training script for BERT+ Classification models.
Trains on AG News or Bangla News datasets.
"""

import os
import sys
import torch
import argparse
from torch.utils.data import DataLoader
from torch.optim import AdamW
from transformers import BertTokenizer
from tqdm import tqdm

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.datasets.ag_news_dataset import AGNewsDataset
from src.datasets.bangla_news_dataset import BanglaNewsDataset
from src.models.bert_baseline import BERTBaselineClassifier
from src.models.bert_plus_attention import BERTPlusAttentionClassifier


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
    parser.add_argument("--max_len", type=int, default=256, help="Max sequence length")
    parser.add_argument("--device", default="cpu", help="Device: cuda or cpu")
    
    args = parser.parse_args()
    
    # Set device
    if args.device == "cuda":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    else:
        device = "cpu"
    print(f"Using device: {device}")
    
    # Initialize tokenizer
    tokenizer = BertTokenizer.from_pretrained("bert-base-multilingual-cased")
    
    print(f"\n{'='*60}")
    print(f"Training Configuration:")
    print(f"  Dataset: {args.dataset}")
    print(f"  Model: {args.model}")
    print(f"  Epochs: {args.epochs}")
    print(f"  Batch Size: {args.batch_size}")
    print(f"  Learning Rate: {args.lr}")
    print(f"{'='*60}\n")
    
    # Load dataset
    if args.dataset == "ag_news":
        print("Loading AG News dataset...")
        data_dir = "data/ag_news/train.csv"
        num_classes = 4
        
        train_dataset = AGNewsDataset(
            csv_path=data_dir,
            tokenizer=tokenizer,
            max_length=args.max_len,
            split="train"
        )
        val_dataset = AGNewsDataset(
            csv_path=data_dir,
            tokenizer=tokenizer,
            max_length=args.max_len,
            split="val"
        )
    else:  # bangla_news
        print("Loading Bangla News dataset...")
        data_dir = "data/bangla_news/bangla_news_5class"
        num_classes = 9
        
        train_dataset = BanglaNewsDataset(
            data_dir=data_dir,
            tokenizer=tokenizer,
            max_len=args.max_len,
            split="train"
        )
        val_dataset = BanglaNewsDataset(
            data_dir=data_dir,
            tokenizer=tokenizer,
            max_len=args.max_len,
            split="val"
        )
    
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
