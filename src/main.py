"""Main entry point for BERT+ thesis."""

import argparse
import os
import yaml
import torch
from torch.utils.data import DataLoader

from src.datasets.ag_news_dataset import AGNewsDataset
from src.datasets.bangla_news_dataset import BanglaNewsDataset
from src.models.bert_baseline import BERTBaselineClassifier
from src.models.bert_plus_attention import BERTPlusAttentionClassifier
from src.train.train_classification import train_model
from transformers import BertTokenizer


def load_config(config_path):
    """Load configuration from YAML file."""
    with open(config_path, 'r') as f:
        return yaml.safe_load(f)


def main():
    """Main function to run classification and summarization."""
    parser = argparse.ArgumentParser(description="BERT+ Thesis")
    parser.add_argument("--task", choices=["classification", "summarization", "all"], 
                       default="classification", help="Task to run")
    parser.add_argument("--mode", choices=["train", "eval", "demo"], 
                       default="train", help="Mode to run")
    parser.add_argument("--config", type=str, default="configs/config.yaml", 
                       help="Config file path")
    parser.add_argument("--dataset", choices=["ag_news", "bangla_news"], 
                       default="bangla_news", help="Dataset to use for classification")
    parser.add_argument("--model", choices=["baseline", "bert_plus_attention"], 
                       default="bert_plus_attention", help="Model to use")
    
    args = parser.parse_args()
    
    # Load configuration
    config = load_config(args.config)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")
    
    if args.task == "classification" or args.task == "all":
        print(f"\n=== Classification Task ===")
        print(f"Dataset: {args.dataset}")
        print(f"Model: {args.model}")
        
        # Initialize tokenizer
        tokenizer = BertTokenizer.from_pretrained("bert-base-multilingual-cased")
        
        if args.dataset == "bangla_news":
            # Load Bangla News Dataset
            data_dir = config["data"]["bangla_news_classes_dir"]
            num_classes = config["model"]["classification"]["bangla_news"]["num_classes"]
            
            print(f"Loading Bangla News dataset from {data_dir}")
            train_dataset = BanglaNewsDataset(
                data_dir=data_dir,
                tokenizer=tokenizer,
                split="train",
                max_len=256
            )
            val_dataset = BanglaNewsDataset(
                data_dir=data_dir,
                tokenizer=tokenizer,
                split="val",
                max_len=256
            )
        else:  # ag_news
            # Load AG News Dataset
            train_path = config["data"]["ag_news_train"]
            num_classes = config["model"]["classification"]["ag_news"]["num_classes"]
            
            print(f"Loading AG News dataset from {train_path}")
            train_dataset = AGNewsDataset(
                csv_path=train_path,
                tokenizer=tokenizer,
                split="train"
            )
            val_dataset = AGNewsDataset(
                csv_path=train_path,
                tokenizer=tokenizer,
                split="val"
            )
        
        # Create data loaders
        batch_size = config["training"]["batch_size"]
        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
        val_loader = DataLoader(val_dataset, batch_size=batch_size)
        
        # Initialize model
        if args.model == "baseline":
            model = BERTBaselineClassifier(num_classes=num_classes)
        else:  # bert_plus_attention
            model = BERTPlusAttentionClassifier(num_classes=num_classes)
        
        print(f"Model initialized with {num_classes} classes")
        
        if args.mode == "train":
            print("Starting training...")
            train_model(
                model=model,
                train_loader=train_loader,
                val_loader=val_loader,
                num_epochs=config["training"]["num_epochs"],
                lr=config["training"]["learning_rate"],
                device=device
            )
            
            # Save model
            output_dir = config["output"]["models_dir"]
            os.makedirs(output_dir, exist_ok=True)
            model_path = os.path.join(output_dir, f"{args.model}_{args.dataset}.pth")
            torch.save(model.state_dict(), model_path)
            print(f"Model saved to {model_path}")
    
    print("\nDone!")


if __name__ == "__main__":
    main()
