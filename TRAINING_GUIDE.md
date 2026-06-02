#!/usr/bin/env python3
"""
Quick examples of how to train the models.
Run these commands from the bert_plus_thesis directory.
"""

# Example 1: Train BERT Baseline on AG News

# python3 train.py --dataset ag_news --model baseline --epochs 3 --batch_size 32

# Example 2: Train BERT + Attention on AG News

# python3 train.py --dataset ag_news --model bert_plus_attention --epochs 3 --batch_size 32

# Example 3: Train BERT Baseline on Bangla News

# python3 train.py --dataset bangla_news --model baseline --epochs 3 --batch_size 32

# Example 4: Train BERT + Attention on Bangla News

# python3 train.py --dataset bangla_news --model bert_plus_attention --epochs 3 --batch_size 32

# With GPU (if available):

# python3 train.py --dataset bangla_news --model bert_plus_attention --device cuda --epochs 5 --batch_size 64

print("""
TRAINING EXAMPLES
=================

Run from: /Users/tanvirahmed/Web-Development/BERT-attention/bert_plus_thesis/

1. Train BERT Baseline on AG News (4 classes):
   python3 train.py --dataset ag_news --model baseline --epochs 3 --batch_size 32

2. Train BERT + Attention on AG News (4 classes):
   python3 train.py --dataset ag_news --model bert_plus_attention --epochs 3 --batch_size 32

3. Train BERT Baseline on Bangla News (9 classes):
   python3 train.py --dataset bangla_news --model baseline --epochs 3 --batch_size 32

4. Train BERT + Attention on Bangla News (9 classes):
   python3 train.py --dataset bangla_news --model bert_plus_attention --epochs 3 --batch_size 32

With more options:
python3 train.py --dataset bangla_news --model bert_plus_attention \\
--epochs 5 --batch_size 64 --lr 2e-5 --max_len 256 --device cpu

Options:
--dataset {ag_news, bangla_news} Dataset to train on (default: bangla_news)
--model {baseline, bert_plus_attention} Model to use (default: bert_plus_attention)
--epochs EPOCHS Number of epochs (default: 3)
--batch_size BATCH_SIZE Batch size (default: 32)
--lr LR Learning rate (default: 2e-5)
--max_len MAX_LEN Max sequence length (default: 256)
--device {cpu, cuda} Device to use (default: cpu)

Outputs:

- Models saved to: outputs/models/
- Named as: {model}\_{dataset}.pth
- Example: bert_plus_attention_bangla_news.pth
  """)
