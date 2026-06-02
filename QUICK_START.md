# Quick Start Guide - Training BERT Models

## Step-by-Step Instructions

### 1. Navigate to Project Directory

```bash
cd /Users/tanvirahmed/Web-Development/BERT-attention/bert_plus_thesis
```

### 2. Run Training Commands

All dependencies are already installed. Use `python3` (not `python`) since Python 3 is what's installed on your system.

## Task 1: AG News Dataset (4 classes)

### 1a. Train BERT Baseline on AG News

```bash
python3 train.py --dataset ag_news --model baseline --epochs 3 --batch_size 32 --device cpu
```

### 1b. Train BERT + Attention on AG News

```bash
python3 train.py --dataset ag_news --model bert_plus_attention --epochs 3 --batch_size 32 --device cpu
```

## Task 2: Bangla News Dataset (9 classes)

### 2a. Train BERT Baseline on Bangla News

```bash
python3 train.py --dataset bangla_news --model baseline --epochs 3 --batch_size 32 --device cpu
```

### 2b. Train BERT + Attention on Bangla News

```bash
python3 train.py --dataset bangla_news --model bert_plus_attention --epochs 3 --batch_size 32 --device cpu
```

---

## Complete Example Session

```bash
# 1. Navigate to project
cd /Users/tanvirahmed/Web-Development/BERT-attention/bert_plus_thesis

# 2. Train all 4 model combinations
echo "Training 1/4: BERT Baseline on AG News"
python3 train.py --dataset ag_news --model baseline --epochs 1 --batch_size 32 --device cpu

echo "Training 2/4: BERT + Attention on AG News"
python3 train.py --dataset ag_news --model bert_plus_attention --epochs 1 --batch_size 32 --device cpu

echo "Training 3/4: BERT Baseline on Bangla News"
python3 train.py --dataset bangla_news --model baseline --epochs 1 --batch_size 32 --device cpu

echo "Training 4/4: BERT + Attention on Bangla News"
python3 train.py --dataset bangla_news --model bert_plus_attention --epochs 1 --batch_size 32 --device cpu

# 3. Check results
ls -la outputs/models/
```

---

## Expected Output

### Files Generated After Training

In `outputs/models/`, you'll see 4 files (one for each model):

```
baseline_ag_news.pth                    # ~440 MB
bert_plus_attention_ag_news.pth         # ~440 MB
baseline_bangla_news.pth                # ~440 MB
bert_plus_attention_bangla_news.pth     # ~440 MB
```

### Training Progress Output

```
==============================================================
Training Configuration:
  Dataset: bangla_news
  Model: bert_plus_attention
  Epochs: 3
  Batch Size: 32
  Learning Rate: 2e-05
==============================================================

Loading Bangla News dataset...
Loaded 2400 train samples from Bangla news dataset
Loaded 600 val samples from Bangla news dataset
Training samples: 2400
Validation samples: 600
Number of classes: 9

Using BERT + Attention model

Starting training for 3 epochs...

--- Epoch 1/3 ---
Training: 100%|████████████████████| 75/75 [02:34<00:00,  2.05s/it]
Train Loss: 1.2345
Evaluating: 100%|████████████████████| 19/19 [00:15<00:00,  0.78s/it]
Val Loss: 0.8765
Val Accuracy: 0.6523
✓ Best model saved to outputs/models/bert_plus_attention_bangla_news.pth

--- Epoch 2/3 ---
...
```

---

## Parameter Guide

| Parameter      | Options                           | Default               | Description                               |
| -------------- | --------------------------------- | --------------------- | ----------------------------------------- |
| `--dataset`    | `ag_news`, `bangla_news`          | `bangla_news`         | Dataset to train on                       |
| `--model`      | `baseline`, `bert_plus_attention` | `bert_plus_attention` | Model architecture                        |
| `--epochs`     | Integer                           | 3                     | Number of training epochs                 |
| `--batch_size` | Integer                           | 32                    | Batch size (increase if memory available) |
| `--lr`         | Float                             | 2e-5                  | Learning rate                             |
| `--max_len`    | Integer                           | 256                   | Max sequence length                       |
| `--device`     | `cpu`, `cuda`                     | `cpu`                 | Device (use `cpu` unless you have GPU)    |

---

## Performance Tips

### If Training is Slow

- Reduce `--batch_size` to 16
- Use fewer `--epochs` for testing (e.g., `--epochs 1`)
- Reduce `--max_len` to 128

### If You Want Faster Training (at cost of accuracy)

```bash
python3 train.py --dataset bangla_news --model bert_plus_attention \
                  --epochs 2 --batch_size 16 --max_len 128 --device cpu
```

### For Better Results (takes longer)

```bash
python3 train.py --dataset bangla_news --model bert_plus_attention \
                  --epochs 10 --batch_size 64 --max_len 512 --device cpu
```

---

## Troubleshooting

### Error: "No module named transformers"

Ensure all packages are installed:

```bash
pip install torch transformers datasets scikit-learn pandas tqdm pyyaml flask
```

### Error: "command not found: python"

Use `python3` instead of `python`:

```bash
python3 train.py --dataset bangla_news --model bert_plus_attention
```

### Error: "cuda" device not found

The script automatically falls back to CPU. Use `--device cpu` explicitly:

```bash
python3 train.py --dataset bangla_news --model bert_plus_attention --device cpu
```

### Out of Memory Error

Reduce batch size:

```bash
python3 train.py --dataset bangla_news --model bert_plus_attention --batch_size 16
```

---

## What's Next (Future Tasks)

After completing training, you can:

1. **Task 3**: Implement summarization models
2. **Task 4**: Evaluate trained models on test sets
3. **Task 5**: Create a web demo interface
4. **Task 6**: Fine-tune hyperparameters for better accuracy

---

## Key Files

- `train.py` - Main training script (this is what you run)
- `src/datasets/` - Dataset loaders for AG News and Bangla News
- `src/models/` - BERT Baseline and BERT+Attention implementations
- `outputs/models/` - Where trained models are saved
- `configs/config.yaml` - Configuration file (optional)

---

Good luck with your thesis! 🚀
