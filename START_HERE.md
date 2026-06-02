# HOW TO RUN YOUR TRAINING - SUMMARY

## The Issue You Had

```
zsh: command not found: python
```

**Solution**: Use `python3` instead of `python` on your system.

---

## Your Goal: Train 4 Model Combinations

✅ **Task 1: AG News (4 classes)**

- BERT Baseline
- BERT + Attention

✅ **Task 2: Bangla News (9 classes)**

- BERT Baseline
- BERT + Attention

---

## Option 1: Simple Commands (Recommended)

Run from: `/Users/tanvirahmed/Web-Development/BERT-attention/bert_plus_thesis/`

### Train One Model at a Time

**1. BERT Baseline on AG News**

```bash
python3 train.py --dataset ag_news --model baseline --epochs 3 --batch_size 32 --device cpu
```

**2. BERT + Attention on AG News**

```bash
python3 train.py --dataset ag_news --model bert_plus_attention --epochs 3 --batch_size 32 --device cpu
```

**3. BERT Baseline on Bangla News**

```bash
python3 train.py --dataset bangla_news --model baseline --epochs 3 --batch_size 32 --device cpu
```

**4. BERT + Attention on Bangla News**

```bash
python3 train.py --dataset bangla_news --model bert_plus_attention --epochs 3 --batch_size 32 --device cpu
```

---

## Option 2: Train All at Once (Bash Script)

Run everything in sequence:

```bash
cd /Users/tanvirahmed/Web-Development/BERT-attention/bert_plus_thesis
bash train_all.sh
```

This will train all 4 models automatically.

---

## Option 3: Custom Configuration

Modify parameters as needed:

```bash
python3 train.py --dataset bangla_news \
                  --model bert_plus_attention \
                  --epochs 5 \
                  --batch_size 64 \
                  --lr 2e-5 \
                  --max_len 256 \
                  --device cpu
```

---

## What You'll See During Training

```
============================================================
Training Configuration:
  Dataset: bangla_news
  Model: bert_plus_attention
  Epochs: 3
  Batch Size: 32
  Learning Rate: 2e-05
============================================================

Loading Bangla News dataset...
Loaded 2400 train samples from Bangla news dataset
...

Starting training for 3 epochs...

--- Epoch 1/3 ---
Training: 100%|████████████████████| 75/75 [02:34<00:00,  2.05s/it]
Train Loss: 1.2345
Val Accuracy: 0.6523
✓ Best model saved to outputs/models/bert_plus_attention_bangla_news.pth
```

---

## Where Are the Trained Models Saved?

After training, models will be in:

```
outputs/models/

Files created:
├── baseline_ag_news.pth
├── bert_plus_attention_ag_news.pth
├── baseline_bangla_news.pth
└── bert_plus_attention_bangla_news.pth
```

Each file is ~440 MB.

---

## Key Files in Your Project

| File                                  | Purpose                                         |
| ------------------------------------- | ----------------------------------------------- |
| `train.py`                            | **Main training script** - This is what you run |
| `train_all.sh`                        | Bash script to train all 4 models automatically |
| `src/datasets/ag_news_dataset.py`     | Loads AG News data from CSV                     |
| `src/datasets/bangla_news_dataset.py` | Loads Bangla News data from CSV files           |
| `src/models/bert_baseline.py`         | BERT Baseline model                             |
| `src/models/bert_plus_attention.py`   | BERT + Attention model                          |
| `src/models/attention_module.py`      | Additive attention mechanism                    |
| `QUICK_START.md`                      | Detailed quick start guide                      |
| `README.md`                           | Full documentation                              |

---

## Common Issues & Solutions

### Issue: "command not found: python"

**Solution**: Use `python3` instead

### Issue: Slow training

**Solution**: Reduce batch size or epochs

```bash
python3 train.py --dataset bangla_news --model bert_plus_attention --epochs 1 --batch_size 16
```

### Issue: Out of memory

**Solution**: Reduce batch size

```bash
python3 train.py --dataset bangla_news --model bert_plus_attention --batch_size 16
```

---

## Recommended First Run

For testing (quick):

```bash
python3 train.py --dataset bangla_news --model bert_plus_attention --epochs 1 --batch_size 16
```

For production (better results):

```bash
python3 train.py --dataset bangla_news --model bert_plus_attention --epochs 10 --batch_size 64
```

---

## Next Steps After Training

1. Evaluate models on test sets (Task 3)
2. Implement summarization training (Task 4)
3. Create web demo interface (Task 5)

---

**READY TO START? Run this:**

```bash
cd /Users/tanvirahmed/Web-Development/BERT-attention/bert_plus_thesis
python3 train.py --dataset bangla_news --model bert_plus_attention --epochs 1
```

Good luck! 🚀
