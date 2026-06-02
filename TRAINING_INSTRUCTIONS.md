# 🚀 TRAINING YOUR MODELS - STEP BY STEP

## Your Setup is Ready! ✅

All the code is set up. You just need to run commands.

---

## IMPORTANT: Use `python3` NOT `python`

On your system, the command is:

```bash
python3   ← Use this
python    ← NOT this (causes "command not found" error)
```

---

## Step 1: Verify Everything Works

First, run this verification script:

```bash
python3 verify_setup.py
```

You should see:

```
✓ Python version: 3.10.x
✓ PyTorch: 2.8.0
✓ Transformers: 5.9.0
... (more packages)
✅ Setup verification complete!
```

---

## Step 2: Train Your Models

Navigate to your project directory:

```bash
cd /Users/tanvirahmed/Web-Development/BERT-attention/bert_plus_thesis
```

### Quick Test (2-3 minutes)

```bash
python3 train.py --dataset bangla_news --model bert_plus_attention --epochs 1 --batch_size 16
```

### Full Training 4 Models Automatically

```bash
bash train_all.sh
```

### Or Train One Model at a Time

**Model 1: BERT Baseline on AG News**

```bash
python3 train.py --dataset ag_news --model baseline --epochs 3 --batch_size 32 --device cpu
```

**Model 2: BERT + Attention on AG News**

```bash
python3 train.py --dataset ag_news --model bert_plus_attention --epochs 3 --batch_size 32 --device cpu
```

**Model 3: BERT Baseline on Bangla News**

```bash
python3 train.py --dataset bangla_news --model baseline --epochs 3 --batch_size 32 --device cpu
```

**Model 4: BERT + Attention on Bangla News**

```bash
python3 train.py --dataset bangla_news --model bert_plus_attention --epochs 3 --batch_size 32 --device cpu
```

---

## Step 3: Check Your Results

After training, your models will be saved in:

```bash
outputs/models/

Files:
├── baseline_ag_news.pth                    (~440 MB)
├── bert_plus_attention_ag_news.pth         (~440 MB)
├── baseline_bangla_news.pth                (~440 MB)
└── bert_plus_attention_bangla_news.pth     (~440 MB)
```

View them:

```bash
ls -lh outputs/models/
```

---

## Timeline & Expected Duration

| Training          | Dataset     | Classes | Approx Time (CPU) |
| ----------------- | ----------- | ------- | ----------------- |
| BERT Baseline     | AG News     | 4       | 8-10 min          |
| BERT + Attention  | AG News     | 4       | 10-12 min         |
| BERT Baseline     | Bangla News | 9       | 15-20 min         |
| BERT + Attention  | Bangla News | 9       | 15-20 min         |
| **TOTAL (all 4)** | -           | -       | **~60 minutes**   |

With fewer epochs (`--epochs 1`): ~15 minutes total

---

## Customization Options

### Faster Training (Lower Quality)

```bash
python3 train.py --dataset bangla_news --model bert_plus_attention \
                  --epochs 1 --batch_size 16 --max_len 128
```

### Better Results (Slower, Needs More Memory)

```bash
python3 train.py --dataset bangla_news --model bert_plus_attention \
                  --epochs 10 --batch_size 64 --max_len 512
```

### Using GPU (if available)

```bash
python3 train.py --dataset bangla_news --model bert_plus_attention --device cuda
```

---

## Troubleshooting

### Error: "No module named 'transformers'"

Reinstall packages:

```bash
pip install torch transformers datasets scikit-learn pandas tqdm pyyaml flask
```

### Error: "zsh: command not found: python"

Use `python3` instead of `python`

### Slow/Hanging

It's probably downloading BERT models (500 MB+) for the first time.
Just wait - it only happens once.

### Out of Memory

Reduce batch size:

```bash
python3 train.py --dataset bangla_news --model bert_plus_attention --batch_size 8
```

---

## What Each File Does

| File                                  | Purpose                                         |
| ------------------------------------- | ----------------------------------------------- |
| `train.py`                            | Main training script - **THIS IS WHAT YOU RUN** |
| `verify_setup.py`                     | Check if everything is installed correctly      |
| `train_all.sh`                        | Automatically train all 4 models                |
| `src/datasets/ag_news_dataset.py`     | Loads AG News from CSV                          |
| `src/datasets/bangla_news_dataset.py` | Loads Bangla News from CSV                      |
| `src/models/bert_baseline.py`         | BERT Baseline model code                        |
| `src/models/bert_plus_attention.py`   | BERT + Attention model code                     |
| `configs/config.yaml`                 | Configuration file                              |

---

## Ready to Go?

### COPY & PASTE THIS COMMAND:

```bash
cd /Users/tanvirahmed/Web-Development/BERT-attention/bert_plus_thesis && python3 train.py --dataset bangla_news --model bert_plus_attention --epochs 1
```

This will:

1. Navigate to your project
2. Train BERT + Attention on Bangla News for 1 epoch (quick test)
3. Save the model to `outputs/models/bert_plus_attention_bangla_news.pth`

Takes ~5-10 minutes.

---

## After Training (Future Tasks)

Your next tasks will be:

1. **Summarization**: Train summarization models
2. **Evaluation**: Test models on test datasets
3. **Demo**: Build web interface

But for now, just focus on completing the 4 training tasks!

---

**Questions?** Check:

- `START_HERE.md` - Quick overview
- `QUICK_START.md` - Detailed guide
- `README.md` - Full documentation

**READY? TRAIN NOW!** 🚀
