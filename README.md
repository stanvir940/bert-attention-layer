# BERT+ Thesis: BERT with Attention Mechanism for Classification and Summarization

This project implements BERT augmented with an additive attention mechanism for text classification and abstractive summarization tasks in both English and Bangla.

## Datasets

### Bangla News Classification

- **9 Categories**: economy, education, entertainment, international, national, politics, science&technology, sports, state
- **Format**: CSV files from multiple news sources (Inqilab, ittefaq, jaijaidin, jugantor, kaler_kontho, somoyer_alo)
- **Location**: `data/bangla_news/bangla_news_5class/`

### AG News Classification

- **4 Categories**: World, Sports, Business, Sci/Tech
- **Format**: Downloaded from Hugging Face datasets
- **Location**: `data/ag_news/`

### Bangla Summarization

- **Datasets**: MultiBanAbs, BN News Summarization
- **Format**: JSONL and JSON
- **Location**: `data/bangla_summarization/`

```
bert_plus_thesis/
├─ data/
│  ├─ ag_news/               # English AG News dataset
│  ├─ bangla_news/           # Bangla 5-class news dataset
│  └─ bangla_summarization/  # Bangla summarization datasets
│
├─ src/
│  ├─ datasets/              # Dataset loaders
│  ├─ models/                # Model implementations
│  ├─ utils/                 # Utility functions
│  ├─ train/                 # Training scripts
│  ├─ eval/                  # Evaluation scripts
│  ├─ demo/                  # Flask demo application
│  └─ main.py                # Main entry point
│
├─ configs/
│  └─ config.yaml            # Configuration file
│
├─ outputs/
│  ├─ models/                # Saved model checkpoints
│  ├─ predictions/           # Predictions and results
│  └─ logs/                  # Training logs
│
├─ requirements.txt
└─ README.md
```

## Installation & Quick Start

1. **Prerequisites**: Ensure you have Python 3.8+ installed

   ```bash
   python3 --version
   ```

2. **Install dependencies** (already done for your system):

   ```bash
   pip install torch transformers datasets scikit-learn pandas tqdm pyyaml flask
   ```

3. **Navigate to project directory**:
   ```bash
   cd /Users/tanvirahmed/Web-Development/BERT-attention/bert_plus_thesis
   ```

## Training Models

Use the `train.py` script to train any model combination. All trained models are saved to `outputs/models/`.

### Train BERT Baseline on AG News (4 classes)

```bash
python3 train.py --dataset ag_news --model baseline --epochs 3 --batch_size 32
```

### Train BERT + Attention on AG News (4 classes)

```bash
python3 train.py --dataset ag_news --model bert_plus_attention --epochs 3 --batch_size 32
```

### Train BERT Baseline on Bangla News (9 classes)

```bash
python3 train.py --dataset bangla_news --model baseline --epochs 3 --batch_size 32
```

### Train BERT + Attention on Bangla News (9 classes)

```bash
python3 train.py --dataset bangla_news --model bert_plus_attention --epochs 3 --batch_size 32
```

### Advanced options:

```bash
python3 train.py --dataset bangla_news \
                  --model bert_plus_attention \
                  --epochs 5 \
                  --batch_size 64 \
                  --lr 2e-5 \
                  --max_len 256 \
                  --device cpu
```

**Training Options:**

- `--dataset`: `ag_news` or `bangla_news` (default: bangla_news)
- `--model`: `baseline` or `bert_plus_attention` (default: bert_plus_attention)
- `--epochs`: Number of training epochs (default: 3)
- `--batch_size`: Batch size (default: 32)
- `--lr`: Learning rate (default: 2e-5)
- `--max_len`: Max sequence length (default: 256)
- `--device`: `cpu` or `cuda` (default: cpu)

**Output Models:**

```
outputs/models/
├── baseline_ag_news.pth
├── bert_plus_attention_ag_news.pth
├── baseline_bangla_news.pth
└── bert_plus_attention_bangla_news.pth
```

## Usage

## Models

- **BERT Baseline**: Standard BERT classifier for text classification
- **BERT + Attention**: BERT with additive attention mechanism for improved classification
- **Abstractive Summarizer**: Seq2Seq model for text summarization

## Datasets

- **AG News**: 4-class English news classification
- **Bangla News**: 5-class Bangla news classification
- **MultiBanAbs**: Bangla abstractive summarization dataset

## Configuration

Edit `configs/config.yaml` to customize:

- Model parameters
- Training hyperparameters
- Data paths
- Output directories

## Results

Results and trained models will be saved to:

- `outputs/models/` - Trained model weights
- `outputs/predictions/` - Prediction results
- `outputs/logs/` - Training logs

## License

This project is part of a thesis work.
