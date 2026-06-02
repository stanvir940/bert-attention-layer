#!/bin/bash

# BERT+ Training Script
# Trains all 4 model combinations: Baseline & BERT+Attention on AG News & Bangla News

echo "============================================================"
echo "BERT+ Classification Model Training"
echo "============================================================"
echo ""

# Colors for output
GREEN='\033[0;32m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

# Default parameters
EPOCHS=3
BATCH_SIZE=32
DEVICE="cpu"
MODELS=("baseline" "bert_plus_attention")
DATASETS=("ag_news" "bangla_news")

echo "Configuration:"
echo "  Epochs: $EPOCHS"
echo "  Batch Size: $BATCH_SIZE"
echo "  Device: $DEVICE"
echo ""

# Create outputs directory
mkdir -p outputs/models

# Training counter
TOTAL=$((${#MODELS[@]} * ${#DATASETS[@]}))
CURRENT=1

# Train all combinations
for dataset in "${DATASETS[@]}"; do
    for model in "${MODELS[@]}"; do
        echo -e "${BLUE}[${CURRENT}/${TOTAL}]${NC} Training: ${GREEN}${model}${NC} on ${GREEN}${dataset}${NC}"
        echo "=================================================="
        
        python3 train.py \
            --dataset "$dataset" \
            --model "$model" \
            --epochs "$EPOCHS" \
            --batch_size "$BATCH_SIZE" \
            --device "$DEVICE"
        
        if [ $? -eq 0 ]; then
            echo -e "${GREEN}✓ Training completed successfully${NC}"
        else
            echo -e "${RED}✗ Training failed${NC}"
        fi
        
        echo ""
        ((CURRENT++))
    done
done

echo "============================================================"
echo -e "${GREEN}All training completed!${NC}"
echo "============================================================"
echo ""
echo "Trained models saved to: outputs/models/"
echo ""
ls -lh outputs/models/
