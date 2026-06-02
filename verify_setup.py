#!/usr/bin/env python3
"""
Verification script to check if everything is set up correctly.
Run this before training to ensure all dependencies are installed.
"""

import sys
import importlib

print("=" * 60)
print("BERT+ Project Verification")
print("=" * 60)
print()

# Check Python version
print(f"✓ Python version: {sys.version}")
print()

# Required packages
required_packages = {
    'torch': 'PyTorch',
    'transformers': 'Transformers',
    'datasets': 'Datasets',
    'sklearn': 'Scikit-learn',
    'pandas': 'Pandas',
    'tqdm': 'TQDM',
    'yaml': 'PyYAML',
    'flask': 'Flask'
}

print("Checking required packages...")
missing_packages = []

for package, name in required_packages.items():
    try:
        mod = importlib.import_module(package)
        version = getattr(mod, '__version__', 'unknown')
        print(f"  ✓ {name}: {version}")
    except ImportError:
        print(f"  ✗ {name}: NOT INSTALLED")
        missing_packages.append(package)

print()

if missing_packages:
    print(f"❌ Missing packages: {', '.join(missing_packages)}")
    print("\nInstall with:")
    print("  pip install torch transformers datasets scikit-learn pandas tqdm pyyaml flask")
    sys.exit(1)
else:
    print("✓ All required packages installed!")

print()

# Check data files
import os

print("Checking data files...")
data_checks = [
    ("AG News train", "data/ag_news/train.csv"),
    ("Bangla News data", "data/bangla_news/bangla_news_5class"),
]

for name, path in data_checks:
    if os.path.exists(path):
        print(f"  ✓ {name}: Found")
    else:
        print(f"  ⚠ {name}: NOT FOUND ({path})")

print()

# Check project structure
print("Checking project structure...")
project_dirs = [
    "src",
    "src/datasets",
    "src/models",
    "src/utils",
    "configs",
    "outputs",
    "outputs/models"
]

for dir_name in project_dirs:
    if os.path.isdir(dir_name):
        print(f"  ✓ {dir_name}/")
    else:
        print(f"  ✗ {dir_name}/ (creating...)")
        os.makedirs(dir_name, exist_ok=True)

print()

# Check Python files
print("Checking Python modules...")
modules = [
    "src/datasets/ag_news_dataset.py",
    "src/datasets/bangla_news_dataset.py",
    "src/models/bert_baseline.py",
    "src/models/bert_plus_attention.py",
    "src/models/attention_module.py",
    "train.py"
]

for module in modules:
    if os.path.exists(module):
        print(f"  ✓ {module}")
    else:
        print(f"  ✗ {module}")

print()
print("=" * 60)
print("✅ Setup verification complete!")
print("=" * 60)
print()
print("You're ready to train! Run:")
print()
print("  python3 train.py --dataset bangla_news --model bert_plus_attention")
print()
