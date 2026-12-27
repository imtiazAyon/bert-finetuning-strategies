# DistilBERT Fine-tuning Strategy Comparison

Comparison of three fine-tuning strategies for IMDB sentiment classification using **DistilBERT-base-uncased**. The LoRA adapter is implemented from scratch as an `nn.Module` — no PEFT library — making the math transparent.

## Results

| Strategy | Trainable Parameters | Best Val Accuracy |
|---|---|---|
| Full fine-tuning | 66,955,010 (66.9M) | **90.2%** |
| Classification head only | 592,130 (592K) | 84.2% |
| LoRA (r=4, α=4) on Q/V layers | 675,122 (675K) | 88.6% |

**Key insight:** LoRA achieves **98.2% of full fine-tuning accuracy with only 1% of the trainable parameters.**

## LoRA Implementation

The `LoRALayer` wraps any `nn.Linear` layer `W` with two low-rank matrices `A` and `B`:

```
output = W(x) + (alpha / r) * B(A(x))
```

- `A` is initialized with `N(0, 1)` — introduces structured noise
- `B` is initialized to zeros — adapter starts as identity (no change to pretrained weights)
- Applied to all **query and value** linear layers in all 6 transformer blocks

## Tech Stack

- Python 3.10+
- PyTorch
- Hugging Face `transformers`, `datasets`, `evaluate`
- DistilBERT-base-uncased (66.9M parameters)

## Data

The IMDB dataset is loaded from a local CSV pair (`pa4/train.csv`, `pa4/eval.csv`). To reproduce without these files, replace the data loading cell with:

```python
from datasets import load_dataset
imdb = load_dataset("imdb")
```

## Setup

```bash
pip install torch transformers datasets evaluate jupyter
```

## Run

```bash
jupyter notebook bert_finetuning.ipynb
```

> Training all three strategies takes several hours on CPU. A GPU is strongly recommended. Each strategy saves its model checkpoint to a local directory.

## Strategy Details

| # | Strategy | What's trained |
|---|---|---|
| 1 | Full fine-tuning | All 66.9M DistilBERT parameters + classifier head |
| 2 | Head-only | Only `pre_classifier` + `classifier` (592K params) |
| 3 | LoRA | Frozen backbone + LoRA adapters on Q/V projections + head |
