# UrbanSound8K ConvNeXt Fine-Tuning

This project compares three ConvNeXt-Base training strategies for urban sound classification. Audio clips are converted into linear spectrogram images, then classified using:

1. ConvNeXt trained from random initialization.
2. ImageNet-pretrained ConvNeXt with a frozen backbone.
3. ImageNet-pretrained ConvNeXt with full fine-tuning.

The main goal is to measure how much transfer learning helps when a vision model is adapted to audio spectrograms.

## Results

These metrics use the UrbanSound8K fold 1 training set with an 80/20 held-out split.

| Experiment | Initialization | Trainable Parameters | Epochs | Final Train Accuracy | Final Held-Out Accuracy |
| --- | --- | --- | ---: | ---: | ---: |
| Scratch ConvNeXt | Random weights | Full model | 5 | 24.52% | 24.43% |
| Frozen backbone | ImageNet weights | Classifier head | 5 | 53.45% | 56.49% |
| Full fine-tuning | ImageNet weights | Full model | 6 | 93.98% | 89.71% |

Full fine-tuning performed best, improving held-out accuracy from 24.4% to 89.7%. The frozen-backbone model also outperformed training from scratch, suggesting that ImageNet features transfer well to spectrogram images.

## Project Structure

```text
.
├── configs/
│   ├── scratch.json
│   ├── frozen.json
│   └── finetune.json
├── reports/
│   ├── baseline_metrics.csv
│   └── experiment_summary.md
├── scripts/
│   ├── compare_experiments.py
│   ├── predict.py
│   ├── prepare_data.py
│   └── train.py
├── src/urbansound_convnext/
│   ├── data.py
│   ├── labels.py
│   ├── model.py
│   ├── training.py
│   ├── utils.py
│   └── visualize.py
└── tests/
```

## Setup

Clone the repository and enter the project directory:

```bash
git clone https://github.com/HenryYHong/Spectrogram-Transfer-Learning.git
cd Spectrogram-Transfer-Learning
```

Create a virtual environment and install dependencies:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e ".[dev]"
```

Run the lightweight tests:

```bash
python -m pytest tests
```

You can also use the included `Makefile`:

```bash
make setup
make test
```

## Data Preparation

Place the UrbanSound training and optional test archives somewhere outside the repo, then prepare the local `data/` directory:

```bash
python scripts/prepare_data.py \
  --train-zip /path/to/urbansound8k_fold1_train.zip \
  --test-zip /path/to/urbansound8k_test.zip \
  --test-csv /path/to/urbansound8k_test.csv \
  --data-dir data
```

This creates:

```text
data/
├── fold1_train/
├── urbansound8k_test/
└── urbansound8k_test.csv
```

The `data/`, `runs/`, and checkpoint files are ignored by Git.

## Training

Run the three experiment modes:

```bash
python scripts/train.py --mode scratch --epochs 5 --batch-size 8 --spectrogram-kind linear --save-model
python scripts/train.py --mode frozen --epochs 5 --batch-size 8 --spectrogram-kind linear --save-model
python scripts/train.py --mode finetune --epochs 6 --batch-size 8 --spectrogram-kind linear --lr 1e-4 --weight-decay 1e-4 --save-model
```

The reported metrics are recorded baselines; reruns can vary slightly by hardware, random seed, and batch size.

Each run writes artifacts under `runs/<mode>/`:

```text
runs/finetune/
├── checkpoint.pt
├── metrics.csv
├── metrics.json
└── metrics.png
```

## Prediction

Generate predictions from a saved checkpoint:

```bash
python scripts/predict.py \
  --checkpoint runs/finetune/checkpoint.pt \
  --output-csv runs/finetune/urbansound8k_test_predictions.csv
```

## Reporting

Create a comparison plot from the baseline metrics:

```bash
python scripts/compare_experiments.py
```

The plot is saved to:

```text
reports/baseline_accuracy.png
```
