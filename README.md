# UrbanSound8K ConvNeXt Fine-Tuning

This project turns short urban audio clips into spectrogram images and compares three ConvNeXt training strategies for sound classification:

1. Training ConvNeXt-Base from scratch.
2. Freezing an ImageNet-pretrained ConvNeXt backbone and training only the classifier head.
3. Fine-tuning the full ImageNet-pretrained ConvNeXt model.

The goal is to show a clean transfer-learning experiment: start with raw `.wav` files, create model-ready spectrograms, train multiple regimes under the same split, and report the tradeoff between compute, data efficiency, and accuracy.

## Results

These metrics use the UrbanSound8K fold 1 training set with an 80/20 held-out split.

| Experiment | Initialization | Trainable Parameters | Epochs | Final Train Accuracy | Final Held-Out Accuracy |
| --- | --- | --- | ---: | ---: | ---: |
| Scratch ConvNeXt | Random weights | Full model | 5 | 24.52% | 24.43% |
| Frozen backbone | ImageNet weights | Classifier head | 5 | 53.45% | 56.49% |
| Full fine-tuning | ImageNet weights | Full model | 6 | 93.98% | 89.71% |

I report held-out validation accuracy here rather than training-set accuracy so the comparison reflects generalization.

## Resume Bullet

Built an UrbanSound8K audio classifier by converting waveforms into spectrogram images and fine-tuning ConvNeXt-Base, comparing scratch training, frozen-feature transfer learning, and full fine-tuning; full fine-tuning improved held-out accuracy from 24.4% to 89.7%.

## Project Structure

```text
.
├── scripts/
│   ├── prepare_data.py            # Prepare local UrbanSound audio folders
│   ├── train.py                   # Train scratch, frozen, or full fine-tune experiments
│   └── predict.py                 # Generate predictions from a saved checkpoint
├── src/urbansound_convnext/
│   ├── data.py                    # Audio loading, spectrograms, datasets, dataloaders
│   ├── labels.py                  # UrbanSound label mapping and filename parsing
│   ├── model.py                   # ConvNeXt adaptation and freezing logic
│   ├── training.py                # Reusable PyTorch training loop
│   ├── utils.py                   # Reproducibility and device helpers
│   └── visualize.py               # Metrics plotting
├── reports/
│   └── baseline_metrics.csv
└── tests/
```

## Setup

Create an environment and install the project:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

Prepare the local audio folders from zip archives:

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

The data folder is ignored by Git because the audio files are large.

## Training

Run each experiment:

```bash
python scripts/train.py --mode scratch --epochs 5 --save-model
python scripts/train.py --mode frozen --epochs 5 --save-model
python scripts/train.py --mode finetune --epochs 6 --lr 1e-4 --weight-decay 1e-4 --save-model
```

Outputs are written under `runs/<mode>/`:

```text
runs/finetune/
├── checkpoint.pt
├── metrics.csv
├── metrics.json
└── metrics.png
```

## Prediction

Generate a submission-style CSV from a saved checkpoint:

```bash
python scripts/predict.py \
  --checkpoint runs/finetune/checkpoint.pt \
  --output-csv runs/finetune/urbansound8k_test_predictions.csv
```

## What To Commit

Commit the project code, README, reports, and tests. Do not commit extracted audio, checkpoints, or generated run folders.
