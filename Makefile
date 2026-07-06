PYTHON ?= .venv/bin/python

.PHONY: help setup test compare train-scratch train-frozen train-finetune

help:
	@echo "Targets:"
	@echo "  setup          Create a virtual environment and install dependencies"
	@echo "  test           Run lightweight unit tests"
	@echo "  compare        Plot baseline experiment comparison"
	@echo "  train-scratch  Train ConvNeXt from random initialization"
	@echo "  train-frozen   Train only the classifier head"
	@echo "  train-finetune Fine-tune the full pretrained model"

setup:
	python3.11 -m venv .venv
	$(PYTHON) -m pip install --upgrade pip
	$(PYTHON) -m pip install -e ".[dev]"

test:
	PYTHONPATH=src $(PYTHON) -m pytest tests

compare:
	$(PYTHON) scripts/compare_experiments.py

train-scratch:
	$(PYTHON) scripts/train.py --mode scratch --epochs 5 --batch-size 8 --spectrogram-kind linear --save-model

train-frozen:
	$(PYTHON) scripts/train.py --mode frozen --epochs 5 --batch-size 8 --spectrogram-kind linear --save-model

train-finetune:
	$(PYTHON) scripts/train.py --mode finetune --epochs 6 --batch-size 8 --spectrogram-kind linear --lr 1e-4 --weight-decay 1e-4 --save-model
