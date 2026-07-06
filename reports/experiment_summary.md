# Experiment Summary

## Question

How much does transfer learning help when ConvNeXt-Base is adapted from image classification to urban sound classification?

## Method

Each audio clip is converted to a mono waveform, resampled to 22.05 kHz, padded or truncated to four seconds, transformed into a mel spectrogram, resized to 224 by 224 pixels, and repeated across three channels for compatibility with ConvNeXt.

The comparison uses the same train/validation split and evaluates three training regimes:

| Regime | Initialization | Trainable weights |
| --- | --- | --- |
| Scratch | Random | Full model |
| Frozen backbone | ImageNet | Classifier head only |
| Full fine-tuning | ImageNet | Full model |

## Takeaway

Full fine-tuning produced the strongest held-out accuracy, reaching 89.7%. The frozen-backbone model was substantially better than training from scratch, which suggests that ImageNet features transfer surprisingly well to spectrogram images. Training from scratch struggled because ConvNeXt-Base has many parameters relative to the size of the fold-level audio dataset.

## Results

| Experiment | Final train accuracy | Final held-out accuracy |
| --- | ---: | ---: |
| Scratch ConvNeXt | 24.5% | 24.4% |
| Frozen backbone | 53.4% | 56.5% |
| Full fine-tuning | 94.0% | 89.7% |

## Next Steps

- Train across all UrbanSound8K folds and report fold-averaged accuracy.
- Add a confusion matrix to inspect which sound classes are most often confused.
- Compare mel spectrograms against linear spectrograms and log-mel variants.
- Try a smaller backbone such as ConvNeXt-Tiny for faster inference.

