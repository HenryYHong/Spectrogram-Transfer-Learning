"""Audio preprocessing and dataset code."""

from __future__ import annotations

from pathlib import Path

import torch
import torch.nn as nn
import torchaudio
import torchvision
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset, Subset

from .labels import parse_urbansound_label, wav_sort_key

DEFAULT_SAMPLE_RATE = 22_050
DEFAULT_CLIP_SECONDS = 4.0
DEFAULT_IMAGE_SIZE = (224, 224)


def load_waveform(
    path: str | Path,
    target_sample_rate: int = DEFAULT_SAMPLE_RATE,
    clip_seconds: float = DEFAULT_CLIP_SECONDS,
) -> torch.Tensor:
    """Load audio, convert to mono, resample, and pad or truncate to a fixed length."""
    waveform, sample_rate = torchaudio.load(str(path))
    waveform = waveform.mean(dim=0, keepdim=True)

    if sample_rate != target_sample_rate:
        waveform = torchaudio.transforms.Resample(sample_rate, target_sample_rate)(waveform)

    target_length = int(target_sample_rate * clip_seconds)
    if target_length <= 0:
        return waveform

    current_length = waveform.shape[1]
    if current_length < target_length:
        waveform = torch.nn.functional.pad(waveform, (0, target_length - current_length))
    else:
        waveform = waveform[:, :target_length]

    return waveform


def build_spectrogram_transform(
    kind: str = "mel",
    sample_rate: int = DEFAULT_SAMPLE_RATE,
    n_fft: int = 1024,
    hop_length: int = 512,
    n_mels: int = 128,
) -> nn.Module:
    """Create a spectrogram transform for image-based ConvNeXt training."""
    if kind == "mel":
        return nn.Sequential(
            torchaudio.transforms.MelSpectrogram(
                sample_rate=sample_rate,
                n_fft=n_fft,
                hop_length=hop_length,
                n_mels=n_mels,
            ),
            torchaudio.transforms.AmplitudeToDB(),
        )
    if kind == "linear":
        return torchaudio.transforms.Spectrogram(n_fft=n_fft, normalized=True)
    raise ValueError(f"Unknown spectrogram kind {kind!r}; expected 'mel' or 'linear'.")


def build_resize_transform(image_size: tuple[int, int] = DEFAULT_IMAGE_SIZE) -> nn.Module:
    """Resize spectrogram tensors to the spatial size expected by ConvNeXt."""
    return torchvision.transforms.Resize(image_size)


def audio_to_model_tensor(
    path: str | Path,
    spectrogram_transform: nn.Module | None = None,
    image_transform: nn.Module | None = None,
    spectrogram_kind: str = "mel",
    target_sample_rate: int = DEFAULT_SAMPLE_RATE,
    clip_seconds: float = DEFAULT_CLIP_SECONDS,
) -> torch.Tensor:
    """Convert one audio file into a 3-channel spectrogram tensor."""
    spectrogram_transform = spectrogram_transform or build_spectrogram_transform(
        kind=spectrogram_kind,
        sample_rate=target_sample_rate,
    )
    image_transform = image_transform or build_resize_transform()

    waveform = load_waveform(path, target_sample_rate=target_sample_rate, clip_seconds=clip_seconds)
    spectrogram = spectrogram_transform(waveform)

    if spectrogram.shape[0] == 1:
        spectrogram = spectrogram.repeat(3, 1, 1)
    elif spectrogram.shape[0] != 3:
        raise ValueError(f"Expected 1 or 3 channels, got shape {tuple(spectrogram.shape)}.")

    spectrogram = image_transform(spectrogram)
    return spectrogram.float()


class UrbanSoundSpectrogramDataset(Dataset):
    """Dataset that returns ConvNeXt-ready spectrogram tensors from `.wav` files."""

    def __init__(
        self,
        audio_dir: str | Path,
        return_targets: bool = True,
        spectrogram_kind: str = "mel",
        target_sample_rate: int = DEFAULT_SAMPLE_RATE,
        clip_seconds: float = DEFAULT_CLIP_SECONDS,
        image_size: tuple[int, int] = DEFAULT_IMAGE_SIZE,
    ) -> None:
        self.audio_dir = Path(audio_dir)
        if not self.audio_dir.exists():
            raise FileNotFoundError(f"Audio directory does not exist: {self.audio_dir}")

        self.file_paths = sorted(self.audio_dir.glob("*.wav"), key=wav_sort_key)
        if not self.file_paths:
            raise FileNotFoundError(f"No .wav files found in {self.audio_dir}")

        self.return_targets = return_targets
        self.target_sample_rate = target_sample_rate
        self.clip_seconds = clip_seconds
        self.spectrogram_transform = build_spectrogram_transform(
            kind=spectrogram_kind,
            sample_rate=target_sample_rate,
        )
        self.image_transform = build_resize_transform(image_size)
        self.labels = [parse_urbansound_label(path.name) for path in self.file_paths] if return_targets else None

    def __len__(self) -> int:
        return len(self.file_paths)

    def __getitem__(self, index: int):
        path = self.file_paths[index]
        spectrogram = audio_to_model_tensor(
            path,
            spectrogram_transform=self.spectrogram_transform,
            image_transform=self.image_transform,
            target_sample_rate=self.target_sample_rate,
            clip_seconds=self.clip_seconds,
        )

        if not self.return_targets:
            return spectrogram

        target = torch.tensor(self.labels[index], dtype=torch.long)
        return spectrogram, target


def make_train_val_dataloaders(
    audio_dir: str | Path,
    batch_size: int = 32,
    val_size: float = 0.2,
    seed: int = 42,
    num_workers: int = 0,
    spectrogram_kind: str = "mel",
    target_sample_rate: int = DEFAULT_SAMPLE_RATE,
    clip_seconds: float = DEFAULT_CLIP_SECONDS,
) -> tuple[DataLoader, DataLoader, UrbanSoundSpectrogramDataset]:
    """Create stratified train and validation dataloaders."""
    dataset = UrbanSoundSpectrogramDataset(
        audio_dir=audio_dir,
        return_targets=True,
        spectrogram_kind=spectrogram_kind,
        target_sample_rate=target_sample_rate,
        clip_seconds=clip_seconds,
    )

    indices = list(range(len(dataset)))
    train_indices, val_indices = train_test_split(
        indices,
        test_size=val_size,
        random_state=seed,
        shuffle=True,
        stratify=dataset.labels,
    )

    train_dataset = Subset(dataset, train_indices)
    val_dataset = Subset(dataset, val_indices)

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
    )
    return train_loader, val_loader, dataset

