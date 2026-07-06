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

DEFAULT_SAMPLE_RATE = None
DEFAULT_CLIP_SECONDS = None
DEFAULT_IMAGE_SIZE = (224, 224)
MEL_SAMPLE_RATE = 22_050


def read_audio(path: str | Path) -> tuple[torch.Tensor, int]:
    """Load a WAV file as a channel-first float tensor.

    SoundFile handles the PCM and ADPCM WAV variants in UrbanSound8K without
    requiring system FFmpeg libraries. Torchaudio and SciPy remain fallbacks.
    """
    try:
        import soundfile as sf

        samples, sample_rate = sf.read(str(path), always_2d=True, dtype="float32")
        waveform = torch.from_numpy(samples).transpose(0, 1)
        return waveform, sample_rate
    except Exception:
        pass

    try:
        return torchaudio.load(str(path))
    except (ImportError, OSError, RuntimeError):
        pass

    from scipy.io import wavfile

    sample_rate, samples = wavfile.read(str(path))
    waveform = torch.as_tensor(samples)

    if waveform.ndim == 1:
        waveform = waveform.unsqueeze(0)
    else:
        waveform = waveform.transpose(0, 1)

    if waveform.dtype == torch.uint8:
        waveform = (waveform.float() - 128.0) / 128.0
    elif not waveform.is_floating_point():
        dtype_info = torch.iinfo(waveform.dtype)
        scale = max(abs(dtype_info.min), dtype_info.max)
        waveform = waveform.float() / scale
    else:
        waveform = waveform.float()

    return waveform, sample_rate


def load_waveform(
    path: str | Path,
    target_sample_rate: int | None = DEFAULT_SAMPLE_RATE,
    clip_seconds: float | None = DEFAULT_CLIP_SECONDS,
) -> torch.Tensor:
    """Load audio, convert to mono, and optionally resample or pad to a fixed length."""
    waveform, sample_rate = read_audio(path)
    waveform = waveform.mean(dim=0, keepdim=True)

    if target_sample_rate is not None and sample_rate != target_sample_rate:
        waveform = torchaudio.transforms.Resample(sample_rate, target_sample_rate)(waveform)

    if clip_seconds is None or target_sample_rate is None:
        return waveform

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
    kind: str = "linear",
    sample_rate: int | None = DEFAULT_SAMPLE_RATE,
    n_fft: int = 1024,
    hop_length: int = 512,
    n_mels: int = 128,
) -> nn.Module:
    """Create a spectrogram transform for image-based ConvNeXt training."""
    if kind == "mel":
        sample_rate = sample_rate or MEL_SAMPLE_RATE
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
    spectrogram_kind: str = "linear",
    target_sample_rate: int | None = DEFAULT_SAMPLE_RATE,
    clip_seconds: float | None = DEFAULT_CLIP_SECONDS,
) -> torch.Tensor:
    """Convert one audio file into a 3-channel spectrogram tensor."""
    if spectrogram_kind == "mel" and target_sample_rate is None:
        target_sample_rate = MEL_SAMPLE_RATE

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
        spectrogram_kind: str = "linear",
        target_sample_rate: int | None = DEFAULT_SAMPLE_RATE,
        clip_seconds: float | None = DEFAULT_CLIP_SECONDS,
        image_size: tuple[int, int] = DEFAULT_IMAGE_SIZE,
    ) -> None:
        self.audio_dir = Path(audio_dir)
        if not self.audio_dir.exists():
            raise FileNotFoundError(f"Audio directory does not exist: {self.audio_dir}")

        self.file_paths = sorted(self.audio_dir.glob("*.wav"), key=wav_sort_key)
        if not self.file_paths:
            raise FileNotFoundError(f"No .wav files found in {self.audio_dir}")

        if spectrogram_kind == "mel" and target_sample_rate is None:
            target_sample_rate = MEL_SAMPLE_RATE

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
    spectrogram_kind: str = "linear",
    target_sample_rate: int | None = DEFAULT_SAMPLE_RATE,
    clip_seconds: float | None = DEFAULT_CLIP_SECONDS,
    stratify: bool = False,
) -> tuple[DataLoader, DataLoader, UrbanSoundSpectrogramDataset]:
    """Create train and validation dataloaders."""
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
        stratify=dataset.labels if stratify else None,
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
