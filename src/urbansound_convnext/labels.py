"""UrbanSound8K label helpers."""

from pathlib import Path

CLASS_ID_TO_SOUND = {
    0: "air_conditioner",
    1: "car_horn",
    2: "children_playing",
    3: "dog_bark",
    4: "drilling",
    5: "engine_idling",
    6: "gun_shot",
    7: "jackhammer",
    8: "siren",
    9: "street_music",
}

SOUND_TO_CLASS_ID = {name: class_id for class_id, name in CLASS_ID_TO_SOUND.items()}


def parse_urbansound_label(filename: str | Path) -> int:
    """Parse the class ID from an UrbanSound8K filename.

    UrbanSound8K filenames follow this pattern:
    fsID-classID-occurrenceID-sliceID.wav
    """
    name = Path(filename).name
    parts = name.split("-")
    if len(parts) < 2:
        raise ValueError(f"Expected UrbanSound8K filename with '-' separators, got {name!r}.")

    try:
        class_id = int(parts[1])
    except ValueError as exc:
        raise ValueError(f"Could not parse class ID from {name!r}.") from exc

    if class_id not in CLASS_ID_TO_SOUND:
        raise ValueError(f"Class ID {class_id} from {name!r} is outside 0-9.")
    return class_id


def wav_sort_key(filename: str | Path) -> tuple[int, int | str]:
    """Sort numbered test files numerically and training files lexicographically."""
    stem = Path(filename).stem
    try:
        return (0, int(stem))
    except ValueError:
        return (1, stem)

