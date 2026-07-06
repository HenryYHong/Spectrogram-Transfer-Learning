import pytest

from urbansound_convnext.labels import CLASS_ID_TO_SOUND, parse_urbansound_label, wav_sort_key


def test_parse_urbansound_label() -> None:
    assert parse_urbansound_label("101415-3-0-2.wav") == 3
    assert CLASS_ID_TO_SOUND[3] == "dog_bark"


def test_parse_urbansound_label_rejects_test_filename() -> None:
    with pytest.raises(ValueError):
        parse_urbansound_label("1.wav")


def test_wav_sort_key_sorts_numbered_files_numerically() -> None:
    filenames = ["10.wav", "2.wav", "1.wav", "101415-3-0-2.wav"]
    assert sorted(filenames, key=wav_sort_key) == ["1.wav", "2.wav", "10.wav", "101415-3-0-2.wav"]

