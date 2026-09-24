from __future__ import annotations

from pathlib import Path

import pytest
from PIL import Image

from training.preprocess_openforensics_faces import PreprocessingError, load_config, load_safe_image


@pytest.fixture
def config() -> dict[str, object]:
    return load_config(Path(__file__).parents[1] / "configs" / "openforensics-preprocessing-v1.yaml")


def test_empty_corrupt_and_unsupported_inputs_fail_with_codes(tmp_path: Path, config: dict[str, object]) -> None:
    for name, expected in [("empty.jpg", "empty_file"), ("bad.jpg", "decode_failed"), ("text.gif", "unsupported_format")]:
        path = tmp_path / name
        if name == "text.gif":
            Image.new("RGB", (2, 2)).save(path, format="GIF")
        else:
            path.write_bytes(b"" if name == "empty.jpg" else b"not an image")
        with pytest.raises(PreprocessingError) as error:
            load_safe_image(path, config)
        assert error.value.code == expected


@pytest.mark.parametrize("mode", ["L", "RGBA", "P"])
def test_supported_inputs_normalize_to_rgb(tmp_path: Path, config: dict[str, object], mode: str) -> None:
    path = tmp_path / f"{mode}.png"
    Image.new(mode, (4, 3)).save(path, format="PNG")
    image = load_safe_image(path, config)
    assert image.mode == "RGB" and image.size == (4, 3)


def test_non_identity_exif_orientation_is_rejected(tmp_path: Path, config: dict[str, object]) -> None:
    path = tmp_path / "rotated.jpg"
    image = Image.new("RGB", (4, 3)); exif = Image.Exif(); exif[274] = 6
    image.save(path, format="JPEG", exif=exif)
    with pytest.raises(PreprocessingError) as error:
        load_safe_image(path, config)
    assert error.value.code == "unsupported_annotation_orientation"
