from __future__ import annotations

import pytest
from PIL import Image

from training.preprocess_openforensics_faces import PreprocessingError, _write_crop, padded_box


def test_padding_before_rounding_and_fractional_coordinates() -> None:
    # pad_x=1.5, pad_y=3.0; floor/ceil are applied only after padding.
    assert padded_box([10.2, 20.7, 10, 20], 100, 100, 0.15) == (8, 17, 22, 44)


@pytest.mark.parametrize(("bbox", "size", "expected"), [
    ([-3, -4, 10, 10], (20, 30), (0, 0, 9, 8)),
    ([15, 25, 10, 10], (20, 30), (13, 23, 20, 30)),
    ([0, 0, 1, 1], (5, 9), (0, 0, 2, 2)),
])
def test_clamps_all_edges_on_non_square_images(bbox: list[float], size: tuple[int, int], expected: tuple[int, int, int, int]) -> None:
    assert padded_box(bbox, *size, 0.15) == expected


def test_outside_box_is_rejected_and_crop_contract_is_fixed(tmp_path) -> None:
    with pytest.raises(PreprocessingError) as error:
        padded_box([50, 50, 2, 2], 20, 20, 0.15)
    assert error.value.code == "invalid_bbox"
    target = tmp_path / "crop.png"
    _write_crop(Image.new("RGB", (3, 40), "blue"), (0, 0, 3, 40), target)
    with Image.open(target) as crop:
        assert crop.mode == "RGB" and crop.format == "PNG" and crop.size == (224, 224)
