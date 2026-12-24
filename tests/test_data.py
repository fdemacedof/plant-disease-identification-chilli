import numpy as np
import pytest
from PIL import Image

tf = pytest.importorskip("tensorflow")

from plantpipe.data import decode_and_resize  # noqa: E402


def _decode(path, size=32, crop=False):
    return decode_and_resize(tf.constant(str(path)), size, crop).numpy()


def test_crop_to_alpha_keeps_only_the_object(tmp_path):
    # Fundo transparente preto; objeto vermelho opaco 20x20 no canto (40..60)
    arr = np.zeros((200, 200, 4), dtype=np.uint8)
    arr[40:60, 40:60] = [255, 0, 0, 255]
    path = tmp_path / "leaf.png"
    Image.fromarray(arr, "RGBA").save(path)

    full = _decode(path)
    cropped = _decode(path, crop=True)
    assert full[..., 0].mean() < 10  # objeto ocupa 1% da imagem inteira
    assert cropped[..., 0].mean() > 200  # recortado, o objeto preenche a imagem
    assert cropped.shape == (32, 32, 3)


@pytest.mark.parametrize("mode, fmt", [("RGB", "JPEG"), ("RGB", "PNG"), ("L", "PNG")])
def test_crop_is_noop_without_alpha(tmp_path, mode, fmt):
    rng = np.random.default_rng(0)
    shape = (50, 70, 3) if mode == "RGB" else (50, 70)
    path = tmp_path / f"img.{fmt.lower()}"
    Image.fromarray(rng.integers(0, 256, shape, dtype=np.uint8), mode).save(path, fmt)
    np.testing.assert_allclose(_decode(path), _decode(path, crop=True))


def test_fully_transparent_image_does_not_fail(tmp_path):
    path = tmp_path / "empty.png"
    Image.fromarray(np.zeros((40, 40, 4), dtype=np.uint8), "RGBA").save(path)
    assert _decode(path, crop=True).shape == (32, 32, 3)
