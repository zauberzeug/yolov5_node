"""Compares the GPU letterbox with Pillow's BILINEAR resize and a padding of 128."""

from collections.abc import Iterator

import numpy as np
import pycuda.driver as cuda  # type: ignore # pylint: disable=import-error
import pytest
from PIL import Image
from pycuda import gpuarray  # type: ignore # pylint: disable=import-error

from yolov5 import compile_letterbox_kernel, letterbox, letterbox_rect

INPUT_SIZE = 640
# Pillow rounds to uint8 between its horizontal and vertical pass, which costs up to about 1/255.
MAX_DIFF = 1.05 / 255
MAX_MEAN_DIFF = 0.5 / 255


@pytest.mark.parametrize(('h', 'w', 'rect'), [
    (1080, 1920, (0, 140, 640, 360)),
    (1920, 1080, (140, 0, 360, 640)),
    (360, 480, (0, 80, 640, 480)),
    (640, 640, (0, 0, 640, 640)),
    (333, 1000, (0, 213, 640, 213)),
    (77, 154, (0, 160, 640, 320)),
    (1000, 1503, (0, 107, 640, 426)),
    (1, 5000, (0, 319, 640, 1)),
])
def test_letterbox_rect(h: int, w: int, rect: tuple[int, int, int, int]) -> None:
    assert letterbox_rect(h, w, INPUT_SIZE, INPUT_SIZE) == rect


@pytest.fixture(scope='module')
def kernel() -> Iterator[cuda.Function]:
    cuda.init()
    context = cuda.Device(0).make_context()
    try:
        yield compile_letterbox_kernel()
    finally:
        context.pop()


@pytest.mark.parametrize(('h', 'w'), [(1080, 1920), (1920, 1080), (360, 480), (333, 1000)])
def test_matches_pillow(kernel: cuda.Function, h: int, w: int) -> None:
    image = random_image(h, w)
    result, _ = run_on_gpu(kernel, image, None)
    assert_matches_pillow(result, image)


def test_image_of_input_size_is_only_normalized(kernel: cuda.Function) -> None:
    image = random_image(INPUT_SIZE, INPUT_SIZE)
    result, _ = run_on_gpu(kernel, image, None)
    np.testing.assert_allclose(result, image.transpose(2, 0, 1)[np.newaxis] / np.float32(255), rtol=1e-6)


def test_non_contiguous_view(kernel: cuda.Function) -> None:
    image = random_image(1080, 1920)[:, :, ::-1]
    result, _ = run_on_gpu(kernel, image, None)
    assert_matches_pillow(result, image)


def test_buffer_grows_but_never_shrinks(kernel: cuda.Function) -> None:
    device_image = None
    for h, w in [(360, 480), (1080, 1920), (360, 480), (1920, 1080)]:
        image = random_image(h, w)
        result, returned = run_on_gpu(kernel, image, device_image)
        assert_matches_pillow(result, image)
        assert returned.nbytes >= image.nbytes
        if device_image is not None and device_image.nbytes >= image.nbytes:
            assert returned is device_image
        device_image = returned


def test_rejects_non_uint8_image(kernel: cuda.Function) -> None:
    image = np.zeros((480, 640, 3), dtype=np.float32)
    with pytest.raises(TypeError):
        run_on_gpu(kernel, image, None)


def run_on_gpu(kernel: cuda.Function, image: np.ndarray,
               device_image: gpuarray.GPUArray | None) -> tuple[np.ndarray, gpuarray.GPUArray]:
    dst = gpuarray.empty((1, 3, INPUT_SIZE, INPUT_SIZE), dtype=np.float32)
    stream = cuda.Stream()
    device_image = letterbox(kernel, image, device_image, dst, stream)
    stream.synchronize()
    return dst.get(), device_image


def random_image(h: int, w: int) -> np.ndarray:
    return np.random.default_rng(h * w).integers(0, 256, size=(h, w, 3), dtype=np.uint8)


def assert_matches_pillow(result: np.ndarray, image: np.ndarray) -> None:
    diff = np.abs(result - run_with_pillow(np.ascontiguousarray(image)))
    assert diff.max() <= MAX_DIFF
    assert diff.mean() <= MAX_MEAN_DIFF


def run_with_pillow(image: np.ndarray) -> np.ndarray:
    h, w, _ = image.shape
    tx, ty, tw, th = letterbox_rect(h, w, INPUT_SIZE, INPUT_SIZE)
    resized = np.asarray(Image.fromarray(image).resize((tw, th), Image.Resampling.BILINEAR))
    padded = np.pad(resized, ((ty, INPUT_SIZE - th - ty), (tx, INPUT_SIZE - tw - tx), (0, 0)), constant_values=128)
    return padded.transpose(2, 0, 1)[np.newaxis].astype(np.float32) / 255
