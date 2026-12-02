import numpy as np
from learning_loop_node.data_classes import Category, ModelInformation
from learning_loop_node.detector.postprocess import Prediction
from learning_loop_node.enums import CategoryType

from yolov5_detector import Yolov5Detector

# beyond the right edge of the first, smaller image in the batch
_PREDICTION = Prediction(x=1000, y=600, width=200, height=150, category_index=0, confidence=0.9)


class _FakeYolov5:
    def infer(self, _image: np.ndarray) -> tuple[list[Prediction], float]:
        return [_PREDICTION], 0.0

    def infer_batch(self, images: list[np.ndarray]) -> tuple[list[list[Prediction]], float]:
        return [[_PREDICTION] for _ in images], 0.0


def _make_detector() -> Yolov5Detector:
    detector = Yolov5Detector.__new__(Yolov5Detector)
    detector.model_info = ModelInformation(
        id='m', host='', organization='', project='', version='1.0',
        categories=[Category(id='a', name='box', type=CategoryType.Box)], resolution=640)
    detector.yolov5 = _FakeYolov5()  # type: ignore[assignment]
    return detector


def test_clips_each_image_to_its_own_size() -> None:
    detector = _make_detector()
    images = [np.zeros((480, 640, 3), dtype=np.uint8), np.zeros((1080, 1920, 3), dtype=np.uint8)]

    batch = [[(d.x, d.y, d.width, d.height) for d in item.box_detections]
             for item in detector.batch_evaluate(images).items]

    assert batch == [[(d.x, d.y, d.width, d.height) for d in detector.evaluate(image).box_detections]
                     for image in images]
    assert batch[1] == [(1000, 600, 200, 150)]


def test_empty_batch() -> None:
    assert _make_detector().batch_evaluate([]).items == []
