"""
Based on https://github.com/wang-xinyu/tensorrtx/blob/7b79de466c7ac2fcf179e65c2fa4718107f236f9/yolov5/yolov5_det_trt.py
MIT License
"""

import logging
import threading
import time
from contextlib import contextmanager
from dataclasses import dataclass

import numpy as np
import pycuda.driver as cuda  # type: ignore # pylint: disable=import-error
import tensorrt as trt  # type: ignore # pylint: disable=import-error
from learning_loop_node.detector.postprocess import Prediction, bbox_iou
from pycuda import gpuarray  # type: ignore # pylint: disable=import-error
from pycuda._driver import (  # type: ignore # pylint: disable=import-error, no-name-in-module
    Error as CudaError,
)
from pycuda.compiler import SourceModule  # type: ignore # pylint: disable=import-error

LEN_ALL_RESULT = 38001
LEN_ONE_RESULT = 38
RGB_CHANNELS = 3

_PREPROCESS_KERNEL_SRC = '''
__global__ void letterbox_resize_hwc_to_nchw(
    const unsigned char *src, float *dst,
    int src_h, int src_w, int dst_h, int dst_w,
    int tx1, int ty1, int tw, int th)
{
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= dst_w || y >= dst_h) return;

    int plane = dst_h * dst_w;
    int dst_offset = y * dst_w + x;

    if (x < tx1 || x >= tx1 + tw || y < ty1 || y >= ty1 + th) {
        float pad = 128.0f / 255.0f;
        dst[dst_offset] = pad;
        dst[plane + dst_offset] = pad;
        dst[2 * plane + dst_offset] = pad;
        return;
    }

    float scale_x = (float)src_w / (float)tw;
    float scale_y = (float)src_h / (float)th;
    // Widen triangle support to the downscale ratio for anti-aliased bilinear resampling.
    float support_x = fmaxf(1.0f, scale_x);
    float support_y = fmaxf(1.0f, scale_y);
    float inv_sup_x = 1.0f / support_x;
    float inv_sup_y = 1.0f / support_y;

    float cx = ((float)(x - tx1) + 0.5f) * scale_x;
    float cy = ((float)(y - ty1) + 0.5f) * scale_y;

    int x_min = max(0, (int)floorf(cx - support_x));
    int x_max = min(src_w - 1, (int)ceilf(cx + support_x) - 1);
    int y_min = max(0, (int)floorf(cy - support_y));
    int y_max = min(src_h - 1, (int)ceilf(cy + support_y) - 1);

    float acc0 = 0.0f;
    float acc1 = 0.0f;
    float acc2 = 0.0f;
    float w_sum = 0.0f;

    for (int sy = y_min; sy <= y_max; ++sy) {
        float dy = fabsf(((float)sy + 0.5f - cy) * inv_sup_y);
        float wy = fmaxf(0.0f, 1.0f - dy);
        if (wy <= 0.0f) continue;
        int row_off = sy * src_w;
        for (int sx = x_min; sx <= x_max; ++sx) {
            float dx = fabsf(((float)sx + 0.5f - cx) * inv_sup_x);
            float wx = fmaxf(0.0f, 1.0f - dx);
            float w = wx * wy;
            if (w <= 0.0f) continue;
            int idx = (row_off + sx) * 3;
            acc0 += w * (float)src[idx];
            acc1 += w * (float)src[idx + 1];
            acc2 += w * (float)src[idx + 2];
            w_sum += w;
        }
    }

    float inv = w_sum > 0.0f ? (1.0f / (w_sum * 255.0f)) : 0.0f;
    dst[dst_offset] = acc0 * inv;
    dst[plane + dst_offset] = acc1 * inv;
    dst[2 * plane + dst_offset] = acc2 * inv;
}
'''


@dataclass(slots=True, kw_only=True)
class InferenceSlot:
    stream: cuda.Stream
    context: trt.tensorrt.IExecutionContext
    device_preprocess_input: gpuarray.GPUArray
    device_inference_input: gpuarray.GPUArray
    device_inference_output: gpuarray.GPUArray
    host_output: np.ndarray


@dataclass(slots=True, kw_only=True)
class BindingDescription:
    name: str
    shape: list[int]
    dtype: np.dtype




class YoLov5TRT:
    """
    description: A YOLOv5 class that warps TensorRT ops, preprocess and postprocess ops.
    """

    def __init__(self, engine_file_path: str, iou_threshold: float, conf_threshold: float) -> None:
        logging.info('Initializing YOLOv5 TRT engine with iou_threshold: %s, conf_threshold: %s',
                     iou_threshold, conf_threshold)
        # Create a Context on this device,
        try:
            cuda.init()
        except CudaError:
            raise RuntimeError('cuda.init() failed .. detector cannot be used! Try to restart the machine.') from None

        self.cuda_init_error = False

        self.iou_threshold = iou_threshold
        """an iou threshold to filter detections during nms"""
        self.conf_threshold = conf_threshold
        """a confidence threshold to filter detections during nms"""

        self.ctx = cuda.Device(0).make_context()
        TRT_LOGGER = trt.Logger(trt.Logger.INFO)
        runtime = trt.Runtime(TRT_LOGGER)

        # Deserialize the engine from file
        with open(engine_file_path, "rb") as f:
            engine = runtime.deserialize_cuda_engine(f.read())

        if engine is None:
            raise RuntimeError(
                f'Failed to deserialize TensorRT engine from {engine_file_path}. '
                'This is typically caused by a TensorRT version mismatch. '
                'The engine file needs to be rebuilt with the current TensorRT version.'
            )

        self._init_engine_IO_binding_descriptions(engine)

        batch_size = self.input_binding.shape[0]
        assert batch_size == 1

        self._preprocess_kernel: tuple[SourceModule, cuda.Function] | None = None

        self.inference_slots: list[InferenceSlot] = []

        # Store
        self.engine = engine

    @contextmanager
    def _active_cuda_context(self):
        assert self.ctx is not None
        self.ctx.push()
        try:
            yield
        finally:
            self.ctx.pop()

    def _init_engine_IO_binding_descriptions(self, engine: trt.ICudaEngine) -> None:
        """
        Set up TensorRT bindings for input and output tensors.
        For YoloV5, there should be exactly one input and one output.

        :param engine: TensorRT CUDA engine
        """
        input_descriptions = []
        output_descriptions = []

        for binding_name in engine:
            shape = list(engine.get_tensor_shape(binding_name))
            print('binding_name:', binding_name, shape)
            dtype = trt.nptype(engine.get_tensor_dtype(binding_name))

            binding_description = BindingDescription(name=binding_name, shape=shape, dtype=dtype)
            if engine.get_tensor_mode(binding_name) == trt.TensorIOMode.INPUT:
                input_descriptions.append(binding_description)
            elif engine.get_tensor_mode(binding_name) == trt.TensorIOMode.OUTPUT:
                output_descriptions.append(binding_description)
            else:
                print(f'unknown binding: "{binding_name}"')

        assert len(input_descriptions) == 1
        assert len(output_descriptions) == 1

        self.input_binding = input_descriptions[0]
        self.output_binding = output_descriptions[0]

    @property
    def input_w(self) -> int:
        return self.input_binding.shape[-1]

    @property
    def input_h(self) -> int:
        return self.input_binding.shape[-2]

    def _create_inference_slot(self) -> InferenceSlot:
        input_img_shape = [self.input_h, self.input_w, 3]
        device_preprocess_input = gpuarray.empty(shape=input_img_shape, dtype=np.uint8)
        device_inference_input = gpuarray.empty(shape=self.input_binding.shape, dtype=self.input_binding.dtype)
        device_inference_output = gpuarray.empty(shape=self.output_binding.shape, dtype=self.output_binding.dtype)
        host_output = cuda.pagelocked_empty(self.output_binding.shape, self.output_binding.dtype)

        return InferenceSlot(
            stream=cuda.Stream(),
            context=self.engine.create_execution_context(),
            device_preprocess_input=device_preprocess_input,
            device_inference_input=device_inference_input,
            device_inference_output=device_inference_output,
            host_output=host_output,
        )

    def _preprocess_image(self, image_raw: np.ndarray, slot: InferenceSlot) -> None:
        """Upload raw HWC uint8 image and run fused GPU letterbox resize, pad, normalize, and HWC-to-NCHW."""
        image = np.ascontiguousarray(image_raw, dtype=np.uint8)
        h, w, c = image.shape
        assert c == RGB_CHANNELS, f'expected 3-channel image, got shape {image.shape}'

        r_w = self.input_w / w
        r_h = self.input_h / h
        if r_h > r_w:
            tw = self.input_w
            th = max(1, int(r_w * h))
            tx1 = 0
            ty1 = int((self.input_h - th) / 2)
        else:
            tw = max(1, int(r_h * w))
            th = self.input_h
            tx1 = int((self.input_w - tw) / 2)
            ty1 = 0

        if slot.device_preprocess_input.shape != image.shape:
            slot.device_preprocess_input = gpuarray.empty(shape=image.shape, dtype=np.uint8)
        slot.device_preprocess_input.set_async(image, stream=slot.stream)
        assert slot.device_preprocess_input.dtype == np.uint8
        assert slot.device_inference_input.dtype == np.float32
        self._letterbox_resize_to_nchw(slot, (tx1, ty1, tw, th))

    def _letterbox_resize_to_nchw(self, slot: InferenceSlot, target_rect: tuple[int, int, int, int]) -> None:
        if self._preprocess_kernel is None:
            module = SourceModule(_PREPROCESS_KERNEL_SRC)
            self._preprocess_kernel = (module, module.get_function('letterbox_resize_hwc_to_nchw'))  # type: ignore
        _, kernel = self._preprocess_kernel

        src_h, src_w, _ = slot.device_preprocess_input.shape
        tx1, ty1, tw, th = target_rect
        block = (16, 16, 1)
        grid = ((self.input_w + 15) // 16, (self.input_h + 15) // 16)
        kernel(
            slot.device_preprocess_input.gpudata,
            slot.device_inference_input.gpudata,
            np.int32(src_h), np.int32(src_w),
            np.int32(self.input_h), np.int32(self.input_w),
            np.int32(tx1), np.int32(ty1), np.int32(tw), np.int32(th),
            block=block, grid=grid, stream=slot.stream,
        )

    def _dispatch_gpu_inference(self, inference_slot: InferenceSlot):
        # Run inference.
        context = inference_slot.context
        context.set_tensor_address(self.input_binding.name, inference_slot.device_inference_input.ptr)
        context.set_tensor_address(self.output_binding.name, inference_slot.device_inference_output.ptr)
        context.execute_async_v3(stream_handle=inference_slot.stream.handle)
        # Transfer predictions back from the GPU.
        cuda.memcpy_dtoh_async(inference_slot.host_output,
                               inference_slot.device_inference_output.ptr, inference_slot.stream)

    # ============================================ PUBLIC METHODS ============================================

    def infer(self, image_raw: np.ndarray) -> tuple[list[Prediction], float]:
        threading.Thread.__init__(self)  # type: ignore

        with self._active_cuda_context():
            inference_slot = self.inference_slots.pop() if self.inference_slots else self._create_inference_slot()

            # Do image preprocess
            origin_h, origin_w, _ = image_raw.shape
            self._preprocess_image(image_raw, inference_slot)

            # Run inference
            start = time.time()
            self._dispatch_gpu_inference(inference_slot)
            # Synchronize the stream
            inference_slot.stream.synchronize()
            end = time.time()

        # Do postprocess
        post_process_results = self._post_process(inference_slot.host_output, origin_h, origin_w)
        detections = _pack_detection_results(*post_process_results)

        self.inference_slots.append(inference_slot)
        return detections, end - start

    def infer_batch(self, images: list[np.ndarray]) -> tuple[list[list[Prediction]], float]:
        threading.Thread.__init__(self)  # type: ignore
        assert self.ctx is not None

        with self._active_cuda_context():
            # Claim slots (and possibly create) slots for all images in the batch
            inference_slots = [self.inference_slots.pop() if self.inference_slots else self._create_inference_slot()
                               for _ in images]

            start = time.time()
            for image, inference_slot in zip(images, inference_slots, strict=True):
                self._preprocess_image(image, inference_slot)
                self._dispatch_gpu_inference(inference_slot)

            end = time.time()

            results = []
            for image, inference_slot in zip(images, inference_slots, strict=True):
                h, w, _ = image.shape
                # Synchronize stream to make sure that inference_slot.host_output has valid values
                inference_slot.stream.synchronize()
                post_process_results = self._post_process(inference_slot.host_output, h, w)
                detections = _pack_detection_results(*post_process_results)
                results.append(detections)
                self.inference_slots.append(inference_slot)

        return results, end - start

    def destroy(self) -> None:
        """
        Destroy the TRT engine and free up resources.

        Advanced destroy function to clean up TRT objects.
        This differs from the original implementation in TensorRTX where only the context was popped.
        We had to apply this modification to avoid a segmentation fault on re-initialization
        (particularly when setting yolov5=None).
        """

        # If init failed or already cleaned up, nothing to do
        if getattr(self, "ctx", None) is None:
            return

        with self._active_cuda_context():
            # 1) Free device buffers
            for slot in getattr(self, "inference_slots", []):
                slot.stream.synchronize()
                try:
                    slot.device_preprocess_tmp.free()
                except Exception:
                    pass
                try:
                    slot.device_input.free()
                except Exception:
                    pass
                try:
                    slot.device_output.free()
                except Exception:
                    pass
                try:
                    del slot.context
                except Exception:
                    pass

            # 2) Destroy TRT objects while context is current
            try:
                del self.engine
            except Exception:
                pass

            # 3) Drop slots and associated ressources
            self.inference_slots = []

        # 4) Drop context
        try:
            self.ctx.detach()  # type: ignore
        except Exception:
            pass
        self.ctx = None

    def xywh2xyxy(self, origin_h: int, origin_w: int, x: np.ndarray) -> np.ndarray:
        """
        Convert nx4 boxes from [x, y, w, h] to [x1, y1, x2, y2] where xy1=top-left, xy2=bottom-right
        param:
            origin_h:   height of original image
            origin_w:   width of original image
            x:          A boxes numpy, each row is a box [center_x, center_y, w, h]
        return:
            y:          A boxes numpy, each row is a box [x1, y1, x2, y2]
        """
        y = np.zeros_like(x)
        r_w = self.input_w / origin_w
        r_h = self.input_h / origin_h
        if r_h > r_w:
            y[:, 0] = x[:, 0] - x[:, 2] / 2
            y[:, 2] = x[:, 0] + x[:, 2] / 2
            y[:, 1] = x[:, 1] - x[:, 3] / 2 - (self.input_h - r_w * origin_h) / 2
            y[:, 3] = x[:, 1] + x[:, 3] / 2 - (self.input_h - r_w * origin_h) / 2
            y /= r_w
        else:
            y[:, 0] = x[:, 0] - x[:, 2] / 2 - (self.input_w - r_h * origin_w) / 2
            y[:, 2] = x[:, 0] + x[:, 2] / 2 - (self.input_w - r_h * origin_w) / 2
            y[:, 1] = x[:, 1] - x[:, 3] / 2
            y[:, 3] = x[:, 1] + x[:, 3] / 2
            y /= r_h

        return y

    def _post_process(self, output_tensor: np.ndarray, origin_h: int, origin_w: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Postprocess the prediction
        param:
            output:     A numpy likes [num_boxes,cx,cy,w,h,conf,cls_id, cx,cy,w,h,conf,cls_id, ...]
            origin_h:   height of original image
            origin_w:   width of original image
        return:
            result_boxes: finally boxes, a boxes numpy, each row is a box [x1, y1, x2, y2]
            result_scores: finally scores, a numpy, each element is the score correspoing to box
            result_classid: finally classid, a numpy, each element is the classid correspoing to box
        """

        output = output_tensor[0, 0:LEN_ALL_RESULT, 0, 0]
        num = int(output[0])  # Get the num of boxes detected
        # Reshape to a 2D ndarray
        pred = np.reshape(output[1:], (-1, LEN_ONE_RESULT))[:num, :]
        pred = pred[:, :6]
        # Do nms
        boxes = self._non_max_suppression(pred, origin_h, origin_w)
        result_boxes = boxes[:, :4] if len(boxes) else np.array([])
        result_scores = boxes[:, 4] if len(boxes) else np.array([])
        result_classid = boxes[:, 5] if len(boxes) else np.array([])
        return result_boxes, result_scores, result_classid

    def _non_max_suppression(self, prediction: np.ndarray, origin_h: int, origin_w: int) -> np.ndarray:
        """
        Removes detections with lower object confidence score than 'conf_thres' and performs
        Non-Maximum Suppression to further filter detections.

        param prediction:  detections, (x1, y1, x2, y2, conf, cls_id)
        param origin_h: original image height
        param origin_w: original image width

        return:
            boxes: output after nms with the shape (x1, y1, x2, y2, conf, cls_id)
        """

        conf_thres = self.conf_threshold
        nms_thres = self.iou_threshold

        # Get the boxes that score > CONF_THRESH
        boxes = prediction[prediction[:, 4] >= conf_thres]
        # Trandform bbox from [center_x, center_y, w, h] to [x1, y1, x2, y2]
        boxes[:, :4] = self.xywh2xyxy(origin_h, origin_w, boxes[:, :4])
        # clip the coordinates
        boxes[:, 0] = np.clip(boxes[:, 0], 0, origin_w - 1)
        boxes[:, 2] = np.clip(boxes[:, 2], 0, origin_w - 1)
        boxes[:, 1] = np.clip(boxes[:, 1], 0, origin_h - 1)
        boxes[:, 3] = np.clip(boxes[:, 3], 0, origin_h - 1)
        # Object confidence
        confs = boxes[:, 4]
        # Sort by the confs
        boxes = boxes[np.argsort(-confs)]

        if len(confs) == 0:
            return boxes

        max_class = int(np.max(boxes[:, -1]))
        num_classes = max_class + 1

        # Perform per-class non-maximum suppression
        keep_boxes = []
        for _class in range(num_classes):
            class_boxes = boxes[boxes[:, -1] == _class]
            while class_boxes.shape[0]:
                # Indices of boxes with lower confidence scores, large IOUs
                large_overlap = bbox_iou(np.expand_dims(class_boxes[0, :4], 0), class_boxes[:, :4]) > nms_thres
                keep_boxes += [class_boxes[0]]
                class_boxes = class_boxes[~large_overlap]
        boxes = np.stack(keep_boxes, 0) if len(keep_boxes) else np.array([])
        return boxes


def _pack_detection_results(
        result_boxes: np.ndarray, result_scores: np.ndarray, result_classid: np.ndarray) -> list[Prediction]:
    """Pack the detection arrays into predictions, for the node to turn into image metadata."""
    predictions = []
    for j, box in enumerate(result_boxes):
        x, y, br_x, br_y = box
        predictions.append(Prediction(
            x=float(x),
            y=float(y),
            width=float(br_x - x),
            height=float(br_y - y),
            category_index=int(result_classid[j]),
            confidence=float(result_scores[j]),
        ))
    return predictions


class WarmUpThread(threading.Thread):
    def __init__(self, yolov5_wrapper: YoLov5TRT) -> None:
        threading.Thread.__init__(self)
        self.yolov5_wrapper = yolov5_wrapper

    def run(self) -> None:
        zeros = np.zeros([self.yolov5_wrapper.input_h, self.yolov5_wrapper.input_w, 3], dtype=np.uint8)
        _, use_time = self.yolov5_wrapper.infer(zeros)
        print(f'warm_up time->{use_time * 1000:.2f}ms')
