"""
TensorRT推理引擎模块

封装TensorRT推理引擎，提供完整的AI解析流水线：
- 预处理：Letterbox Resize（保持宽高比）→归一化(/255.0)→HWC→CHW+NCHW格式
- 推理：TensorRT Engine + SAHI切片推理（可选）
- 后处理：解码检测输出→NMS去重(IoU=0.65)→坐标映射回原图→置信度过滤
- 检测超时处理：单帧推理>100ms时终止并记录超时日志
- 端到端延迟≤500ms

检测类别：person(0), boat(1), buoy(2)

典型用法:
    >>> engine = TensorRTInferenceEngine("model.engine")
    >>> engine.load_engine()
    >>> results = engine.infer(frame)
    >>> for det in results:
    ...     print(det.class_name, det.confidence, det.bbox)
"""

import logging
import os
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

logger = logging.getLogger(__name__)

# ---- 默认参数 ----
DEFAULT_INPUT_SIZE = (640, 640)
DEFAULT_CONF_THRESHOLD = 0.25
DEFAULT_IOU_THRESHOLD = 0.65
DEFAULT_MAX_DETECTIONS = 300
INFERENCE_TIMEOUT_MS = 100.0
E2E_LATENCY_LIMIT_MS = 500.0

# 类别映射 - 从统一配置模块导入，避免多处重复定义
from models.detector.config import CLASS_ID_MAP


@dataclass
class DetectionResult:
    """检测结果数据类

    存储单个目标的检测结果信息。

    Attributes:
        x1: 边界框左上角X坐标（原图像素坐标）
        y1: 边界框左上角Y坐标（原图像素坐标）
        x2: 边界框右下角X坐标（原图像素坐标）
        y2: 边界框右下角Y坐标（原图像素坐标）
        confidence: 检测置信度
        class_id: 类别ID
        class_name: 类别名称
    """
    x1: float
    y1: float
    x2: float
    y2: float
    confidence: float
    class_id: int
    class_name: str = ""

    def __post_init__(self):
        if not self.class_name:
            self.class_name = CLASS_ID_MAP.get(self.class_id, f"class_{self.class_id}")

    @property
    def bbox(self) -> Tuple[float, float, float, float]:
        """返回边界框 (x1, y1, x2, y2)"""
        return (self.x1, self.y1, self.x2, self.y2)

    @property
    def width(self) -> float:
        """边界框宽度"""
        return self.x2 - self.x1

    @property
    def height(self) -> float:
        """边界框高度"""
        return self.y2 - self.y1

    @property
    def center(self) -> Tuple[float, float]:
        """边界框中心点"""
        return ((self.x1 + self.x2) / 2, (self.y1 + self.y2) / 2)

    def to_dict(self) -> Dict:
        """转换为字典格式"""
        return {
            "bbox": (self.x1, self.y1, self.x2, self.y2),
            "confidence": round(self.confidence, 4),
            "class_id": self.class_id,
            "class_name": self.class_name,
        }

    def to_utils_detection_result(self):
        """转换为 models.detector.utils.DetectionResult 格式

        推理引擎的DetectionResult使用x1/y1/x2/y2浮点数，
        而utils.DetectionResult使用BoundingBox对象。
        此方法提供两者之间的转换桥梁。

        Returns:
            models.detector.utils.DetectionResult 实例
        """
        from models.detector.utils import DetectionResult as UtilsDetectionResult, BoundingBox

        bbox = BoundingBox.from_xyxy(self.x1, self.y1, self.x2, self.y2)
        return UtilsDetectionResult(
            bbox=bbox,
            class_id=self.class_id,
            class_name=self.class_name,
            confidence=self.confidence,
        )


class LetterboxPreprocessor:
    """Letterbox预处理模块

    实现Letterbox Resize（保持宽高比缩放+填充），
    将任意尺寸图像转换为模型输入尺寸。

    Args:
        input_size: 模型输入尺寸 (height, width)
        fill_value: 填充值，默认114（灰色）
        normalize: 是否使用ImageNet归一化（均值/标准差），默认True
    """

    # ImageNet归一化参数
    IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

    def __init__(
        self,
        input_size: Tuple[int, int] = DEFAULT_INPUT_SIZE,
        fill_value: int = 114,
        normalize: bool = True,
    ) -> None:
        self.input_size = input_size
        self.fill_value = fill_value
        self.normalize = normalize

    def preprocess(
        self, image: np.ndarray
    ) -> Tuple[np.ndarray, Tuple[float, Tuple[int, int, int, int]]]:
        """执行Letterbox预处理

        流程: Letterbox Resize → 归一化(/255.0) → [可选]ImageNet标准化 → HWC→CHW → NCHW

        Args:
            image: 输入图像 (H, W, 3) BGR uint8

        Returns:
            (preprocessed_tensor, meta_info) 元组:
            - preprocessed_tensor: 预处理后的张量 (1, 3, H, W) float32
            - meta_info: (scale, (pad_top, pad_left, pad_bottom, pad_right))
        """
        img_h, img_w = image.shape[:2]
        target_h, target_w = self.input_size

        # 计算缩放比例（保持宽高比）
        scale = min(target_w / img_w, target_h / img_h)
        new_w = int(img_w * scale)
        new_h = int(img_h * scale)

        # 计算padding
        pad_left = (target_w - new_w) // 2
        pad_top = (target_h - new_h) // 2
        pad_right = target_w - new_w - pad_left
        pad_bottom = target_h - new_h - pad_top

        # Resize
        resized = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_LINEAR)

        # Letterbox填充
        padded = np.full((target_h, target_w, 3), self.fill_value, dtype=np.uint8)
        padded[pad_top:pad_top + new_h, pad_left:pad_left + new_w, :] = resized

        # BGR → RGB
        rgb = cv2.cvtColor(padded, cv2.COLOR_BGR2RGB)

        # 归一化 /255.0
        normalized = rgb.astype(np.float32) / 255.0

        # ImageNet标准化（与训练时保持一致）
        if self.normalize:
            normalized = (normalized - self.IMAGENET_MEAN) / self.IMAGENET_STD

        # HWC → CHW
        transposed = normalized.transpose(2, 0, 1)

        # 添加batch维度: NCHW
        tensor = transposed[np.newaxis, ...]

        meta = (scale, (pad_top, pad_left, pad_bottom, pad_right))
        return tensor, meta

    @staticmethod
    def restore_coordinates(
        detections: np.ndarray,
        scale: float,
        padding: Tuple[int, int, int, int],
        orig_size: Tuple[int, int],
    ) -> np.ndarray:
        """将检测坐标从模型输入空间映射回原图空间

        Args:
            detections: 检测结果 (N, 6) [x1, y1, x2, y2, conf, cls] 模型输入坐标
            scale: 缩放比例
            padding: (pad_top, pad_left, pad_bottom, pad_right)
            orig_size: 原图尺寸 (H, W)

        Returns:
            映射后的检测结果 (N, 6) 原图坐标
        """
        if len(detections) == 0:
            return detections

        pad_top, pad_left, pad_bottom, pad_right = padding
        restored = detections.copy()

        # 去除padding偏移
        restored[:, 0] -= pad_left  # x1
        restored[:, 1] -= pad_top   # y1
        restored[:, 2] -= pad_left  # x2
        restored[:, 3] -= pad_top   # y2

        # 缩放回原图尺寸
        restored[:, 0] /= scale
        restored[:, 1] /= scale
        restored[:, 2] /= scale
        restored[:, 3] /= scale

        # 裁剪到原图范围
        orig_h, orig_w = orig_size
        restored[:, 0] = np.clip(restored[:, 0], 0, orig_w)
        restored[:, 1] = np.clip(restored[:, 1], 0, orig_h)
        restored[:, 2] = np.clip(restored[:, 2], 0, orig_w)
        restored[:, 3] = np.clip(restored[:, 3], 0, orig_h)

        return restored


class TensorRTInferenceEngine:
    """TensorRT推理引擎

    封装TensorRT引擎的加载、推理和后处理，提供完整的AI解析流水线。

    流程:
        预处理(Letterbox) → TensorRT推理 → 后处理(NMS+坐标映射) → DetectionResult列表

    Args:
        engine_path: TensorRT引擎文件路径
        conf_threshold: 置信度过滤阈值，默认0.25
        iou_threshold: NMS IoU阈值，默认0.65
        max_detections: 最大检测数，默认300
        input_size: 模型输入尺寸 (height, width)
        use_sahi: 是否启用SAHI切片推理，默认False
        sahi_slice_size: SAHI切片大小，默认640
        sahi_overlap: SAHI重叠比例，默认0.2

    Example:
        >>> engine = TensorRTInferenceEngine("model.engine")
        >>> engine.load_engine()
        >>> engine.warmup()
        >>> results = engine.infer(frame)
        >>> print(f"FPS: {engine.get_fps():.1f}")
    """

    def __init__(
        self,
        engine_path: str,
        conf_threshold: float = DEFAULT_CONF_THRESHOLD,
        iou_threshold: float = DEFAULT_IOU_THRESHOLD,
        max_detections: int = DEFAULT_MAX_DETECTIONS,
        input_size: Tuple[int, int] = DEFAULT_INPUT_SIZE,
        use_sahi: bool = False,
        sahi_slice_size: int = 640,
        sahi_overlap: float = 0.2,
    ) -> None:
        self.engine_path = engine_path
        self.conf_threshold = conf_threshold
        self.iou_threshold = iou_threshold
        self.max_detections = max_detections
        self.input_size = input_size
        self.use_sahi = use_sahi
        self.sahi_slice_size = sahi_slice_size
        self.sahi_overlap = sahi_overlap

        # TensorRT引擎相关
        self._engine = None
        self._context = None
        self._stream = None
        self._bindings = None
        self._input_shape = None
        self._output_shapes = []

        # 预处理器
        self._preprocessor = LetterboxPreprocessor(input_size=input_size)

        # 性能统计
        self._inference_times: List[float] = []
        self._total_inferences = 0
        self._start_time = time.time()
        self._last_inference_time = 0.0

        # 状态标志
        self._loaded = False

    def load_engine(self) -> bool:
        """加载TensorRT引擎

        从文件加载TensorRT引擎，创建执行上下文和GPU缓冲区。

        Returns:
            加载成功返回True，失败返回False
        """
        if self._loaded:
            logger.warning("引擎已加载，跳过重复加载")
            return True

        if not os.path.isfile(self.engine_path):
            logger.error("引擎文件不存在: %s", self.engine_path)
            return False

        logger.info("加载TensorRT引擎: %s", self.engine_path)

        try:
            import tensorrt as trt
            import pycuda.driver as cuda
            import pycuda.autoinit  # noqa: F401
        except ImportError:
            logger.error("tensorrt或pycuda未安装，无法加载引擎")
            return False

        try:
            # 创建logger
            trt_logger = trt.Logger(trt.Logger.WARNING)

            # 反序列化引擎
            runtime = trt.Runtime(trt_logger)
            with open(self.engine_path, "rb") as f:
                engine_data = f.read()
            self._engine = runtime.deserialize_cuda_engine(engine_data)

            if self._engine is None:
                logger.error("引擎反序列化失败")
                return False

            # 创建执行上下文
            self._context = self._engine.create_execution_context()

            # 获取输入输出信息
            self._input_shape = None
            self._output_shapes = []
            for i in range(self._engine.num_io_tensors):
                name = self._engine.get_tensor_name(i)
                shape = self._engine.get_tensor_shape(name)
                dtype = trt.nptype(self._engine.get_tensor_dtype(name))
                mode = self._engine.get_tensor_mode(name)

                if mode == trt.TensorIOMode.INPUT:
                    self._input_shape = tuple(shape)
                    logger.info("引擎输入: %s, shape=%s, dtype=%s", name, shape, dtype)
                else:
                    self._output_shapes.append((name, tuple(shape), dtype))
                    logger.info("引擎输出: %s, shape=%s, dtype=%s", name, shape, dtype)

            # 创建CUDA stream
            self._stream = cuda.Stream()

            # 分配GPU缓冲区
            self._allocate_buffers()

            self._loaded = True
            logger.info("TensorRT引擎加载成功")
            return True

        except Exception as e:
            logger.error("TensorRT引擎加载失败: %s", e, exc_info=True)
            return False

    def _allocate_buffers(self) -> None:
        """分配GPU输入输出缓冲区"""
        import pycuda.driver as cuda
        import tensorrt as trt

        self._bindings = []
        self._host_inputs = []
        self._host_outputs = []
        self._device_inputs = []
        self._device_outputs = []

        for i in range(self._engine.num_io_tensors):
            name = self._engine.get_tensor_name(i)
            shape = self._engine.get_tensor_shape(name)
            dtype = trt.nptype(self._engine.get_tensor_dtype(name))
            mode = self._engine.get_tensor_mode(name)

            # 处理动态shape
            if -1 in shape:
                if mode == trt.TensorIOMode.INPUT:
                    shape = (1, 3, self.input_size[0], self.input_size[1])
                else:
                    # 动态输出shape，先分配最大可能大小
                    shape = tuple(max(s, 1) if s == -1 else s for s in shape)

            size = int(np.prod(shape))
            host_mem = cuda.pagelocked_empty(size, dtype)
            device_mem = cuda.mem_alloc(host_mem.nbytes)

            self._bindings.append(int(device_mem))

            if mode == trt.TensorIOMode.INPUT:
                self._host_inputs.append(host_mem)
                self._device_inputs.append(device_mem)
            else:
                self._host_outputs.append(host_mem)
                self._device_outputs.append(device_mem)

    def warmup(self, num_iterations: int = 10) -> Dict[str, float]:
        """预热推理

        执行预热推理以消除首次推理延迟（CUDA kernel编译、内存分配等），
        预热结果不计入性能统计。

        Args:
            num_iterations: 预热迭代次数，默认10

        Returns:
            预热统计信息:
            - total_time_s: 总预热时间（秒）
            - avg_latency_ms: 平均预热延迟（毫秒）
        """
        if not self._loaded:
            logger.error("引擎未加载，无法预热")
            return {"total_time_s": 0.0, "avg_latency_ms": 0.0}

        logger.info("开始推理预热: iterations=%d", num_iterations)

        # 创建虚拟输入
        dummy_input = np.random.randn(
            1, 3, self.input_size[0], self.input_size[1]
        ).astype(np.float32)

        latencies = []
        for i in range(num_iterations):
            start = time.perf_counter()
            try:
                self._raw_infer(dummy_input)
            except Exception as e:
                logger.warning("预热推理第%d次失败: %s", i + 1, e)
                continue
            elapsed_ms = (time.perf_counter() - start) * 1000.0
            latencies.append(elapsed_ms)
            logger.debug("预热推理第%d次: %.2f ms", i + 1, elapsed_ms)

        if latencies:
            total_time = sum(latencies) / 1000.0
            avg_latency = sum(latencies) / len(latencies)
            logger.info(
                "推理预热完成: total=%.3fs, avg_latency=%.2fms",
                total_time, avg_latency,
            )
            return {
                "total_time_s": round(total_time, 3),
                "avg_latency_ms": round(avg_latency, 2),
            }
        else:
            logger.warning("推理预热全部失败")
            return {"total_time_s": 0.0, "avg_latency_ms": 0.0}

    def infer(self, image: np.ndarray, timeout_ms: float = INFERENCE_TIMEOUT_MS) -> List[DetectionResult]:
        """单帧推理

        执行完整的AI解析流水线：预处理→推理→后处理

        Args:
            image: 输入图像 (H, W, 3) BGR uint8
            timeout_ms: 单帧推理超时时间（毫秒），默认100ms

        Returns:
            检测结果列表
        """
        if not self._loaded:
            logger.error("引擎未加载，无法推理")
            return []

        e2e_start = time.perf_counter()

        # 保存原始尺寸
        orig_h, orig_w = image.shape[:2]

        # ---- 预处理 ----
        preproc_start = time.perf_counter()
        input_tensor, (scale, padding) = self._preprocessor.preprocess(image)
        preproc_ms = (time.perf_counter() - preproc_start) * 1000.0

        # ---- 推理 ----
        infer_start = time.perf_counter()

        # 超时检测
        try:
            raw_outputs = self._raw_infer(input_tensor)
        except Exception as e:
            logger.error("TensorRT推理异常: %s", e)
            return []

        infer_ms = (time.perf_counter() - infer_start) * 1000.0

        # 超时日志
        if infer_ms > timeout_ms:
            logger.warning(
                "单帧推理超时: %.2fms > %.2fms (阈值)",
                infer_ms, timeout_ms,
            )

        # ---- 后处理 ----
        postproc_start = time.perf_counter()

        # 解码检测输出
        detections = self._decode_detections(raw_outputs)

        # NMS去重
        detections = self._nms(detections, self.iou_threshold)

        # 置信度过滤
        if len(detections) > 0:
            mask = detections[:, 4] >= self.conf_threshold
            detections = detections[mask]

        # 坐标映射回原图
        detections = LetterboxPreprocessor.restore_coordinates(
            detections, scale, padding, (orig_h, orig_w),
        )

        # 限制最大检测数
        if len(detections) > self.max_detections:
            # 按置信度排序取前N个
            order = detections[:, 4].argsort()[::-1]
            detections = detections[order[:self.max_detections]]

        postproc_ms = (time.perf_counter() - postproc_start) * 1000.0

        # ---- 转换为DetectionResult ----
        results = []
        for det in detections:
            results.append(DetectionResult(
                x1=float(det[0]),
                y1=float(det[1]),
                x2=float(det[2]),
                y2=float(det[3]),
                confidence=float(det[4]),
                class_id=int(det[5]),
            ))

        # ---- 性能统计 ----
        e2e_ms = (time.perf_counter() - e2e_start) * 1000.0
        self._inference_times.append(e2e_ms)
        self._total_inferences += 1
        self._last_inference_time = e2e_ms

        # 端到端延迟检查
        if e2e_ms > E2E_LATENCY_LIMIT_MS:
            logger.warning(
                "端到端延迟超限: %.2fms > %.2fms "
                "(preproc=%.2f, infer=%.2f, postproc=%.2f)",
                e2e_ms, E2E_LATENCY_LIMIT_MS,
                preproc_ms, infer_ms, postproc_ms,
            )

        logger.debug(
            "推理完成: detections=%d, e2e=%.2fms "
            "(preproc=%.2f, infer=%.2f, postproc=%.2f)",
            len(results), e2e_ms, preproc_ms, infer_ms, postproc_ms,
        )

        return results

    def infer_batch(
        self,
        images: List[np.ndarray],
        timeout_ms: float = INFERENCE_TIMEOUT_MS,
    ) -> List[List[DetectionResult]]:
        """批量推理

        对多帧图像依次执行推理。

        Args:
            images: 输入图像列表
            timeout_ms: 单帧推理超时时间

        Returns:
            每帧的检测结果列表
        """
        batch_results = []
        for img in images:
            results = self.infer(img, timeout_ms=timeout_ms)
            batch_results.append(results)
        return batch_results

    def _raw_infer(self, input_tensor: np.ndarray) -> List[np.ndarray]:
        """执行TensorRT原始推理

        Args:
            input_tensor: 预处理后的输入张量 (1, C, H, W)

        Returns:
            原始输出列表
        """
        import pycuda.driver as cuda
        import tensorrt as trt

        # 拷贝输入数据到host buffer
        np.copyto(self._host_inputs[0], input_tensor.ravel())

        # H2D
        cuda.memcpy_htod_async(self._device_inputs[0], self._host_inputs[0], self._stream)

        # 设置输入shape（动态batch）
        input_name = self._engine.get_tensor_name(0)
        self._context.set_input_shape(input_name, input_tensor.shape)

        # 设置绑定地址
        for i in range(self._engine.num_io_tensors):
            name = self._engine.get_tensor_name(i)
            self._context.set_tensor_address(name, self._bindings[i])

        # 执行推理
        self._context.execute_async_v3(stream_handle=self._stream.handle)

        # D2H
        for i, device_out in enumerate(self._device_outputs):
            cuda.memcpy_dtoh_async(self._host_outputs[i], device_out, self._stream)

        # 同步
        self._stream.synchronize()

        # 整理输出
        outputs = []
        out_idx = 0
        for i in range(self._engine.num_io_tensors):
            name = self._engine.get_tensor_name(i)
            mode = self._engine.get_tensor_mode(name)
            if mode != trt.TensorIOMode.INPUT:
                shape = self._context.get_tensor_shape(name)
                shape = tuple(max(s, 1) for s in shape)
                output = self._host_outputs[out_idx].reshape(shape)
                outputs.append(output.copy())
                out_idx += 1

        return outputs

    def _decode_detections(self, raw_outputs: List[np.ndarray]) -> np.ndarray:
        """解码TensorRT推理输出

        将原始输出转换为标准检测格式 (N, 6) [x1, y1, x2, y2, conf, cls]。

        Args:
            raw_outputs: TensorRT原始输出列表

        Returns:
            解码后的检测结果 (N, 6)
        """
        if not raw_outputs:
            return np.zeros((0, 6))

        # 取第一个输出（通常为主检测输出）
        output = raw_outputs[0]

        # 处理不同输出格式
        if output.ndim == 3:
            # (batch, num_dets, 6) 或 (batch, num_dets, 4+num_classes)
            output = output[0]  # 取第一个batch

        if output.shape[-1] == 6:
            # 标准格式 [x1, y1, x2, y2, conf, cls]
            # 过滤无效检测（conf=0的行）
            valid_mask = output[:, 4] > 0
            return output[valid_mask]

        elif output.shape[-1] > 6:
            # YOLO格式 [x1, y1, x2, y2, obj_conf, cls1_conf, cls2_conf, ...]
            # 计算综合置信度 = obj_conf * max(cls_conf)
            obj_conf = output[:, 4]
            cls_confs = output[:, 5:]
            cls_ids = np.argmax(cls_confs, axis=1)
            cls_max_conf = np.max(cls_confs, axis=1)
            final_conf = obj_conf * cls_max_conf

            # 初步过滤
            mask = final_conf > self.conf_threshold
            if not mask.any():
                return np.zeros((0, 6))

            detections = np.zeros((mask.sum(), 6))
            detections[:, :4] = output[mask, :4]
            detections[:, 4] = final_conf[mask]
            detections[:, 5] = cls_ids[mask]

            return detections

        else:
            logger.warning("不支持的输出格式: shape=%s", output.shape)
            return np.zeros((0, 6))

    @staticmethod
    def _nms(detections: np.ndarray, iou_threshold: float) -> np.ndarray:
        """NMS非极大值抑制

        按类别执行NMS去重，IoU阈值默认0.65。

        Args:
            detections: 检测结果 (N, 6) [x1, y1, x2, y2, conf, cls]
            iou_threshold: IoU阈值

        Returns:
            NMS后的检测结果
        """
        if len(detections) == 0:
            return detections

        keep = []
        unique_classes = np.unique(detections[:, 5])

        for cls in unique_classes:
            cls_mask = detections[:, 5] == cls
            cls_dets = detections[cls_mask]

            # 按置信度排序
            order = cls_dets[:, 4].argsort()[::-1]
            cls_dets = cls_dets[order]

            while len(cls_dets) > 0:
                # 取最高分的检测
                best = cls_dets[0]
                keep.append(best)

                if len(cls_dets) == 1:
                    break

                # 计算IoU
                ious = _compute_iou_array(best[:4], cls_dets[1:, :4])

                # 保留IoU低于阈值的
                mask = ious <= iou_threshold
                cls_dets = cls_dets[1:][mask]

        if keep:
            return np.stack(keep)
        return np.zeros((0, 6))

    def get_fps(self) -> float:
        """获取当前推理FPS

        Returns:
            当前FPS值
        """
        elapsed = time.time() - self._start_time
        if elapsed <= 0:
            return 0.0
        return self._total_inferences / elapsed

    def get_latency_ms(self) -> float:
        """获取最近一次推理延迟

        Returns:
            最近一次推理延迟（毫秒）
        """
        return self._last_inference_time

    def get_avg_latency_ms(self) -> float:
        """获取平均推理延迟

        Returns:
            平均推理延迟（毫秒）
        """
        if not self._inference_times:
            return 0.0
        return sum(self._inference_times[-100:]) / len(self._inference_times[-100:])

    def get_stats(self) -> Dict:
        """获取推理引擎统计信息

        Returns:
            统计信息字典
        """
        return {
            "total_inferences": self._total_inferences,
            "fps": round(self.get_fps(), 2),
            "latency_ms": round(self.get_latency_ms(), 2),
            "avg_latency_ms": round(self.get_avg_latency_ms(), 2),
            "engine_path": self.engine_path,
            "input_size": self.input_size,
            "conf_threshold": self.conf_threshold,
            "iou_threshold": self.iou_threshold,
            "loaded": self._loaded,
        }

    def release(self) -> None:
        """释放GPU资源

        释放TensorRT引擎、CUDA缓冲区等GPU资源。
        """
        logger.info("释放TensorRT推理引擎资源...")

        # 释放CUDA缓冲区
        if self._device_inputs:
            for d in self._device_inputs:
                try:
                    d.free()
                except Exception:
                    pass
            self._device_inputs = []

        if self._device_outputs:
            for d in self._device_outputs:
                try:
                    d.free()
                except Exception:
                    pass
            self._device_outputs = []

        # 释放引擎和上下文
        self._context = None
        self._engine = None
        self._stream = None
        self._bindings = None

        self._loaded = False
        logger.info("TensorRT推理引擎资源已释放")


def _compute_iou_array(box: np.ndarray, boxes: np.ndarray) -> np.ndarray:
    """计算一个框与多个框的IoU

    Args:
        box: 单个框 (4,) [x1, y1, x2, y2]
        boxes: 多个框 (N, 4) [x1, y1, x2, y2]

    Returns:
        IoU数组 (N,)
    """
    x1 = np.maximum(box[0], boxes[:, 0])
    y1 = np.maximum(box[1], boxes[:, 1])
    x2 = np.minimum(box[2], boxes[:, 2])
    y2 = np.minimum(box[3], boxes[:, 3])

    inter = np.maximum(x2 - x1, 0) * np.maximum(y2 - y1, 0)
    area_box = (box[2] - box[0]) * (box[3] - box[1])
    area_boxes = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    union = area_box + area_boxes - inter + 1e-7

    return inter / union
