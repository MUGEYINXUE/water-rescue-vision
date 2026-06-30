"""
FPS基准测试模块 - 推理性能基准测试。

实现功能：
- 连续推理1000帧，记录每帧推理耗时
- 计算平均FPS、最低FPS、FPS标准差
- FPS标准差>均值20%时延长至3000帧
- 必须标注硬件型号、TensorRT版本、推理精度
"""

import logging
import platform
import time
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional

import numpy as np

logger = logging.getLogger(__name__)

# 默认测试帧数
DEFAULT_NUM_FRAMES = 1000
EXTENDED_NUM_FRAMES = 3000

# FPS标准差阈值（均值的20%）
FPS_STD_RATIO_THRESHOLD = 0.20


@dataclass
class FPSBenchmarkResult:
    """FPS基准测试结果。

    Attributes:
        avg_fps: 平均FPS
        min_fps: 最低FPS
        max_fps: 最高FPS
        fps_std: FPS标准差
        median_fps: FPS中位数
        p95_fps: FPS 95百分位数
        p99_fps: FPS 99百分位数
        total_frames: 总测试帧数
        total_time_s: 总测试时间（秒）
        per_frame_ms: 每帧推理耗时列表（毫秒）
        hardware_info: 硬件信息
        tensorrt_version: TensorRT版本
        inference_precision: 推理精度
        is_extended: 是否为延长测试
    """
    avg_fps: float = 0.0
    min_fps: float = 0.0
    max_fps: float = 0.0
    fps_std: float = 0.0
    median_fps: float = 0.0
    p95_fps: float = 0.0
    p99_fps: float = 0.0
    total_frames: int = 0
    total_time_s: float = 0.0
    per_frame_ms: List[float] = field(default_factory=list)
    hardware_info: str = ""
    tensorrt_version: str = ""
    inference_precision: str = ""
    is_extended: bool = False

    def to_dict(self) -> Dict:
        """将结果转换为字典。

        Returns:
            结果字典
        """
        return {
            "avg_fps": round(self.avg_fps, 4),
            "min_fps": round(self.min_fps, 4),
            "max_fps": round(self.max_fps, 4),
            "fps_std": round(self.fps_std, 4),
            "median_fps": round(self.median_fps, 4),
            "p95_fps": round(self.p95_fps, 4),
            "p99_fps": round(self.p99_fps, 4),
            "total_frames": self.total_frames,
            "total_time_s": round(self.total_time_s, 4),
            "hardware_info": self.hardware_info,
            "tensorrt_version": self.tensorrt_version,
            "inference_precision": self.inference_precision,
            "is_extended": self.is_extended,
        }


class FPSBenchmark:
    """FPS基准测试类。

    连续推理指定帧数，记录每帧推理耗时，计算FPS统计指标。
    当FPS标准差超过均值的20%时，自动延长测试至3000帧。

    Attributes:
        num_frames: 测试帧数
        hardware_info: 硬件型号
        tensorrt_version: TensorRT版本
        inference_precision: 推理精度
    """

    def __init__(
        self,
        num_frames: int = DEFAULT_NUM_FRAMES,
        hardware_info: str = "",
        tensorrt_version: str = "",
        inference_precision: str = "fp16",
    ) -> None:
        """初始化FPS基准测试器。

        Args:
            num_frames: 测试帧数（默认1000）
            hardware_info: 硬件型号（如 "Jetson Orin NX"）
            tensorrt_version: TensorRT版本（如 "8.6.0"）
            inference_precision: 推理精度（fp32/fp16/int8）
        """
        self.num_frames: int = num_frames
        self.hardware_info: str = hardware_info or self._detect_hardware_info()
        self.tensorrt_version: str = tensorrt_version or self._detect_tensorrt_version()
        self.inference_precision: str = inference_precision

    @staticmethod
    def _detect_hardware_info() -> str:
        """自动检测硬件信息。

        Returns:
            硬件信息字符串
        """
        info_parts = [
            f"Platform: {platform.platform()}",
            f"Processor: {platform.processor()}",
        ]

        # 尝试检测GPU信息
        try:
            import torch
            if torch.cuda.is_available():
                gpu_name = torch.cuda.get_device_name(0)
                gpu_mem = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
                info_parts.append(f"GPU: {gpu_name} ({gpu_mem:.1f}GB)")
        except ImportError:
            pass

        return " | ".join(info_parts)

    @staticmethod
    def _detect_tensorrt_version() -> str:
        """自动检测TensorRT版本。

        Returns:
            TensorRT版本字符串
        """
        try:
            import tensorrt as trt
            return trt.__version__
        except ImportError:
            return "N/A"

    def _run_inference(
        self,
        inference_fn: Callable[[np.ndarray], None],
        dummy_input: np.ndarray,
        num_frames: int,
        warmup_frames: int = 10,
    ) -> List[float]:
        """执行推理并记录每帧耗时。

        Args:
            inference_fn: 推理函数，接受numpy数组输入
            dummy_input: 虚拟输入数据
            num_frames: 推理帧数
            warmup_frames: 预热帧数（不计入统计）

        Returns:
            每帧推理耗时列表（毫秒）
        """
        # 预热
        logger.info("预热 %d 帧...", warmup_frames)
        for _ in range(warmup_frames):
            try:
                inference_fn(dummy_input)
            except Exception as e:
                logger.error("预热推理失败: %s", e)
                return []

        # 正式测试
        logger.info("开始FPS基准测试，共 %d 帧...", num_frames)
        per_frame_ms: List[float] = []

        for i in range(num_frames):
            start_time = time.perf_counter()
            try:
                inference_fn(dummy_input)
            except Exception as e:
                logger.error("第 %d 帧推理失败: %s", i, e)
                continue
            elapsed_ms = (time.perf_counter() - start_time) * 1000.0
            per_frame_ms.append(elapsed_ms)

            # 进度报告
            if (i + 1) % 100 == 0:
                current_fps = 1000.0 / (sum(per_frame_ms[-100:]) / 100)
                logger.info(
                    "进度: %d/%d 帧，当前FPS: %.1f",
                    i + 1, num_frames, current_fps,
                )

        return per_frame_ms

    def _compute_statistics(self, per_frame_ms: List[float]) -> FPSBenchmarkResult:
        """根据每帧耗时计算FPS统计指标。

        Args:
            per_frame_ms: 每帧推理耗时列表（毫秒）

        Returns:
            FPS基准测试结果
        """
        if not per_frame_ms:
            return FPSBenchmarkResult(
                hardware_info=self.hardware_info,
                tensorrt_version=self.tensorrt_version,
                inference_precision=self.inference_precision,
            )

        per_frame_ms_arr = np.array(per_frame_ms)

        # 计算FPS（每帧）
        fps_per_frame = 1000.0 / per_frame_ms_arr

        avg_fps = float(np.mean(fps_per_frame))
        min_fps = float(np.min(fps_per_frame))
        max_fps = float(np.max(fps_per_frame))
        fps_std = float(np.std(fps_per_frame))
        median_fps = float(np.median(fps_per_frame))
        p95_fps = float(np.percentile(fps_per_frame, 95))
        p99_fps = float(np.percentile(fps_per_frame, 99))
        total_time_s = float(np.sum(per_frame_ms_arr)) / 1000.0

        return FPSBenchmarkResult(
            avg_fps=avg_fps,
            min_fps=min_fps,
            max_fps=max_fps,
            fps_std=fps_std,
            median_fps=median_fps,
            p95_fps=p95_fps,
            p99_fps=p99_fps,
            total_frames=len(per_frame_ms),
            total_time_s=total_time_s,
            per_frame_ms=per_frame_ms,
            hardware_info=self.hardware_info,
            tensorrt_version=self.tensorrt_version,
            inference_precision=self.inference_precision,
        )

    def run(
        self,
        inference_fn: Callable[[np.ndarray], None],
        input_shape: tuple = (1, 3, 640, 640),
        input_dtype: type = np.float32,
    ) -> FPSBenchmarkResult:
        """执行FPS基准测试。

        连续推理指定帧数，记录每帧推理耗时，计算FPS统计指标。
        当FPS标准差超过均值的20%时，自动延长测试至3000帧。

        Args:
            inference_fn: 推理函数，接受numpy数组输入
            input_shape: 输入数据形状
            input_dtype: 输入数据类型

        Returns:
            FPS基准测试结果
        """
        # 创建虚拟输入
        dummy_input = np.random.randn(*input_shape).astype(input_dtype)

        # 第一轮测试
        per_frame_ms = self._run_inference(
            inference_fn, dummy_input, self.num_frames,
        )

        result = self._compute_statistics(per_frame_ms)

        # 检查是否需要延长测试
        if result.avg_fps > 0 and result.fps_std / result.avg_fps > FPS_STD_RATIO_THRESHOLD:
            logger.warning(
                "FPS标准差/均值 = %.2f%% > %.0f%%，延长测试至 %d 帧",
                (result.fps_std / result.avg_fps) * 100,
                FPS_STD_RATIO_THRESHOLD * 100,
                EXTENDED_NUM_FRAMES,
            )

            # 延长测试
            extended_per_frame_ms = self._run_inference(
                inference_fn, dummy_input, EXTENDED_NUM_FRAMES,
            )

            result = self._compute_statistics(extended_per_frame_ms)
            result.is_extended = True

        # 打印结果摘要
        logger.info("=" * 50)
        logger.info("FPS基准测试结果")
        logger.info("=" * 50)
        logger.info("硬件: %s", result.hardware_info)
        logger.info("TensorRT: %s", result.tensorrt_version)
        logger.info("推理精度: %s", result.inference_precision)
        logger.info("总帧数: %d", result.total_frames)
        logger.info("总耗时: %.2f 秒", result.total_time_s)
        logger.info("平均FPS: %.2f", result.avg_fps)
        logger.info("最低FPS: %.2f", result.min_fps)
        logger.info("最高FPS: %.2f", result.max_fps)
        logger.info("FPS标准差: %.2f", result.fps_std)
        logger.info("FPS中位数: %.2f", result.median_fps)
        logger.info("FPS P95: %.2f", result.p95_fps)
        logger.info("FPS P99: %.2f", result.p99_fps)
        if result.is_extended:
            logger.info("(延长测试)")
        logger.info("=" * 50)

        return result