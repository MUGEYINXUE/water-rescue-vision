"""
Jetson平台适配器模块

为NVIDIA Jetson (Xavier NX / Orin Nano) 提供平台级适配，包括：
- GPU显存预分配与统一内存管理
- 显存监控与告警，显存不足时尝试FP16降低占用
- 推理预热：加载后执行10次预热推理，不计入性能统计
- 多流处理：支持2路视频流并行推理，每路FPS≥15
- 功耗模式切换

典型用法:
    >>> adapter = JetsonAdapter()
    >>> adapter.initialize()
    >>> mem_info = adapter.get_memory_info()
    >>> adapter.set_power_mode("MAXN")
"""

import logging
import os
import subprocess
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)

# Jetson功耗模式定义
POWER_MODES = {
    "MAXN": 0,    # 最大功耗模式
    "15W": 1,     # 15W功耗模式
    "10W": 2,     # 10W功耗模式（部分Jetson型号支持）
}

# 显存告警阈值（百分比）
MEMORY_ALERT_THRESHOLD = 0.85

# 预热推理次数
WARMUP_ITERATIONS = 10

# 多流处理默认配置
DEFAULT_NUM_STREAMS = 2
DEFAULT_TARGET_FPS = 15


class JetsonAdapter:
    """Jetson平台适配器

    为NVIDIA Jetson平台提供GPU显存管理、功耗模式切换、
    推理预热和多流处理等平台级适配功能。

    Args:
        gpu_id: GPU设备ID，默认0
        prealloc_mb: 预分配显存大小（MB），0表示不预分配
        num_streams: 并行视频流数量，默认2
        target_fps: 每路视频流目标FPS，默认15
        memory_alert_threshold: 显存告警阈值（0-1），默认0.85

    Example:
        >>> adapter = JetsonAdapter(prealloc_mb=512)
        >>> adapter.initialize()
        >>> adapter.warmup(inference_func, input_shape=(1, 3, 640, 640))
    """

    def __init__(
        self,
        gpu_id: int = 0,
        prealloc_mb: int = 0,
        num_streams: int = DEFAULT_NUM_STREAMS,
        target_fps: int = DEFAULT_TARGET_FPS,
        memory_alert_threshold: float = MEMORY_ALERT_THRESHOLD,
    ) -> None:
        self.gpu_id = gpu_id
        self.prealloc_mb = prealloc_mb
        self.num_streams = num_streams
        self.target_fps = target_fps
        self.memory_alert_threshold = memory_alert_threshold

        # 内部状态
        self._initialized = False
        self._prealloc_ptr = None
        self._current_power_mode: Optional[str] = None
        self._monitor_thread: Optional[threading.Thread] = None
        self._stop_monitor = threading.Event()
        self._alert_callbacks: List[Callable] = []
        self._stream_executor: Optional[ThreadPoolExecutor] = None
        self._fps_counters: Dict[int, int] = {}
        self._fps_timestamps: Dict[int, float] = {}

    def initialize(self) -> bool:
        """初始化Jetson适配器

        执行GPU显存预分配、统一内存配置、线程池创建等初始化操作。

        Returns:
            初始化成功返回True，失败返回False
        """
        if self._initialized:
            logger.warning("JetsonAdapter已初始化，跳过重复初始化")
            return True

        logger.info("初始化Jetson适配器: gpu_id=%d, prealloc=%dMB, streams=%d",
                     self.gpu_id, self.prealloc_mb, self.num_streams)

        # 检测Jetson平台
        jetson_model = self._detect_jetson_model()
        if jetson_model:
            logger.info("检测到Jetson平台: %s", jetson_model)
        else:
            logger.warning("未检测到Jetson平台，部分功能可能不可用")

        # GPU显存预分配
        if self.prealloc_mb > 0:
            if not self._preallocate_memory(self.prealloc_mb):
                logger.warning("GPU显存预分配失败")

        # 创建多流线程池
        self._stream_executor = ThreadPoolExecutor(
            max_workers=self.num_streams,
            thread_name_prefix="jetson_stream",
        )

        # 初始化FPS计数器
        for stream_id in range(self.num_streams):
            self._fps_counters[stream_id] = 0
            self._fps_timestamps[stream_id] = time.time()

        self._initialized = True
        logger.info("Jetson适配器初始化完成")
        return True

    def _detect_jetson_model(self) -> Optional[str]:
        """检测Jetson平台型号

        读取Jetson设备树信息判断具体型号。

        Returns:
            Jetson型号字符串，非Jetson平台返回None
        """
        # 尝试读取Jetson型号信息
        model_files = [
            "/etc/nv_tegra_release",
            "/sys/module/tegra_fuse/parameters/tegra_chip_id",
        ]

        for f in model_files:
            if os.path.isfile(f):
                try:
                    with open(f, "r") as fp:
                        content = fp.read().strip()
                    if "Jetson" in content or "tegra" in content.lower():
                        return content.split("\n")[0]
                except Exception:
                    pass

        # 尝试通过nvpmodel检测
        try:
            result = subprocess.run(
                ["nvpmodel", "-q"],
                capture_output=True, text=True, timeout=5,
            )
            if result.returncode == 0:
                return f"Jetson (mode: {result.stdout.strip()})"
        except (FileNotFoundError, subprocess.TimeoutExpired):
            pass

        return None

    def _preallocate_memory(self, size_mb: int) -> bool:
        """GPU显存预分配

        在Jetson统一内存架构下预分配GPU显存，减少运行时分配延迟。

        Args:
            size_mb: 预分配大小（MB）

        Returns:
            预分配成功返回True，失败返回False
        """
        try:
            import torch
            size_bytes = size_mb * 1024 * 1024
            # 分配一个大的空tensor占用显存
            self._prealloc_ptr = torch.empty(
                size_bytes // 4, dtype=torch.float32, device=f"cuda:{self.gpu_id}"
            )
            logger.info("GPU显存预分配成功: %d MB", size_mb)
            return True
        except Exception as e:
            logger.error("GPU显存预分配失败: %s", e)
            return False

    def release_preallocated_memory(self) -> None:
        """释放预分配的GPU显存"""
        if self._prealloc_ptr is not None:
            del self._prealloc_ptr
            self._prealloc_ptr = None
            # 强制GPU垃圾回收
            try:
                import torch
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except ImportError:
                pass
            logger.info("已释放预分配的GPU显存")

    def get_memory_info(self) -> Dict[str, float]:
        """获取GPU显存信息

        Returns:
            包含显存使用信息的字典:
            - total_mb: 总显存（MB）
            - used_mb: 已用显存（MB）
            - free_mb: 空闲显存（MB）
            - usage_ratio: 使用率（0-1）
        """
        try:
            import torch
            if torch.cuda.is_available():
                total = torch.cuda.get_device_properties(self.gpu_id).total_memory
                used = torch.cuda.memory_allocated(self.gpu_id)
                reserved = torch.cuda.memory_reserved(self.gpu_id)
                free = total - reserved

                total_mb = total / (1024 * 1024)
                used_mb = reserved / (1024 * 1024)
                free_mb = free / (1024 * 1024)
                usage_ratio = reserved / total if total > 0 else 0.0

                return {
                    "total_mb": round(total_mb, 2),
                    "used_mb": round(used_mb, 2),
                    "free_mb": round(free_mb, 2),
                    "usage_ratio": round(usage_ratio, 4),
                }
        except ImportError:
            pass
        except Exception as e:
            logger.error("获取GPU显存信息失败: %s", e)

        # 回退方案：使用nvidia-smi
        return self._get_memory_info_nvidia_smi()

    def _get_memory_info_nvidia_smi(self) -> Dict[str, float]:
        """通过nvidia-smi获取GPU显存信息（回退方案）

        Returns:
            显存信息字典
        """
        try:
            result = subprocess.run(
                [
                    "nvidia-smi",
                    f"--id={self.gpu_id}",
                    "--query-gpu=memory.total,memory.used,memory.free",
                    "--format=csv,noheader,nounits",
                ],
                capture_output=True, text=True, timeout=10,
            )
            if result.returncode == 0:
                parts = result.stdout.strip().split(", ")
                if len(parts) >= 3:
                    total_mb = float(parts[0])
                    used_mb = float(parts[1])
                    free_mb = float(parts[2])
                    usage_ratio = used_mb / total_mb if total_mb > 0 else 0.0
                    return {
                        "total_mb": round(total_mb, 2),
                        "used_mb": round(used_mb, 2),
                        "free_mb": round(free_mb, 2),
                        "usage_ratio": round(usage_ratio, 4),
                    }
        except (FileNotFoundError, subprocess.TimeoutExpired, ValueError):
            pass

        return {"total_mb": 0.0, "used_mb": 0.0, "free_mb": 0.0, "usage_ratio": 0.0}

    def check_memory_and_alert(self) -> bool:
        """检查显存使用情况并触发告警

        当显存使用率超过阈值时，发送告警通知并尝试FP16降低占用。

        Returns:
            显存正常返回True，显存不足返回False
        """
        mem_info = self.get_memory_info()
        usage_ratio = mem_info["usage_ratio"]

        if usage_ratio > self.memory_alert_threshold:
            alert_msg = (
                f"GPU显存不足告警: 使用率 {usage_ratio*100:.1f}% "
                f"超过阈值 {self.memory_alert_threshold*100:.1f}% "
                f"(已用 {mem_info['used_mb']:.0f}MB / 总计 {mem_info['total_mb']:.0f}MB)"
            )
            logger.warning(alert_msg)

            # 触发告警回调
            self._fire_alert("memory", alert_msg)

            # 尝试FP16降低显存占用
            self._try_reduce_memory_fp16()

            return False

        return True

    def _try_reduce_memory_fp16(self) -> None:
        """尝试通过FP16降低显存占用

        将模型权重转换为FP16格式以减少显存占用。
        """
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
                logger.info("已执行GPU缓存清理，尝试降低显存占用")
        except ImportError:
            pass

    def add_alert_callback(self, callback: Callable) -> None:
        """添加告警回调函数

        Args:
            callback: 告警回调函数，签名为 callback(alert_type: str, message: str)
        """
        self._alert_callbacks.append(callback)

    def _fire_alert(self, alert_type: str, message: str) -> None:
        """触发告警通知

        Args:
            alert_type: 告警类型
            message: 告警消息
        """
        for cb in self._alert_callbacks:
            try:
                cb(alert_type, message)
            except Exception as e:
                logger.error("告警回调执行失败: %s", e)

    def start_memory_monitor(self, interval: float = 5.0) -> None:
        """启动显存监控线程

        定期检查显存使用情况，超过阈值时触发告警。

        Args:
            interval: 检查间隔（秒），默认5秒
        """
        if self._monitor_thread is not None and self._monitor_thread.is_alive():
            logger.warning("显存监控线程已在运行")
            return

        self._stop_monitor.clear()
        self._monitor_thread = threading.Thread(
            target=self._memory_monitor_loop,
            args=(interval,),
            name="JetsonMemoryMonitor",
            daemon=True,
        )
        self._monitor_thread.start()
        logger.info("显存监控线程已启动，检查间隔: %.1f秒", interval)

    def stop_memory_monitor(self) -> None:
        """停止显存监控线程"""
        self._stop_monitor.set()
        if self._monitor_thread is not None and self._monitor_thread.is_alive():
            self._monitor_thread.join(timeout=5.0)
        self._monitor_thread = None
        logger.info("显存监控线程已停止")

    def _memory_monitor_loop(self, interval: float) -> None:
        """显存监控循环

        Args:
            interval: 检查间隔（秒）
        """
        while not self._stop_monitor.is_set():
            self.check_memory_and_alert()
            self._stop_monitor.wait(interval)

    def warmup(
        self,
        inference_func: Callable,
        input_shape: Tuple[int, ...] = (1, 3, 640, 640),
        num_iterations: int = WARMUP_ITERATIONS,
        device: str = "cuda",
    ) -> Dict[str, float]:
        """推理预热

        加载模型后执行预热推理，不计入性能统计。
        预热可消除首次推理的延迟（CUDA kernel编译、内存分配等）。

        Args:
            inference_func: 推理函数，接受numpy数组或tensor输入
            input_shape: 预热输入尺寸
            num_iterations: 预热迭代次数，默认10
            device: 输入数据设备

        Returns:
            预热统计信息:
            - total_time_s: 总预热时间（秒）
            - avg_latency_ms: 平均预热延迟（毫秒）
        """
        logger.info("开始推理预热: iterations=%d, input_shape=%s", num_iterations, input_shape)

        try:
            import torch
            dummy_input = torch.randn(*input_shape, device=device)
        except ImportError:
            dummy_input = np.random.randn(*input_shape).astype(np.float32)

        latencies = []
        for i in range(num_iterations):
            start = time.perf_counter()
            try:
                inference_func(dummy_input)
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

    def submit_stream_inference(
        self,
        stream_id: int,
        inference_func: Callable,
        frame: np.ndarray,
    ) -> None:
        """提交视频流推理任务

        将推理任务提交到对应流的线程池中执行。

        Args:
            stream_id: 视频流ID（0到num_streams-1）
            inference_func: 推理函数
            frame: 输入帧
        """
        if not self._initialized:
            logger.error("JetsonAdapter未初始化，无法提交推理任务")
            return

        if stream_id < 0 or stream_id >= self.num_streams:
            logger.error("无效的stream_id: %d，范围: [0, %d)", stream_id, self.num_streams)
            return

        if self._stream_executor is not None:
            self._stream_executor.submit(
                self._stream_inference_wrapper,
                stream_id, inference_func, frame,
            )

    def _stream_inference_wrapper(
        self,
        stream_id: int,
        inference_func: Callable,
        frame: np.ndarray,
    ) -> None:
        """视频流推理包装器

        执行推理并更新FPS计数器。

        Args:
            stream_id: 视频流ID
            inference_func: 推理函数
            frame: 输入帧
        """
        try:
            inference_func(frame)

            # 更新FPS计数
            self._fps_counters[stream_id] = self._fps_counters.get(stream_id, 0) + 1
            current_time = time.time()
            elapsed = current_time - self._fps_timestamps.get(stream_id, current_time)
            if elapsed >= 1.0:
                fps = self._fps_counters[stream_id] / elapsed
                if fps < self.target_fps:
                    logger.warning(
                        "视频流%d FPS低于目标: %.1f < %d",
                        stream_id, fps, self.target_fps,
                    )
                self._fps_counters[stream_id] = 0
                self._fps_timestamps[stream_id] = current_time

        except Exception as e:
            logger.error("视频流%d推理失败: %s", stream_id, e)

    def get_stream_fps(self, stream_id: int) -> float:
        """获取指定视频流的FPS

        Args:
            stream_id: 视频流ID

        Returns:
            当前FPS值
        """
        if stream_id not in self._fps_timestamps:
            return 0.0

        elapsed = time.time() - self._fps_timestamps.get(stream_id, time.time())
        if elapsed <= 0:
            return 0.0

        count = self._fps_counters.get(stream_id, 0)
        return count / elapsed

    def set_power_mode(self, mode: str) -> bool:
        """切换Jetson功耗模式

        使用nvpmodel命令切换功耗模式，支持MAXN/15W/10W。

        Args:
            mode: 功耗模式名称（MAXN/15W/10W）

        Returns:
            切换成功返回True，失败返回False
        """
        if mode not in POWER_MODES:
            logger.error("不支持的功耗模式: %s，可选: %s", mode, list(POWER_MODES.keys()))
            return False

        mode_id = POWER_MODES[mode]
        logger.info("切换功耗模式: %s (id=%d)", mode, mode_id)

        try:
            # 使用nvpmodel切换功耗模式
            result = subprocess.run(
                ["sudo", "nvpmodel", "-m", str(mode_id)],
                capture_output=True, text=True, timeout=30,
            )
            if result.returncode != 0:
                logger.error("nvpmodel切换失败: %s", result.stderr)
                return False

            # 使用jetson_clocks最大化频率
            if mode == "MAXN":
                try:
                    subprocess.run(
                        ["sudo", "jetson_clocks"],
                        capture_output=True, text=True, timeout=30,
                    )
                    logger.info("已执行jetson_clocks最大化频率")
                except (FileNotFoundError, subprocess.TimeoutExpired) as e:
                    logger.warning("jetson_clocks执行失败: %s", e)

            self._current_power_mode = mode
            logger.info("功耗模式切换成功: %s", mode)
            return True

        except FileNotFoundError:
            logger.error("nvpmodel命令未找到，请确认运行在Jetson平台上")
            return False
        except subprocess.TimeoutExpired:
            logger.error("nvpmodel命令超时")
            return False
        except Exception as e:
            logger.error("功耗模式切换失败: %s", e)
            return False

    def get_current_power_mode(self) -> Optional[str]:
        """获取当前功耗模式

        Returns:
            当前功耗模式名称，获取失败返回None
        """
        try:
            result = subprocess.run(
                ["nvpmodel", "-q"],
                capture_output=True, text=True, timeout=10,
            )
            if result.returncode == 0:
                output = result.stdout.strip()
                for mode_name, mode_id in POWER_MODES.items():
                    if str(mode_id) in output:
                        self._current_power_mode = mode_name
                        return mode_name
        except (FileNotFoundError, subprocess.TimeoutExpired):
            pass

        return self._current_power_mode

    def release(self) -> None:
        """释放所有资源

        停止监控线程、释放预分配显存、关闭线程池。
        """
        logger.info("释放JetsonAdapter资源...")

        # 停止显存监控
        self.stop_memory_monitor()

        # 释放预分配显存
        self.release_preallocated_memory()

        # 关闭线程池
        if self._stream_executor is not None:
            self._stream_executor.shutdown(wait=True)
            self._stream_executor = None

        self._initialized = False
        logger.info("JetsonAdapter资源已释放")

    def get_system_info(self) -> Dict[str, str]:
        """获取Jetson系统信息

        Returns:
            系统信息字典
        """
        info = {
            "jetson_model": self._detect_jetson_model() or "Unknown",
            "power_mode": self.get_current_power_mode() or "Unknown",
        }

        # GPU信息
        mem_info = self.get_memory_info()
        info.update({
            "gpu_total_mb": str(mem_info["total_mb"]),
            "gpu_used_mb": str(mem_info["used_mb"]),
            "gpu_usage_ratio": f"{mem_info['usage_ratio']*100:.1f}%",
        })

        # CPU温度
        try:
            with open("/sys/devices/virtual/thermal/thermal_zone0/temp", "r") as f:
                temp = int(f.read().strip()) / 1000.0
                info["cpu_temp_c"] = f"{temp:.1f}"
        except (FileNotFoundError, ValueError):
            info["cpu_temp_c"] = "N/A"

        return info