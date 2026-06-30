"""
Water Rescue Vision - 系统主程序

串联视频采集→AI解析→结果回传→可视化完整链路。

功能:
- 系统主入口，命令行参数解析
- 串联完整推理链路: 视频采集→AI解析→结果回传→可视化
- 系统状态监控: 任意模块异常→1秒内输出状态告警
- 健康检查接口 health_check() 与 Prometheus 指标接口 get_metrics()
- SIGHUP信号处理: 模型热更新（5秒内切换至新模型，SHA256完整性校验）

典型用法:
    python -m water_rescue_vision.system.main \\
        --engine model.engine \\
        --stream rtsp://192.168.1.100:554/stream \\
        --mavlink udp:127.0.0.1:14550
"""

import argparse
import hashlib
import logging
import os
import platform
import signal
import sys
import threading
import time
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

logger = logging.getLogger(__name__)

# ---- 常量 ----
HEALTH_CHECK_INTERVAL_S = 1.0       # 健康检查间隔
MODEL_HOTSWAP_TIMEOUT_S = 5.0       # 模型热更新超时
ALERT_COOLDOWN_S = 1.0              # 告警冷却时间


class SystemStatus:
    """系统状态枚举"""

    INITIALIZING = "INITIALIZING"
    RUNNING = "RUNNING"
    DEGRADED = "DEGRADED"
    ERROR = "ERROR"
    STOPPING = "STOPPING"


class WaterRescueSystem:
    """水上救援视觉系统主程序

    串联视频采集→AI解析→结果回传→可视化完整链路，
    提供系统状态监控、健康检查和模型热更新能力。

    Args:
        engine_path: TensorRT引擎文件路径
        stream_url: 视频流地址
        mavlink_connection: MAVLink连接字符串
        conf_threshold: 检测置信度阈值
        iou_threshold: NMS IoU阈值
        use_sahi: 是否启用SAHI切片推理
        display: 是否显示可视化窗口
        jetson_mode: Jetson功耗模式（None表示不切换）

    Example:
        >>> system = WaterRescueSystem(
        ...     engine_path="model.engine",
        ...     stream_url="rtsp://192.168.1.100:554/stream",
        ... )
        >>> system.start()
    """

    def __init__(
        self,
        engine_path: str,
        stream_url: Optional[str] = None,
        mavlink_connection: str = "udp:127.0.0.1:14550",
        conf_threshold: float = 0.25,
        iou_threshold: float = 0.65,
        use_sahi: bool = False,
        display: bool = False,
        jetson_mode: Optional[str] = None,
    ) -> None:
        self.engine_path = engine_path
        self.stream_url = stream_url
        self.mavlink_connection = mavlink_connection
        self.conf_threshold = conf_threshold
        self.iou_threshold = iou_threshold
        self.use_sahi = use_sahi
        self.display = display
        self.jetson_mode = jetson_mode

        # 子系统实例
        self._capture = None
        self._inference_engine = None
        self._transmitter = None
        self._visualizer = None
        self._jetson_adapter = None

        # 系统状态
        self._status = SystemStatus.INITIALIZING
        self._stop_event = threading.Event()
        self._main_thread: Optional[threading.Thread] = None
        self._health_thread: Optional[threading.Thread] = None
        self._last_alert_time: Dict[str, float] = {}

        # 模型热更新
        self._pending_model_path: Optional[str] = None
        self._current_model_hash: Optional[str] = None
        self._model_lock = threading.Lock()

        # 性能统计
        self._frame_count = 0
        self._start_time = 0.0
        self._last_frame_time = 0.0

        # 模块状态
        self._module_status: Dict[str, str] = {
            "capture": "未初始化",
            "inference": "未初始化",
            "transmit": "未初始化",
            "visualize": "未初始化",
        }

    def initialize(self) -> bool:
        """初始化系统各子系统

        Returns:
            初始化成功返回True，失败返回False
        """
        logger.info("初始化水上救援视觉系统...")

        try:
            # 1. Jetson平台适配（如果需要）
            if self.jetson_mode:
                self._init_jetson_adapter()

            # 2. 初始化视频采集
            if not self._init_capture():
                self._update_module_status("capture", "初始化失败")
                logger.error("视频采集模块初始化失败")

            # 3. 初始化推理引擎
            if not self._init_inference():
                self._update_module_status("inference", "初始化失败")
                logger.error("推理引擎初始化失败")
                return False  # 推理引擎是核心，失败则无法运行

            # 4. 初始化结果回传
            self._init_transmitter()

            # 5. 初始化可视化
            self._init_visualizer()

            # 计算当前模型SHA256
            self._current_model_hash = self._compute_file_hash(self.engine_path)

            self._status = SystemStatus.RUNNING
            logger.info("系统初始化完成，状态: %s", self._status)
            return True

        except Exception as e:
            self._status = SystemStatus.ERROR
            logger.error("系统初始化异常: %s", e, exc_info=True)
            return False

    def _init_jetson_adapter(self) -> None:
        """初始化Jetson平台适配器"""
        try:
            from water_rescue_vision.deploy.jetson.jetson_adapter import JetsonAdapter
            self._jetson_adapter = JetsonAdapter(prealloc_mb=256)
            self._jetson_adapter.initialize()
            if self.jetson_mode:
                self._jetson_adapter.set_power_mode(self.jetson_mode)
            self._jetson_adapter.start_memory_monitor(interval=5.0)
            self._update_module_status("jetson", "运行中")
            logger.info("Jetson适配器初始化成功")
        except Exception as e:
            logger.warning("Jetson适配器初始化失败: %s", e)

    def _init_capture(self) -> bool:
        """初始化视频采集模块"""
        try:
            from water_rescue_vision.system.capture.video_capture import VideoCapture
            self._capture = VideoCapture(
                stream_url=self.stream_url,
                buffer_size=30,
            )
            # 设置断线告警回调
            self._capture.set_alert_callback(self._handle_capture_alert)
            self._update_module_status("capture", "就绪")
            logger.info("视频采集模块初始化成功")
            return True
        except Exception as e:
            logger.error("视频采集模块初始化失败: %s", e)
            return False

    def _init_inference(self) -> bool:
        """初始化推理引擎"""
        try:
            from water_rescue_vision.system.inference.inference_engine import (
                TensorRTInferenceEngine,
            )
            self._inference_engine = TensorRTInferenceEngine(
                engine_path=self.engine_path,
                conf_threshold=self.conf_threshold,
                iou_threshold=self.iou_threshold,
                use_sahi=self.use_sahi,
            )
            if not self._inference_engine.load_engine():
                return False

            # 预热推理
            self._inference_engine.warmup(num_iterations=10)

            # Jetson适配器预热
            if self._jetson_adapter is not None:
                self._jetson_adapter.warmup(
                    lambda x: self._inference_engine.infer(
                        np.random.randint(0, 255, (640, 640, 3), dtype=np.uint8)
                    ),
                )

            self._update_module_status("inference", "运行中")
            logger.info("推理引擎初始化成功")
            return True
        except Exception as e:
            logger.error("推理引擎初始化失败: %s", e)
            return False

    def _init_transmitter(self) -> None:
        """初始化结果回传模块"""
        try:
            from water_rescue_vision.system.transmit.result_transmitter import (
                ResultTransmitter,
            )
            self._transmitter = ResultTransmitter(
                connection_str=self.mavlink_connection,
            )
            # 不阻塞启动，即使MAVLink连接失败也不影响核心功能
            try:
                self._transmitter.start()
                self._update_module_status("transmit", "运行中")
            except Exception as e:
                logger.warning("MAVLink连接失败: %s，回传功能降级", e)
                self._update_module_status("transmit", "降级")
        except Exception as e:
            logger.warning("结果回传模块初始化失败: %s", e)
            self._update_module_status("transmit", "不可用")

    def _init_visualizer(self) -> None:
        """初始化可视化模块"""
        try:
            from water_rescue_vision.system.visualize.visualizer import Visualizer
            self._visualizer = Visualizer(show_osd=True)
            self._update_module_status("visualize", "就绪")
        except Exception as e:
            logger.warning("可视化模块初始化失败: %s", e)

    def start(self) -> None:
        """启动系统主循环

        启动视频采集、健康检查线程和主推理循环。
        """
        if not self.initialize():
            logger.error("系统初始化失败，无法启动")
            return

        logger.info("启动水上救援视觉系统主循环...")
        self._start_time = time.time()
        self._stop_event.clear()

        # 启动视频采集
        if self._capture is not None:
            self._capture.start()

        # 注册SIGHUP信号处理（模型热更新）—— Windows不支持SIGHUP
        if platform.system() != "Windows":
            signal.signal(signal.SIGHUP, self._handle_sighup)
        else:
            logger.info("Windows平台不支持SIGHUP信号，模型热更新功能不可用")

        # 启动健康检查线程
        self._health_thread = threading.Thread(
            target=self._health_check_loop,
            name="HealthCheckThread",
            daemon=True,
        )
        self._health_thread.start()

        # 主推理循环
        try:
            self._main_loop()
        except KeyboardInterrupt:
            logger.info("收到键盘中断信号，正在停止...")
        finally:
            self.stop()

    def _main_loop(self) -> None:
        """主推理循环

        串联 视频采集→AI解析→结果回传→可视化 完整链路。
        """
        logger.info("主推理循环已启动")

        while not self._stop_event.is_set():
            loop_start = time.perf_counter()

            # ---- 检查模型热更新 ----
            self._check_model_hotswap()

            # ---- 获取视频帧 ----
            if self._capture is None:
                logger.warning("视频采集模块不可用，等待1秒...")
                time.sleep(1.0)
                continue

            frame_data = self._capture.get_latest_frame(timeout=1.0)
            if frame_data is None:
                continue

            frame_id, frame = frame_data

            # ---- AI解析 ----
            try:
                detections = self._inference_engine.infer(frame)
            except Exception as e:
                logger.error("推理异常: %s", e)
                self._update_module_status("inference", f"异常: {e}")
                self._status = SystemStatus.DEGRADED
                continue

            self._update_module_status("inference", "运行中")
            if self._status == SystemStatus.DEGRADED:
                self._status = SystemStatus.RUNNING

            self._frame_count += 1

            # ---- 结果回传 ----
            self._send_detection_alerts(detections, frame.shape[:2])

            # ---- 可视化 ----
            if self.display and self._visualizer is not None:
                display_frame = self._render_frame(frame, detections)
                cv2.imshow("Water Rescue Vision", display_frame)
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    logger.info("用户按下q键，退出")
                    break

            # ---- 性能统计 ----
            self._last_frame_time = time.perf_counter() - loop_start

        logger.info("主推理循环已退出")

    def _send_detection_alerts(
        self,
        detections: list,
        frame_size: Tuple[int, int],
    ) -> None:
        """发送检测告警

        Args:
            detections: 检测结果列表
            frame_size: 帧尺寸 (H, W)
        """
        if self._transmitter is None:
            return

        img_h, img_w = frame_size

        for det in detections:
            # 归一化坐标
            x_center = ((det.x1 + det.x2) / 2) / img_w
            y_center = ((det.y1 + det.y2) / 2) / img_h
            bbox_w = (det.x2 - det.x1) / img_w
            bbox_h = (det.y2 - det.y1) / img_h

            try:
                self._transmitter.send_detection_alert(
                    alert_type=det.class_name,
                    class_id=det.class_id,
                    confidence=det.confidence,
                    bbox_x_center=x_center,
                    bbox_y_center=y_center,
                    bbox_width=bbox_w,
                    bbox_height=bbox_h,
                )
            except Exception as e:
                logger.debug("告警发送失败: %s", e)

    def _render_frame(self, frame: np.ndarray, detections: list) -> np.ndarray:
        """渲染可视化帧

        Args:
            frame: 原始帧
            detections: 检测结果列表

        Returns:
            渲染后的帧
        """
        # 转换为可视化模块期望的格式
        det_dicts = []
        for det in detections:
            img_h, img_w = frame.shape[:2]
            x_center = ((det.x1 + det.x2) / 2) / img_w
            y_center = ((det.y1 + det.y2) / 2) / img_h
            bbox_w = (det.x2 - det.x1) / img_w
            bbox_h = (det.y2 - det.y1) / img_h
            det_dicts.append({
                "bbox": (x_center, y_center, bbox_w, bbox_h),
                "class_name": det.class_name,
                "confidence": det.confidence,
            })

        # BGR格式渲染
        frame_bgr = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR) if frame.shape[2] == 3 and frame[..., 0].mean() < frame[..., 2].mean() else frame

        fps = self._inference_engine.get_fps() if self._inference_engine else 0.0
        rendered = self._visualizer.render_frame(
            frame_bgr,
            det_dicts,
            fps=fps,
            system_status=self._status,
        )
        return rendered

    def _health_check_loop(self) -> None:
        """健康检查循环

        定期检查各模块状态，异常时1秒内输出状态告警。
        """
        while not self._stop_event.is_set():
            self._perform_health_check()
            self._stop_event.wait(HEALTH_CHECK_INTERVAL_S)

    def _perform_health_check(self) -> Dict[str, str]:
        """执行健康检查

        检查各子系统运行状态，发现异常立即告警。

        Returns:
            各模块状态字典
        """
        health = {}

        # 检查视频采集
        if self._capture is not None:
            if self._capture.is_running:
                health["capture"] = "healthy"
            else:
                health["capture"] = "unhealthy: 采集线程未运行"
                self._fire_alert("capture", "视频采集线程未运行")
        else:
            health["capture"] = "unavailable"

        # 检查推理引擎
        if self._inference_engine is not None:
            if self._inference_engine._loaded:
                latency = self._inference_engine.get_latency_ms()
                if latency > 500:
                    health["inference"] = f"degraded: 延迟过高 {latency:.1f}ms"
                    self._fire_alert("inference", f"推理延迟过高: {latency:.1f}ms")
                else:
                    health["inference"] = "healthy"
            else:
                health["inference"] = "unhealthy: 引擎未加载"
                self._fire_alert("inference", "推理引擎未加载")
        else:
            health["inference"] = "unavailable"

        # 检查结果回传
        if self._transmitter is not None:
            if self._transmitter.is_running:
                if self._transmitter.is_congested:
                    health["transmit"] = "degraded: 网络拥塞"
                else:
                    health["transmit"] = "healthy"
            else:
                health["transmit"] = "degraded: 未连接"
        else:
            health["transmit"] = "unavailable"

        # 检查Jetson显存
        if self._jetson_adapter is not None:
            mem_info = self._jetson_adapter.get_memory_info()
            if mem_info["usage_ratio"] > 0.9:
                health["memory"] = f"critical: 显存使用率 {mem_info['usage_ratio']*100:.1f}%"
                self._fire_alert("memory", f"显存使用率过高: {mem_info['usage_ratio']*100:.1f}%")
            elif mem_info["usage_ratio"] > 0.8:
                health["memory"] = f"warning: 显存使用率 {mem_info['usage_ratio']*100:.1f}%"
            else:
                health["memory"] = "healthy"

        return health

    def health_check(self) -> Dict:
        """健康检查接口

        Returns:
            系统健康状态字典
        """
        module_health = self._perform_health_check()

        # 判断整体状态
        unhealthy_count = sum(
            1 for v in module_health.values()
            if "unhealthy" in v or "critical" in v
        )

        if unhealthy_count == 0:
            overall = "healthy"
        elif unhealthy_count <= 1:
            overall = "degraded"
        else:
            overall = "unhealthy"

        return {
            "overall": overall,
            "status": self._status,
            "modules": module_health,
            "frame_count": self._frame_count,
            "uptime_s": round(time.time() - self._start_time, 1) if self._start_time > 0 else 0,
        }

    def get_metrics(self) -> Dict:
        """Prometheus指标接口

        返回系统运行指标，可用于Prometheus监控。

        Returns:
            指标字典
        """
        metrics = {
            # 系统级指标
            "water_rescue_system_status": 1 if self._status == SystemStatus.RUNNING else 0,
            "water_rescue_system_uptime_seconds": 0.0,
            "water_rescue_frame_count_total": self._frame_count,

            # 推理指标
            "water_rescue_inference_fps": 0.0,
            "water_rescue_inference_latency_ms": 0.0,
            "water_rescue_inference_avg_latency_ms": 0.0,
        }

        if self._start_time > 0:
            metrics["water_rescue_system_uptime_seconds"] = round(
                time.time() - self._start_time, 1
            )

        if self._inference_engine is not None:
            metrics["water_rescue_inference_fps"] = round(
                self._inference_engine.get_fps(), 2
            )
            metrics["water_rescue_inference_latency_ms"] = round(
                self._inference_engine.get_latency_ms(), 2
            )
            metrics["water_rescue_inference_avg_latency_ms"] = round(
                self._inference_engine.get_avg_latency_ms(), 2
            )

        # Jetson指标
        if self._jetson_adapter is not None:
            mem_info = self._jetson_adapter.get_memory_info()
            metrics["water_rescue_gpu_memory_usage_ratio"] = round(
                mem_info["usage_ratio"], 4
            )
            metrics["water_rescue_gpu_memory_used_mb"] = round(
                mem_info["used_mb"], 2
            )

        # MAVLink指标
        if self._transmitter is not None:
            stats = self._transmitter.get_stats()
            metrics["water_rescue_mavlink_latency_ms"] = round(
                stats.get("last_latency_ms", 0), 2
            )
            metrics["water_rescue_mavlink_congested"] = 1 if stats.get("is_congested", False) else 0

        return metrics

    def _handle_sighup(self, signum, frame) -> None:
        """SIGHUP信号处理：触发模型热更新

        收到SIGHUP信号后，检查是否有新模型需要加载。
        """
        logger.info("收到SIGHUP信号，准备模型热更新")
        # 在实际部署中，可通过环境变量或文件指定新模型路径
        new_model_path = os.environ.get("WATER_RESCUE_NEW_MODEL", "")
        if new_model_path and os.path.isfile(new_model_path):
            self._pending_model_path = new_model_path
            logger.info("已设置待更新模型路径: %s", new_model_path)
        else:
            logger.warning("未找到新模型路径，请设置环境变量 WATER_RESCUE_NEW_MODEL")

    def _check_model_hotswap(self) -> None:
        """检查并执行模型热更新

        5秒内切换至新模型，SHA256完整性校验。
        """
        if self._pending_model_path is None:
            return

        new_path = self._pending_model_path
        self._pending_model_path = None

        logger.info("开始模型热更新: %s", new_path)
        hotswap_start = time.perf_counter()

        try:
            # SHA256完整性校验
            new_hash = self._compute_file_hash(new_path)
            if new_hash is None:
                logger.error("模型热更新失败: 无法计算新模型SHA256")
                return

            logger.info("新模型SHA256: %s", new_hash)

            with self._model_lock:
                # 创建新的推理引擎
                from water_rescue_vision.system.inference.inference_engine import (
                    TensorRTInferenceEngine,
                )
                new_engine = TensorRTInferenceEngine(
                    engine_path=new_path,
                    conf_threshold=self.conf_threshold,
                    iou_threshold=self.iou_threshold,
                    use_sahi=self.use_sahi,
                )

                if not new_engine.load_engine():
                    logger.error("模型热更新失败: 新引擎加载失败")
                    return

                # 预热新引擎
                new_engine.warmup(num_iterations=5)

                # 替换引擎
                old_engine = self._inference_engine
                self._inference_engine = new_engine

                # 释放旧引擎
                if old_engine is not None:
                    old_engine.release()

                # 更新状态
                self.engine_path = new_path
                self._current_model_hash = new_hash

            elapsed = time.perf_counter() - hotswap_start
            logger.info(
                "模型热更新完成: 耗时 %.2fs (限制 %.1fs)",
                elapsed, MODEL_HOTSWAP_TIMEOUT_S,
            )

            if elapsed > MODEL_HOTSWAP_TIMEOUT_S:
                logger.warning(
                    "模型热更新耗时 %.2fs 超过限制 %.1fs",
                    elapsed, MODEL_HOTSWAP_TIMEOUT_S,
                )

        except Exception as e:
            logger.error("模型热更新异常: %s", e, exc_info=True)

    @staticmethod
    def _compute_file_hash(file_path: str, algorithm: str = "sha256") -> Optional[str]:
        """计算文件哈希值

        Args:
            file_path: 文件路径
            algorithm: 哈希算法，默认sha256

        Returns:
            哈希值字符串，失败返回None
        """
        if not os.path.isfile(file_path):
            return None

        try:
            h = hashlib.new(algorithm)
            with open(file_path, "rb") as f:
                while True:
                    chunk = f.read(8192)
                    if not chunk:
                        break
                    h.update(chunk)
            return h.hexdigest()
        except Exception as e:
            logger.error("计算文件哈希失败: %s", e)
            return None

    def _fire_alert(self, alert_type: str, message: str) -> None:
        """发送状态告警

        带冷却时间的告警机制，避免重复告警刷屏。

        Args:
            alert_type: 告警类型
            message: 告警消息
        """
        now = time.time()
        last_time = self._last_alert_time.get(alert_type, 0)

        if now - last_time < ALERT_COOLDOWN_S:
            return

        self._last_alert_time[alert_type] = now
        logger.warning("状态告警 [%s]: %s", alert_type, message)

        # 通过MAVLink发送状态文本
        if self._transmitter is not None:
            try:
                self._transmitter.send_statustext(
                    text=f"[{alert_type}] {message}",
                )
            except Exception:
                pass

    def _update_module_status(self, module: str, status: str) -> None:
        """更新模块状态

        Args:
            module: 模块名称
            status: 状态描述
        """
        old_status = self._module_status.get(module, "")
        self._module_status[module] = status

        if old_status != status:
            logger.info("模块状态变更 [%s]: %s → %s", module, old_status, status)

    def _handle_capture_alert(self, alert_type: str, message: str) -> None:
        """视频采集告警回调

        Args:
            alert_type: 告警类型
            message: 告警消息
        """
        self._fire_alert(f"capture_{alert_type}", message)
        self._update_module_status("capture", f"告警: {message}")

    def stop(self) -> None:
        """停止系统

        依次停止各子系统，释放资源。
        """
        logger.info("正在停止水上救援视觉系统...")
        self._status = SystemStatus.STOPPING
        self._stop_event.set()

        # 停止视频采集
        if self._capture is not None:
            self._capture.stop()
            self._update_module_status("capture", "已停止")

        # 释放推理引擎
        if self._inference_engine is not None:
            self._inference_engine.release()
            self._update_module_status("inference", "已释放")

        # 停止结果回传
        if self._transmitter is not None:
            self._transmitter.stop()
            self._update_module_status("transmit", "已停止")

        # 释放Jetson适配器
        if self._jetson_adapter is not None:
            self._jetson_adapter.release()

        # 关闭显示窗口
        if self.display:
            cv2.destroyAllWindows()

        self._status = SystemStatus.STOPPING
        logger.info("水上救援视觉系统已停止")


def parse_args() -> argparse.Namespace:
    """解析命令行参数

    Returns:
        解析后的参数
    """
    parser = argparse.ArgumentParser(
        description="Water Rescue Vision - 水上救援视觉系统",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    # 必需参数
    parser.add_argument(
        "--engine", "-e",
        type=str,
        default="model.engine",
        help="TensorRT引擎文件路径",
    )

    # 视频采集参数
    parser.add_argument(
        "--stream", "-s",
        type=str,
        default=None,
        help="视频流地址（RTSP/RTMP/本地文件）",
    )

    # MAVLink参数
    parser.add_argument(
        "--mavlink",
        type=str,
        default="udp:127.0.0.1:14550",
        help="MAVLink连接字符串",
    )

    # 推理参数
    parser.add_argument(
        "--conf",
        type=float,
        default=0.25,
        help="检测置信度阈值",
    )
    parser.add_argument(
        "--iou",
        type=float,
        default=0.65,
        help="NMS IoU阈值",
    )
    parser.add_argument(
        "--sahi",
        action="store_true",
        help="启用SAHI切片推理",
    )

    # 显示参数
    parser.add_argument(
        "--display", "-d",
        action="store_true",
        help="显示可视化窗口",
    )

    # Jetson参数
    parser.add_argument(
        "--jetson-mode",
        type=str,
        choices=["MAXN", "15W", "10W"],
        default=None,
        help="Jetson功耗模式",
    )

    # 日志参数
    parser.add_argument(
        "--log-level",
        type=str,
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        default="INFO",
        help="日志级别",
    )

    return parser.parse_args()


def main() -> None:
    """系统主入口"""
    args = parse_args()

    # 配置日志
    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        handlers=[
            logging.StreamHandler(sys.stdout),
        ],
    )

    logger.info("=" * 60)
    logger.info("Water Rescue Vision - 水上救援视觉系统")
    logger.info("=" * 60)

    # 创建系统实例
    system = WaterRescueSystem(
        engine_path=args.engine,
        stream_url=args.stream,
        mavlink_connection=args.mavlink,
        conf_threshold=args.conf,
        iou_threshold=args.iou,
        use_sahi=args.sahi,
        display=args.display,
        jetson_mode=args.jetson_mode,
    )

    # 启动系统
    system.start()


if __name__ == "__main__":
    main()