"""
视频采集模块 - RTSP/RTMP流接入与帧缓冲管理。

实现异步生产-消费模式的视频流采集，支持：
- RTSP/RTMP流接入（FFmpeg解码器 + OpenCV VideoCapture）
- 帧缓冲队列（最新帧策略，丢弃旧帧）
- 断线自动重连（5秒超时检测，最多3次重试）
- 帧预处理（BGR→RGB转换，分辨率检查）
- 图像解码失败跳帧与警告日志
"""

import logging
import os
import threading
import time
from queue import Queue, Full, Empty
from typing import Optional, Tuple

import cv2
import numpy as np

logger = logging.getLogger(__name__)

# 默认视频流地址占位符
DEFAULT_RTSP_URL = "YOUR_RTSP_URL_HERE"


class VideoCapture:
    """视频采集类，支持RTSP/RTMP流接入与异步帧缓冲。

    使用异步生产-消费模式：
    - 生产者线程：持续从视频流读取帧，写入缓冲队列
    - 消费者接口：get_frame() 获取最新帧

    当队列已满时，采用最新帧策略（丢弃旧帧），确保消费者始终获取
    最新的视频帧，避免延迟累积。

    Attributes:
        stream_url: 视频流地址（RTSP/RTMP/本地文件）
        buffer_size: 帧缓冲队列大小
        reconnect_timeout: 断线重连超时时间（秒）
        max_reconnect_attempts: 最大重连次数
        min_resolution: 最低分辨率要求 (width, height)
        is_running: 采集线程是否运行中
    """

    def __init__(
        self,
        stream_url: Optional[str] = None,
        buffer_size: int = 30,
        reconnect_timeout: float = 5.0,
        max_reconnect_attempts: int = 3,
        min_resolution: Tuple[int, int] = (1920, 1080),
        use_ffmpeg: bool = True,
    ) -> None:
        """初始化视频采集器。

        Args:
            stream_url: 视频流地址，为None时从环境变量 VIDEO_STREAM_URL 读取
            buffer_size: 帧缓冲队列最大容量
            reconnect_timeout: 断线重连超时时间（秒）
            max_reconnect_attempts: 最大重连尝试次数
            min_resolution: 最低分辨率要求 (width, height)
            use_ffmpeg: 是否使用FFmpeg解码器后端
        """
        # 视频流地址：优先参数 > 环境变量 > 默认占位符
        self.stream_url: str = (
            stream_url
            or os.environ.get("VIDEO_STREAM_URL")
            or DEFAULT_RTSP_URL
        )
        self.buffer_size: int = buffer_size
        self.reconnect_timeout: float = reconnect_timeout
        self.max_reconnect_attempts: int = max_reconnect_attempts
        self.min_resolution: Tuple[int, int] = min_resolution
        self.use_ffmpeg: bool = use_ffmpeg

        # 帧缓冲队列
        self._frame_queue: Queue = Queue(maxsize=buffer_size)
        # 控制标志
        self._is_running: bool = False
        self._stop_event: threading.Event = threading.Event()
        # 采集线程
        self._capture_thread: Optional[threading.Thread] = None
        # 当前帧ID（递增计数器）
        self._frame_id: int = 0
        # 帧率统计
        self._fps: float = 0.0
        self._last_fps_time: float = 0.0
        self._fps_frame_count: int = 0

        # 断线告警回调（可由外部设置）
        self._alert_callback: Optional[callable] = None

    @property
    def is_running(self) -> bool:
        """采集线程是否运行中。"""
        return self._is_running

    @property
    def fps(self) -> float:
        """当前采集帧率。"""
        return self._fps

    def set_alert_callback(self, callback: callable) -> None:
        """设置断线告警回调函数。

        Args:
            callback: 告警回调函数，签名为 callback(alert_type: str, message: str)
        """
        self._alert_callback = callback

    def _send_alert(self, alert_type: str, message: str) -> None:
        """发送告警通知。

        Args:
            alert_type: 告警类型
            message: 告警消息
        """
        logger.warning("告警 [%s]: %s", alert_type, message)
        if self._alert_callback is not None:
            try:
                self._alert_callback(alert_type, message)
            except Exception as e:
                logger.error("告警回调执行失败: %s", e)

    def _create_capture(self) -> Optional[cv2.VideoCapture]:
        """创建视频捕获对象。

        使用FFmpeg后端（若启用）或默认后端打开视频流。

        Returns:
            成功返回 VideoCapture 对象，失败返回 None
        """
        if self.use_ffmpeg:
            # 使用FFmpeg解码器后端
            cap = cv2.VideoCapture(self.stream_url, cv2.CAP_FFMPEG)
        else:
            cap = cv2.VideoCapture(self.stream_url)

        if not cap.isOpened():
            logger.error("无法打开视频流: %s", self.stream_url)
            return None

        # 设置缓冲区大小为1，减少延迟
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

        return cap

    def _check_resolution(self, frame: np.ndarray) -> bool:
        """检查帧分辨率是否满足最低要求。

        Args:
            frame: 输入帧（BGR格式）

        Returns:
            分辨率满足要求返回 True，否则返回 False
        """
        height, width = frame.shape[:2]
        min_w, min_h = self.min_resolution
        if width < min_w or height < min_h:
            logger.warning(
                "帧分辨率 %dx%d 低于最低要求 %dx%d",
                width, height, min_w, min_h,
            )
            return False
        return True

    def _preprocess_frame(self, frame: np.ndarray) -> np.ndarray:
        """帧预处理：BGR→RGB转换。

        Args:
            frame: BGR格式的帧

        Returns:
            RGB格式的帧
        """
        return cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    def _update_fps(self) -> None:
        """更新帧率统计。"""
        current_time = time.time()
        self._fps_frame_count += 1
        elapsed = current_time - self._last_fps_time
        if elapsed >= 1.0:
            self._fps = self._fps_frame_count / elapsed
            self._fps_frame_count = 0
            self._last_fps_time = current_time

    def _capture_loop(self) -> None:
        """采集线程主循环。

        持续从视频流读取帧，写入缓冲队列。
        当队列已满时，丢弃旧帧（最新帧策略）。
        支持断线自动重连。
        """
        cap: Optional[cv2.VideoCapture] = None
        reconnect_count: int = 0

        while not self._stop_event.is_set():
            # 创建或重连视频捕获
            if cap is None or not cap.isOpened():
                if reconnect_count >= self.max_reconnect_attempts:
                    self._send_alert(
                        "视频流断开",
                        f"已达到最大重连次数({self.max_reconnect_attempts})，"
                        f"视频流地址: {self.stream_url}",
                    )
                    break

                if reconnect_count > 0:
                    logger.info(
                        "尝试第 %d/%d 次重连...",
                        reconnect_count, self.max_reconnect_attempts,
                    )
                    time.sleep(self.reconnect_timeout)

                cap = self._create_capture()
                if cap is None:
                    reconnect_count += 1
                    continue
                else:
                    reconnect_count = 0
                    logger.info("视频流连接成功: %s", self.stream_url)

            # 读取帧
            ret, frame = cap.read()
            if not ret or frame is None:
                logger.warning("帧读取失败，可能发生断线")
                # 释放当前捕获对象，触发重连
                if cap is not None:
                    cap.release()
                    cap = None
                reconnect_count += 1
                continue

            # 检查帧是否有效
            if frame.size == 0:
                logger.warning("图像解码失败，跳过当前帧")
                continue

            # 分辨率检查（仅记录警告，不丢弃帧）
            self._check_resolution(frame)

            # 帧预处理：BGR→RGB
            try:
                rgb_frame = self._preprocess_frame(frame)
            except Exception as e:
                logger.warning("帧预处理失败，跳过当前帧: %s", e)
                continue

            # 写入缓冲队列（最新帧策略）
            self._frame_id += 1
            try:
                self._frame_queue.put_nowait((self._frame_id, rgb_frame))
            except Full:
                # 队列已满，丢弃最旧帧
                try:
                    self._frame_queue.get_nowait()
                except Empty:
                    pass
                try:
                    self._frame_queue.put_nowait((self._frame_id, rgb_frame))
                except Full:
                    pass

            # 更新帧率
            self._update_fps()

        # 清理
        if cap is not None:
            cap.release()
        self._is_running = False
        logger.info("视频采集线程已停止")

    def start(self) -> bool:
        """启动视频采集。

        创建并启动采集线程，开始异步读取视频帧。

        Returns:
            启动成功返回 True，已运行或启动失败返回 False
        """
        if self._is_running:
            logger.warning("视频采集已在运行中")
            return False

        self._stop_event.clear()
        self._is_running = True
        self._last_fps_time = time.time()
        self._fps_frame_count = 0

        self._capture_thread = threading.Thread(
            target=self._capture_loop,
            name="VideoCaptureThread",
            daemon=True,
        )
        self._capture_thread.start()
        logger.info("视频采集已启动，流地址: %s", self.stream_url)
        return True

    def stop(self) -> None:
        """停止视频采集。

        设置停止标志并等待采集线程结束。
        """
        self._stop_event.set()
        if self._capture_thread is not None and self._capture_thread.is_alive():
            self._capture_thread.join(timeout=5.0)
        self._is_running = False
        logger.info("视频采集已停止")

    def get_frame(self, timeout: float = 1.0) -> Optional[Tuple[int, np.ndarray]]:
        """从缓冲队列获取最新帧。

        Args:
            timeout: 等待超时时间（秒）

        Returns:
            成功返回 (frame_id, rgb_frame) 元组，
            队列为空或超时返回 None
        """
        try:
            return self._frame_queue.get(timeout=timeout)
        except Empty:
            return None

    def get_latest_frame(self, timeout: float = 1.0) -> Optional[Tuple[int, np.ndarray]]:
        """获取队列中最新的帧，丢弃中间的旧帧。

        适用于对实时性要求高的场景，确保获取的是最新帧。

        Args:
            timeout: 等待超时时间（秒）

        Returns:
            成功返回 (frame_id, rgb_frame) 元组，
            队列为空或超时返回 None
        """
        latest: Optional[Tuple[int, np.ndarray]] = None
        # 先尝试获取一帧（带超时）
        try:
            latest = self._frame_queue.get(timeout=timeout)
        except Empty:
            return None

        # 排空队列中剩余的旧帧，只保留最新
        while not self._frame_queue.empty():
            try:
                latest = self._frame_queue.get_nowait()
            except Empty:
                break

        return latest

    def get_queue_size(self) -> int:
        """获取当前缓冲队列中的帧数。

        Returns:
            队列中待消费的帧数
        """
        return self._frame_queue.qsize()

    def __enter__(self) -> "VideoCapture":
        """上下文管理器入口。"""
        self.start()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        """上下文管理器出口。"""
        self.stop()