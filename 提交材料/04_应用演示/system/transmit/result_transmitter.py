"""
结果回传模块 - MAVLink消息发送与拥塞控制。

实现检测结果的MAVLink回传，包括：
- MAVLink消息发送（HEARTBEAT、GLOBAL_POSITION_INT、STATUSTEXT、自定义检测告警）
- 传输协议：UDP（默认）+ TCP（可靠传输）
- 拥塞控制：延迟>500ms时降级为仅回传person告警
- 落水人员检测→200ms内发送告警
- MAVLink协议错误时记录错误并重发
"""

import logging
import socket
import threading
import time
from queue import Queue, Empty
from typing import Optional, List

from .mavlink_messages import (
    MavlinkHeartbeat,
    MavlinkGlobalPosition,
    MavlinkStatusText,
    DetectionAlertMessage,
    MavlinkSeverity,
    MavlinkProtocol,
    build_heartbeat_packet,
    build_statustext_packet,
    build_detection_alert_packet,
)

logger = logging.getLogger(__name__)

# 默认MAVLink连接配置
DEFAULT_MAVLINK_CONNECTION = "udp:127.0.0.1:14550"
DEFAULT_SYSTEM_ID = 255
DEFAULT_COMPONENT_ID = 1
DEFAULT_TARGET_SYSTEM = 1
DEFAULT_TARGET_COMPONENT = 1

# 拥塞控制参数
CONGESTION_LATENCY_THRESHOLD_MS = 500.0  # 延迟阈值（毫秒）
MAX_RESEND_ATTEMPTS = 3  # 最大重发次数
PERSON_ALERT_TIMEOUT_MS = 200.0  # 落水人员告警超时（毫秒）

# 心跳间隔
HEARTBEAT_INTERVAL_S = 1.0


class ResultTransmitter:
    """检测结果回传类，基于MAVLink协议。

    支持UDP/TCP传输协议，具备拥塞控制能力。
    当网络延迟超过500ms时，自动降级为仅回传person告警，
    确保关键告警的及时送达。

    Attributes:
        connection_str: MAVLink连接字符串
        protocol: 传输协议（UDP/TCP）
        system_id: 本系统ID
        component_id: 本组件ID
        target_system: 目标系统ID
        target_component: 目标组件ID
        is_running: 发送线程是否运行中
    """

    def __init__(
        self,
        connection_str: str = DEFAULT_MAVLINK_CONNECTION,
        protocol: MavlinkProtocol = MavlinkProtocol.UDP,
        system_id: int = DEFAULT_SYSTEM_ID,
        component_id: int = DEFAULT_COMPONENT_ID,
        target_system: int = DEFAULT_TARGET_SYSTEM,
        target_component: int = DEFAULT_TARGET_COMPONENT,
        alert_conf_threshold: float = 0.6,
    ) -> None:
        """初始化结果回传器。

        Args:
            connection_str: MAVLink连接字符串，格式为 "udp:host:port" 或 "tcp:host:port"
            protocol: 传输协议
            system_id: 本系统ID
            component_id: 本组件ID
            target_system: 目标系统ID
            target_component: 目标组件ID
            alert_conf_threshold: 告警置信度阈值
        """
        self.connection_str: str = connection_str
        self.protocol: MavlinkProtocol = protocol
        self.system_id: int = system_id
        self.component_id: int = component_id
        self.target_system: int = target_system
        self.target_component: int = target_component
        self.alert_conf_threshold: float = alert_conf_threshold

        # 解析连接字符串
        self._host: str = "127.0.0.1"
        self._port: int = 14550
        self._parse_connection(connection_str)

        # 发送队列
        self._send_queue: Queue = Queue(maxsize=100)
        # 控制标志
        self._is_running: bool = False
        self._stop_event: threading.Event = threading.Event()
        # 发送线程
        self._send_thread: Optional[threading.Thread] = None
        self._heartbeat_thread: Optional[threading.Thread] = None
        # Socket
        self._socket: Optional[socket.socket] = None
        # 拥塞控制状态
        self._congested: bool = False
        self._last_latency_ms: float = 0.0
        # 延迟测量
        self._last_send_time: float = 0.0
        self._last_ack_time: float = 0.0
        # 线程锁
        self._lock: threading.Lock = threading.Lock()

    def _parse_connection(self, connection_str: str) -> None:
        """解析MAVLink连接字符串。

        支持格式：
        - "udp:host:port"
        - "tcp:host:port"

        Args:
            connection_str: 连接字符串
        """
        try:
            parts = connection_str.split(":")
            if len(parts) >= 3:
                self._host = parts[1]
                self._port = int(parts[2])
                if parts[0].lower() == "tcp":
                    self.protocol = MavlinkProtocol.TCP
                else:
                    self.protocol = MavlinkProtocol.UDP
            else:
                logger.warning(
                    "连接字符串格式不正确: %s，使用默认值",
                    connection_str,
                )
        except (ValueError, IndexError) as e:
            logger.error("解析连接字符串失败: %s，使用默认值", e)

    @property
    def is_running(self) -> bool:
        """发送线程是否运行中。"""
        return self._is_running

    @property
    def is_congested(self) -> bool:
        """当前是否处于拥塞状态。"""
        return self._congested

    @property
    def last_latency_ms(self) -> float:
        """最近一次发送延迟（毫秒）。"""
        return self._last_latency_ms

    def _create_socket(self) -> bool:
        """创建Socket连接。

        Returns:
            创建成功返回 True，失败返回 False
        """
        try:
            if self.protocol == MavlinkProtocol.UDP:
                self._socket = socket.socket(
                    socket.AF_INET, socket.SOCK_DGRAM,
                )
                self._socket.settimeout(2.0)
                logger.info(
                    "UDP Socket已创建，目标: %s:%d",
                    self._host, self._port,
                )
            else:
                self._socket = socket.socket(
                    socket.AF_INET, socket.SOCK_STREAM,
                )
                self._socket.settimeout(5.0)
                self._socket.connect((self._host, self._port))
                logger.info(
                    "TCP连接已建立，目标: %s:%d",
                    self._host, self._port,
                )
            return True
        except socket.error as e:
            logger.error("创建Socket失败: %s", e)
            self._socket = None
            return False

    def _close_socket(self) -> None:
        """关闭Socket连接。"""
        if self._socket is not None:
            try:
                self._socket.close()
            except Exception as e:
                logger.error("关闭Socket失败: %s", e)
            self._socket = None

    def _send_raw(self, data: bytes) -> bool:
        """发送原始字节数据。

        Args:
            data: 待发送的字节数据

        Returns:
            发送成功返回 True，失败返回 False
        """
        if self._socket is None:
            logger.error("Socket未初始化，无法发送数据")
            return False

        try:
            start_time = time.time()
            if self.protocol == MavlinkProtocol.UDP:
                self._socket.sendto(data, (self._host, self._port))
            else:
                self._socket.sendall(data)

            # 更新延迟测量
            elapsed_ms = (time.time() - start_time) * 1000.0
            self._last_latency_ms = elapsed_ms
            self._update_congestion_state()

            return True
        except socket.timeout:
            logger.warning("发送超时")
            self._last_latency_ms = 2000.0  # 标记为高延迟
            self._update_congestion_state()
            return False
        except socket.error as e:
            logger.error("发送失败: %s", e)
            return False

    def _send_with_retry(self, data: bytes, max_retries: int = MAX_RESEND_ATTEMPTS) -> bool:
        """带重试的发送。

        MAVLink协议错误时记录错误并重发。

        Args:
            data: 待发送的字节数据
            max_retries: 最大重试次数

        Returns:
            发送成功返回 True，所有重试均失败返回 False
        """
        for attempt in range(max_retries):
            if self._send_raw(data):
                return True
            logger.warning(
                "发送失败，尝试重发 (%d/%d)",
                attempt + 1, max_retries,
            )
            time.sleep(0.05 * (attempt + 1))  # 递增等待
        logger.error("重发%d次后仍然失败", max_retries)
        return False

    def _update_congestion_state(self) -> None:
        """更新拥塞控制状态。

        当延迟超过500ms时，标记为拥塞状态，
        降级为仅回传person告警。
        """
        with self._lock:
            was_congested = self._congested
            self._congested = self._last_latency_ms > CONGESTION_LATENCY_THRESHOLD_MS

            if self._congested and not was_congested:
                logger.warning(
                    "网络拥塞检测：延迟 %.1fms > %.1fms，"
                    "降级为仅回传person告警",
                    self._last_latency_ms,
                    CONGESTION_LATENCY_THRESHOLD_MS,
                )
            elif not self._congested and was_congested:
                logger.info(
                    "网络恢复：延迟 %.1fms，恢复全量回传",
                    self._last_latency_ms,
                )

    def _should_send_alert(self, alert_type: str) -> bool:
        """判断是否应发送该告警。

        拥塞状态下仅发送person告警。

        Args:
            alert_type: 告警类型

        Returns:
            应发送返回 True，否则返回 False
        """
        if self._congested and alert_type != "person":
            return False
        return True

    def _send_loop(self) -> None:
        """发送线程主循环。

        从发送队列中取出消息并发送。
        """
        while not self._stop_event.is_set():
            try:
                data = self._send_queue.get(timeout=0.5)
            except Empty:
                continue

            if data is None:
                continue

            self._send_with_retry(data)

        logger.info("发送线程已停止")

    def _heartbeat_loop(self) -> None:
        """心跳线程主循环。

        每秒发送一次HEARTBEAT消息，维持通信链路。
        """
        while not self._stop_event.is_set():
            try:
                packet = build_heartbeat_packet(
                    system_id=self.system_id,
                    component_id=self.component_id,
                )
                self._send_with_retry(packet)
            except Exception as e:
                logger.error("发送心跳失败: %s", e)

            self._stop_event.wait(HEARTBEAT_INTERVAL_S)

        logger.info("心跳线程已停止")

    def start(self) -> bool:
        """启动结果回传器。

        创建Socket连接，启动发送线程和心跳线程。

        Returns:
            启动成功返回 True，失败返回 False
        """
        if self._is_running:
            logger.warning("结果回传器已在运行中")
            return False

        if not self._create_socket():
            logger.error("Socket创建失败，无法启动回传器")
            return False

        self._stop_event.clear()
        self._is_running = True

        # 启动发送线程
        self._send_thread = threading.Thread(
            target=self._send_loop,
            name="MavlinkSendThread",
            daemon=True,
        )
        self._send_thread.start()

        # 启动心跳线程
        self._heartbeat_thread = threading.Thread(
            target=self._heartbeat_loop,
            name="MavlinkHeartbeatThread",
            daemon=True,
        )
        self._heartbeat_thread.start()

        logger.info("结果回传器已启动，连接: %s", self.connection_str)
        return True

    def stop(self) -> None:
        """停止结果回传器。

        停止发送线程和心跳线程，关闭Socket连接。
        """
        self._stop_event.set()

        if self._send_thread is not None and self._send_thread.is_alive():
            self._send_thread.join(timeout=3.0)

        if self._heartbeat_thread is not None and self._heartbeat_thread.is_alive():
            self._heartbeat_thread.join(timeout=3.0)

        self._close_socket()
        self._is_running = False
        logger.info("结果回传器已停止")

    def send_detection_alert(
        self,
        alert_type: str,
        class_id: int,
        confidence: float,
        bbox_x_center: float,
        bbox_y_center: float,
        bbox_width: float,
        bbox_height: float,
        priority: int = 0,
    ) -> bool:
        """发送检测告警。

        落水人员检测时，确保200ms内发送告警。

        Args:
            alert_type: 告警类型（person/boat/buoy）
            class_id: 目标类别ID
            confidence: 检测置信度
            bbox_x_center: 边界框中心X
            bbox_y_center: 边界框中心Y
            bbox_width: 边界框宽度
            bbox_height: 边界框高度
            priority: 优先级（0=自动计算）

        Returns:
            成功入队返回 True，拥塞丢弃或入队失败返回 False
        """
        # 置信度检查
        if confidence < self.alert_conf_threshold:
            return False

        # 拥塞控制：仅发送person告警
        if not self._should_send_alert(alert_type):
            logger.debug(
                "拥塞状态，跳过非person告警: %s", alert_type,
            )
            return False

        # 构建检测告警消息
        packet = build_detection_alert_packet(
            alert_type=alert_type,
            class_id=class_id,
            confidence=confidence,
            bbox_x_center=bbox_x_center,
            bbox_y_center=bbox_y_center,
            bbox_width=bbox_width,
            bbox_height=bbox_height,
            priority=priority,
            system_id=self.system_id,
            component_id=self.component_id,
        )

        # person告警：高优先级，确保200ms内发送
        if alert_type == "person":
            # 直接发送，不经过队列
            start_time = time.time()
            success = self._send_with_retry(packet)
            elapsed_ms = (time.time() - start_time) * 1000.0
            if elapsed_ms > PERSON_ALERT_TIMEOUT_MS:
                logger.warning(
                    "落水人员告警发送耗时 %.1fms，超过 %dms 阈值",
                    elapsed_ms, PERSON_ALERT_TIMEOUT_MS,
                )
            return success
        else:
            # 非person告警：入队发送
            try:
                self._send_queue.put_nowait(packet)
                return True
            except Exception as e:
                logger.error("告警入队失败: %s", e)
                return False

    def send_statustext(
        self,
        text: str,
        severity: int = MavlinkSeverity.ALERT,
    ) -> bool:
        """发送状态文本消息。

        Args:
            text: 告警文本
            severity: 严重级别

        Returns:
            成功入队返回 True，失败返回 False
        """
        packet = build_statustext_packet(
            text=text,
            severity=severity,
            system_id=self.system_id,
            component_id=self.component_id,
        )
        try:
            self._send_queue.put_nowait(packet)
            return True
        except Exception as e:
            logger.error("状态文本入队失败: %s", e)
            return False

    def send_global_position(
        self,
        lat: float,
        lon: float,
        alt: float,
        relative_alt: float = 0.0,
        vx: float = 0.0,
        vy: float = 0.0,
        vz: float = 0.0,
        hdg: float = 0.0,
    ) -> bool:
        """发送全局位置信息。

        Args:
            lat: 纬度（度）
            lon: 经度（度）
            alt: 海拔高度（米）
            relative_alt: 相对高度（米）
            vx: X轴速度（m/s）
            vy: Y轴速度（m/s）
            vz: Z轴速度（m/s）
            hdg: 航向（度）

        Returns:
            成功入队返回 True，失败返回 False
        """
        msg = MavlinkGlobalPosition(
            system_id=self.system_id,
            component_id=self.component_id,
            target_system=self.target_system,
            target_component=self.target_component,
            lat=int(lat * 1e7),
            lon=int(lon * 1e7),
            alt=int(alt * 1000),  # 米→毫米
            relative_alt=int(relative_alt * 1000),
            vx=int(vx * 100),  # m/s→cm/s
            vy=int(vy * 100),
            vz=int(vz * 100),
            hdg=int(hdg * 100) if hdg > 0 else 0xFFFF,  # 度→厘度
        )
        packet = msg.serialize()
        try:
            self._send_queue.put_nowait(packet)
            return True
        except Exception as e:
            logger.error("位置信息入队失败: %s", e)
            return False

    def get_stats(self) -> dict:
        """获取回传器统计信息。

        Returns:
            包含统计信息的字典
        """
        return {
            "is_running": self._is_running,
            "is_congested": self._congested,
            "last_latency_ms": self._last_latency_ms,
            "queue_size": self._send_queue.qsize(),
            "protocol": self.protocol.name,
            "connection": self.connection_str,
        }

    def __enter__(self) -> "ResultTransmitter":
        """上下文管理器入口。"""
        self.start()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        """上下文管理器出口。"""
        self.stop()