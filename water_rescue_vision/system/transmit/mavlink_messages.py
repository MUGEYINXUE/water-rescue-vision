"""
MAVLink消息格式定义与封装模块。

定义MAVLink自定义消息格式，包括：
- 标准MAVLink消息封装（HEARTBEAT、GLOBAL_POSITION_INT、STATUSTEXT）
- 自定义检测告警消息（msgid=50001）
- 消息序列化与反序列化
"""

import logging
import struct
import time
from dataclasses import dataclass, field
from enum import IntEnum
from typing import Optional

logger = logging.getLogger(__name__)

# MAVLink 常量定义
MAVLINK_STX = 0xFD  # MAVLink 2.0 起始标志
MAVLINK_HEADER_LEN = 11
MAVLINK_CHECKSUM_LEN = 2
MAVLINK_MAX_PAYLOAD_LEN = 255

# 自定义消息ID
CUSTOM_DETECTION_ALERT_MSGID = 50001


class MavlinkProtocol(IntEnum):
    """MAVLink传输协议枚举。"""
    UDP = 0
    TCP = 1


class MavlinkSeverity(IntEnum):
    """MAVLink STATUSTEXT 严重级别。"""
    EMERGENCY = 0
    ALERT = 1
    CRITICAL = 2
    ERROR = 3
    WARNING = 4
    NOTICE = 5
    INFO = 6
    DEBUG = 7


class MavlinkMode(IntEnum):
    """MAVLink 系统模式。"""
    PREFLIGHT = 0
    STABILIZE_DISARMED = 80
    STABILIZE_ARMED = 208
    MANUAL_DISARMED = 64
    MANUAL_ARMED = 192


class MavlinkState(IntEnum):
    """MAVLink 系统状态。"""
    UNINIT = 0
    BOOT = 1
    CALIBRATING = 2
    STANDBY = 3
    ACTIVE = 4
    CRITICAL = 5


@dataclass
class MavlinkHeartbeat:
    """MAVLink HEARTBEAT 消息封装。

    用于维持通信链路活跃状态。

    Attributes:
        system_id: 系统ID
        component_id: 组件ID
        target_system: 目标系统ID
        target_component: 目标组件ID
        type: 飞行器类型（如 GCS=6）
        autopilot: 自动驾驶仪类型（如 INVALID=8）
        base_mode: 基本模式
        custom_mode: 自定义模式
        system_status: 系统状态
    """
    system_id: int = 255
    component_id: int = 1
    target_system: int = 1
    target_component: int = 1
    type: int = 6  # GCS
    autopilot: int = 8  # INVALID
    base_mode: int = MavlinkMode.MANUAL_DISARMED
    custom_mode: int = 0
    system_status: int = MavlinkState.ACTIVE

    def serialize(self) -> bytes:
        """序列化HEARTBEAT消息为字节流。

        Returns:
            序列化后的字节流
        """
        # HEARTBEAT消息格式: custom_mode(4B) + type(1B) + autopilot(1B)
        # + base_mode(1B) + system_status(1B) + mavlink_version(2B)
        payload = struct.pack(
            "<IBBBHB",
            self.custom_mode,
            self.type,
            self.autopilot,
            self.base_mode,
            self.system_status,
            3,  # MAVLink版本
        )
        return self._build_packet(msgid=0, payload=payload)

    def _build_packet(self, msgid: int, payload: bytes) -> bytes:
        """构建MAVLink 2.0数据包。

        Args:
            msgid: 消息ID
            payload: 消息负载

        Returns:
            完整的MAVLink数据包
        """
        seq = 0  # 简化处理，实际应由发送器维护
        payload_len = len(payload)
        # MAVLink 2.0 header: STX + payload_len + incompat_flags
        # + compat_flags + seq + sysid + compid + msgid(3B)
        header = struct.pack(
            "<BBBBBBBI",
            MAVLINK_STX,
            payload_len,
            0,  # incompat_flags
            0,  # compat_flags
            seq,
            self.system_id,
            self.component_id,
            msgid & 0xFFFFFF,
        )
        # 简化的校验和（实际MAVLink使用CRC16）
        checksum = self._calculate_checksum(msgid, payload)
        return header + payload + struct.pack("<H", checksum)

    @staticmethod
    def _calculate_checksum(msgid: int, payload: bytes) -> int:
        """计算简化的CRC校验和。

        注意：实际MAVLink使用CRC16-CCITT，此处简化实现。

        Args:
            msgid: 消息ID
            payload: 消息负载

        Returns:
            16位校验和
        """
        crc = 0xFFFF
        data = struct.pack("<I", msgid) + payload
        for byte in data:
            crc ^= byte
            for _ in range(8):
                if crc & 0x0001:
                    crc = (crc >> 1) ^ 0xA001
                else:
                    crc >>= 1
        return crc


@dataclass
class MavlinkGlobalPosition:
    """MAVLink GLOBAL_POSITION_INT 消息封装。

    用于发送目标坐标信息。

    Attributes:
        system_id: 系统ID
        component_id: 组件ID
        target_system: 目标系统ID
        target_component: 目标组件ID
        lat: 纬度（度×1e7）
        lon: 经度（度×1e7）
        alt: 海拔高度（mm）
        relative_alt: 相对高度（mm）
        vx: X轴速度（cm/s）
        vy: Y轴速度（cm/s）
        vz: Z轴速度（cm/s）
        hdg: 航向（cdeg，0~36000）
    """
    system_id: int = 255
    component_id: int = 1
    target_system: int = 1
    target_component: int = 1
    lat: int = 0
    lon: int = 0
    alt: int = 0
    relative_alt: int = 0
    vx: int = 0
    vy: int = 0
    vz: int = 0
    hdg: int = 0xFFFF

    def serialize(self) -> bytes:
        """序列化GLOBAL_POSITION_INT消息为字节流。

        Returns:
            序列化后的字节流
        """
        # GLOBAL_POSITION_INT: time_boot_ms(4B) + lat(4B) + lon(4B)
        # + alt(4B) + relative_alt(4B) + vx(2B) + vy(2B) + vz(2B) + hdg(2B)
        payload = struct.pack(
            "<IiiiihhhH",
            int(time.time() * 1000) & 0xFFFFFFFF,  # time_boot_ms (uint32 wrap)
            self.lat,
            self.lon,
            self.alt,
            self.relative_alt,
            self.vx,
            self.vy,
            self.vz,
            self.hdg,
        )
        heartbeat = MavlinkHeartbeat(
            system_id=self.system_id,
            component_id=self.component_id,
        )
        return heartbeat._build_packet(msgid=33, payload=payload)


@dataclass
class MavlinkStatusText:
    """MAVLink STATUSTEXT 消息封装。

    用于发送告警文本信息。

    Attributes:
        system_id: 系统ID
        component_id: 组件ID
        target_system: 目标系统ID
        target_component: 目标组件ID
        severity: 严重级别
        text: 告警文本（最长50字节）
    """
    system_id: int = 255
    component_id: int = 1
    target_system: int = 1
    target_component: int = 1
    severity: int = MavlinkSeverity.ALERT
    text: str = ""

    def serialize(self) -> bytes:
        """序列化STATUSTEXT消息为字节流。

        Returns:
            序列化后的字节流
        """
        # STATUSTEXT: severity(1B) + text(50B) + id(2B) + chunk_seq(1B)
        text_bytes = self.text.encode("utf-8")[:50].ljust(50, b"\x00")
        payload = struct.pack(
            "<B50sHB",
            self.severity,
            text_bytes,
            0,  # id
            0,  # chunk_seq
        )
        heartbeat = MavlinkHeartbeat(
            system_id=self.system_id,
            component_id=self.component_id,
        )
        return heartbeat._build_packet(msgid=253, payload=payload)


@dataclass
class DetectionAlertMessage:
    """自定义检测告警消息（msgid=50001）。

    用于发送水域救援检测告警，包含目标类别、置信度、
    边界框坐标等信息。

    Attributes:
        system_id: 系统ID
        component_id: 组件ID
        target_system: 目标系统ID
        target_component: 目标组件ID
        alert_type: 告警类型（person/boat/buoy）
        class_id: 目标类别ID（0=person, 1=boat, 2=buoy）
        confidence: 检测置信度 [0.0, 1.0]
        bbox_x_center: 边界框中心X（归一化）
        bbox_y_center: 边界框中心Y（归一化）
        bbox_width: 边界框宽度（归一化）
        bbox_height: 边界框高度（归一化）
        priority: 优先级（1=高/person, 2=中/boat, 3=低/buoy）
        timestamp: 时间戳（ISO 8601）
    """
    system_id: int = 255
    component_id: int = 1
    target_system: int = 1
    target_component: int = 1
    alert_type: str = "person"
    class_id: int = 0
    confidence: float = 0.0
    bbox_x_center: float = 0.0
    bbox_y_center: float = 0.0
    bbox_width: float = 0.0
    bbox_height: float = 0.0
    priority: int = 1
    timestamp: str = ""

    def __post_init__(self) -> None:
        """初始化后处理：设置默认时间戳和优先级。"""
        if not self.timestamp:
            self.timestamp = time.strftime("%Y-%m-%dT%H:%M:%S.000Z", time.gmtime())
        if self.priority == 0:
            self.priority = self._calculate_priority()

    def _calculate_priority(self) -> int:
        """根据告警类型计算优先级。

        Returns:
            优先级（1=高, 2=中, 3=低）
        """
        priority_map = {"person": 1, "boat": 2, "buoy": 3}
        return priority_map.get(self.alert_type, 3)

    def serialize(self) -> bytes:
        """序列化自定义检测告警消息为字节流。

        消息格式：
        - alert_type: 8字节字符串
        - class_id: 1字节无符号整数
        - confidence: 4字节浮点数
        - bbox: 4×4字节浮点数（x_center, y_center, width, height）
        - priority: 1字节无符号整数
        - timestamp: 28字节字符串

        Returns:
            序列化后的字节流
        """
        alert_type_bytes = self.alert_type.encode("utf-8")[:8].ljust(8, b"\x00")
        timestamp_bytes = self.timestamp.encode("utf-8")[:28].ljust(28, b"\x00")

        payload = struct.pack(
            "<8sB5fB28s",
            alert_type_bytes,
            self.class_id,
            self.confidence,
            self.bbox_x_center,
            self.bbox_y_center,
            self.bbox_width,
            self.bbox_height,
            self.priority,
            timestamp_bytes,
        )
        heartbeat = MavlinkHeartbeat(
            system_id=self.system_id,
            component_id=self.component_id,
        )
        return heartbeat._build_packet(
            msgid=CUSTOM_DETECTION_ALERT_MSGID,
            payload=payload,
        )

    @classmethod
    def deserialize(cls, data: bytes) -> Optional["DetectionAlertMessage"]:
        """从字节流反序列化检测告警消息。

        Args:
            data: 序列化后的字节流

        Returns:
            反序列化后的 DetectionAlertMessage 对象，失败返回 None
        """
        try:
            # 跳过MAVLink头部
            if len(data) < MAVLINK_HEADER_LEN:
                logger.error("数据长度不足，无法解析MAVLink头部")
                return None

            payload_start = MAVLINK_HEADER_LEN
            payload = data[payload_start:-MAVLINK_CHECKSUM_LEN]

            if len(payload) < 58:  # 最小负载长度: 8+1+5*4+1+28=58
                logger.error("负载长度不足，无法解析检测告警消息")
                return None

            unpacked = struct.unpack("<8sB5fB28s", payload[:58])
            alert_type = unpacked[0].rstrip(b"\x00").decode("utf-8")
            class_id = unpacked[1]
            confidence = unpacked[2]
            bbox_x_center = unpacked[3]
            bbox_y_center = unpacked[4]
            bbox_width = unpacked[5]
            bbox_height = unpacked[6]
            priority = unpacked[7]
            timestamp = unpacked[8].rstrip(b"\x00").decode("utf-8")

            return cls(
                alert_type=alert_type,
                class_id=class_id,
                confidence=confidence,
                bbox_x_center=bbox_x_center,
                bbox_y_center=bbox_y_center,
                bbox_width=bbox_width,
                bbox_height=bbox_height,
                priority=priority,
                timestamp=timestamp,
            )
        except Exception as e:
            logger.error("反序列化检测告警消息失败: %s", e)
            return None


def build_heartbeat_packet(
    system_id: int = 255,
    component_id: int = 1,
) -> bytes:
    """构建HEARTBEAT数据包的便捷函数。

    Args:
        system_id: 系统ID
        component_id: 组件ID

    Returns:
        序列化后的HEARTBEAT数据包
    """
    msg = MavlinkHeartbeat(
        system_id=system_id,
        component_id=component_id,
    )
    return msg.serialize()


def build_statustext_packet(
    text: str,
    severity: int = MavlinkSeverity.ALERT,
    system_id: int = 255,
    component_id: int = 1,
) -> bytes:
    """构建STATUSTEXT数据包的便捷函数。

    Args:
        text: 告警文本
        severity: 严重级别
        system_id: 系统ID
        component_id: 组件ID

    Returns:
        序列化后的STATUSTEXT数据包
    """
    msg = MavlinkStatusText(
        system_id=system_id,
        component_id=component_id,
        severity=severity,
        text=text,
    )
    return msg.serialize()


def build_detection_alert_packet(
    alert_type: str,
    class_id: int,
    confidence: float,
    bbox_x_center: float,
    bbox_y_center: float,
    bbox_width: float,
    bbox_height: float,
    priority: int = 0,
    system_id: int = 255,
    component_id: int = 1,
) -> bytes:
    """构建自定义检测告警数据包的便捷函数。

    Args:
        alert_type: 告警类型
        class_id: 目标类别ID
        confidence: 检测置信度
        bbox_x_center: 边界框中心X
        bbox_y_center: 边界框中心Y
        bbox_width: 边界框宽度
        bbox_height: 边界框高度
        priority: 优先级（0=自动计算）
        system_id: 系统ID
        component_id: 组件ID

    Returns:
        序列化后的检测告警数据包
    """
    msg = DetectionAlertMessage(
        system_id=system_id,
        component_id=component_id,
        alert_type=alert_type,
        class_id=class_id,
        confidence=confidence,
        bbox_x_center=bbox_x_center,
        bbox_y_center=bbox_y_center,
        bbox_width=bbox_width,
        bbox_height=bbox_height,
        priority=priority,
    )
    return msg.serialize()