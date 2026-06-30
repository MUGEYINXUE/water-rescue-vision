"""结果回传模块（MAVLink）。"""

from .result_transmitter import ResultTransmitter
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

__all__ = [
    "ResultTransmitter",
    "MavlinkHeartbeat",
    "MavlinkGlobalPosition",
    "MavlinkStatusText",
    "DetectionAlertMessage",
    "MavlinkSeverity",
    "MavlinkProtocol",
    "build_heartbeat_packet",
    "build_statustext_packet",
    "build_detection_alert_packet",
]
