"""
QGroundControl 视频流回传与AI检测结果融合显示 Demo

功能：
1. 通过MAVLink连接QGroundControl地面站
2. 接收无人机视频流（RTSP/RTMP）
3. 实时AI目标检测（落水人员/船只/浮标）
4. 检测结果通过MAVLink回传至地面站
5. 视频流叠加AI检测框后转发至地面站显示

依赖：
    pip install pymavlink opencv-python torch numpy

用法：
    python qgc_demo.py --video rtsp://YOUR_STREAM_URL --mavlink udp:127.0.0.1:14550

    # 使用本地视频文件测试
    python qgc_demo.py --video test_video.mp4 --mavlink udp:127.0.0.1:14550

    # 无MAVLink连接，仅本地显示
    python qgc_demo.py --video test_video.mp4 --no-mavlink
"""

import argparse
import logging
import os
import sys
import time
import threading
from pathlib import Path
from dataclasses import dataclass, field
from typing import List, Optional

import cv2
import numpy as np

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)

CLASS_NAMES = ["person", "boat", "buoy"]
CLASS_COLORS = {
    0: (0, 0, 255),
    1: (255, 178, 50),
    2: (0, 255, 255),
}
ALERT_CLASSES = {0}


@dataclass
class Detection:
    class_id: int
    class_name: str
    confidence: float
    bbox: List[float]
    alert: bool = False


class MAVLinkBridge:
    """MAVLink通信桥接器

    负责与QGroundControl地面站建立MAVLink连接，
    发送AI检测结果和告警信息。
    """

    def __init__(self, connection_str: str = "udp:127.0.0.1:14550"):
        self.connection_str = connection_str
        self.master = None
        self.connected = False
        self._lock = threading.Lock()

    def connect(self) -> bool:
        try:
            from pymavlink import mavutil

            logger.info(f"[MAVLink] 正在连接: {self.connection_str}")
            self.master = mavutil.mavlink_connection(self.connection_str)
            self.master.wait_heartbeat(timeout=10)
            self.connected = True
            logger.info(f"[MAVLink] 连接成功! 系统ID={self.master.target_system}")
            return True
        except ImportError:
            logger.warning("[MAVLink] pymavlink未安装，MAVLink功能不可用")
            return False
        except Exception as e:
            logger.error(f"[MAVLink] 连接失败: {e}")
            return False

    def send_detection(self, detection: Detection, frame_idx: int = 0):
        if not self.connected or self.master is None:
            return

        with self._lock:
            try:
                self.master.mav.custom_data_send(
                    message_id=50001,
                    data=[
                        float(detection.class_id),
                        detection.confidence,
                        detection.bbox[0] if len(detection.bbox) > 0 else 0.0,
                        detection.bbox[1] if len(detection.bbox) > 1 else 0.0,
                        detection.bbox[2] if len(detection.bbox) > 2 else 0.0,
                        detection.bbox[3] if len(detection.bbox) > 3 else 0.0,
                    ],
                )
            except Exception as e:
                logger.debug(f"[MAVLink] 发送检测消息失败: {e}")

    def send_alert(self, detection: Detection):
        if not self.connected or self.master is None:
            return

        with self._lock:
            try:
                self.master.mav.statustext_send(
                    severity=2,
                    text=f"ALERT: {detection.class_name} detected! conf={detection.confidence:.2f}".encode()[:50],
                )
            except Exception as e:
                logger.debug(f"[MAVLink] 发送告警失败: {e}")

    def close(self):
        if self.master:
            self.master.close()
            self.connected = False


class InferenceEngine:
    """AI推理引擎

    封装模型加载和推理逻辑，支持PyTorch和TensorRT后端。
    """

    def __init__(self, weights_path: str, device: str = "cuda:0", backend: str = "pytorch"):
        self.weights_path = weights_path
        self.device_str = device
        self.backend = backend
        self.model = None
        self.device = None

    def load_model(self):
        import torch

        self.device = torch.device(self.device_str if torch.cuda.is_available() else "cpu")

        if self.backend == "pytorch":
            from models.detector.yolo_v11 import YOLOv11WaterRescue

            self.model = YOLOv11WaterRescue()
            state_dict = torch.load(self.weights_path, map_location="cpu", weights_only=False)
            if isinstance(state_dict, dict) and "model_state_dict" in state_dict:
                self.model.load_state_dict(state_dict["model_state_dict"])
            else:
                self.model.load_state_dict(state_dict)
            self.model = self.model.to(self.device).eval()
        elif self.backend == "tensorrt":
            from system.inference.inference_engine import TensorRTInferenceEngine

            self.model = TensorRTInferenceEngine(engine_path=self.weights_path)
            self.model.warmup()

        logger.info(f"[Inference] 模型加载完成: {self.weights_path}, backend={self.backend}")

    def predict(self, img_bgr: np.ndarray, conf_thres: float = 0.25) -> List[Detection]:
        import torch

        img_padded, ratio, pad = self._letterbox(img_bgr, 640)
        img_rgb = cv2.cvtColor(img_padded, cv2.COLOR_BGR2RGB)
        img_tensor = torch.from_numpy(img_rgb).permute(2, 0, 1).float() / 255.0
        img_tensor = img_tensor.unsqueeze(0).to(self.device)

        with torch.no_grad():
            outputs = self.model(img_tensor)

        detections = self._postprocess(outputs, ratio, pad, conf_thres)
        return detections

    def _letterbox(self, img, new_shape=640, color=(114, 114, 114)):
        h, w = img.shape[:2]
        r = min(new_shape / h, new_shape / w)
        new_h, new_w = int(h * r), int(w * r)
        img_resized = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
        dh, dw = new_shape - new_h, new_shape - new_w
        top, bottom = dh // 2, dh - dh // 2
        left, right = dw // 2, dw - dw // 2
        img_padded = cv2.copyMakeBorder(img_resized, top, bottom, left, right, cv2.BORDER_CONSTANT, value=color)
        return img_padded, r, (left, top)

    def _postprocess(self, outputs, ratio, pad, conf_thres):
        import torch

        det_list = outputs.get("detections", [])
        if not det_list or len(det_list) == 0:
            return []
        det = det_list[0]
        if det.numel() == 0:
            return []

        det = det.cpu().numpy()
        results = []
        for d in det:
            x1, y1, x2, y2, conf, cls = d[:6]
            if conf < conf_thres:
                continue
            x1 = (x1 - pad[0]) / ratio
            y1 = (y1 - pad[1]) / ratio
            x2 = (x2 - pad[0]) / ratio
            y2 = (y2 - pad[1]) / ratio
            cls_id = int(cls)
            results.append(Detection(
                class_id=cls_id,
                class_name=CLASS_NAMES[cls_id] if cls_id < len(CLASS_NAMES) else "unknown",
                confidence=float(conf),
                bbox=[float(x1), float(y1), float(x2), float(y2)],
                alert=cls_id in ALERT_CLASSES,
            ))
        return results


class VideoOverlay:
    """视频叠加渲染器

    将AI检测结果渲染到视频帧上，生成OSD信息。
    """

    @staticmethod
    def draw(frame: np.ndarray, detections: List[Detection], fps: float, frame_idx: int) -> np.ndarray:
        img = frame.copy()

        for det in detections:
            x1, y1, x2, y2 = [int(v) for v in det.bbox]
            color = CLASS_COLORS.get(det.class_id, (255, 255, 255))
            thickness = 3 if det.alert else 2
            cv2.rectangle(img, (x1, y1), (x2, y2), color, thickness)

            label = f"{det.class_name} {det.confidence:.2f}"
            if det.alert:
                label = "⚠ " + label
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)
            cv2.rectangle(img, (x1, y1 - th - 6), (x1 + tw + 4, y1), color, -1)
            cv2.putText(img, label, (x1 + 2, y1 - 3), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

        cv2.putText(img, f"FPS: {fps:.1f}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 2)
        cv2.putText(img, f"Detections: {len(detections)}", (10, 65), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
        cv2.putText(img, f"Frame: {frame_idx}", (10, 95), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 200, 0), 1)

        alerts = [d for d in detections if d.alert]
        if alerts:
            cv2.putText(img, f"ALERT: {len(alerts)} person(s) detected!", (10, img.shape[0] - 20),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 3)

        return img


class RTMPStreamer:
    """RTMP推流器

    将叠加了AI检测结果的视频帧推送到RTMP服务器，
    供QGroundControl或其他播放器拉流显示。
    """

    def __init__(self, rtmp_url: str, width: int = 640, height: int = 480, fps: int = 30):
        self.rtmp_url = rtmp_url
        self.width = width
        self.height = height
        self.fps = fps
        self.writer = None

    def start(self):
        fourcc = cv2.VideoWriter_fourcc(*'XVID')
        self.writer = cv2.VideoWriter(self.rtmp_url, fourcc, self.fps, (self.width, self.height))
        if self.writer.isOpened():
            logger.info(f"[RTMP] 推流启动: {self.rtmp_url}")
        else:
            logger.warning(f"[RTMP] 推流启动失败: {self.rtmp_url}")

    def write(self, frame: np.ndarray):
        if self.writer and self.writer.isOpened():
            frame_resized = cv2.resize(frame, (self.width, self.height))
            self.writer.write(frame_resized)

    def close(self):
        if self.writer:
            self.writer.release()


class QGCDemo:
    """QGroundControl演示主程序

    串联视频采集→AI推理→结果回传→融合显示的完整流程。
    """

    def __init__(self, args):
        self.args = args
        self.mavlink = None
        self.engine = None
        self.streamer = None
        self.running = False

    def setup(self):
        if not self.args.no_mavlink:
            self.mavlink = MAVLinkBridge(self.args.mavlink)
            if not self.mavlink.connect():
                logger.warning("[Demo] MAVLink连接失败，将仅进行本地显示")

        if self.args.weights:
            self.engine = InferenceEngine(
                weights_path=self.args.weights,
                device=self.args.device,
                backend=self.args.backend,
            )
            self.engine.load_model()

        if self.args.rtmp_url:
            self.streamer = RTMPStreamer(
                rtmp_url=self.args.rtmp_url,
                width=self.args.stream_width,
                height=self.args.stream_height,
                fps=self.args.stream_fps,
            )
            self.streamer.start()

    def run(self):
        self.running = True
        cap = cv2.VideoCapture(self.args.video)
        if not cap.isOpened():
            logger.error(f"[Demo] 无法打开视频源: {self.args.video}")
            return

        fps_list = []
        frame_idx = 0
        logger.info("[Demo] 开始运行，按 'q' 退出")

        while self.running:
            ret, frame = cap.read()
            if not ret:
                if self.args.video.startswith("rtsp://") or self.args.video.startswith("rtmp://"):
                    logger.warning("[Demo] 视频流断开，5秒后重连...")
                    time.sleep(5)
                    cap.release()
                    cap = cv2.VideoCapture(self.args.video)
                    continue
                else:
                    break

            t0 = time.time()

            if self.engine:
                detections = self.engine.predict(frame, conf_thres=self.args.conf_thres)
            else:
                detections = []

            dt = time.time() - t0
            fps = 1.0 / max(dt, 1e-6)
            fps_list.append(fps)

            img_out = VideoOverlay.draw(frame, detections, fps, frame_idx)

            if self.mavlink and self.mavlink.connected:
                for det in detections:
                    self.mavlink.send_detection(det, frame_idx)
                    if det.alert:
                        self.mavlink.send_alert(det)

            if self.streamer:
                self.streamer.write(img_out)

            if self.args.show:
                cv2.imshow("Water Rescue - QGC Demo", img_out)
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break

            frame_idx += 1
            if frame_idx % 100 == 0 and fps_list:
                avg_fps = np.mean(fps_list[-100:])
                logger.info(f"[Demo] Frame {frame_idx}: avg FPS={avg_fps:.1f}, detections={len(detections)}")

        cap.release()
        if fps_list:
            logger.info(f"[Demo] 总帧数: {frame_idx}, 平均FPS: {np.mean(fps_list):.1f}")

        self.cleanup()

    def cleanup(self):
        self.running = False
        if self.mavlink:
            self.mavlink.close()
        if self.streamer:
            self.streamer.close()
        cv2.destroyAllWindows()
        logger.info("[Demo] 已退出")


def parse_args():
    parser = argparse.ArgumentParser(
        description="QGroundControl 视频流回传与AI检测融合显示 Demo",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--video", type=str, required=True, help="视频源：本地视频文件/RTSP流地址")
    parser.add_argument("--weights", type=str, default=None, help="模型权重路径(.pt/.engine)")
    parser.add_argument("--backend", type=str, default="pytorch", choices=["pytorch", "tensorrt"], help="推理后端")
    parser.add_argument("--device", type=str, default="cuda:0", help="推理设备")
    parser.add_argument("--conf-thres", type=float, default=0.25, help="置信度阈值")
    parser.add_argument("--mavlink", type=str, default="udp:127.0.0.1:14550", help="MAVLink连接地址")
    parser.add_argument("--no-mavlink", action="store_true", help="禁用MAVLink连接")
    parser.add_argument("--rtmp-url", type=str, default=None, help="RTMP推流地址")
    parser.add_argument("--stream-width", type=int, default=640, help="推流分辨率宽度")
    parser.add_argument("--stream-height", type=int, default=480, help="推流分辨率高度")
    parser.add_argument("--stream-fps", type=int, default=30, help="推流帧率")
    parser.add_argument("--show", action="store_true", help="本地显示推理结果")
    return parser.parse_args()


def main():
    args = parse_args()

    logger.info("=" * 60)
    logger.info("QGroundControl 视频流回传与AI检测融合显示 Demo")
    logger.info("=" * 60)
    logger.info(f"视频源: {args.video}")
    logger.info(f"模型权重: {args.weights}")
    logger.info(f"MAVLink: {'禁用' if args.no_mavlink else args.mavlink}")
    logger.info(f"RTMP推流: {args.rtmp_url or '未启用'}")
    logger.info("=" * 60)

    demo = QGCDemo(args)
    demo.setup()
    demo.run()


if __name__ == "__main__":
    main()