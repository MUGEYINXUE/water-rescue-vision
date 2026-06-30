"""
Water Rescue Vision - 推理入口脚本

支持单图推理、视频流推理、SAHI切片推理三种模式。
推理后端支持PyTorch原生推理和TensorRT加速推理。

用法:
    # 单图推理
    python infer.py --source image.jpg --weights best.pt

    # 视频流推理
    python infer.py --source rtsp://YOUR_STREAM_URL --weights best.pt --stream

    # SAHI切片推理（小目标增强）
    python infer.py --source image.jpg --weights best.pt --sahi

    # TensorRT推理
    python infer.py --source image.jpg --weights best.engine --backend tensorrt
"""

import argparse
import logging
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch

PROJECT_ROOT = Path(__file__).parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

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


def parse_args():
    parser = argparse.ArgumentParser(
        description="Water Rescue Vision - 推理入口",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--source", type=str, required=True, help="输入源：图片路径/视频路径/RTSP流地址")
    parser.add_argument("--weights", type=str, required=True, help="模型权重路径(.pt/.engine)")
    parser.add_argument("--backend", type=str, default="pytorch", choices=["pytorch", "tensorrt"], help="推理后端")
    parser.add_argument("--conf-thres", type=float, default=0.25, help="置信度阈值")
    parser.add_argument("--iou-thres", type=float, default=0.45, help="NMS IoU阈值")
    parser.add_argument("--img-size", type=int, default=640, help="推理图像尺寸")
    parser.add_argument("--device", type=str, default="cuda:0", help="推理设备")
    parser.add_argument("--stream", action="store_true", help="视频流模式")
    parser.add_argument("--sahi", action="store_true", help="启用SAHI切片推理")
    parser.add_argument("--sahi-size", type=int, default=320, help="SAHI切片尺寸")
    parser.add_argument("--sahi-overlap", type=float, default=0.2, help="SAHI切片重叠率")
    parser.add_argument("--save-dir", type=str, default="runs/infer", help="结果保存目录")
    parser.add_argument("--show", action="store_true", help="显示推理结果")
    parser.add_argument("--pretrained", type=str, default=None, help="预训练权重路径(迁移学习)")
    return parser.parse_args()


def load_pytorch_model(weights_path, device, pretrained_path=None):
    from models.detector.yolo_v11 import YOLOv11WaterRescue

    model = YOLOv11WaterRescue()
    if pretrained_path:
        model.load_pretrained(pretrained_path)
    state_dict = torch.load(weights_path, map_location="cpu", weights_only=False)
    if isinstance(state_dict, dict) and "model_state_dict" in state_dict:
        model.load_state_dict(state_dict["model_state_dict"])
    else:
        model.load_state_dict(state_dict)
    model = model.to(device).eval()
    return model


def load_tensorrt_engine(engine_path):
    from system.inference.inference_engine import TensorRTInferenceEngine

    engine = TensorRTInferenceEngine(engine_path=engine_path)
    engine.warmup()
    return engine


def letterbox(img, new_shape=640, color=(114, 114, 114)):
    h, w = img.shape[:2]
    r = min(new_shape / h, new_shape / w)
    new_h, new_w = int(h * r), int(w * r)
    img_resized = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    dh, dw = new_shape - new_h, new_shape - new_w
    top, bottom = dh // 2, dh - dh // 2
    left, right = dw // 2, dw - dw // 2
    img_padded = cv2.copyMakeBorder(img_resized, top, bottom, left, right, cv2.BORDER_CONSTANT, value=color)
    return img_padded, r, (left, top)


def preprocess(img_bgr, img_size=640):
    img_padded, ratio, pad = letterbox(img_bgr, img_size)
    img_rgb = cv2.cvtColor(img_padded, cv2.COLOR_BGR2RGB)
    img_tensor = torch.from_numpy(img_rgb).permute(2, 0, 1).float() / 255.0
    img_tensor = img_tensor.unsqueeze(0)
    return img_tensor, ratio, pad


def postprocess_pytorch(outputs, ratio, pad, conf_thres=0.25, iou_thres=0.45):
    detections = outputs.get("detections", [])
    if not detections or len(detections) == 0:
        return []
    det = detections[0]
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
        results.append({
            "bbox": [float(x1), float(y1), float(x2), float(y2)],
            "confidence": float(conf),
            "class_id": int(cls),
            "class_name": CLASS_NAMES[int(cls)] if int(cls) < len(CLASS_NAMES) else "unknown",
        })
    return results


def draw_detections(img, results):
    for r in results:
        x1, y1, x2, y2 = [int(v) for v in r["bbox"]]
        cls_id = r["class_id"]
        conf = r["confidence"]
        color = CLASS_COLORS.get(cls_id, (255, 255, 255))
        cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
        label = f'{r["class_name"]} {conf:.2f}'
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 1)
        cv2.rectangle(img, (x1, y1 - th - 4), (x1 + tw, y1), color, -1)
        cv2.putText(img, label, (x1, y1 - 2), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
    return img


def infer_single_image(model, source, args, device):
    img_bgr = cv2.imread(source)
    if img_bgr is None:
        logger.error(f"无法读取图像: {source}")
        return
    img_tensor, ratio, pad = preprocess(img_bgr, args.img_size)
    img_tensor = img_tensor.to(device)

    with torch.no_grad():
        t0 = time.time()
        if args.backend == "pytorch":
            outputs = model(img_tensor)
        else:
            outputs = model.infer(img_tensor)
        dt = (time.time() - t0) * 1000

    results = postprocess_pytorch(outputs, ratio, pad, args.conf_thres, args.iou_thres)
    logger.info(f"检测到 {len(results)} 个目标, 耗时 {dt:.1f}ms")

    img_out = draw_detections(img_bgr.copy(), results)
    save_path = os.path.join(args.save_dir, os.path.basename(source))
    os.makedirs(args.save_dir, exist_ok=True)
    cv2.imwrite(save_path, img_out)
    logger.info(f"结果已保存至: {save_path}")

    if args.show:
        cv2.imshow("Water Rescue Detection", img_out)
        cv2.waitKey(0)
        cv2.destroyAllWindows()


def infer_video_stream(model, source, args, device):
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        logger.error(f"无法打开视频源: {source}")
        return

    os.makedirs(args.save_dir, exist_ok=True)
    fps_list = []
    frame_count = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            if args.stream:
                logger.warning("视频流断开，5秒后重连...")
                time.sleep(5)
                cap.release()
                cap = cv2.VideoCapture(source)
                continue
            break

        img_tensor, ratio, pad = preprocess(frame, args.img_size)
        img_tensor = img_tensor.to(device)

        with torch.no_grad():
            t0 = time.time()
            if args.backend == "pytorch":
                outputs = model(img_tensor)
            else:
                outputs = model.infer(img_tensor)
            dt = (time.time() - t0) * 1000

        results = postprocess_pytorch(outputs, ratio, pad, args.conf_thres, args.iou_thres)
        fps = 1000.0 / max(dt, 1)
        fps_list.append(fps)
        frame_count += 1

        img_out = draw_detections(frame.copy(), results)
        cv2.putText(img_out, f"FPS: {fps:.1f}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 2)
        cv2.putText(img_out, f"Detections: {len(results)}", (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

        if args.show:
            cv2.imshow("Water Rescue Detection", img_out)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

        if frame_count % 100 == 0 and fps_list:
            avg_fps = np.mean(fps_list[-100:])
            logger.info(f"Frame {frame_count}: avg FPS={avg_fps:.1f}, detections={len(results)}")

    cap.release()
    if fps_list:
        logger.info(f"总帧数: {frame_count}, 平均FPS: {np.mean(fps_list):.1f}")


def infer_sahi(model, source, args, device):
    from models.sahi.slice_inference import SAHIInference

    img_bgr = cv2.imread(source)
    if img_bgr is None:
        logger.error(f"无法读取图像: {source}")
        return

    sahi_infer = SAHIInference(
        model=model,
        slice_size=args.sahi_size,
        overlap_ratio=args.sahi_overlap,
        conf_threshold=args.conf_thres,
        iou_threshold=args.iou_thres,
    )

    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    t0 = time.time()
    results = sahi_infer.predict(img_rgb)
    dt = (time.time() - t0) * 1000
    logger.info(f"SAHI检测到 {len(results)} 个目标, 耗时 {dt:.1f}ms")

    det_results = []
    for r in results:
        det_results.append({
            "bbox": [r.bbox.x1, r.bbox.y1, r.bbox.x2, r.bbox.y2],
            "confidence": r.confidence,
            "class_id": r.class_id,
            "class_name": CLASS_NAMES[r.class_id] if r.class_id < len(CLASS_NAMES) else "unknown",
        })

    img_out = draw_detections(img_bgr.copy(), det_results)
    save_path = os.path.join(args.save_dir, f"sahi_{os.path.basename(source)}")
    os.makedirs(args.save_dir, exist_ok=True)
    cv2.imwrite(save_path, img_out)
    logger.info(f"SAHI结果已保存至: {save_path}")


def main():
    args = parse_args()
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")

    logger.info("=" * 60)
    logger.info("Water Rescue Vision - Inference")
    logger.info("=" * 60)
    logger.info(f"Source: {args.source}")
    logger.info(f"Weights: {args.weights}")
    logger.info(f"Backend: {args.backend}")
    logger.info(f"Device: {device}")
    logger.info(f"SAHI: {args.sahi}")
    logger.info("=" * 60)

    if args.backend == "pytorch":
        model = load_pytorch_model(args.weights, device, args.pretrained)
    else:
        model = load_tensorrt_engine(args.weights)

    is_stream = args.source.startswith("rtsp://") or args.source.startswith("rtmp://") or args.stream
    is_image = os.path.isfile(args.source) and args.source.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp'))

    if args.sahi and is_image:
        infer_sahi(model, args.source, args, device)
    elif is_stream or (os.path.isfile(args.source) and not is_image):
        infer_video_stream(model, args.source, args, device)
    elif is_image:
        infer_single_image(model, args.source, args, device)
    else:
        logger.error(f"不支持的输入源: {args.source}")


if __name__ == "__main__":
    main()