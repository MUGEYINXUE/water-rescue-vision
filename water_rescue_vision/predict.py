"""
Water Rescue Vision - 推理/测试脚本

加载训练好的模型权重，对未标注的测试图像进行推理，
输出检测结果（含可视化），支持SAHI切片推理。

用法:
    # 对单张图片推理
    python predict.py --source path/to/image.jpg

    # 对文件夹推理
    python predict.py --source path/to/images/

    # 对视频推理
    python predict.py --source path/to/video.mp4

    # 使用摄像头推理
    python predict.py --source 0

    # 启用SAHI切片推理（适合大图小目标）
    python predict.py --source path/to/images/ --sahi

    # 指定权重和输出目录
    python predict.py --source path/to/images/ --weights runs/train/best.pt --output runs/predict

检测类别:
    0: person（落水者）
    1: boat（船只）
    2: surfboard（冲浪板）
    3: wood（木材）
    4: life_buoy（救生圈）
"""

import argparse
import json
import logging
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import cv2
import numpy as np
import torch

# 添加项目根目录到sys.path
PROJECT_ROOT = Path(__file__).parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# 配置日志
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)

# ---- 常量定义 ----
# 支持的图像扩展名
IMG_EXTENSIONS = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp")
# 支持的视频扩展名
VIDEO_EXTENSIONS = (".mp4", ".avi", ".mov", ".mkv", ".wmv", ".flv")


def parse_args():
    """解析命令行参数"""
    parser = argparse.ArgumentParser(
        description="Water Rescue Vision - 推理脚本",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    # ---- 模型权重 ----
    parser.add_argument(
        "--weights",
        type=str,
        default=None,
        help="模型权重路径（默认自动搜索 runs/train/best.pt）",
    )

    # ---- 输入源 ----
    parser.add_argument(
        "--source",
        type=str,
        required=True,
        help="输入源（图片路径/文件夹/视频文件/摄像头ID）",
    )

    # ---- 输出 ----
    parser.add_argument(
        "--output",
        type=str,
        default="runs/predict",
        help="输出目录",
    )

    # ---- 推理参数 ----
    parser.add_argument(
        "--conf",
        type=float,
        default=0.25,
        help="置信度阈值",
    )
    parser.add_argument(
        "--iou",
        type=float,
        default=0.45,
        help="NMS IoU阈值",
    )
    parser.add_argument(
        "--img-size",
        type=int,
        default=640,
        help="输入图像尺寸",
    )

    # ---- SAHI切片推理 ----
    parser.add_argument(
        "--sahi",
        action="store_true",
        help="是否启用SAHI切片推理",
    )
    parser.add_argument(
        "--sahi-size",
        type=int,
        default=640,
        help="SAHI切片大小",
    )
    parser.add_argument(
        "--sahi-overlap",
        type=float,
        default=0.2,
        help="SAHI重叠比例",
    )

    # ---- 设备 ----
    parser.add_argument(
        "--device",
        type=str,
        default="cuda:0",
        help="推理设备（如 cuda:0, cpu）",
    )

    # ---- 保存选项 ----
    parser.add_argument(
        "--save-txt",
        action="store_true",
        help="是否保存检测结果为txt",
    )
    parser.add_argument(
        "--save-img",
        action="store_true",
        default=True,
        help="是否保存可视化图像",
    )
    parser.add_argument(
        "--no-save-img",
        action="store_true",
        help="不保存可视化图像",
    )
    parser.add_argument(
        "--show",
        action="store_true",
        help="是否显示实时结果",
    )

    return parser.parse_args()


def find_weights(weights_path: Optional[str] = None) -> str:
    """自动搜索模型权重文件

    搜索顺序:
        1. 用户指定的路径
        2. runs/train/best.pt
        3. runs/train/best_latest.pt
        4. runs/train/ 下最新的 best.pt

    Args:
        weights_path: 用户指定的权重路径，None则自动搜索

    Returns:
        权重文件路径

    Raises:
        FileNotFoundError: 找不到任何权重文件
    """
    # 用户指定路径
    if weights_path is not None:
        if os.path.isfile(weights_path):
            return weights_path
        else:
            raise FileNotFoundError(f"指定的权重文件不存在: {weights_path}")

    # 自动搜索 runs/train/ 目录
    train_dir = PROJECT_ROOT / "runs" / "train"
    if not train_dir.exists():
        raise FileNotFoundError(
            f"训练输出目录不存在: {train_dir}\n"
            f"请先训练模型（运行 python train.py），或通过 --weights 指定权重路径。"
        )

    # 搜索 best.pt
    best_pt = train_dir / "best.pt"
    if best_pt.exists():
        return str(best_pt)

    # 搜索 best_latest.pt
    best_latest_pt = train_dir / "best_latest.pt"
    if best_latest_pt.exists():
        return str(best_latest_pt)

    # 搜索子目录中的 best.pt（如 runs/train/exp/best.pt）
    sub_dirs = sorted(train_dir.iterdir(), key=lambda p: p.stat().st_mtime, reverse=True)
    for sub_dir in sub_dirs:
        if sub_dir.is_dir():
            sub_best = sub_dir / "best.pt"
            if sub_best.exists():
                return str(sub_best)
            sub_best_latest = sub_dir / "best_latest.pt"
            if sub_best_latest.exists():
                return str(sub_best_latest)

    # 检查是否有任何权重文件
    all_pt_files = list(train_dir.rglob("*.pt"))
    if not all_pt_files:
        raise FileNotFoundError(
            f"在 {train_dir} 中未找到任何权重文件（.pt）。\n"
            f"请先训练模型（运行 python train.py），或通过 --weights 指定权重路径。"
        )

    # 返回最新的 .pt 文件
    latest_pt = max(all_pt_files, key=lambda p: p.stat().st_mtime)
    logger.warning(f"未找到 best.pt，使用最新的权重文件: {latest_pt}")
    return str(latest_pt)


def load_model(weights_path: str, device: torch.device, conf: float = 0.25, iou: float = 0.45):
    """加载检测模型

    Args:
        weights_path: 权重文件路径
        device: 推理设备
        conf: 置信度阈值
        iou: NMS IoU阈值

    Returns:
        加载好权重的模型（eval模式）
    """
    from models.detector.yolo_v11 import YOLOv11WaterRescue

    logger.info(f"加载模型权重: {weights_path}")

    # 构建模型
    model = YOLOv11WaterRescue(
        num_classes=5,
        depth_multiple=0.25,
        width_multiple=0.50,
        conf_threshold=conf,
        iou_threshold=iou,
    )

    # 加载权重
    model.load_pretrained(weights_path, verbose=True)

    # 移到设备并切换到推理模式
    model = model.to(device)
    model.eval()

    # 打印模型信息
    model_info = model.get_model_info()
    logger.info(f"模型参数量: {model_info.get('total_params_M', 'N/A')}")
    logger.info(f"检测类别数: {model_info.get('num_classes', 'N/A')}")

    return model


def preprocess_image(image: np.ndarray, img_size: int = 640) -> Tuple[torch.Tensor, float, Tuple[int, int]]:
    """图像预处理（letterbox方式）

    将图像缩放并填充到指定尺寸，保持宽高比。

    Args:
        image: 输入图像 (H, W, 3)，BGR格式，uint8
        img_size: 目标尺寸

    Returns:
        tensor: 预处理后的张量 (1, 3, img_size, img_size)
        scale: 缩放比例
        (pad_w, pad_h): 填充偏移量
    """
    # BGR -> RGB
    img = image[:, :, ::-1].copy()

    # 归一化到 [0, 1]
    img = img.astype(np.float32) / 255.0

    # Letterbox缩放
    h, w = img.shape[:2]
    scale = min(img_size / h, img_size / w)
    new_h, new_w = int(h * scale), int(w * scale)

    # 使用torch进行双线性插值缩放
    img_tensor = torch.from_numpy(img).permute(2, 0, 1).unsqueeze(0)  # (1, 3, H, W)
    img_tensor = torch.nn.functional.interpolate(
        img_tensor, size=(new_h, new_w), mode="bilinear", align_corners=False
    )

    # Padding到img_size x img_size
    pad_h = img_size - new_h
    pad_w = img_size - new_w
    pad_top = pad_h // 2
    pad_left = pad_w // 2

    # 灰色填充 (114/255)
    pad_value = 114.0 / 255.0
    padded = torch.nn.functional.pad(
        img_tensor,
        (pad_left, pad_w - pad_left, pad_top, pad_h - pad_top),
        mode="constant",
        value=pad_value,
    )

    return padded, scale, (pad_left, pad_top)


def postprocess_detections(
    detections: torch.Tensor,
    scale: float,
    pad_offset: Tuple[int, int],
    orig_shape: Tuple[int, int],
    img_size: int = 640,
) -> np.ndarray:
    """后处理检测结果：将模型输出的坐标映射回原图

    模型输出坐标基于640x640的letterbox图像，
    需要去除padding并缩放回原图尺寸。

    Args:
        detections: 检测结果 (N, 6) [x1, y1, x2, y2, conf, cls]
        scale: letterbox缩放比例
        pad_offset: (pad_left, pad_top) 填充偏移
        orig_shape: 原图尺寸 (H, W)
        img_size: 模型输入尺寸

    Returns:
        映射到原图坐标的检测结果 (N, 6)
    """
    if isinstance(detections, torch.Tensor):
        dets = detections.cpu().numpy().copy()
    else:
        dets = detections.copy()

    if len(dets) == 0:
        return dets

    pad_left, pad_top = pad_offset

    # 去除padding偏移
    dets[:, 0] -= pad_left
    dets[:, 1] -= pad_top
    dets[:, 2] -= pad_left
    dets[:, 3] -= pad_top

    # 缩放回原图尺寸
    if scale > 0:
        dets[:, 0] /= scale
        dets[:, 1] /= scale
        dets[:, 2] /= scale
        dets[:, 3] /= scale

    # 裁剪到原图范围
    orig_h, orig_w = orig_shape
    dets[:, 0] = np.clip(dets[:, 0], 0, orig_w)
    dets[:, 1] = np.clip(dets[:, 1], 0, orig_h)
    dets[:, 2] = np.clip(dets[:, 2], 0, orig_w)
    dets[:, 3] = np.clip(dets[:, 3], 0, orig_h)

    return dets


def draw_detections(
    image: np.ndarray,
    detections: np.ndarray,
    line_width: int = 2,
    font_scale: float = 0.6,
) -> np.ndarray:
    """在图像上绘制检测框

    使用 CLASS_COLORS 中定义的颜色和 CLASS_LABELS_CN 中的中文标签。

    Args:
        image: 输入图像 (H, W, 3)，BGR格式
        detections: 检测结果 (N, 6) [x1, y1, x2, y2, conf, cls]
        line_width: 框线宽度
        font_scale: 字体大小

    Returns:
        绘制了检测框的图像
    """
    from models.detector.config import CLASS_COLORS, CLASS_LABELS_CN, CLASS_ID_MAP

    img = image.copy()

    for det in detections:
        x1, y1, x2, y2, conf, cls_id = det
        cls_id = int(cls_id)

        # 获取颜色和标签
        color = CLASS_COLORS.get(cls_id, (0, 255, 0))
        label_cn = CLASS_LABELS_CN.get(cls_id, str(cls_id))
        label_en = CLASS_ID_MAP.get(cls_id, str(cls_id))
        text = f"{label_cn}({label_en}) {conf:.2f}"

        # 转换为整数坐标
        x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)

        # 绘制边界框
        cv2.rectangle(img, (x1, y1), (x2, y2), color, line_width)

        # 绘制标签背景
        font_thickness = max(line_width - 1, 1)
        (text_w, text_h), baseline = cv2.getTextSize(
            text, cv2.FONT_HERSHEY_SIMPLEX, font_scale, font_thickness
        )
        # 标签背景框
        cv2.rectangle(
            img,
            (x1, y1 - text_h - baseline - 4),
            (x1 + text_w, y1),
            color,
            -1,
        )
        # 标签文字（白色）
        cv2.putText(
            img,
            text,
            (x1, y1 - baseline - 2),
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale,
            (255, 255, 255),
            font_thickness,
            cv2.LINE_AA,
        )

    return img


def save_detection_txt(
    detections: np.ndarray,
    save_path: str,
    orig_shape: Tuple[int, int],
) -> None:
    """保存检测结果为YOLO格式的txt文件

    格式: class_id cx cy w h conf（归一化坐标）

    Args:
        detections: 检测结果 (N, 6) [x1, y1, x2, y2, conf, cls]
        save_path: 保存路径
        orig_shape: 原图尺寸 (H, W)
    """
    orig_h, orig_w = orig_shape

    with open(save_path, "w", encoding="utf-8") as f:
        for det in detections:
            x1, y1, x2, y2, conf, cls_id = det
            cls_id = int(cls_id)

            # 转换为归一化的中心坐标格式
            cx = ((x1 + x2) / 2.0) / orig_w
            cy = ((y1 + y2) / 2.0) / orig_h
            w = (x2 - x1) / orig_w
            h = (y2 - y1) / orig_h

            f.write(f"{cls_id} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f} {conf:.6f}\n")


def collect_image_paths(source: str) -> List[Path]:
    """收集输入源的图像路径

    支持单张图片、文件夹。

    Args:
        source: 输入源路径

    Returns:
        图像路径列表
    """
    source_path = Path(source)

    if source_path.is_file():
        if source_path.suffix.lower() in IMG_EXTENSIONS:
            return [source_path]
        else:
            raise ValueError(f"不支持的图像格式: {source_path.suffix}")

    elif source_path.is_dir():
        img_paths = []
        for ext in IMG_EXTENSIONS:
            img_paths.extend(sorted(source_path.glob(f"*{ext}")))
            img_paths.extend(sorted(source_path.glob(f"*{ext.upper()}")))
        # 去重
        seen = set()
        unique_paths = []
        for p in img_paths:
            if p.stem not in seen:
                seen.add(p.stem)
                unique_paths.append(p)
        if not unique_paths:
            raise ValueError(f"在目录 {source_path} 中未找到任何图像文件")
        return unique_paths

    else:
        raise FileNotFoundError(f"输入源不存在: {source}")


def is_video_source(source: str) -> bool:
    """判断输入源是否为视频

    Args:
        source: 输入源路径或摄像头ID

    Returns:
        是否为视频源
    """
    # 摄像头ID
    if source.isdigit():
        return True

    # 视频文件
    source_path = Path(source)
    if source_path.is_file() and source_path.suffix.lower() in VIDEO_EXTENSIONS:
        return True

    return False


def predict_single_image(
    model: torch.nn.Module,
    image: np.ndarray,
    img_size: int = 640,
    device: torch.device = torch.device("cpu"),
    sahi_infer=None,
) -> Tuple[np.ndarray, Tuple[float, Tuple[int, int]]]:
    """对单张图像执行推理

    Args:
        model: 检测模型
        image: 输入图像 (H, W, 3)，BGR格式，uint8
        img_size: 输入图像尺寸
        device: 推理设备
        sahi_infer: SAHI推理模块（None则不使用）

    Returns:
        detections: 检测结果 (N, 6) [x1, y1, x2, y2, conf, cls]（原图坐标）
        (scale, pad_offset): letterbox参数
    """
    orig_shape = image.shape[:2]

    if sahi_infer is not None:
        # 使用SAHI切片推理
        detections = sahi_infer(image)
        # SAHI的输出已经是原图坐标，无需后处理
        return detections, (1.0, (0, 0))

    # 普通推理
    tensor, scale, pad_offset = preprocess_image(image, img_size)
    tensor = tensor.to(device)

    with torch.no_grad():
        results = model(tensor)

    # 提取检测结果
    if isinstance(results, dict) and "detections" in results:
        dets = results["detections"]
        if isinstance(dets, list) and len(dets) > 0:
            det = dets[0]  # batch中第一个
            if isinstance(det, torch.Tensor):
                det = det.cpu().numpy()
            else:
                det = np.array(det)
        else:
            det = np.zeros((0, 6))
    else:
        det = np.zeros((0, 6))

    # 后处理：映射回原图坐标
    detections = postprocess_detections(det, scale, pad_offset, orig_shape, img_size)

    return detections, (scale, pad_offset)


def run_predict_images(
    model: torch.nn.Module,
    image_paths: List[Path],
    args,
    device: torch.device,
    sahi_infer=None,
) -> List[Dict]:
    """对图像列表执行推理

    Args:
        model: 检测模型
        image_paths: 图像路径列表
        args: 命令行参数
        device: 推理设备
        sahi_infer: SAHI推理模块

    Returns:
        所有图像的检测结果列表
    """
    from models.detector.config import CLASS_LABELS_CN, CLASS_ID_MAP

    save_img = args.save_img and not args.no_save_img
    output_dir = Path(args.output)
    all_results = []

    logger.info(f"开始推理，共 {len(image_paths)} 张图像")

    total_time = 0.0
    total_detections = 0

    for idx, img_path in enumerate(image_paths):
        # 读取图像
        try:
            buf = np.fromfile(str(img_path), dtype=np.uint8)
            image = cv2.imdecode(buf, cv2.IMREAD_COLOR)
        except Exception:
            image = cv2.imread(str(img_path))

        if image is None:
            logger.warning(f"无法读取图像: {img_path}，跳过")
            continue

        orig_shape = image.shape[:2]

        # 推理
        t_start = time.time()
        detections, (scale, pad_offset) = predict_single_image(
            model, image, args.img_size, device, sahi_infer
        )
        t_end = time.time()
        infer_time = t_end - t_start
        total_time += infer_time

        num_det = len(detections)
        total_detections += num_det

        # 保存检测结果
        result_info = {
            "image_path": str(img_path),
            "image_name": img_path.name,
            "image_shape": list(orig_shape),
            "num_detections": num_det,
            "inference_time": round(infer_time, 4),
            "detections": [],
        }

        for det in detections:
            x1, y1, x2, y2, conf, cls_id = det
            cls_id = int(cls_id)
            result_info["detections"].append({
                "class_id": cls_id,
                "class_name": CLASS_ID_MAP.get(cls_id, str(cls_id)),
                "class_name_cn": CLASS_LABELS_CN.get(cls_id, str(cls_id)),
                "bbox_xyxy": [round(float(x1), 2), round(float(y1), 2),
                              round(float(x2), 2), round(float(y2), 2)],
                "confidence": round(float(conf), 4),
            })

        all_results.append(result_info)

        # 保存可视化图像
        if save_img:
            vis_img = draw_detections(image, detections)
            save_path = output_dir / "images" / img_path.name
            save_path.parent.mkdir(parents=True, exist_ok=True)
            try:
                cv2.imencode(img_path.suffix, vis_img)[1].tofile(str(save_path))
            except Exception:
                cv2.imwrite(str(save_path), vis_img)

        # 保存检测txt
        if args.save_txt:
            txt_path = output_dir / "labels" / (img_path.stem + ".txt")
            txt_path.parent.mkdir(parents=True, exist_ok=True)
            save_detection_txt(detections, str(txt_path), orig_shape)

        # 显示实时结果
        if args.show:
            vis_img = draw_detections(image, detections)
            cv2.imshow("Water Rescue Detection", vis_img)
            key = cv2.waitKey(1) & 0xFF
            if key == 27 or key == ord("q"):  # ESC或q退出
                logger.info("用户中断显示")
                break

        # 打印进度
        if (idx + 1) % 10 == 0 or (idx + 1) == len(image_paths):
            logger.info(
                f"进度: [{idx + 1}/{len(image_paths)}] "
                f"{img_path.name}: {num_det}个检测, "
                f"耗时{infer_time:.3f}s"
            )

    # 关闭显示窗口
    if args.show:
        cv2.destroyAllWindows()

    return all_results


def run_predict_video(
    model: torch.nn.Module,
    source: str,
    args,
    device: torch.device,
    sahi_infer=None,
) -> List[Dict]:
    """对视频或摄像头执行推理

    Args:
        model: 检测模型
        source: 视频文件路径或摄像头ID
        args: 命令行参数
        device: 推理设备
        sahi_infer: SAHI推理模块

    Returns:
        检测结果列表
    """
    from models.detector.config import CLASS_LABELS_CN, CLASS_ID_MAP

    save_img = args.save_img and not args.no_save_img
    output_dir = Path(args.output)

    # 打开视频源
    is_camera = source.isdigit()
    if is_camera:
        cap = cv2.VideoCapture(int(source))
        logger.info(f"打开摄像头: {source}")
    else:
        cap = cv2.VideoCapture(source)
        logger.info(f"打开视频: {source}")

    if not cap.isOpened():
        raise RuntimeError(f"无法打开视频源: {source}")

    # 获取视频信息
    fps = cap.get(cv2.CAP_PROP_FPS)
    frame_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    logger.info(f"视频信息: {frame_w}x{frame_h}, {fps:.1f}FPS, 共{total_frames}帧")

    # 视频写入器
    video_writer = None
    if save_img and not is_camera:
        video_save_path = output_dir / "video_result.mp4"
        video_save_path.parent.mkdir(parents=True, exist_ok=True)
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        video_writer = cv2.VideoWriter(str(video_save_path), fourcc, fps, (frame_w, frame_h))
        logger.info(f"视频将保存到: {video_save_path}")

    all_results = []
    frame_idx = 0
    total_time = 0.0
    total_detections = 0

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            frame_idx += 1
            orig_shape = frame.shape[:2]

            # 推理
            t_start = time.time()
            detections, _ = predict_single_image(
                model, frame, args.img_size, device, sahi_infer
            )
            t_end = time.time()
            infer_time = t_end - t_start
            total_time += infer_time

            num_det = len(detections)
            total_detections += num_det

            # 保存结果信息
            result_info = {
                "frame_idx": frame_idx,
                "image_shape": list(orig_shape),
                "num_detections": num_det,
                "inference_time": round(infer_time, 4),
                "detections": [],
            }
            for det in detections:
                x1, y1, x2, y2, conf, cls_id = det
                cls_id = int(cls_id)
                result_info["detections"].append({
                    "class_id": cls_id,
                    "class_name": CLASS_ID_MAP.get(cls_id, str(cls_id)),
                    "class_name_cn": CLASS_LABELS_CN.get(cls_id, str(cls_id)),
                    "bbox_xyxy": [round(float(x1), 2), round(float(y1), 2),
                                  round(float(x2), 2), round(float(y2), 2)],
                    "confidence": round(float(conf), 4),
                })
            all_results.append(result_info)

            # 绘制检测结果
            vis_frame = draw_detections(frame, detections)

            # 写入视频
            if video_writer is not None:
                video_writer.write(vis_frame)

            # 显示实时结果
            if args.show:
                cv2.imshow("Water Rescue Detection", vis_frame)
                key = cv2.waitKey(1) & 0xFF
                if key == 27 or key == ord("q"):  # ESC或q退出
                    logger.info("用户中断显示")
                    break

            # 打印进度
            if frame_idx % 30 == 0:
                logger.info(
                    f"帧: {frame_idx}/{total_frames if total_frames > 0 else '?'} "
                    f"检测数: {num_det}, 耗时: {infer_time:.3f}s"
                )

    finally:
        cap.release()
        if video_writer is not None:
            video_writer.release()
        if args.show:
            cv2.destroyAllWindows()

    logger.info(f"视频推理完成: 共{frame_idx}帧, 平均{total_time / max(frame_idx, 1):.3f}s/帧")

    return all_results


def save_summary_json(all_results: List[Dict], output_dir: str, source: str) -> None:
    """保存汇总JSON文件

    Args:
        all_results: 所有检测结果
        output_dir: 输出目录
        source: 输入源
    """
    from models.detector.config import CLASS_LABELS_CN, CLASS_ID_MAP

    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    # 统计信息
    total_images = len(all_results)
    total_detections = sum(r["num_detections"] for r in all_results)
    total_infer_time = sum(r["inference_time"] for r in all_results)

    # 按类别统计
    class_stats = {}
    for r in all_results:
        for det in r["detections"]:
            cls_id = det["class_id"]
            cls_name = det["class_name"]
            if cls_name not in class_stats:
                class_stats[cls_name] = {
                    "class_id": cls_id,
                    "class_name_cn": CLASS_LABELS_CN.get(cls_id, str(cls_id)),
                    "count": 0,
                }
            class_stats[cls_name]["count"] += 1

    summary = {
        "source": source,
        "total_images": total_images,
        "total_detections": total_detections,
        "total_inference_time": round(total_infer_time, 4),
        "avg_inference_time": round(total_infer_time / max(total_images, 1), 4),
        "fps": round(1.0 / (total_infer_time / max(total_images, 1)), 2) if total_infer_time > 0 else 0,
        "class_statistics": class_stats,
        "results": all_results,
    }

    json_path = output_path / "predictions.json"
    with open(str(json_path), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    logger.info(f"汇总结果已保存: {json_path}")


def print_summary(all_results: List[Dict], source: str) -> None:
    """打印统计信息

    Args:
        all_results: 所有检测结果
        source: 输入源
    """
    from models.detector.config import CLASS_LABELS_CN, CLASS_ID_MAP

    total_images = len(all_results)
    total_detections = sum(r["num_detections"] for r in all_results)
    total_infer_time = sum(r["inference_time"] for r in all_results)

    # 按类别统计
    class_stats = {}
    for r in all_results:
        for det in r["detections"]:
            cls_id = det["class_id"]
            cls_name = det["class_name"]
            if cls_name not in class_stats:
                class_stats[cls_name] = 0
            class_stats[cls_name] += 1

    avg_time = total_infer_time / max(total_images, 1)
    fps = 1.0 / avg_time if avg_time > 0 else 0

    print("\n" + "=" * 60)
    print("推理结果统计")
    print("=" * 60)
    print(f"输入源:       {source}")
    print(f"图像数量:     {total_images}")
    print(f"检测总数:     {total_detections}")
    print(f"总推理时间:   {total_infer_time:.2f}s")
    print(f"平均推理时间: {avg_time:.4f}s/图")
    print(f"推理FPS:      {fps:.1f}")
    print("-" * 60)
    print("各类别检测数量:")
    for cls_name, count in sorted(class_stats.items(), key=lambda x: x[1], reverse=True):
        cls_id = CLASS_ID_MAP.get(cls_name, None)
        cls_cn = CLASS_LABELS_CN.get(cls_id, "") if cls_id is not None else ""
        print(f"  {cls_cn}({cls_name}): {count}")
    print("=" * 60)


def main():
    """推理主函数"""
    args = parse_args()

    # ---- 设备 ----
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        logger.warning(f"CUDA不可用，切换到CPU推理")
        device = torch.device("cpu")
    else:
        device = torch.device(args.device)
    logger.info(f"推理设备: {device}")

    # ---- 查找权重 ----
    try:
        weights_path = find_weights(args.weights)
    except FileNotFoundError as e:
        logger.error(str(e))
        sys.exit(1)

    # ---- 加载模型 ----
    model = load_model(weights_path, device, conf=args.conf, iou=args.iou)

    # ---- SAHI模块 ----
    sahi_infer = None
    if args.sahi:
        from models.sahi.slice_inference import SAHIInference
        sahi_infer = SAHIInference(
            model=model,
            slice_size=args.sahi_size,
            overlap_ratio=args.sahi_overlap,
            conf_threshold=args.conf,
            enabled=True,
        )
        logger.info(f"SAHI切片推理已启用: 切片大小={args.sahi_size}, 重叠比例={args.sahi_overlap}")

    # ---- 创建输出目录 ----
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)
    logger.info(f"输出目录: {output_dir}")

    # ---- 判断输入源类型并执行推理 ----
    if is_video_source(args.source):
        # 视频或摄像头
        all_results = run_predict_video(model, args.source, args, device, sahi_infer)
    else:
        # 图片或文件夹
        try:
            image_paths = collect_image_paths(args.source)
        except (ValueError, FileNotFoundError) as e:
            logger.error(str(e))
            sys.exit(1)

        all_results = run_predict_images(model, image_paths, args, device, sahi_infer)

    # ---- 保存汇总JSON ----
    if all_results:
        save_summary_json(all_results, args.output, args.source)
        print_summary(all_results, args.source)
    else:
        logger.warning("未获得任何推理结果")

    logger.info("推理完成！")


if __name__ == "__main__":
    main()