import cv2
import json
import os
import numpy as np
from pathlib import Path
from collections import defaultdict

VIDEO_DIR = Path(__file__).parent / "video_split_fullhd"
OUTPUT_DIR = Path(__file__).parent / "images"
ANNOTATION_FILE = Path(__file__).parent / "annotations_5_custom_classes.json"
FPS_SAMPLE = 1

OUTPUT_DIR.mkdir(exist_ok=True)

with open(ANNOTATION_FILE) as f:
    coco = json.load(f)

video_to_filenames = defaultdict(set)
for img in coco["images"]:
    fname = img["file_name"]
    parts = fname.rsplit("_", 1)
    if len(parts) == 2:
        video_name = parts[0]
        video_to_filenames[video_name].add(fname)

existing = {f.name for f in OUTPUT_DIR.glob("*.PNG")}
print(f"已存在图片: {len(existing)}张")

video_files = sorted(VIDEO_DIR.glob("*.mp4"))
total_extracted = 0

for video_path in video_files:
    video_stem = video_path.stem
    if video_stem not in video_to_filenames:
        continue
    
    valid_names = video_to_filenames[video_stem]
    needed = valid_names - existing
    if not needed:
        continue
    
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        continue
    
    fps = cap.get(cv2.CAP_PROP_FPS)
    interval = int(fps / FPS_SAMPLE)
    if interval < 1:
        interval = 1
    
    extracted = 0
    frame_idx = 0
    
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        if frame_idx % interval == 0:
            fname = f"{video_stem}_{frame_idx:06d}.PNG"
            if fname in needed:
                out_path = str(OUTPUT_DIR / fname)
                _, buf = cv2.imencode(".png", frame)
                with open(out_path, "wb") as f:
                    buf.tofile(f)
                extracted += 1
        frame_idx += 1
    
    cap.release()
    total_extracted += extracted
    print(f"  {video_path.name}: +{extracted}张")

total_files = len(list(OUTPUT_DIR.glob("*.PNG")))
total_size = sum(f.stat().st_size for f in OUTPUT_DIR.glob("*.PNG"))
print(f"\n=== 完成 ===")
print(f"本次新增: {total_extracted}张")
print(f"总图片: {total_files}张")
print(f"总大小: {total_size/1024/1024/1024:.1f}GB")