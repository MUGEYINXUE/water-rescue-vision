"""验证增强版数据集的类别分布和完整性"""
import os
from pathlib import Path
from collections import Counter

DATASET_DIR = Path(r"D:\0硕士\研1\2025_2026\智能建造大赛\project\database\mobdrone_yolo_enhanced")
CLASS_NAMES = ["person", "boat", "surfboard", "wood", "life_buoy"]

print("=" * 60)
print("增强版数据集验证")
print("=" * 60)

# 1. 基本结构
print("\n[1] 目录结构:")
for item in sorted(DATASET_DIR.rglob("*")):
    if item.is_dir():
        n_files = len(list(item.iterdir()))
        print(f"  {item.relative_to(DATASET_DIR)}: {n_files} files")

# 2. dataset.yaml
yaml_path = DATASET_DIR / "dataset.yaml"
if yaml_path.exists():
    print(f"\n[2] dataset.yaml:")
    print(yaml_path.read_text(encoding="utf-8"))

# 3. 逐split详细统计
print("[3] 逐split类别分布:")
total_counts = Counter()
for split_name in ["train", "val"]:
    img_dir = DATASET_DIR / "images" / split_name
    lbl_dir = DATASET_DIR / "labels" / split_name

    n_imgs = len(list(img_dir.glob("*"))) if img_dir.exists() else 0
    n_lbls = len(list(lbl_dir.glob("*.txt"))) if lbl_dir.exists() else 0

    # 统计类别
    class_counts = Counter()
    n_empty_labels = 0
    n_total_boxes = 0

    for lbl_file in sorted(lbl_dir.glob("*.txt")):
        with open(lbl_file, "r") as f:
            lines = [l.strip() for l in f if l.strip()]
        if not lines:
            n_empty_labels += 1
        for line in lines:
            parts = line.split()
            if parts:
                cls_id = int(parts[0])
                class_counts[cls_id] += 1
                n_total_boxes += 1

    print(f"\n  {split_name}:")
    print(f"    图像数: {n_imgs}")
    print(f"    标签数: {n_lbls}")
    print(f"    总bbox数: {n_total_boxes}")
    print(f"    空标签数: {n_empty_labels}")
    print(f"    类别分布:")
    for cid in sorted(class_counts.keys()):
        print(f"      {CLASS_NAMES[cid]} (id={cid}): {class_counts[cid]}")
        total_counts[cid] += class_counts[cid]

    # 检查图像-标签对应
    img_stems = {f.stem for f in img_dir.glob("*")}
    lbl_stems = {f.stem for f in lbl_dir.glob("*.txt")}
    missing_lbl = img_stems - lbl_stems
    missing_img = lbl_stems - img_stems
    if missing_lbl:
        print(f"    缺少标签的图像: {len(missing_lbl)}")
    if missing_img:
        print(f"    缺少图像的标签: {len(missing_img)}")

# 4. 总体统计
print(f"\n[4] 总体统计:")
print(f"  总类别分布:")
for cid in sorted(total_counts.keys()):
    print(f"    {CLASS_NAMES[cid]}: {total_counts[cid]}")

# 5. 与原始数据集对比
print(f"\n[5] 与原始数据集对比:")
print(f"  原始数据集 (mobdrone_yolo):")
print(f"    train: 2887张, person:2153, boat:654, surfboard:0, wood:223, life_buoy:0")
print(f"    val: 1305张, person:1601, boat:744, surfboard:68, wood:339, life_buoy:360")
print(f"  增强数据集 (mobdrone_yolo_enhanced):")
for split_name in ["train", "val"]:
    lbl_dir = DATASET_DIR / "labels" / split_name
    class_counts = Counter()
    for lbl_file in lbl_dir.glob("*.txt"):
        with open(lbl_file, "r") as f:
            for line in f:
                parts = line.strip().split()
                if parts:
                    class_counts[int(parts[0])] += 1
    img_dir = DATASET_DIR / "images" / split_name
    n_imgs = len(list(img_dir.glob("*")))
    parts_str = ", ".join(f"{CLASS_NAMES[cid]}:{class_counts.get(cid, 0)}" for cid in range(5))
    print(f"    {split_name}: {n_imgs}张, {parts_str}")

# 6. 磁盘空间
import shutil
total, used, free = shutil.disk_usage("D:/")
dataset_size = sum(f.stat().st_size for f in DATASET_DIR.rglob("*") if f.is_file())
print(f"\n[6] 磁盘空间:")
print(f"  数据集大小: {dataset_size/1024**3:.2f}GB")
print(f"  磁盘剩余: {free/1024**3:.1f}GB")