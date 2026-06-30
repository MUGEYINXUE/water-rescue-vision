import json
import os
import shutil
from pathlib import Path
from collections import defaultdict

DATABASE_DIR = Path(r"D:\0硕士\研1\2025_2026\智能建造大赛\project\database")
IMAGES_DIR = DATABASE_DIR / "images"
ANNOTATION_FILE = DATABASE_DIR / "annotations_subset_1fps.json"
OUTPUT_DIR = DATABASE_DIR / "mobdrone_yolo"

CATEGORY_MAP = {
    1: 0,
    2: 1,
    3: 2,
    4: 3,
    5: 4,
}

CATEGORY_NAMES = {
    1: "person",
    2: "boat",
    3: "surfboard",
    4: "wood",
    5: "life_buoy",
}

with open(ANNOTATION_FILE) as f:
    coco = json.load(f)

img_id_to_info = {img["id"]: img for img in coco["images"]}

img_to_anns = defaultdict(list)
for ann in coco["annotations"]:
    img_to_anns[ann["image_id"]].append(ann)

for split_prefix, split_name in [("DJI_0915", "train"), ("DJI_0804", "val")]:
    split_img_dir = OUTPUT_DIR / "images" / split_name
    split_lbl_dir = OUTPUT_DIR / "labels" / split_name
    split_img_dir.mkdir(parents=True, exist_ok=True)
    split_lbl_dir.mkdir(parents=True, exist_ok=True)

    count_img = 0
    count_ann = 0

    for img in coco["images"]:
        if not img["file_name"].startswith(split_prefix):
            continue

        src_img = IMAGES_DIR / img["file_name"]
        if not src_img.exists():
            continue

        dst_img = split_img_dir / img["file_name"]
        shutil.copy2(str(src_img), str(dst_img))

        anns = img_to_anns.get(img["id"], [])
        img_w = img["width"]
        img_h = img["height"]

        yolo_lines = []
        for ann in anns:
            cat_id = ann["category_id"]
            mapped_id = CATEGORY_MAP.get(cat_id)
            if mapped_id is None:
                continue

            x, y, w, h = ann["bbox"]
            cx = (x + w / 2) / img_w
            cy = (y + h / 2) / img_h
            nw = w / img_w
            nh = h / img_h

            cx = max(0.0, min(1.0, cx))
            cy = max(0.0, min(1.0, cy))
            nw = max(0.0, min(1.0, nw))
            nh = max(0.0, min(1.0, nh))

            yolo_lines.append(f"{mapped_id} {cx:.6f} {cy:.6f} {nw:.6f} {nh:.6f}")
            count_ann += 1

        lbl_name = img["file_name"].rsplit(".", 1)[0] + ".txt"
        with open(split_lbl_dir / lbl_name, "w") as f:
            f.write("\n".join(yolo_lines))

        count_img += 1

    print(f"{split_name}: {count_img}张图, {count_ann}条标注")

class_names_yaml = {v: CATEGORY_NAMES[k] for k, v in CATEGORY_MAP.items()}
yaml_content = f"""path: {OUTPUT_DIR.as_posix()}
train: images/train
val: images/val

nc: {len(CATEGORY_MAP)}
names: {list(class_names_yaml.values())}
"""
with open(OUTPUT_DIR / "dataset.yaml", "w", encoding="utf-8") as f:
    f.write(yaml_content)

print(f"\n数据集已准备: {OUTPUT_DIR}")
print(f"dataset.yaml 已生成")