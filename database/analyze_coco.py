"""分析COCO标注文件，统计类别分布和视频来源"""
import json
from collections import Counter, defaultdict
from pathlib import Path

ANNOTATION_FILE = Path(__file__).parent / "annotations_5_custom_classes.json"

with open(ANNOTATION_FILE, "r") as f:
    data = json.load(f)

# 分析类别
cats = [(c["id"], c["name"]) for c in data["categories"]]
print("Categories:", cats)

# 统计每个类别的实例数
cat_map = {c["id"]: c["name"] for c in data["categories"]}
class_counts = Counter(ann["category_id"] for ann in data["annotations"])
print("\nClass distribution:")
for cid, count in sorted(class_counts.items()):
    cname = cat_map.get(cid, "unknown")
    print(f"  {cname} (id={cid}): {count}")

# 找出包含surfboard和life_buoy的图像
img_ids_surfboard = set()
img_ids_lifebuoy = set()
for ann in data["annotations"]:
    cname = cat_map.get(ann["category_id"])
    if cname == "surfboard":
        img_ids_surfboard.add(ann["image_id"])
    elif cname == "life_buoy":
        img_ids_lifebuoy.add(ann["image_id"])

print(f"\nImages with surfboard: {len(img_ids_surfboard)}")
print(f"Images with life_buoy: {len(img_ids_lifebuoy)}")

# 找出这些图像对应的视频/帧信息
img_map = {img["id"]: img for img in data["images"]}
video_frames = defaultdict(list)
for img_id in img_ids_surfboard | img_ids_lifebuoy:
    img_info = img_map[img_id]
    file_name = img_info.get("file_name", "")
    parts = file_name.replace(".png", "").replace(".PNG", "").split("_")
    if len(parts) >= 4:
        video_name = "_".join(parts[:4])
    else:
        video_name = file_name
    video_frames[video_name].append(file_name)

print("\nVideos containing surfboard/life_buoy:")
for vname, frames in sorted(video_frames.items()):
    print(f"  {vname}: {len(frames)} frames")

# 总图像数和视频数
total_images = len(data["images"])
total_annotations = len(data["annotations"])
print(f"\nTotal images: {total_images}")
print(f"Total annotations: {total_annotations}")

# 分析所有图像的视频来源
all_video_frames = defaultdict(int)
for img in data["images"]:
    fn = img.get("file_name", "")
    parts = fn.replace(".png", "").replace(".PNG", "").split("_")
    if len(parts) >= 4:
        vname = "_".join(parts[:4])
    else:
        vname = fn
    all_video_frames[vname] += 1

print(f"\nAll videos in annotation file: {len(all_video_frames)}")
for vname, count in sorted(all_video_frames.items()):
    print(f"  {vname}: {count} images")

# 分析每个视频的类别分布
print("\n=== Per-video class distribution ===")
video_class_counts = defaultdict(lambda: Counter())
for ann in data["annotations"]:
    img_info = img_map[ann["image_id"]]
    fn = img_info.get("file_name", "")
    parts = fn.replace(".png", "").replace(".PNG", "").split("_")
    if len(parts) >= 4:
        vname = "_".join(parts[:4])
    else:
        vname = fn
    cname = cat_map.get(ann["category_id"], "unknown")
    video_class_counts[vname][cname] += 1

for vname in sorted(video_class_counts.keys()):
    counts = video_class_counts[vname]
    parts = [f"{cname}:{cnt}" for cname, cnt in sorted(counts.items())]
    print(f"  {vname}: {', '.join(parts)}")