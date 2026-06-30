"""分析1fps子集标注文件"""
import json
from collections import Counter, defaultdict

with open(r"D:/0硕士/研1/2025_2026/智能建造大赛/project/database/annotations_subset_1fps.json", "r") as f:
    data = json.load(f)

cat_map = {c["id"]: c["name"] for c in data["categories"]}
class_counts = Counter(ann["category_id"] for ann in data["annotations"])
print("1fps subset - Class distribution:")
for cid, count in sorted(class_counts.items()):
    cname = cat_map.get(cid, "unknown")
    print(f"  {cname} (id={cid}): {count}")
print(f"Total images: {len(data['images'])}")
print(f"Total annotations: {len(data['annotations'])}")

# Check which videos have surfboard/life_buoy
img_map = {img["id"]: img for img in data["images"]}
img_ids_surfboard = set()
img_ids_lifebuoy = set()
for ann in data["annotations"]:
    cname = cat_map.get(ann["category_id"])
    if cname == "surfboard":
        img_ids_surfboard.add(ann["image_id"])
    elif cname == "life_buoy":
        img_ids_lifebuoy.add(ann["image_id"])

print(f"Images with surfboard: {len(img_ids_surfboard)}")
print(f"Images with life_buoy: {len(img_ids_lifebuoy)}")

# Video distribution
all_video_frames = defaultdict(int)
for img in data["images"]:
    fn = img.get("file_name", "")
    parts = fn.replace(".png", "").replace(".PNG", "").split("_")
    if len(parts) >= 4:
        vname = "_".join(parts[:4])
    else:
        vname = fn
    all_video_frames[vname] += 1

print(f"Videos: {len(all_video_frames)}")
for vname, count in sorted(all_video_frames.items()):
    print(f"  {vname}: {count}")

# Per-video class distribution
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

print("\nPer-video class distribution:")
for vname in sorted(video_class_counts.keys()):
    counts = video_class_counts[vname]
    parts_str = ", ".join(f"{cname}:{cnt}" for cname, cnt in sorted(counts.items()))
    print(f"  {vname}: {parts_str}")