import json
from pathlib import Path

ANNOTATION_FILE = Path(r'D:\0硕士\研1\2025_2026\智能建造大赛\project\database\annotations_5_custom_classes.json')
IMAGES_DIR = Path(r'D:\0硕士\研1\2025_2026\智能建造大赛\project\database\images')

with open(ANNOTATION_FILE) as f:
    coco = json.load(f)

existing = {f.name for f in IMAGES_DIR.glob("*.PNG")}
print(f"已有图片: {len(existing)}")

sub_images = [img for img in coco["images"] if img["file_name"] in existing]
sub_img_ids = {img["id"] for img in sub_images}
sub_anns = [ann for ann in coco["annotations"] if ann["image_id"] in sub_img_ids]

sub_coco = {
    "images": sub_images,
    "annotations": sub_anns,
    "categories": coco["categories"]
}

out_path = Path(r'D:\0硕士\研1\2025_2026\智能建造大赛\project\database\annotations_subset_1fps.json')
with open(out_path, "w") as f:
    json.dump(sub_coco, f)

num_cats = len(coco["categories"])
print(f"子集标注: {len(sub_images)}张图, {len(sub_anns)}条标注, {num_cats}个类别")
for cat in coco["categories"]:
    count = sum(1 for a in sub_anns if a["category_id"] == cat["id"])
    print(f"  {cat['name']}: {count}条")

train_imgs = [img for img in sub_images if img["file_name"].startswith("DJI_0915")]
test_imgs = [img for img in sub_images if img["file_name"].startswith("DJI_0804")]
print(f"\n训练集(DJI_0915): {len(train_imgs)}张")
print(f"测试集(DJI_0804): {len(test_imgs)}张")