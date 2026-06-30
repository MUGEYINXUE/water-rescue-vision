"""
增强版MOBDrone数据集构建脚本 v3

核心改进：
1. 重新划分train/val，确保surfboard和life_buoy类别在train和val中都有样本
2. 从视频中额外抽取包含surfboard/life_buoy的帧（提高采样密度）
3. 按视频分段名称划分split，避免数据泄露
4. COCO标注转YOLO格式
5. 使用硬链接节省磁盘空间

原始问题：
- surfboard: 训练集0实例，验证集68实例
- life_buoy: 训练集0实例，验证集360实例
原因：所有DJI_0804系列视频（含surfboard/life_buoy）被全部分到val

帧文件名格式: DJI_0804_0012_50m_1_000000.PNG
  - 视频分段名: DJI_0804_0012_50m_1 (对应视频文件 DJI_0804_0012_50m_1.mp4)
  - 帧号: 000000
"""

import json
import os
import shutil
import cv2
from pathlib import Path
from collections import Counter, defaultdict

# ============ 配置 ============
DATABASE_DIR = Path(r"D:\0硕士\研1\2025_2026\智能建造大赛\project\database")
VIDEO_DIR = DATABASE_DIR / "video_split_fullhd"
IMAGES_DIR = DATABASE_DIR / "images"
COCO_FILE = DATABASE_DIR / "annotations_5_custom_classes.json"
COCO_1FPS_FILE = DATABASE_DIR / "annotations_subset_1fps.json"
OUTPUT_DIR = DATABASE_DIR / "mobdrone_yolo_enhanced"

# 类别映射：COCO ID -> YOLO ID
CATEGORY_MAP = {1: 0, 2: 1, 3: 2, 4: 3, 5: 4}
CATEGORY_NAMES = {1: "person", 2: "boat", 3: "surfboard", 4: "wood", 5: "life_buoy"}

# 稀有类别
RARE_CATEGORIES = {"surfboard", "life_buoy"}

# Train/Val划分比例
TRAIN_RATIO = 0.7


def get_video_segment_name(filename: str) -> str:
    """从帧文件名提取视频分段名称

    帧文件名格式:
      - DJI_0804_0012_50m_1_000000.PNG -> DJI_0804_0012_50m_1
      - DJI_0915_0001_40m_000000.PNG -> DJI_0915_0001_40m
    """
    name = filename.replace(".png", "").replace(".PNG", "")
    parts = name.split("_")
    # 最后一个部分是帧号（6位数字），去掉它
    if len(parts) >= 5 and parts[-1].isdigit():
        return "_".join(parts[:-1])
    return name


def get_video_group(video_segment_name: str) -> str:
    """获取视频组（DJI_0804或DJI_0915）"""
    if video_segment_name.startswith("DJI_0804"):
        return "DJI_0804"
    elif video_segment_name.startswith("DJI_0915"):
        return "DJI_0915"
    return "unknown"


def get_base_video_name(video_segment_name: str) -> str:
    """获取基础视频名（不含分段号）
    DJI_0804_0012_50m_1 -> DJI_0804_0012_50m
    DJI_0915_0001_40m -> DJI_0915_0001_40m
    """
    parts = video_segment_name.split("_")
    if len(parts) >= 5 and parts[-1].isdigit() and len(parts[-1]) == 1:
        return "_".join(parts[:-1])
    return video_segment_name


def analyze_coco_annotations(coco_data: dict) -> dict:
    """分析COCO标注，返回各类统计信息"""
    cat_map = {c["id"]: c["name"] for c in coco_data["categories"]}
    img_map = {img["id"]: img for img in coco_data["images"]}

    video_class_counts = defaultdict(lambda: Counter())
    video_images = defaultdict(list)
    rare_segments = set()
    rare_base_videos = set()

    for ann in coco_data["annotations"]:
        img_info = img_map[ann["image_id"]]
        fn = img_info.get("file_name", "")
        seg_name = get_video_segment_name(fn)
        cname = cat_map.get(ann["category_id"], "unknown")
        video_class_counts[seg_name][cname] += 1

        if cname in RARE_CATEGORIES:
            rare_segments.add(seg_name)
            rare_base_videos.add(get_base_video_name(seg_name))

    for img in coco_data["images"]:
        fn = img.get("file_name", "")
        seg_name = get_video_segment_name(fn)
        video_images[seg_name].append(img)

    return {
        "cat_map": cat_map,
        "img_map": img_map,
        "video_class_counts": video_class_counts,
        "video_images": video_images,
        "rare_segments": rare_segments,
        "rare_base_videos": rare_base_videos,
    }


def split_videos_by_group(
    segment_names: list,
    rare_segments: set,
    rare_base_videos: set,
    video_class_counts: dict,
) -> dict:
    """按视频分段划分train/val"""
    base_to_segments = defaultdict(list)
    for seg_name in segment_names:
        base_name = get_base_video_name(seg_name)
        base_to_segments[base_name].append(seg_name)

    groups = defaultdict(list)
    for base_name, segs in base_to_segments.items():
        group = get_video_group(base_name)
        groups[group].append((base_name, segs))

    train_segments = set()
    val_segments = set()

    for group_name, base_videos in sorted(groups.items()):
        rare_bases = [(bn, segs) for bn, segs in base_videos if bn in rare_base_videos]
        non_rare_bases = [(bn, segs) for bn, segs in base_videos if bn not in rare_base_videos]

        if len(rare_bases) > 0:
            # 按surfboard实例数排序，选含surfboard最少的到val
            # 但确保val中至少有一个含surfboard的视频分段
            rare_bases_sorted = sorted(
                rare_bases,
                key=lambda x: sum(
                    cnt for cname, cnt in video_class_counts.get(
                        x[1][0], Counter()
                    ).items()
                    if cname == "surfboard"
                ),
            )

            # 找出含surfboard的基础视频
            surfboard_bases = []
            non_surf_rare_bases = []
            for bn, segs in rare_bases_sorted:
                has_surf = any(
                    video_class_counts.get(seg, Counter()).get("surfboard", 0) > 0
                    for seg in segs
                )
                if has_surf:
                    surfboard_bases.append((bn, segs))
                else:
                    non_surf_rare_bases.append((bn, segs))

            # 至少1个含surfboard的视频到val（选最少的）
            n_val_rare = max(1, len(rare_bases) // 4)
            val_count = 0

            # 先分配含surfboard最少的到val
            if surfboard_bases:
                val_segments.update(surfboard_bases[0][1])
                train_segments.update(surfboard_bases[0][1])  # 先加到train
                # 然后从train移到val
                train_segments -= set(surfboard_bases[0][1])
                val_count += 1

            # 剩余含surfboard的到train
            for bn, segs in surfboard_bases[1:]:
                train_segments.update(segs)

            # 非surfboard稀有视频按比例分配
            for i, (bn, segs) in enumerate(non_surf_rare_bases):
                if val_count < n_val_rare:
                    val_segments.update(segs)
                    val_count += 1
                else:
                    train_segments.update(segs)

        n_total = len(non_rare_bases)
        n_train = int(n_total * TRAIN_RATIO)
        non_rare_sorted = sorted(non_rare_bases, key=lambda x: x[0])
        for i, (bn, segs) in enumerate(non_rare_sorted):
            if i < n_train:
                train_segments.update(segs)
            else:
                val_segments.update(segs)

    return {"train": train_segments, "val": val_segments}


def extract_specific_frames_from_video(
    video_path: Path,
    output_dir: Path,
    video_stem: str,
    target_frame_indices: set,
) -> int:
    """从视频中抽取指定帧号的帧"""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        print(f"  无法打开: {video_path.name}")
        return 0

    extracted = 0
    frame_idx = 0

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        if frame_idx in target_frame_indices:
            fname = f"{video_stem}_{frame_idx:06d}.PNG"
            out_path = str(output_dir / fname)
            if not os.path.exists(out_path):
                _, buf = cv2.imencode(".png", frame)
                with open(out_path, "wb") as f:
                    buf.tofile(f)
            extracted += 1

        frame_idx += 1

    cap.release()
    return extracted


def coco_bbox_to_yolo(bbox: list, img_w: int, img_h: int) -> list:
    """COCO bbox [x,y,w,h] -> YOLO [cx,cy,w,h] 归一化坐标"""
    x, y, w, h = bbox
    cx = (x + w / 2) / img_w
    cy = (y + h / 2) / img_h
    nw = w / img_w
    nh = h / img_h
    cx = max(0.0, min(1.0, cx))
    cy = max(0.0, min(1.0, cy))
    nw = max(0.0, min(1.0, nw))
    nh = max(0.0, min(1.0, nh))
    return [cx, cy, nw, nh]


def build_yolo_labels(
    coco_data: dict,
    img_ids: set,
    split_name: str,
    output_dir: Path,
    img_map: dict,
) -> tuple:
    """为指定split生成YOLO格式标注"""
    lbl_dir = output_dir / "labels" / split_name
    lbl_dir.mkdir(parents=True, exist_ok=True)

    img_to_anns = defaultdict(list)
    for ann in coco_data["annotations"]:
        if ann["image_id"] in img_ids:
            img_to_anns[ann["image_id"]].append(ann)

    count_img = 0
    count_ann = 0
    class_counts = Counter()

    for img_id in sorted(img_ids):
        img_info = img_map[img_id]
        fn = img_info["file_name"]
        img_w = img_info["width"]
        img_h = img_info["height"]

        anns = img_to_anns.get(img_id, [])
        yolo_lines = []

        for ann in anns:
            cat_id = ann["category_id"]
            mapped_id = CATEGORY_MAP.get(cat_id)
            if mapped_id is None:
                continue

            yolo_bbox = coco_bbox_to_yolo(ann["bbox"], img_w, img_h)
            yolo_lines.append(
                f"{mapped_id} {yolo_bbox[0]:.6f} {yolo_bbox[1]:.6f} "
                f"{yolo_bbox[2]:.6f} {yolo_bbox[3]:.6f}"
            )
            count_ann += 1
            class_counts[mapped_id] += 1

        lbl_name = fn.rsplit(".", 1)[0] + ".txt"
        with open(lbl_dir / lbl_name, "w") as f:
            f.write("\n".join(yolo_lines))

        count_img += 1

    return count_img, count_ann, class_counts


def main():
    print("=" * 60)
    print("增强版MOBDrone数据集构建 v3")
    print("=" * 60)

    # ========== 1. 加载COCO标注 ==========
    print("\n[1/7] 加载COCO标注...")
    with open(COCO_FILE, "r") as f:
        coco_full = json.load(f)
    with open(COCO_1FPS_FILE, "r") as f:
        coco_1fps = json.load(f)

    analysis = analyze_coco_annotations(coco_full)
    cat_map = analysis["cat_map"]
    img_map = analysis["img_map"]
    video_class_counts = analysis["video_class_counts"]
    video_images = analysis["video_images"]
    rare_segments = analysis["rare_segments"]
    rare_base_videos = analysis["rare_base_videos"]

    print(f"  全量标注: {len(coco_full['images'])}张图, {len(coco_full['annotations'])}条标注")
    print(f"  1fps子集: {len(coco_1fps['images'])}张图, {len(coco_1fps['annotations'])}条标注")
    print(f"  视频分段数: {len(video_images)}")
    print(f"  含稀有类别的视频分段: {len(rare_segments)}个")
    print(f"  含稀有类别的基础视频: {len(rare_base_videos)}个")

    # ========== 2. 划分train/val ==========
    print("\n[2/7] 划分train/val（按视频分段，避免数据泄露）...")
    all_segment_names = list(video_images.keys())
    split = split_videos_by_group(
        all_segment_names, rare_segments, rare_base_videos, video_class_counts
    )

    print(f"  Train视频分段: {len(split['train'])}个")
    print(f"  Val视频分段: {len(split['val'])}个")

    for split_name, seg_set in [("train", split["train"]), ("val", split["val"])]:
        split_counts = Counter()
        for seg_name in seg_set:
            for cname, cnt in video_class_counts[seg_name].items():
                split_counts[cname] += cnt
        print(f"  {split_name} (全量COCO): {dict(split_counts)}")

    # ========== 3. 确定要抽取的帧 ==========
    print("\n[3/7] 确定帧抽取计划...")

    existing_filenames = set()
    for img in coco_1fps["images"]:
        existing_filenames.add(img["file_name"])

    # 找出含稀有类别标注的图像
    surfboard_img_ids = set()
    lifebuoy_img_ids = set()
    for ann in coco_full["annotations"]:
        cname = cat_map.get(ann["category_id"])
        if cname == "surfboard":
            surfboard_img_ids.add(ann["image_id"])
        elif cname == "life_buoy":
            lifebuoy_img_ids.add(ann["image_id"])

    # surfboard: 全部额外帧都抽取
    surf_extra = set()
    for img_id in surfboard_img_ids:
        fn = img_map[img_id]["file_name"]
        if fn not in existing_filenames:
            surf_extra.add(fn)

    # life_buoy: 2fps采样（每隔1帧取1帧）
    lb_extra_all = []
    for img_id in lifebuoy_img_ids:
        fn = img_map[img_id]["file_name"]
        if fn not in existing_filenames:
            lb_extra_all.append(fn)
    lb_extra_all.sort()

    lb_extra = set()
    for i, fn in enumerate(lb_extra_all):
        if i % 2 == 0:
            lb_extra.add(fn)

    extra_filenames = surf_extra | lb_extra
    print(f"  1fps子集帧数: {len(existing_filenames)}")
    print(f"  surfboard额外帧: {len(surf_extra)}")
    print(f"  life_buoy额外帧(2fps): {len(lb_extra)}")
    print(f"  总额外帧: {len(extra_filenames)}")
    print(f"  总帧数: {len(existing_filenames) + len(extra_filenames)}")

    # ========== 4. 清理旧输出目录 ==========
    print("\n[4/7] 清理旧输出目录...")
    if OUTPUT_DIR.exists():
        shutil.rmtree(OUTPUT_DIR)
        print(f"  已删除: {OUTPUT_DIR}")

    # ========== 5. 从视频抽取额外帧 + 复制已有帧 ==========
    print("\n[5/7] 构建数据集（复制已有帧 + 抽取额外帧）...")

    # 构建图像ID到split的映射
    img_id_to_split = {}
    for img in coco_full["images"]:
        fn = img["file_name"]
        seg_name = get_video_segment_name(fn)
        if seg_name in split["train"]:
            img_id_to_split[img["id"]] = "train"
        elif seg_name in split["val"]:
            img_id_to_split[img["id"]] = "val"

    # 按split分组图像ID
    all_filenames = existing_filenames | extra_filenames
    split_img_ids = {"train": set(), "val": set()}
    for img in coco_full["images"]:
        fn = img["file_name"]
        if fn not in all_filenames:
            continue
        s = img_id_to_split.get(img["id"])
        if s:
            split_img_ids[s].add(img["id"])

    # 创建split目录
    for split_name in ["train", "val"]:
        split_img_dir = OUTPUT_DIR / "images" / split_name
        split_img_dir.mkdir(parents=True, exist_ok=True)

    # 复制已有帧到对应split目录
    print("  复制已有1fps帧到split目录...")
    copied = 0
    for img_id in split_img_ids["train"] | split_img_ids["val"]:
        img_info = img_map[img_id]
        fn = img_info["file_name"]
        s = img_id_to_split[img_id]
        src = IMAGES_DIR / fn
        dst = OUTPUT_DIR / "images" / s / fn
        if src.exists() and not dst.exists():
            # 使用硬链接节省空间
            try:
                os.link(str(src), str(dst))
            except OSError:
                shutil.copy2(str(src), str(dst))
            copied += 1
    print(f"  已复制/硬链接: {copied}张")

    # 从视频抽取额外帧
    print("  从视频抽取额外帧...")
    video_files = sorted(VIDEO_DIR.glob("*.mp4"))
    video_file_map = {vf.stem: vf for vf in video_files}

    # 按视频分段分组额外帧
    extra_by_segment = defaultdict(set)
    for fn in extra_filenames:
        seg_name = get_video_segment_name(fn)
        extra_by_segment[seg_name].add(fn)

    total_extracted = 0
    for seg_name in sorted(extra_by_segment.keys()):
        vf = video_file_map.get(seg_name)
        if vf is None:
            print(f"  警告: 找不到视频文件 {seg_name}.mp4")
            continue

        needed = extra_by_segment[seg_name]

        # 确定该分段属于哪个split
        # 取该分段中任意一帧的split
        sample_fn = next(iter(needed))
        sample_img_id = None
        for img in coco_full["images"]:
            if img["file_name"] == sample_fn:
                sample_img_id = img["id"]
                break
        target_split = img_id_to_split.get(sample_img_id, "train")
        target_dir = OUTPUT_DIR / "images" / target_split

        # 从帧文件名中提取帧号
        target_frame_indices = set()
        for fn in needed:
            name = fn.replace(".PNG", "").replace(".png", "")
            parts = name.split("_")
            if parts[-1].isdigit():
                target_frame_indices.add(int(parts[-1]))

        n_extracted = extract_specific_frames_from_video(
            vf, target_dir, seg_name, target_frame_indices
        )
        total_extracted += n_extracted
        print(f"  {seg_name} -> {target_split}: 需要{len(needed)}帧, 抽取{n_extracted}张")

    print(f"  总额外抽取: {total_extracted}张")

    # ========== 6. 生成YOLO格式标注 ==========
    print("\n[6/7] 生成YOLO格式标注...")

    # 重新扫描实际存在的文件
    for split_name in ["train", "val"]:
        split_img_dir = OUTPUT_DIR / "images" / split_name
        existing_files = {f.name for f in split_img_dir.iterdir() if f.is_file()}

        # 重建该split的图像ID集合（只包含实际存在的文件）
        actual_img_ids = set()
        for img in coco_full["images"]:
            fn = img["file_name"]
            if fn in existing_files:
                actual_img_ids.add(img["id"])

        count_img, count_ann, class_counts = build_yolo_labels(
            coco_full, actual_img_ids, split_name, OUTPUT_DIR, img_map
        )

        print(f"  {split_name}: {count_img}张图, {count_ann}条标注")
        for cid in sorted(class_counts.keys()):
            cname = CATEGORY_NAMES.get(
                [k for k, v in CATEGORY_MAP.items() if v == cid][0], "unknown"
            )
            print(f"    {cname} (yolo_id={cid}): {class_counts[cid]}")

    # ========== 7. 生成dataset.yaml ==========
    print("\n[7/7] 生成dataset.yaml...")

    class_names_yaml = {v: CATEGORY_NAMES[k] for k, v in CATEGORY_MAP.items()}
    yaml_content = f"""path: {OUTPUT_DIR.as_posix()}
train: images/train
val: images/val

nc: {len(CATEGORY_MAP)}
names: {list(class_names_yaml.values())}
"""
    with open(OUTPUT_DIR / "dataset.yaml", "w", encoding="utf-8") as f:
        f.write(yaml_content)

    print(f"  dataset.yaml 已生成")

    # ========== 最终统计 ==========
    print("\n" + "=" * 60)
    print("增强版数据集构建完成！")
    print("=" * 60)
    print(f"输出目录: {OUTPUT_DIR}")

    total_counts = Counter()
    for split_name in ["train", "val"]:
        split_img_dir = OUTPUT_DIR / "images" / split_name
        n_imgs = len(list(split_img_dir.glob("*"))) if split_img_dir.exists() else 0

        # 统计标注
        lbl_dir = OUTPUT_DIR / "labels" / split_name
        for lbl_file in lbl_dir.glob("*.txt"):
            with open(lbl_file, "r") as f:
                for line in f:
                    parts = line.strip().split()
                    if parts:
                        total_counts[int(parts[0])] += 1

        print(f"  {split_name}: {n_imgs}张图")

    class_names_list = ["person", "boat", "surfboard", "wood", "life_buoy"]
    print(f"\n总类别分布:")
    for cid in sorted(total_counts.keys()):
        print(f"  {class_names_list[cid]} (yolo_id={cid}): {total_counts[cid]}")

    print("\n与原始数据集对比:")
    print("  原始: surfboard训练0实例, life_buoy训练0实例")
    print(f"  增强: surfboard总{total_counts.get(2, 0)}实例, life_buoy总{total_counts.get(4, 0)}实例")


if __name__ == "__main__":
    main()
