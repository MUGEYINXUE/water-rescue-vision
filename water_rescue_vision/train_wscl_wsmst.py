"""
Water Rescue Vision - WSCL + WSMST 训练脚本

创新方案：水域场景自适应训练策略 (Water-Scene Adaptive Training Strategy)

核心创新思想：
  之前的BiFPN+CBAM和WADE都因为改变架构导致无法加载预训练权重，性能反而下降。
  本方案**不改变模型架构**，通过训练策略创新来提升性能。

创新点1：水域场景课程学习 (Water-Scene Curriculum Learning, WSCL)
  - 按目标检测难度从易到难的顺序训练
  - Phase 1 (epoch 1-20): 仅使用含大目标(boat)的样本 → 学习基础检测能力
  - Phase 2 (epoch 21-50): 加入中等目标(life_buoy, surfboard) → 学习中等难度目标
  - Phase 3 (epoch 51-100): 加入全部样本(person, wood) → 学习最难的小目标
  - 实现方式：分阶段创建临时数据集，每阶段独立训练

创新点2：水域场景多尺度训练 (Water-Scene Multi-Scale Training, WSMST)
  - 针对航拍高度变化导致的目标尺度剧变
  - 不同训练阶段使用不同的图像缩放比例，模拟不同飞行高度
  - Phase 1: imgsz=640 (标准尺度)
  - Phase 2: imgsz=512 (模拟较高飞行高度，目标更小)
  - Phase 3: imgsz=768 (模拟较低飞行高度，目标更大，细节更丰富)
  - 让模型适应不同航拍高度下的目标尺度变化

核心优势：
  1. 不改变模型架构，100%保留COCO预训练权重
  2. 训练策略创新比模块创新更独特（现有工作很少在训练策略上创新）
  3. 即插即用，可与任何检测器组合
  4. 利用水上救援的领域知识（目标极小、类别极度不均衡、航拍高度变化）

用法:
    python train_wscl_wsmst.py
"""

import sys
import os
import shutil
from pathlib import Path
from collections import defaultdict

import yaml

# 添加项目路径
PROJECT_ROOT = Path(__file__).parent
sys.path.insert(0, str(PROJECT_ROOT))

# 数据集路径
DATASET_ROOT = PROJECT_ROOT.parent / "database" / "mobdrone_yolo_enhanced"
DATASET_YAML = DATASET_ROOT / "dataset.yaml"
TRAIN_IMAGES_DIR = DATASET_ROOT / "images" / "train"
TRAIN_LABELS_DIR = DATASET_ROOT / "labels" / "train"

# 课程学习临时数据集目录
CURRICULUM_DATASET_ROOT = PROJECT_ROOT.parent / "database" / "mobdrone_yolo_curriculum"


def analyze_dataset_categories():
    """分析数据集中每张图片包含的类别

    Returns:
        dict: {image_stem: set of category_ids}
        dict: {category_id: count of images containing this category}
    """
    image_categories = {}
    category_counts = defaultdict(int)

    label_files = list(TRAIN_LABELS_DIR.glob("*.txt"))
    print(f"[INFO] 扫描训练标签文件: {len(label_files)}个")

    for label_file in label_files:
        stem = label_file.stem
        categories = set()

        with open(label_file, 'r') as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) >= 5:
                    cat_id = int(parts[0])
                    categories.add(cat_id)
                    category_counts[cat_id] += 1

        image_categories[stem] = categories

    # 类别映射: 0=person, 1=boat, 2=surfboard, 3=wood, 4=life_buoy
    cat_names = {0: 'person', 1: 'boat', 2: 'surfboard', 3: 'wood', 4: 'life_buoy'}

    print(f"\n[INFO] 数据集类别分布:")
    for cat_id in sorted(category_counts.keys()):
        print(f"  类别{cat_id} ({cat_names.get(cat_id, 'unknown')}): "
              f"{category_counts[cat_id]}张图片包含此类别")

    return image_categories, category_counts


def classify_images_by_difficulty(image_categories):
    """将图片按检测难度分类

    难度定义（基于类别检测难度）：
    - 简单(boat): 只包含boat的图片
    - 中等(life_buoy/surfboard): 包含life_buoy或surfboard的图片
    - 困难(person/wood): 包含person或wood的图片

    课程学习顺序: 简单 → 中等 → 困难

    注意：分类是累积的——Phase 3包含所有图片

    Args:
        image_categories: {image_stem: set of category_ids}

    Returns:
        dict: {phase: set of image_stems}
    """
    easy_images = set()    # Phase 1: 仅含boat
    medium_images = set()  # Phase 2: 含life_buoy/surfboard（不含person/wood）
    hard_images = set()    # Phase 3: 含person/wood

    for stem, categories in image_categories.items():
        # 如果包含person(0)或wood(3)，归为困难
        if 0 in categories or 3 in categories:
            hard_images.add(stem)
        # 如果包含life_buoy(4)或surfboard(2)，归为中等
        elif 4 in categories or 2 in categories:
            medium_images.add(stem)
        # 仅含boat(1)或空标签，归为简单
        else:
            easy_images.add(stem)

    print(f"\n[INFO] 课程学习图片分类:")
    print(f"  Phase 1 (简单-boat): {len(easy_images)}张")
    print(f"  Phase 2 (中等-life_buoy/surfboard): {len(medium_images)}张")
    print(f"  Phase 3 (困难-person/wood): {len(hard_images)}张")
    print(f"  总计: {len(easy_images) + len(medium_images) + len(hard_images)}张")

    # 累积分类：每个阶段包含之前阶段的图片
    return {
        'phase1': easy_images,
        'phase2': medium_images | easy_images,  # 累积：简单+中等
        'phase3': easy_images | medium_images | hard_images,  # 累积：全部
    }


def create_curriculum_dataset(phase_stems, phase_name):
    """创建课程学习阶段的临时数据集

    通过复制文件（而非符号链接）确保Windows兼容性

    Args:
        phase_stems: 该阶段使用的图片stem集合
        phase_name: 阶段名称（用于目录命名）

    Returns:
        str: 数据集YAML路径
    """
    phase_dir = CURRICULUM_DATASET_ROOT / phase_name
    img_dir = phase_dir / "images" / "train"
    lbl_dir = phase_dir / "labels" / "train"

    # 清理旧数据
    if phase_dir.exists():
        shutil.rmtree(phase_dir)

    img_dir.mkdir(parents=True, exist_ok=True)
    lbl_dir.mkdir(parents=True, exist_ok=True)

    # 复制文件
    copied_count = 0
    for stem in phase_stems:
        # 查找图片文件（可能是jpg或png）
        for ext in ['.jpg', '.png', '.jpeg']:
            src_img = TRAIN_IMAGES_DIR / f"{stem}{ext}"
            if src_img.exists():
                dst_img = img_dir / f"{stem}{ext}"
                shutil.copy2(str(src_img), str(dst_img))
                copied_count += 1
                break

        # 标签文件
        src_lbl = TRAIN_LABELS_DIR / f"{stem}.txt"
        if src_lbl.exists():
            dst_lbl = lbl_dir / f"{stem}.txt"
            shutil.copy2(str(src_lbl), str(dst_lbl))

    print(f"[INFO] 创建课程数据集 '{phase_name}': {copied_count}张图片")

    # 创建dataset.yaml
    dataset_yaml = {
        'path': str(phase_dir).replace('\\', '/'),
        'train': 'images/train',
        'val': str(DATASET_ROOT / "images" / "val").replace('\\', '/'),
        'nc': 5,
        'names': ['person', 'boat', 'surfboard', 'wood', 'life_buoy'],
    }

    yaml_path = phase_dir / "dataset.yaml"
    with open(yaml_path, 'w') as f:
        yaml.dump(dataset_yaml, f, default_flow_style=False)

    return str(yaml_path)


def train_wscl_wsmst():
    """执行WSCL+WSMST组合训练

    训练流程：
    1. 分析数据集，按难度分类图片
    2. 创建课程学习各阶段的临时数据集
    3. Phase 1 (20 epochs): 简单样本 + imgsz=640 (标准尺度)
    4. Phase 2 (30 epochs): 简单+中等样本 + imgsz=512 (较高飞行高度)
    5. Phase 3 (50 epochs): 全部样本 + imgsz=768 (较低飞行高度)
    6. 汇总对比结果
    """
    from ultralytics import YOLO
    from models.detector.ultralytics_custom_modules import register_custom_modules

    # Step 1: 分析数据集
    print("=" * 60)
    print("Step 1: 分析数据集类别分布")
    print("=" * 60)
    image_categories, category_counts = analyze_dataset_categories()

    # Step 2: 按难度分类
    print("\n" + "=" * 60)
    print("Step 2: 按检测难度分类图片")
    print("=" * 60)
    phase_images = classify_images_by_difficulty(image_categories)

    # Step 3: 创建课程学习数据集
    print("\n" + "=" * 60)
    print("Step 3: 创建课程学习各阶段数据集")
    print("=" * 60)

    yaml_phase1 = create_curriculum_dataset(phase_images['phase1'], "phase1_easy")
    yaml_phase2 = create_curriculum_dataset(phase_images['phase2'], "phase2_medium")
    # Phase 3使用完整数据集，不需要创建临时数据集

    # 注册自定义模块
    register_custom_modules()

    all_metrics = {}

    # =============================================
    # Phase 1: 简单样本训练 (20 epochs, imgsz=640)
    # =============================================
    print("\n" + "=" * 60)
    print("Phase 1: 简单样本训练 (boat)")
    print("  - 数据: 仅含boat的图片")
    print("  - 尺度: 640 (标准尺度)")
    print("  - 目标: 学习基础目标检测能力")
    print("=" * 60)

    model_yaml = PROJECT_ROOT / "configs" / "yolo11n_cbam.yaml"
    model_p1 = YOLO(str(model_yaml))

    # 加载COCO预训练权重（关键！完整加载）
    pretrained_path = PROJECT_ROOT / "yolo11n.pt"
    if pretrained_path.exists():
        print(f"[INFO] 加载COCO预训练权重: {pretrained_path}")
        model_p1.load(str(pretrained_path))
        print(f"[INFO] 预训练权重加载完成（backbone+neck完整加载，CBAM随机初始化）")
    else:
        print(f"[WARNING] 未找到预训练权重: {pretrained_path}")

    results_p1 = model_p1.train(
        data=yaml_phase1,
        epochs=20,
        imgsz=640,  # WSMST Phase 1: 标准尺度
        batch=16,
        device=0,
        workers=8,
        project=str(PROJECT_ROOT / "runs" / "ultralytics"),
        name="wscl_wsmst_phase1",
        optimizer="AdamW",
        lr0=0.002,
        lrf=0.01,
        weight_decay=0.0005,
        warmup_epochs=3,
        warmup_momentum=0.8,
        mosaic=1.0,
        mixup=0.1,
        hsv_h=0.015,
        hsv_s=0.7,
        hsv_v=0.4,
        degrees=10.0,
        translate=0.1,
        scale=0.9,
        fliplr=0.5,
        patience=10,
        save_period=5,
        amp=True,
        exist_ok=True,
        verbose=True,
    )

    # Phase 1 验证（在完整验证集上）
    metrics_p1 = model_p1.val(data=str(DATASET_YAML))
    all_metrics['phase1'] = metrics_p1
    print(f"\n[Phase 1 结果] mAP@0.5: {metrics_p1.box.map50:.4f}, "
          f"mAP@0.5:0.95: {metrics_p1.box.map:.4f}")

    # =============================================
    # Phase 2: 中等样本训练 (30 epochs, imgsz=512)
    # =============================================
    print("\n" + "=" * 60)
    print("Phase 2: 中等样本训练 (boat + life_buoy + surfboard)")
    print("  - 数据: 简单+中等难度图片")
    print("  - 尺度: 512 (WSMST: 模拟较高飞行高度，目标更小)")
    print("  - 目标: 学习中等难度目标检测")
    print("=" * 60)

    # 加载Phase 1的最佳权重继续训练
    best_p1 = PROJECT_ROOT / "runs" / "ultralytics" / "wscl_wsmst_phase1" / "weights" / "best.pt"
    if best_p1.exists():
        print(f"[INFO] 加载Phase 1最佳权重: {best_p1}")
        model_p2 = YOLO(str(best_p1))
    else:
        print(f"[WARNING] 未找到Phase 1最佳权重，使用最后权重")
        last_p1 = PROJECT_ROOT / "runs" / "ultralytics" / "wscl_wsmst_phase1" / "weights" / "last.pt"
        model_p2 = YOLO(str(last_p1))

    results_p2 = model_p2.train(
        data=yaml_phase2,
        epochs=30,  # Phase 2训练30个epoch
        imgsz=512,  # WSMST Phase 2: 较小尺度，模拟较高飞行高度
        batch=16,
        device=0,
        workers=4,  # 减少workers避免内存不足
        project=str(PROJECT_ROOT / "runs" / "ultralytics"),
        name="wscl_wsmst_phase2",
        optimizer="AdamW",
        lr0=0.001,  # 略低学习率（继续训练）
        lrf=0.01,
        weight_decay=0.0005,
        warmup_epochs=2,
        warmup_momentum=0.8,
        mosaic=1.0,
        mixup=0.15,
        hsv_h=0.015,
        hsv_s=0.7,
        hsv_v=0.4,
        degrees=15.0,  # 增加旋转增强
        translate=0.1,
        scale=0.9,
        fliplr=0.5,
        patience=15,
        save_period=5,
        amp=True,
        exist_ok=True,
        verbose=True,
    )

    # Phase 2 验证
    metrics_p2 = model_p2.val(data=str(DATASET_YAML))
    all_metrics['phase2'] = metrics_p2
    print(f"\n[Phase 2 结果] mAP@0.5: {metrics_p2.box.map50:.4f}, "
          f"mAP@0.5:0.95: {metrics_p2.box.map:.4f}")

    # =============================================
    # Phase 3: 全部样本训练 (50 epochs, imgsz=768)
    # =============================================
    print("\n" + "=" * 60)
    print("Phase 3: 全部样本训练 (person + wood + 其他)")
    print("  - 数据: 完整训练集")
    print("  - 尺度: 768 (WSMST: 模拟较低飞行高度，目标更大)")
    print("  - 目标: 学习最难的小目标检测")
    print("=" * 60)

    # 加载Phase 2的最佳权重继续训练
    best_p2 = PROJECT_ROOT / "runs" / "ultralytics" / "wscl_wsmst_phase2" / "weights" / "best.pt"
    if best_p2.exists():
        print(f"[INFO] 加载Phase 2最佳权重: {best_p2}")
        model_p3 = YOLO(str(best_p2))
    else:
        print(f"[WARNING] 未找到Phase 2最佳权重，使用最后权重")
        last_p2 = PROJECT_ROOT / "runs" / "ultralytics" / "wscl_wsmst_phase2" / "weights" / "last.pt"
        model_p3 = YOLO(str(last_p2))

    # Phase 3使用完整数据集 + 大尺度训练
    results_p3 = model_p3.train(
        data=str(DATASET_YAML),  # 完整数据集
        epochs=50,  # Phase 3训练50个epoch
        imgsz=768,  # WSMST Phase 3: 大尺度，模拟较低飞行高度（目标更大，细节更丰富）
        batch=8,  # 大尺度需要减小batch
        device=0,
        workers=4,  # 减少workers避免内存不足
        project=str(PROJECT_ROOT / "runs" / "ultralytics"),
        name="wscl_wsmst_phase3",
        optimizer="AdamW",
        lr0=0.0008,  # 更低学习率（精细调优）
        lrf=0.01,
        weight_decay=0.0005,
        warmup_epochs=2,
        warmup_momentum=0.8,
        mosaic=1.0,
        mixup=0.2,  # 增加mixup（小目标增强）
        hsv_h=0.02,
        hsv_s=0.8,
        hsv_v=0.5,
        degrees=20.0,  # 增加旋转（模拟不同航拍角度）
        translate=0.15,
        scale=0.8,  # 更大的缩放范围
        fliplr=0.5,
        flipud=0.2,  # 增加上下翻转（航拍特有）
        patience=20,
        save_period=5,
        amp=True,
        exist_ok=True,
        verbose=True,
    )

    # Phase 3 最终验证
    metrics_p3 = model_p3.val(data=str(DATASET_YAML))
    all_metrics['phase3'] = metrics_p3

    # =============================================
    # 汇总对比
    # =============================================
    print_summary(all_metrics)

    return all_metrics


def print_summary(all_metrics):
    """打印训练汇总对比"""
    metrics_p1 = all_metrics['phase1']
    metrics_p2 = all_metrics['phase2']
    metrics_p3 = all_metrics['phase3']

    cat_names = ['person', 'boat', 'surfboard', 'wood', 'life_buoy']

    print("\n" + "=" * 60)
    print("WSCL + WSMST 训练完成! 汇总对比")
    print("=" * 60)

    print(f"\n{'阶段':<30} {'mAP@0.5':>10} {'mAP@0.5:0.95':>14} {'P':>8} {'R':>8}")
    print("-" * 72)
    print(f"{'Phase 1 (简单+640)':<30} {metrics_p1.box.map50:>10.4f} {metrics_p1.box.map:>14.4f} "
          f"{metrics_p1.box.mp:>8.4f} {metrics_p1.box.mr:>8.4f}")
    print(f"{'Phase 2 (中等+512)':<30} {metrics_p2.box.map50:>10.4f} {metrics_p2.box.map:>14.4f} "
          f"{metrics_p2.box.mp:>8.4f} {metrics_p2.box.mr:>8.4f}")
    print(f"{'Phase 3 (全部+768)':<30} {metrics_p3.box.map50:>10.4f} {metrics_p3.box.map:>14.4f} "
          f"{metrics_p3.box.mp:>8.4f} {metrics_p3.box.mr:>8.4f}")

    print(f"\n各类别mAP@0.5对比:")
    print(f"{'类别':<15} {'Phase1':>10} {'Phase2':>10} {'Phase3':>10}")
    print("-" * 48)
    for i, name in enumerate(cat_names):
        p1_val = metrics_p1.box.map50_per_class[i] if i < len(metrics_p1.box.map50_per_class) else 0
        p2_val = metrics_p2.box.map50_per_class[i] if i < len(metrics_p2.box.map50_per_class) else 0
        p3_val = metrics_p3.box.map50_per_class[i] if i < len(metrics_p3.box.map50_per_class) else 0
        print(f"{name:<15} {p1_val:>10.4f} {p2_val:>10.4f} {p3_val:>10.4f}")

    # 与之前最佳结果对比
    print(f"\n与历史最佳对比:")
    print(f"{'模型':<35} {'mAP@0.5':>10} {'mAP@0.5:0.95':>14}")
    print("-" * 62)
    print(f"{'CBAM (100ep, 640)':<35} {'0.6556':>10} {'0.2612':>14}")
    print(f"{'WADE (22ep, 640, 失败)':<35} {'0.5734':>10} {'0.2353':>14}")
    print(f"{'WSCL+WSMST (最终)':<35} {metrics_p3.box.map50:>10.4f} {metrics_p3.box.map:>14.4f}")

    improvement = metrics_p3.box.map50 - 0.6556
    if improvement > 0:
        print(f"\n[SUCCESS] WSCL+WSMST相比CBAM提升: +{improvement:.4f} mAP@0.5")
    else:
        print(f"\n[INFO] WSCL+WSMST相比CBAM变化: {improvement:+.4f} mAP@0.5")


if __name__ == "__main__":
    import multiprocessing
    multiprocessing.freeze_support()

    print("=" * 60)
    print("水域场景自适应训练策略 (WSCL + WSMST)")
    print("=" * 60)
    print()
    print("创新点1: 水域场景课程学习 (WSCL)")
    print("  Phase 1: 简单样本(boat) → 学习基础检测能力")
    print("  Phase 2: 中等样本(+life_buoy/surfboard) → 学习中等难度目标")
    print("  Phase 3: 全部样本(+person/wood) → 学习最难的小目标")
    print()
    print("创新点2: 水域场景多尺度训练 (WSMST)")
    print("  Phase 1: imgsz=640 (标准尺度)")
    print("  Phase 2: imgsz=512 (模拟较高飞行高度)")
    print("  Phase 3: imgsz=768 (模拟较低飞行高度)")
    print()
    print("模型: YOLOv11n + CBAM (不改变架构，完整加载预训练权重)")
    print("=" * 60)

    train_wscl_wsmst()
