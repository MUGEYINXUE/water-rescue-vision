"""
Water-Aware Small-Object Copy-Paste (WASOCP) 数据增强

创新点：
1. 水域感知粘贴策略：使用颜色空间分析检测水面区域，确保粘贴位置在水面上
2. 尺度感知选择：只提取极小/小目标(person, wood, life_buoy)进行粘贴
3. 密度控制：避免粘贴区域目标过于密集
4. 边缘融合：使用高斯模糊边缘实现自然过渡

核心思路：
- 从训练图中提取小目标的图像patch
- 在其他训练图的水面区域粘贴这些小目标
- 创建增强后的训练数据集，增加小目标样本量2-3倍

用法:
    python wasocp_augmentation.py
"""

import os
import random
import shutil
from pathlib import Path
from collections import defaultdict
import numpy as np
import cv2
from PIL import Image
from tqdm import tqdm


def cv2_imread_chinese(filepath):
    """读取含中文路径的图像（PIL读取后转cv2格式）"""
    img_pil = Image.open(filepath)
    img_bgr = cv2.cvtColor(np.array(img_pil), cv2.COLOR_RGB2BGR)
    return img_bgr


def cv2_imwrite_chinese(filepath, img_bgr):
    """写入含中文路径的图像（cv2格式转PIL后保存）"""
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    img_pil = Image.fromarray(img_rgb)
    img_pil.save(filepath)


# ========== 配置 ==========
class Config:
    # 源数据集路径
    src_img_dir = Path(r'D:/0硕士/研1/2025_2026/智能建造大赛/project/database/mobdrone_yolo_enhanced/images/train')
    src_lbl_dir = Path(r'D:/0硕士/研1/2025_2026/智能建造大赛/project/database/mobdrone_yolo_enhanced/labels/train')
    
    # 增强数据集输出路径
    dst_root = Path(r'D:/0硕士/研1/2025_2026/智能建造大赛/project/database/mobdrone_yolo_wasocp')
    dst_img_dir = dst_root / 'images' / 'train'
    dst_lbl_dir = dst_root / 'labels' / 'train'
    
    # 需要增强的小目标类别 (person=0, wood=3, life_buoy=4)
    small_obj_classes = [0, 3, 4]
    class_names = ['person', 'boat', 'surfboard', 'wood', 'life_buoy']
    
    # 小目标面积阈值（绝对像素面积）
    # person: 73% < 32x32=1024, wood: 73% < 96x96=9216
    max_area_for_paste = 96 * 96  # 只粘贴面积<96x96的目标
    
    # 每张图最多粘贴的小目标数量
    max_paste_per_image = 3
    
    # 增强倍数：对多少比例的原图进行增强
    augment_ratio = 0.5  # 50%的原图会被增强
    
    # 水面检测参数 (HSV颜色空间)
    water_h_low = 85    # 蓝色色相下界
    water_h_high = 135  # 蓝色色相上界
    water_s_low = 30    # 饱和度下界
    water_s_high = 200  # 饱和度上界
    water_v_low = 60    # 明度下界
    water_v_high = 220  # 明度上界
    
    # 边缘融合参数
    blur_kernel = 5     # 高斯模糊核大小
    blend_alpha = 0.85  # 粘贴透明度
    
    # 随机种子
    seed = 42


def detect_water_mask(img_bgr):
    """检测水面区域掩码
    
    使用HSV颜色空间分析，检测蓝色/青色水面区域。
    航拍水域通常呈现蓝色/青色调。
    
    Args:
        img_bgr: BGR格式的图像
        
    Returns:
        mask: 水面区域二值掩码 (0=非水面, 255=水面)
    """
    cfg = Config
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    
    # 水面颜色范围（蓝色/青色）
    lower_water = np.array([cfg.water_h_low, cfg.water_s_low, cfg.water_v_low])
    upper_water = np.array([cfg.water_h_high, cfg.water_s_high, cfg.water_v_high])
    mask = cv2.inRange(hsv, lower_water, upper_water)
    
    # 形态学操作去噪
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    
    return mask


def extract_small_objects(img_bgr, labels, img_w, img_h):
    """从图像中提取小目标的patch
    
    Args:
        img_bgr: BGR格式图像
        labels: 标注列表 [(cls_id, cx, cy, bw, bh), ...]
        img_w: 图像宽度
        img_h: 图像高度
        
    Returns:
        patches: [(cls_id, patch_img, abs_w, abs_h), ...]
    """
    cfg = Config
    patches = []
    
    for cls_id, cx, cy, bw, bh in labels:
        if cls_id not in cfg.small_obj_classes:
            continue
        
        # 计算绝对坐标
        abs_cx = cx * img_w
        abs_cy = cy * img_h
        abs_w = bw * img_w
        abs_h = bh * img_h
        abs_area = abs_w * abs_h
        
        # 只提取小目标
        if abs_area > cfg.max_area_for_paste:
            continue
        if abs_w < 8 or abs_h < 8:  # 太小的不提取
            continue
        
        # 计算patch边界（带1-2px边距）
        margin = 2
        x1 = max(0, int(abs_cx - abs_w / 2) - margin)
        y1 = max(0, int(abs_cy - abs_h / 2) - margin)
        x2 = min(img_w, int(abs_cx + abs_w / 2) + margin)
        y2 = min(img_h, int(abs_cy + abs_h / 2) + margin)
        
        patch = img_bgr[y1:y2, x1:x2]
        if patch.size == 0:
            continue
        
        patches.append((cls_id, patch, abs_w, abs_h))
    
    return patches


def find_paste_positions(water_mask, patch_w, patch_h, num_positions, existing_boxes=None):
    """在水面区域找到合适的粘贴位置
    
    创新点：水域感知粘贴策略
    1. 只在水面区域粘贴
    2. 避开已有目标区域
    3. 密度控制，避免过于密集
    
    Args:
        water_mask: 水面区域掩码
        patch_w: 要粘贴的patch宽度
        patch_h: 要粘贴的patch高度
        num_positions: 需要找到的位置数量
        existing_boxes: 已有目标的边界框列表 [(x1,y1,x2,y2), ...]
        
    Returns:
        positions: [(x, y), ...] 粘贴位置列表
    """
    h, w = water_mask.shape
    positions = []
    
    # 膨胀已有目标区域，作为排除区域
    exclude_mask = np.zeros_like(water_mask)
    if existing_boxes:
        for x1, y1, x2, y2 in existing_boxes:
            # 扩大排除区域
            pad = 15
            ex1 = max(0, int(x1) - pad)
            ey1 = max(0, int(y1) - pad)
            ex2 = min(w, int(x2) + pad)
            ey2 = min(h, int(y2) + pad)
            exclude_mask[ey1:ey2, ex1:ex2] = 255
    
    # 有效粘贴区域 = 水面 - 排除区域
    valid_mask = cv2.bitwise_and(water_mask, cv2.bitwise_not(exclude_mask))
    
    # 腐蚀边缘，避免粘贴到边界
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (max(patch_w, patch_h) + 10, max(patch_w, patch_h) + 10))
    valid_mask = cv2.erode(valid_mask, kernel)
    
    # 找到有效区域的轮廓
    contours, _ = cv2.findContours(valid_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return positions
    
    # 按面积排序，优先选择大区域
    contours = sorted(contours, key=cv2.contourArea, reverse=True)
    
    # 在轮廓区域内随机采样位置
    attempts = 0
    max_attempts = num_positions * 50
    
    while len(positions) < num_positions and attempts < max_attempts:
        attempts += 1
        
        # 随机选择一个轮廓
        contour = random.choice(contours[:3])  # 从前3大轮廓中选
        if cv2.contourArea(contour) < patch_w * patch_h * 2:
            continue
        
        # 在轮廓内随机采样点
        x_rect, y_rect, w_rect, h_rect = cv2.boundingRect(contour)
        x = random.randint(x_rect, max(x_rect, x_rect + w_rect - int(patch_w)))
        y = random.randint(y_rect, max(y_rect, y_rect + h_rect - int(patch_h)))
        
        # 检查该位置是否在有效区域内
        roi = valid_mask[y:y+int(patch_h), x:x+int(patch_w)]
        if roi.size == 0:
            continue
        
        # 至少70%的patch区域在水面内
        water_ratio = np.sum(roi > 0) / roi.size
        if water_ratio < 0.7:
            continue
        
        # 检查与已粘贴位置的距离（密度控制）
        too_close = False
        for px, py in positions:
            dist = np.sqrt((x - px) ** 2 + (y - py) ** 2)
            if dist < max(patch_w, patch_h) * 1.5:
                too_close = True
                break
        
        if not too_close:
            positions.append((x, y))
    
    return positions


def paste_object_with_blend(img_bgr, patch, x, y, alpha=0.85):
    """将目标patch粘贴到图像上，带边缘融合效果
    
    创新点：高斯边缘融合，使粘贴目标与背景自然过渡
    
    Args:
        img_bgr: 目标图像
        patch: 要粘贴的patch
        x, y: 粘贴位置（左上角）
        alpha: 粘贴透明度
        
    Returns:
        img_bgr: 粘贴后的图像
    """
    cfg = Config
    ph, pw = patch.shape[:2]
    h, w = img_bgr.shape[:2]
    
    # 边界检查
    if x + pw > w or y + ph > h:
        return img_bgr
    if x < 0 or y < 0:
        return img_bgr
    
    # 创建融合掩码（中心不透明，边缘半透明）
    mask = np.ones((ph, pw), dtype=np.float32) * alpha
    
    # 边缘渐变（2-3像素）
    edge = min(3, ph // 4, pw // 4)
    if edge > 0:
        for i in range(edge):
            factor = (i + 1) / (edge + 1) * alpha
            mask[i, :] = min(mask[i, :], factor)       # 上边
            mask[-(i+1), :] = min(mask[-(i+1), :], factor)  # 下边
            mask[:, i] = min(mask[:, i], factor)        # 左边
            mask[:, -(i+1)] = min(mask[:, -(i+1)], factor)  # 右边
    
    # Alpha blending
    roi = img_bgr[y:y+ph, x:x+pw]
    mask_3c = mask[:, :, np.newaxis]
    blended = (patch.astype(np.float32) * mask_3c + roi.astype(np.float32) * (1 - mask_3c)).astype(np.uint8)
    img_bgr[y:y+ph, x:x+pw] = blended
    
    return img_bgr


def run_wasocp_augmentation():
    """执行WASOCP数据增强主流程"""
    cfg = Config
    random.seed(cfg.seed)
    np.random.seed(cfg.seed)
    
    print("=" * 60)
    print("WASOCP: Water-Aware Small-Object Copy-Paste 增强开始")
    print("=" * 60)
    
    # 1. 创建输出目录
    cfg.dst_img_dir.mkdir(parents=True, exist_ok=True)
    cfg.dst_lbl_dir.mkdir(parents=True, exist_ok=True)
    
    # 同时复制val数据
    val_src_img = cfg.src_img_dir.parent / 'val'
    val_src_lbl = cfg.src_lbl_dir.parent / 'val'
    val_dst_img = cfg.dst_root / 'images' / 'val'
    val_dst_lbl = cfg.dst_root / 'labels' / 'val'
    val_dst_img.mkdir(parents=True, exist_ok=True)
    val_dst_lbl.mkdir(parents=True, exist_ok=True)
    
    # 复制val数据（不增强）
    print("[INFO] 复制验证集数据...")
    for f in val_src_img.glob('*'):
        shutil.copy2(f, val_dst_img / f.name)
    for f in val_src_lbl.glob('*'):
        shutil.copy2(f, val_dst_lbl / f.name)
    print(f"[INFO] 验证集复制完成: {len(list(val_dst_img.glob('*')))} 图像")
    
    # 2. 第一遍扫描：收集所有小目标patch
    print("\n[Step 1] 扫描训练集，提取小目标patch...")
    
    all_patches = defaultdict(list)  # cls_id -> [(patch_img, abs_w, abs_h), ...]
    img_labels = {}  # img_name -> [(cls_id, cx, cy, bw, bh), ...]
    img_sizes = {}   # img_name -> (w, h)
    
    label_files = list(cfg.src_lbl_dir.glob('*.txt'))
    
    for lbl_file in tqdm(label_files, desc="扫描标签"):
        img_name = lbl_file.stem
        img_file = cfg.src_img_dir / (img_name + '.PNG')
        if not img_file.exists():
            img_file = cfg.src_img_dir / (img_name + '.png')
        if not img_file.exists():
            continue
        
        # 读取图像
        try:
            img_bgr = cv2_imread_chinese(str(img_file))
        except Exception:
            continue
        img_h, img_w = img_bgr.shape[:2]
        img_sizes[img_name] = (img_w, img_h)
        
        # 读取标签
        labels = []
        with open(lbl_file) as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) < 5:
                    continue
                cls_id = int(parts[0])
                cx, cy, bw, bh = float(parts[1]), float(parts[2]), float(parts[3]), float(parts[4])
                labels.append((cls_id, cx, cy, bw, bh))
        
        img_labels[img_name] = labels
        
        # 提取小目标patch
        patches = extract_small_objects(img_bgr, labels, img_w, img_h)
        for cls_id, patch, abs_w, abs_h in patches:
            all_patches[cls_id].append((patch, abs_w, abs_h))
    
    # 打印统计
    print("\n[INFO] 提取到的小目标patch统计:")
    for cls_id in cfg.small_obj_classes:
        n = len(all_patches[cls_id])
        print(f"  {cfg.class_names[cls_id]}: {n} patches")
    
    # 2.5 过滤质量差的patch
    print("\n[INFO] 过滤低质量patch...")
    for cls_id in cfg.small_obj_classes:
        filtered = []
        for patch, abs_w, abs_h in all_patches[cls_id]:
            ph, pw = patch.shape[:2]
            # 过滤太小的patch
            if pw < 10 or ph < 10:
                continue
            # 过滤太模糊的patch（拉普拉斯方差）
            gray = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY)
            lap_var = cv2.Laplacian(gray, cv2.CV_64F).var()
            if lap_var < 5:  # 太模糊
                continue
            filtered.append((patch, abs_w, abs_h))
        all_patches[cls_id] = filtered
        print(f"  {cfg.class_names[cls_id]}: 过滤后 {len(filtered)} patches")
    
    # 3. 第二遍：复制原图并增强
    print("\n[Step 2] 生成增强数据集...")
    
    # 确定哪些图像需要增强
    all_img_names = list(img_labels.keys())
    num_to_augment = int(len(all_img_names) * cfg.augment_ratio)
    augment_images = set(random.sample(all_img_names, num_to_augment))
    
    total_pasted = defaultdict(int)
    
    for img_name in tqdm(all_img_names, desc="生成增强数据"):
        img_file = cfg.src_img_dir / (img_name + '.PNG')
        if not img_file.exists():
            img_file = cfg.src_img_dir / (img_name + '.png')
        
        lbl_file = cfg.src_lbl_dir / (img_name + '.txt')
        
        if img_name in augment_images:
            # 增强模式：复制原图 + 粘贴小目标
            try:
                img_bgr = cv2_imread_chinese(str(img_file))
            except Exception:
                # 如果读取失败，直接复制原图
                shutil.copy2(str(img_file), str(cfg.dst_img_dir / img_file.name))
                shutil.copy2(str(lbl_file), str(cfg.dst_lbl_dir / lbl_file.name))
                continue
            
            img_h, img_w = img_bgr.shape[:2]
            labels = list(img_labels[img_name])
            
            # 检测水面区域
            water_mask = detect_water_mask(img_bgr)
            water_ratio = np.sum(water_mask > 0) / water_mask.size
            
            # 如果水面区域太少（<10%），跳过粘贴
            if water_ratio < 0.1:
                shutil.copy2(str(img_file), str(cfg.dst_img_dir / img_file.name))
                shutil.copy2(str(lbl_file), str(cfg.dst_lbl_dir / lbl_file.name))
                continue
            
            # 计算已有目标的边界框
            existing_boxes = []
            for cls_id, cx, cy, bw, bh in labels:
                abs_cx = cx * img_w
                abs_cy = cy * img_h
                abs_w = bw * img_w
                abs_h = bh * img_h
                x1 = abs_cx - abs_w / 2
                y1 = abs_cy - abs_h / 2
                x2 = abs_cx + abs_w / 2
                y2 = abs_cy + abs_h / 2
                existing_boxes.append((x1, y1, x2, y2))
            
            # 随机选择要粘贴的小目标
            num_paste = random.randint(1, cfg.max_paste_per_image)
            pasted_labels = list(labels)  # 复制原始标签
            
            for _ in range(num_paste):
                # 随机选择一个类别
                cls_id = random.choice(cfg.small_obj_classes)
                if not all_patches[cls_id]:
                    continue
                
                # 随机选择一个patch
                patch, orig_abs_w, orig_abs_h = random.choice(all_patches[cls_id])
                
                # 随机缩放（0.7x ~ 1.3x）
                scale = random.uniform(0.7, 1.3)
                new_w = int(orig_abs_w * scale)
                new_h = int(orig_abs_h * scale)
                
                if new_w < 8 or new_h < 8:
                    continue
                
                # resize patch
                resized_patch = cv2.resize(patch, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
                
                # 找到合适的粘贴位置
                positions = find_paste_positions(water_mask, new_w, new_h, 1, existing_boxes)
                
                if not positions:
                    continue
                
                px, py = positions[0]
                
                # 粘贴目标（带边缘融合）
                img_bgr = paste_object_with_blend(img_bgr, resized_patch, px, py, alpha=cfg.blend_alpha)
                
                # 更新标签（YOLO格式：归一化的cx, cy, bw, bh）
                new_cx = (px + new_w / 2) / img_w
                new_cy = (py + new_h / 2) / img_h
                new_bw = new_w / img_w
                new_bh = new_h / img_h
                
                pasted_labels.append((cls_id, new_cx, new_cy, new_bw, new_bh))
                existing_boxes.append((px, py, px + new_w, py + new_h))
                
                total_pasted[cls_id] += 1
            
            # 保存增强后的图像
            cv2_imwrite_chinese(str(cfg.dst_img_dir / (img_name + '.PNG')), img_bgr)
            
            # 保存增强后的标签
            with open(cfg.dst_lbl_dir / (img_name + '.txt'), 'w') as f:
                for cls_id, cx, cy, bw, bh in pasted_labels:
                    f.write(f"{cls_id} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}\n")
        else:
            # 非增强模式：直接复制原图
            shutil.copy2(str(img_file), str(cfg.dst_img_dir / img_file.name))
            shutil.copy2(str(lbl_file), str(cfg.dst_lbl_dir / lbl_file.name))
    
    # 4. 创建dataset.yaml
    dataset_yaml = cfg.dst_root / 'dataset.yaml'
    with open(dataset_yaml, 'w') as f:
        f.write(f"path: {cfg.dst_root}\n")
        f.write(f"train: images/train\n")
        f.write(f"val: images/val\n\n")
        f.write(f"nc: 5\n")
        f.write(f"names: ['person', 'boat', 'surfboard', 'wood', 'life_buoy']\n")
    
    # 5. 打印统计
    print("\n" + "=" * 60)
    print("WASOCP增强完成!")
    print("=" * 60)
    print(f"原始训练图像数: {len(all_img_names)}")
    print(f"增强图像数: {num_to_augment}")
    print(f"增强比例: {cfg.augment_ratio*100:.0f}%")
    print(f"\n粘贴的小目标统计:")
    for cls_id in cfg.small_obj_classes:
        n = total_pasted[cls_id]
        print(f"  {cfg.class_names[cls_id]}: 粘贴了 {n} 个")
    print(f"总计粘贴: {sum(total_pasted.values())} 个小目标")
    print(f"\n增强数据集路径: {cfg.dst_root}")
    print(f"dataset.yaml: {dataset_yaml}")


if __name__ == "__main__":
    run_wasocp_augmentation()