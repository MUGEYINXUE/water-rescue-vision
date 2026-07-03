"""分析训练数据中目标尺度分布"""
import os
from pathlib import Path
from collections import defaultdict
import numpy as np
from PIL import Image

label_dir = Path(r'D:/0硕士/研1/2025_2026/智能建造大赛/project/database/mobdrone_yolo_enhanced/labels/train')
img_dir = Path(r'D:/0硕士/研1/2025_2026/智能建造大赛/project/database/mobdrone_yolo_enhanced/images/train')

# 统计每个目标的相对面积
class_areas = defaultdict(list)
class_names = ['person', 'boat', 'surfboard', 'wood', 'life_buoy']

processed = 0
for lbl_file in label_dir.glob('*.txt'):
    img_file = img_dir / (lbl_file.stem + '.PNG')
    if not img_file.exists():
        img_file = img_dir / (lbl_file.stem + '.png')
    if not img_file.exists():
        continue
    
    try:
        img = Image.open(str(img_file))
        w, h = img.size
    except:
        continue
    
    with open(lbl_file) as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) < 5:
                continue
            cls_id = int(parts[0])
            cx, cy, bw, bh = float(parts[1]), float(parts[2]), float(parts[3]), float(parts[4])
            area_ratio = bw * bh
            abs_w = bw * w
            abs_h = bh * h
            class_areas[cls_id].append({
                'area_ratio': area_ratio,
                'abs_w': abs_w,
                'abs_h': abs_h,
                'abs_area': abs_w * abs_h,
            })
    
    processed += 1
    if processed % 1000 == 0:
        print(f'Processed {processed} images...')

print(f'\nTotal processed: {processed} images')

# 打印统计
for cls_id in range(5):
    areas = class_areas[cls_id]
    if not areas:
        print(f'{class_names[cls_id]}: No instances')
        continue
    abs_areas = [a['abs_area'] for a in areas]
    abs_ws = [a['abs_w'] for a in areas]
    abs_hs = [a['abs_h'] for a in areas]
    area_ratios = [a['area_ratio'] for a in areas]
    
    print(f'\n{class_names[cls_id]} ({len(areas)} instances):')
    print(f'  Absolute area (pixels): mean={np.mean(abs_areas):.0f}, median={np.median(abs_areas):.0f}, min={np.min(abs_areas):.0f}, max={np.max(abs_areas):.0f}')
    print(f'  Absolute width: mean={np.mean(abs_ws):.1f}, median={np.median(abs_ws):.1f}')
    print(f'  Absolute height: mean={np.mean(abs_hs):.1f}, median={np.median(abs_hs):.1f}')
    print(f'  Area ratio: mean={np.mean(area_ratios):.6f}, median={np.median(area_ratios):.6f}')
    
    # 按尺度分类
    tiny = sum(1 for a in abs_areas if a < 32*32)
    small = sum(1 for a in abs_areas if 32*32 <= a < 96*96)
    medium = sum(1 for a in abs_areas if 96*96 <= a < 256*256)
    large = sum(1 for a in abs_areas if a >= 256*256)
    total = len(abs_areas)
    print(f'  Scale distribution: tiny(<32x32)={tiny}({tiny/total*100:.1f}%), small(32-96)={small}({small/total*100:.1f}%), medium(96-256)={medium}({medium/total*100:.1f}%), large(>256)={large}({large/total*100:.1f}%)')

# 额外分析：在1280px训练分辨率下的目标尺度
print('\n' + '='*60)
print('在1280px训练分辨率下的目标尺度分析（假设原图resize到1280）')
print('='*60)
# 获取图片尺寸分布
img_sizes = []
for lbl_file in list(label_dir.glob('*.txt'))[:100]:
    img_file = img_dir / (lbl_file.stem + '.PNG')
    if not img_file.exists():
        continue
    try:
        img = Image.open(str(img_file))
        img_sizes.append(img.size)
    except:
        pass

if img_sizes:
    widths = [s[0] for s in img_sizes]
    heights = [s[1] for s in img_sizes]
    print(f'Image size range: {min(widths)}x{min(heights)} ~ {max(widths)}x{max(heights)}')
    print(f'Mean image size: {np.mean(widths):.0f}x{np.mean(heights):.0f}')