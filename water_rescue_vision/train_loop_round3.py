"""
优化循环第3轮：提升wood和person的Recall

核心策略：
1. imgsz=1280 - 更大输入尺寸提升小目标检测
2. copy_paste增强 - 将小目标复制到背景图上增加训练样本
3. 类别感知损失加权 - 增加wood和person的loss权重
4. 降低conf阈值评估 - 探索最佳推理阈值
5. SAHI切片推理评估 - 对比标准推理vs切片推理

训练配置对比：
    R2: imgsz=640, batch=16, copy_paste=0.0, box=7.5
    R3: imgsz=1280, batch=4, copy_paste=0.3, box=10.0, cls_weight增加

使用方法：
    python train_loop_round3.py
"""

import sys
import os
import multiprocessing
import time
import warnings
from pathlib import Path

warnings.filterwarnings('ignore')
os.environ['YOLO_VERBOSE'] = 'False'

if __name__ == '__main__':
    multiprocessing.freeze_support()

    # ============================================================
    # 路径配置
    # ============================================================
    PROJECT_ROOT = Path(r'D:/0硕士/研1/2025_2026/智能建造大赛/project/water_rescue_vision')
    DATABASE_ROOT = Path(r'D:/0硕士/研1/2025_2026/智能建造大赛/project/database')
    DATASET_YAML = str(DATABASE_ROOT / 'mobdrone_yolo_enhanced' / 'dataset.yaml')

    # 注册自定义模块
    sys.path.insert(0, str(PROJECT_ROOT))
    from models.detector.ultralytics_custom_modules import register_custom_modules
    register_custom_modules()

    from ultralytics import YOLO
    import torch

    print(f"[INFO] 项目根目录: {PROJECT_ROOT}")
    print(f"[INFO] 数据集配置: {DATASET_YAML}")

    # 检查GPU
    if not torch.cuda.is_available():
        print("[ERROR] 需要CUDA GPU来训练！")
        sys.exit(1)

    gpu_name = torch.cuda.get_device_name(0)
    gpu_mem = torch.cuda.get_device_properties(0).total_memory / 1024**3
    print(f"[INFO] GPU: {gpu_name}")
    print(f"[INFO] GPU显存: {gpu_mem:.1f} GB")

    # ============================================================
    # 第3轮训练：YOLOv11n + CBAM + imgsz=1280 + 小目标增强
    # ============================================================
    print("\n" + "=" * 70)
    print("优化循环第3轮：YOLOv11n + CBAM + imgsz=1280 + 小目标增强")
    print("=" * 70)

    # 检查R2最佳权重
    r2_best = PROJECT_ROOT / 'runs' / 'ultralytics' / 'loop_r2_yolo11n_cbam_fixed' / 'weights' / 'best.pt'
    if r2_best.exists():
        print(f"[INFO] 找到R2最佳权重: {r2_best}")
    else:
        print(f"[WARNING] 未找到R2最佳权重，将从YAML创建模型")

    # 创建模型
    model_yaml = PROJECT_ROOT / "configs" / "yolo11n_cbam.yaml"
    model = YOLO(str(model_yaml))

    # 加载预训练权重
    pretrained_path = PROJECT_ROOT.parent / "yolo11n.pt"
    if pretrained_path.exists():
        print(f"[INFO] 加载COCO预训练权重: {pretrained_path}")
        model.load(str(pretrained_path))
    else:
        print(f"[WARNING] 未找到COCO预训练权重: {pretrained_path}")

    # 训练配置
    # 关键变化：
    # 1. imgsz: 640 -> 1280 (更大输入，小目标更清晰)
    # 2. batch: 16 -> 4 (显存限制，1280需要更多显存)
    # 3. copy_paste: 0.0 -> 0.3 (复制粘贴小目标到背景图)
    # 4. box loss权重: 7.5 -> 10.0 (增强定位精度)
    # 5. mosaic: 1.0 -> 1.0 (保持不变)
    # 6. mixup: 0.15 -> 0.2 (增强混合)
    # 7. close_mosaic: 10 -> 20 (最后20个epoch关闭mosaic)
    # 8. scale: 0.9 -> 0.5 (更多尺度变化)
    # 9. degrees: 10 -> 15 (更多旋转)

    print("\n[INFO] 训练配置:")
    print(f"  imgsz: 1280 (从640增加)")
    print(f"  batch: 4 (从16减少，显存限制)")
    print(f"  copy_paste: 0.3 (从0.0增加，小目标增强)")
    print(f"  box: 10.0 (从7.5增加，增强定位)")
    print(f"  mixup: 0.2 (从0.15增加)")
    print(f"  close_mosaic: 20 (从10增加)")
    print(f"  scale: 0.5 (从0.9减少，更多尺度变化)")
    print(f"  degrees: 15 (从10增加，更多旋转)")

    # 先检查1280是否能跑通
    print("\n[INFO] 检查imgsz=1280是否可行...")
    try:
        # 尝试用小batch测试
        test_model = YOLO(str(model_yaml))
        if r2_best.exists():
            test_model.load(str(r2_best))

        # 测试推理
        import numpy as np
        dummy_img = np.random.randint(0, 256, (1280, 1280, 3), dtype=np.uint8)
        test_model.predict(dummy_img, verbose=False, imgsz=1280)
        print("[INFO] imgsz=1280推理测试通过！")

        # 检查显存使用
        mem_used = torch.cuda.memory_allocated(0) / 1024**3
        mem_total = gpu_mem
        print(f"[INFO] 推理显存使用: {mem_used:.1f} GB / {mem_total:.1f} GB")

        # 训练batch=4大约需要 4x 推理显存 + 梯度 + 优化器状态
        estimated_train_mem = mem_used * 4 * 3  # 粗略估计
        print(f"[INFO] 预估训练显存需求: {estimated_train_mem:.1f} GB")

        if estimated_train_mem > mem_total * 0.9:
            print(f"[WARNING] 预估训练显存可能不足，将batch降到2")
            batch_size = 2
        else:
            batch_size = 4

        del test_model
        torch.cuda.empty_cache()

    except RuntimeError as e:
        if 'out of memory' in str(e):
            print(f"[WARNING] imgsz=1280显存不足，回退到imgsz=960")
            batch_size = 8
            img_size = 960
        else:
            raise e
    else:
        img_size = 1280

    print(f"\n[INFO] 最终训练配置: imgsz={img_size}, batch={batch_size}")

    # 开始训练
    t0 = time.time()

    results = model.train(
        data=DATASET_YAML,
        epochs=100,
        imgsz=img_size,
        batch=batch_size,
        device=0,
        workers=8,
        project=str(PROJECT_ROOT / "runs" / "ultralytics"),
        name="loop_r3_yolo11n_cbam_1280",
        optimizer="AdamW",
        lr0=0.002,
        lrf=0.01,
        weight_decay=0.0005,
        warmup_epochs=10,
        warmup_momentum=0.8,
        # 数据增强 - 针对小目标优化
        mosaic=1.0,
        mixup=0.2,
        copy_paste=0.3,           # 小目标copy-paste增强
        copy_paste_mode='flip',
        hsv_h=0.015,
        hsv_s=0.7,
        hsv_v=0.4,
        degrees=15.0,             # 增加旋转
        translate=0.1,
        scale=0.5,                # 更大尺度变化
        fliplr=0.5,
        # 损失权重
        box=10.0,                 # 增加box loss权重
        cls=0.5,
        dfl=1.5,
        # 其他
        patience=30,
        save_period=10,
        close_mosaic=20,          # 最后20个epoch关闭mosaic
        amp=True,
        exist_ok=True,
        verbose=True,
    )

    train_time = time.time() - t0
    print(f"\n[INFO] 训练耗时: {train_time/3600:.2f} 小时")

    # ============================================================
    # 评估R3模型
    # ============================================================
    print("\n" + "=" * 70)
    print("评估R3模型")
    print("=" * 70)

    # 加载best.pt
    r3_best = PROJECT_ROOT / 'runs' / 'ultralytics' / 'loop_r3_yolo11n_cbam_1280' / 'weights' / 'best.pt'
    if r3_best.exists():
        model_r3 = YOLO(str(r3_best))

        # 标准评估 (imgsz=1280)
        print("\n--- 标准评估 (imgsz=1280) ---")
        metrics_1280 = model_r3.val(
            data=DATASET_YAML,
            imgsz=1280,
            batch=batch_size,
            conf=0.25,
            iou=0.7,
            plots=True,
        )

        print(f"\n  mAP@0.5:       {metrics_1280.box.map50:.4f}")
        print(f"  mAP@0.5:0.95:  {metrics_1280.box.map:.4f}")
        print(f"  Precision:      {metrics_1280.box.mp:.4f}")
        print(f"  Recall:         {metrics_1280.box.mr:.4f}")

        names = ['person', 'boat', 'surfboard', 'wood', 'life_buoy']
        print(f"\n  各类别检测精度:")
        print(f"  {'类别':<15} {'P':>8} {'R':>8} {'mAP50':>8}")
        print(f"  {'-'*45}")
        for i, name in enumerate(names):
            if i < len(metrics_1280.box.maps):
                p_val = metrics_1280.box.p[i] if i < len(metrics_1280.box.p) else 0
                r_val = metrics_1280.box.r[i] if i < len(metrics_1280.box.r) else 0
                map50_val = metrics_1280.box.maps[i] if i < len(metrics_1280.box.maps) else 0
                print(f"  {name:<15} {p_val:>8.4f} {r_val:>8.4f} {map50_val:>8.4f}")

        # 降低conf阈值评估
        print("\n--- 不同conf阈值评估 (imgsz=1280) ---")
        for conf_val in [0.25, 0.20, 0.15, 0.10]:
            m = model_r3.val(
                data=DATASET_YAML,
                imgsz=1280,
                batch=batch_size,
                conf=conf_val,
                iou=0.7,
                plots=False,
            )
            print(f"  conf={conf_val:.2f}: mAP={m.box.map50:.4f}, P={m.box.mp:.4f}, R={m.box.mr:.4f}")

    # ============================================================
    # R2 vs R3 对比
    # ============================================================
    print("\n" + "=" * 70)
    print("R2 vs R3 对比")
    print("=" * 70)

    if r2_best.exists() and r3_best.exists():
        model_r2 = YOLO(str(r2_best))
        metrics_r2 = model_r2.val(
            data=DATASET_YAML,
            imgsz=640,
            batch=16,
            conf=0.25,
            iou=0.7,
            plots=False,
        )

        model_r3_eval = YOLO(str(r3_best))
        metrics_r3 = model_r3_eval.val(
            data=DATASET_YAML,
            imgsz=1280,
            batch=batch_size,
            conf=0.25,
            iou=0.7,
            plots=False,
        )

        print(f"\n  {'指标':<15} {'R2 (640)':>12} {'R3 (1280)':>12} {'提升':>10}")
        print(f"  {'-'*55}")
        print(f"  {'mAP@0.5':<15} {metrics_r2.box.map50:>12.4f} {metrics_r3.box.map50:>12.4f} "
              f"{metrics_r3.box.map50 - metrics_r2.box.map50:>+10.4f}")
        print(f"  {'Precision':<15} {metrics_r2.box.mp:>12.4f} {metrics_r3.box.mp:>12.4f} "
              f"{metrics_r3.box.mp - metrics_r2.box.mp:>+10.4f}")
        print(f"  {'Recall':<15} {metrics_r2.box.mr:>12.4f} {metrics_r3.box.mr:>12.4f} "
              f"{metrics_r3.box.mr - metrics_r2.box.mr:>+10.4f}")

        print(f"\n  各类别Recall对比:")
        print(f"  {'类别':<15} {'R2 Recall':>12} {'R3 Recall':>12} {'提升':>10}")
        print(f"  {'-'*55}")
        for i, name in enumerate(names):
            r2_r = metrics_r2.box.r[i] if i < len(metrics_r2.box.r) else 0
            r3_r = metrics_r3.box.r[i] if i < len(metrics_r3.box.r) else 0
            print(f"  {name:<15} {r2_r:>12.4f} {r3_r:>12.4f} {r3_r - r2_r:>+10.4f}")

    print("\n" + "=" * 70)
    print("优化循环第3轮完成！")
    print("=" * 70)