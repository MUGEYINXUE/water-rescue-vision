"""
FPS推理速度测试 & P-R曲线生成脚本

赛题要求：
1. 必须提供在指定边缘端硬件上的真实推理帧率FPS，要求动态视频处理至少达到30FPS实时标准
2. 需提供完整Precision-Recall曲线图，详细列出各类目标（落水人员、船只、浮标）的检测精度

使用方法：
    python benchmark_fps_and_pr.py
"""

import sys
import time
import multiprocessing
import os
import warnings

# 抑制ultralytics的WARNING
warnings.filterwarnings('ignore')
os.environ['YOLO_VERBOSE'] = 'False'

if __name__ == '__main__':
    multiprocessing.freeze_support()

    # ============================================================
    # 路径配置
    # ============================================================
    PROJECT_ROOT = r'D:/0硕士/研1/2025_2026/智能建造大赛/project/water_rescue_vision'
    DATABASE_ROOT = r'D:/0硕士/研1/2025_2026/智能建造大赛/project/database'
    DATASET_YAML = os.path.join(DATABASE_ROOT, 'mobdrone_yolo_enhanced', 'dataset.yaml')

    # 模型权重路径
    MODEL_N_CBAM = os.path.join(
        PROJECT_ROOT, 'runs', 'ultralytics', 'loop_r2_yolo11n_cbam_fixed', 'weights', 'best.pt'
    )
    MODEL_S_CBAM = os.path.join(
        PROJECT_ROOT, 'runs', 'ultralytics', 'loop_r2_yolo11s_cbam', 'weights', 'best.pt'
    )

    # 视频路径（用于动态视频FPS测试）
    VIDEO_PATH = os.path.join(DATABASE_ROOT, 'video_split_fullhd', 'DJI_0804_0001_30m_1.mp4')
    VIDEO_PATH_ALT = os.path.join(DATABASE_ROOT, 'video_split_fullhd', 'DJI_0804_0005_30m.mp4')

    # 注册自定义模块
    sys.path.insert(0, PROJECT_ROOT)
    from models.detector.ultralytics_custom_modules import register_custom_modules
    register_custom_modules()

    from ultralytics import YOLO
    import torch
    import numpy as np
    import cv2

    # 检查CUDA可用性
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"[INFO] 使用设备: {device}")
    if device == 'cuda':
        print(f"[INFO] GPU: {torch.cuda.get_device_name(0)}")
        print(f"[INFO] GPU显存: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB")

    # 使用numpy随机图像代替torch tensor（避免归一化WARNING）
    dummy_img = np.random.randint(0, 256, (640, 640, 3), dtype=np.uint8)

    # ============================================================
    # Part 1: FPS推理速度测试
    # ============================================================
    print("\n" + "=" * 70)
    print("Part 1: FPS推理速度测试")
    print("=" * 70)

    # --- 1.1 YOLOv11n+CBAM FPS测试 ---
    print("\n--- YOLOv11n+CBAM ---")
    if os.path.exists(MODEL_N_CBAM):
        model_n = YOLO(MODEL_N_CBAM)

        # Warmup
        print("[INFO] Warmup中...")
        for _ in range(10):
            model_n.predict(dummy_img, verbose=False, imgsz=640)

        # 不同输入尺寸的FPS测试（使用numpy图像）
        for imgsz in [640, 480, 320]:
            times = []
            for _ in range(100):
                t0 = time.time()
                model_n.predict(dummy_img, verbose=False, imgsz=imgsz)
                times.append(time.time() - t0)
            avg_time = np.mean(times)
            std_time = np.std(times)
            fps = 1.0 / avg_time
            print(f"  imgsz={imgsz}: avg_time={avg_time*1000:.1f}ms (std={std_time*1000:.1f}ms), FPS={fps:.1f}")

        # 视频FPS测试
        video_file = VIDEO_PATH if os.path.exists(VIDEO_PATH) else VIDEO_PATH_ALT
        if os.path.exists(video_file):
            print(f"\n[INFO] 视频FPS测试: {os.path.basename(video_file)}")
            for imgsz in [640, 480, 320]:
                cap = cv2.VideoCapture(video_file)
                frame_count = 0
                t0 = time.time()
                while frame_count < 100:
                    ret, frame = cap.read()
                    if not ret:
                        break
                    model_n.predict(frame, verbose=False, imgsz=imgsz)
                    frame_count += 1
                cap.release()
                elapsed = time.time() - t0
                video_fps = frame_count / elapsed
                print(f"  YOLOv11n+CBAM Video FPS ({imgsz}x{imgsz}): {video_fps:.1f} (处理{frame_count}帧, 耗时{elapsed:.2f}s)")
        else:
            print(f"[WARNING] 视频文件不存在: {video_file}")
    else:
        print(f"[WARNING] 模型文件不存在: {MODEL_N_CBAM}")

    # --- 1.2 YOLOv11s+CBAM FPS测试 ---
    print("\n--- YOLOv11s+CBAM ---")
    if os.path.exists(MODEL_S_CBAM):
        model_s = YOLO(MODEL_S_CBAM)

        # Warmup
        print("[INFO] Warmup中...")
        for _ in range(10):
            model_s.predict(dummy_img, verbose=False, imgsz=640)

        # 不同输入尺寸的FPS测试
        for imgsz in [640, 480, 320]:
            times = []
            for _ in range(100):
                t0 = time.time()
                model_s.predict(dummy_img, verbose=False, imgsz=imgsz)
                times.append(time.time() - t0)
            avg_time = np.mean(times)
            std_time = np.std(times)
            fps = 1.0 / avg_time
            print(f"  imgsz={imgsz}: avg_time={avg_time*1000:.1f}ms (std={std_time*1000:.1f}ms), FPS={fps:.1f}")

        # 视频FPS测试
        if os.path.exists(video_file):
            print(f"\n[INFO] 视频FPS测试: {os.path.basename(video_file)}")
            cap = cv2.VideoCapture(video_file)
            frame_count = 0
            t0 = time.time()
            while frame_count < 100:
                ret, frame = cap.read()
                if not ret:
                    break
                model_s.predict(frame, verbose=False, imgsz=640)
                frame_count += 1
            cap.release()
            elapsed = time.time() - t0
            video_fps = frame_count / elapsed
            print(f"  YOLOv11s+CBAM Video FPS (640x640): {video_fps:.1f} (处理{frame_count}帧, 耗时{elapsed:.2f}s)")
    else:
        print(f"[WARNING] 模型文件不存在: {MODEL_S_CBAM}")

    # ============================================================
    # Part 2: P-R曲线生成
    # ============================================================
    print("\n" + "=" * 70)
    print("Part 2: P-R曲线生成")
    print("=" * 70)

    # --- 2.1 YOLOv11n+CBAM P-R曲线 ---
    print("\n--- YOLOv11n+CBAM 验证 & P-R曲线 ---")
    if os.path.exists(MODEL_N_CBAM):
        model_n = YOLO(MODEL_N_CBAM)
        metrics_n = model_n.val(
            data=DATASET_YAML,
            save_json=True,
            plots=True,
            imgsz=640,
            batch=16,
        )

        print(f"\n  === YOLOv11n+CBAM 评估结果 ===")
        print(f"  mAP@0.5:       {metrics_n.box.map50:.4f}")
        print(f"  mAP@0.5:0.95:  {metrics_n.box.map:.4f}")
        print(f"  Precision:      {metrics_n.box.mp:.4f}")
        print(f"  Recall:         {metrics_n.box.mr:.4f}")

        # 各类别详细指标
        names = ['person', 'boat', 'surfboard', 'wood', 'life_buoy']
        print(f"\n  各类别检测精度:")
        print(f"  {'类别':<15} {'P':>8} {'R':>8} {'mAP50':>8} {'mAP50-95':>10}")
        print(f"  {'-'*55}")
        for i, name in enumerate(names):
            if i < len(metrics_n.box.maps):
                p_val = metrics_n.box.p[i] if i < len(metrics_n.box.p) else 0
                r_val = metrics_n.box.r[i] if i < len(metrics_n.box.r) else 0
                map50_val = metrics_n.box.maps[i] if i < len(metrics_n.box.maps) else 0
                print(f"  {name:<15} {p_val:>8.4f} {r_val:>8.4f} {map50_val:>8.4f}")
    else:
        print(f"[WARNING] 模型文件不存在: {MODEL_N_CBAM}")

    # --- 2.2 YOLOv11s+CBAM P-R曲线 ---
    print("\n--- YOLOv11s+CBAM 验证 & P-R曲线 ---")
    if os.path.exists(MODEL_S_CBAM):
        model_s = YOLO(MODEL_S_CBAM)
        metrics_s = model_s.val(
            data=DATASET_YAML,
            save_json=True,
            plots=True,
            imgsz=640,
            batch=16,
        )

        print(f"\n  === YOLOv11s+CBAM 评估结果 ===")
        print(f"  mAP@0.5:       {metrics_s.box.map50:.4f}")
        print(f"  mAP@0.5:0.95:  {metrics_s.box.map:.4f}")
        print(f"  Precision:      {metrics_s.box.mp:.4f}")
        print(f"  Recall:         {metrics_s.box.mr:.4f}")

        # 各类别详细指标
        names = ['person', 'boat', 'surfboard', 'wood', 'life_buoy']
        print(f"\n  各类别检测精度:")
        print(f"  {'类别':<15} {'P':>8} {'R':>8} {'mAP50':>8} {'mAP50-95':>10}")
        print(f"  {'-'*55}")
        for i, name in enumerate(names):
            if i < len(metrics_s.box.maps):
                p_val = metrics_s.box.p[i] if i < len(metrics_s.box.p) else 0
                r_val = metrics_s.box.r[i] if i < len(metrics_s.box.r) else 0
                map50_val = metrics_s.box.maps[i] if i < len(metrics_s.box.maps) else 0
                print(f"  {name:<15} {p_val:>8.4f} {r_val:>8.4f} {map50_val:>8.4f}")
    else:
        print(f"[WARNING] 模型文件不存在: {MODEL_S_CBAM}")

    # ============================================================
    # Part 3: 收集所有图表文件路径
    # ============================================================
    print("\n" + "=" * 70)
    print("Part 3: 训练输出图表文件路径")
    print("=" * 70)

    runs_dir = os.path.join(PROJECT_ROOT, 'runs', 'ultralytics')
    chart_files = {}

    for run_name in os.listdir(runs_dir):
        run_path = os.path.join(runs_dir, run_name)
        if not os.path.isdir(run_path):
            continue
        charts = []
        for f in os.listdir(run_path):
            if f.endswith('.png'):
                charts.append(os.path.join(run_path, f))
        # 也检查val子目录
        val_dir = os.path.join(run_path, 'val')
        if os.path.isdir(val_dir):
            for f in os.listdir(val_dir):
                if f.endswith('.png'):
                    charts.append(os.path.join(val_dir, f))
        # 也检查val2, val3等子目录
        for subdir in os.listdir(run_path):
            sub_path = os.path.join(run_path, subdir)
            if os.path.isdir(sub_path) and subdir.startswith('val'):
                for f in os.listdir(sub_path):
                    if f.endswith('.png'):
                        charts.append(os.path.join(sub_path, f))
        if charts:
            chart_files[run_name] = sorted(charts)

    for run_name, files in chart_files.items():
        print(f"\n  [{run_name}]")
        for f in files:
            print(f"    {f}")

    print("\n" + "=" * 70)
    print("测试完成！")
    print("=" * 70)
