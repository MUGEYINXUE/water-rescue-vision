"""评估WADE模型并对比CBAM baseline"""
import sys
import multiprocessing
from pathlib import Path

multiprocessing.freeze_support()

PROJECT_ROOT = Path(__file__).parent
sys.path.insert(0, str(PROJECT_ROOT))

from ultralytics import YOLO
from models.detector.ultralytics_custom_modules import register_custom_modules


def evaluate_model(model_path, model_name):
    """评估模型"""
    register_custom_modules()
    model = YOLO(str(model_path))
    metrics = model.val(
        data=str(PROJECT_ROOT.parent / "database" / "mobdrone_yolo_enhanced" / "dataset.yaml"),
        imgsz=640,
        batch=8,
        device=0,
        workers=4,
        verbose=True,
    )

    sep = "=" * 60
    print(f"\n{sep}")
    print(f"{model_name} 评估结果")
    print(sep)
    print(f"mAP@0.5: {metrics.box.map50:.4f}")
    print(f"mAP@0.5:0.95: {metrics.box.map:.4f}")
    print(f"各类别mAP@0.5:")
    class_names = ['person', 'boat', 'surfboard', 'wood', 'life_buoy']
    for i, name in enumerate(class_names):
        print(f"  {name}: {metrics.box.ap50[i]:.4f}")
    print(f"Precision: {metrics.box.mp:.4f}")
    print(f"Recall: {metrics.box.mr:.4f}")
    print(sep)

    return metrics


def main():
    # 评估WADE best模型
    wade_best = PROJECT_ROOT / "runs" / "ultralytics" / "wade_enhanced" / "weights" / "best.pt"
    if wade_best.exists():
        print("[INFO] 评估WADE best模型")
        wade_metrics = evaluate_model(wade_best, "YOLOv11n + WADE (best)")

    # 评估WADE last模型
    wade_last = PROJECT_ROOT / "runs" / "ultralytics" / "wade_enhanced" / "weights" / "last.pt"
    if wade_last.exists():
        print("\n[INFO] 评估WADE last模型")
        wade_last_metrics = evaluate_model(wade_last, "YOLOv11n + WADE (last)")

    # 评估CBAM模型
    cbam_best = PROJECT_ROOT / "runs" / "ultralytics" / "loop_r2_yolo11n_cbam_fixed" / "weights" / "best.pt"
    if cbam_best.exists():
        print("\n[INFO] 评估CBAM baseline模型")
        cbam_metrics = evaluate_model(cbam_best, "YOLOv11n + CBAM (best)")

    # 对比总结
    print("\n" + "=" * 60)
    print("对比总结")
    print("=" * 60)


if __name__ == "__main__":
    main()