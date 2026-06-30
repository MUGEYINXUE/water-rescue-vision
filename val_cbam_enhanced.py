import sys
sys.path.insert(0, r'D:/0硕士/研1/2025_2026/智能建造大赛/project/water_rescue_vision')
from models.detector.ultralytics_custom_modules import register_custom_modules
register_custom_modules()
from ultralytics import YOLO

if __name__ == '__main__':
    model = YOLO(r'D:/0硕士/研1/2025_2026/智能建造大赛/project/water_rescue_vision/runs/ultralytics/loop_r1_cbam_enhanced/weights/best.pt')
    metrics = model.val(data=r'D:/0硕士/研1/2025_2026/智能建造大赛/project/database/mobdrone_yolo_enhanced/dataset.yaml', workers=0)

    print(f"mAP@0.5: {metrics.box.map50:.4f}")
    print(f"mAP@0.5:0.95: {metrics.box.map:.4f}")
    print(f"Per-class mAP@0.5: {metrics.box.map50_per_class}")
    print(f"Precision: {metrics.box.mp:.4f}")
    print(f"Recall: {metrics.box.mr:.4f}")

    # Print class names if available
    if hasattr(metrics, 'names'):
        print(f"\nClass names: {metrics.names}")
        for i, name in metrics.names.items():
            if i < len(metrics.box.map50_per_class):
                print(f"  {name}: mAP@0.5 = {metrics.box.map50_per_class[i]:.4f}")
