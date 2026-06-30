from ultralytics import YOLO

if __name__ == '__main__':
    model = YOLO("D:/0硕士/研1/2025_2026/智能建造大赛/project/water_rescue_vision/runs/ultralytics/baseline_yolo11n/weights/last.pt")
    results = model.train(resume=True)
