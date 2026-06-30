"""
恢复YOLOv11n+CBAM增强数据集训练脚本
从epoch 33中断处继续训练
"""
import sys
import os
import multiprocessing

# Windows multiprocessing保护
multiprocessing.freeze_support()

# 确保项目路径在sys.path中
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def main():
    from models.detector.ultralytics_custom_modules import register_custom_modules
    register_custom_modules()

    from ultralytics import YOLO

    # 加载中断的权重，resume训练
    model = YOLO('runs/ultralytics/loop_r1_cbam_enhanced/weights/last.pt')
    model.train(resume=True)


if __name__ == '__main__':
    main()