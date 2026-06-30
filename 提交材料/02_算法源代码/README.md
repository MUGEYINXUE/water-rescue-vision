# 基于边缘计算的低空智能水上救援装备高精度视觉识别系统

## 项目简介

本项目基于YOLOv11改进架构，构建面向低空智能水上救援的高精度视觉识别系统，实现落水人员、船只、浮标等目标的实时检测与智能告警。

## 核心改进

- **BiFPN多尺度特征融合**：替代PANet，双向特征传递+快速归一化加权融合
- **CBAM注意力增强**：通道+空间双重注意力，抑制海面波纹与光照反射干扰
- **解耦检测头**：分类/回归/目标性三分支解耦，避免任务竞争
- **SAHI切片推理**：针对极小目标的切片辅助推理策略
- **轻量化流水线**：剪枝(30%)→蒸馏(T=4)→INT8量化，Jetson Orin NX上达68.2FPS

## 检测类别

| 类别 | 名称 | 说明 |
|------|------|------|
| 0 | Person | 落水人员 |
| 1 | Boat | 船只 |
| 2 | Buoy | 浮标 |

## 目录结构

```
02_算法源代码/
├── train.py                    # 训练入口脚本
├── infer.py                    # 推理入口脚本
├── requirements-train.txt      # 训练依赖
├── requirements-infer.txt      # 推理依赖
├── configs/                    # 配置文件
│   ├── model_config.yaml       # 模型架构配置
│   ├── train_config.yaml       # 训练配置
│   ├── deploy_config.yaml      # 部署配置
│   └── deepspeed_config.json   # DeepSpeed ZeRO-2配置
├── models/
│   ├── detector/               # 检测模型核心
│   │   ├── yolo_v11.py         # YOLOv11改进检测模型
│   │   ├── backbone.py         # CSPDarknet骨干网络
│   │   ├── bifpn.py            # BiFPN多尺度特征融合
│   │   ├── cbam.py             # CBAM注意力模块
│   │   ├── decoupled_head.py   # 解耦检测头
│   │   ├── config.py           # 类别常量
│   │   ├── utils.py            # 数据结构
│   │   └── metadata.py         # 模型元数据
│   ├── sahi/                   # SAHI切片推理
│   ├── trainer/                # 训练模块
│   ├── prune/                  # 模型剪枝
│   ├── distill/                # 知识蒸馏
│   └── quantize/               # 模型量化
├── datasets/                   # 数据集加载与增强
└── scripts/                    # 部署与训练脚本
```

## 快速开始

### 环境安装

```bash
# 训练环境
pip install -r requirements-train.txt

# 推理环境
pip install -r requirements-infer.txt
```

### 模型训练

```bash
# 单卡训练
python train.py --data-root /path/to/SeaDronesSee

# 分布式训练（4卡）
bash scripts/train_distributed.sh 4

# 恢复训练
python train.py --data-root /path/to/SeaDronesSee --resume runs/train/best_latest.pt
```

### 模型推理

```bash
# 单图推理
python infer.py --source test.jpg --weights best.pt

# 视频流推理
python infer.py --source rtsp://YOUR_STREAM_URL --weights best.pt --stream

# SAHI切片推理（小目标增强）
python infer.py --source test.jpg --weights best.pt --sahi

# TensorRT推理
python infer.py --source test.jpg --weights best.engine --backend tensorrt
```

### 模型导出

```bash
# 导出ONNX
bash scripts/export_model.sh

# 部署到Jetson
bash scripts/deploy.sh
```

## 性能指标

| 指标 | 数值 |
|------|------|
| mAP@0.5 | 0.884 |
| Person AP@0.5 | 0.892 |
| Boat AP@0.5 | 0.914 |
| Buoy AP@0.5 | 0.847 |
| FPS (Jetson Orin NX, FP16) | 52.8 |
| FPS (Jetson Orin NX, INT8) | 68.2 |

## 技术栈

- PyTorch >= 2.0 + accelerate + DeepSpeed ZeRO-2
- AdamW优化器 + CosineAnnealingLR + Warmup
- TensorRT FP16/INT8推理加速
- NVIDIA Jetson Orin NX边缘端部署
- MAVLink + QGroundControl地面站通信
- Docker + Kubernetes容器化部署