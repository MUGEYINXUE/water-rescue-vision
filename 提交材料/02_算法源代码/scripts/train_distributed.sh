#!/bin/bash
# ============================================
# Water Rescue Vision - 分布式训练启动脚本
# ============================================
# 使用 accelerate + DeepSpeed ZeRO-2 进行分布式训练
# NCCL后端，FP16混合精度
#
# 用法:
#   bash scripts/train_distributed.sh [NUM_GPUS]
#   bash scripts/train_distributed.sh 4
#
# 环境变量:
#   DATA_ROOT        - 数据集根目录（必填）
#   TEACHER_MODEL    - 教师模型路径（可选，用于知识蒸馏）
#   RESUME_CKPT      - 恢复训练的checkpoint路径（可选）

set -e

# ---- 参数解析 ----
NUM_GPUS=${1:-$(nvidia-smi -L 2>/dev/null | wc -l)}

# 如果无法检测GPU数量，默认使用1
if [ -z "$NUM_GPUS" ] || [ "$NUM_GPUS" -eq 0 ]; then
    NUM_GPUS=1
fi

echo "============================================"
echo "Water Rescue Vision - 分布式训练"
echo "============================================"
echo "GPU数量: ${NUM_GPUS}"
echo "后端: NCCL"
echo "精度: FP16混合精度"
echo "DeepSpeed: ZeRO-2"
echo "============================================"

# ---- 数据路径检查 ----
DATA_ROOT=${DATA_ROOT:-"YOUR_DATA_ROOT_HERE"}
if [ "$DATA_ROOT" = "YOUR_DATA_ROOT_HERE" ]; then
    echo "[ERROR] 请设置 DATA_ROOT 环境变量指定数据集路径"
    echo "  示例: export DATA_ROOT=/path/to/sea_drones_see"
    echo "  或:   DATA_ROOT=/path/to/sea_drones_see bash scripts/train_distributed.sh"
    exit 1
fi

echo "[INFO] 数据集路径: ${DATA_ROOT}"

# ---- 构建训练参数 ----
TRAIN_ARGS=""
TRAIN_ARGS="${TRAIN_ARGS} --data-root ${DATA_ROOT}"
TRAIN_ARGS="${TRAIN_ARGS} --model-config configs/model_config.yaml"
TRAIN_ARGS="${TRAIN_ARGS} --train-config configs/train_config.yaml"
TRAIN_ARGS="${TRAIN_ARGS} --deepspeed-config configs/deepspeed_config.json"

# 可选参数
if [ -n "${TEACHER_MODEL}" ]; then
    TRAIN_ARGS="${TRAIN_ARGS} --teacher-model ${TEACHER_MODEL}"
    echo "[INFO] 教师模型: ${TEACHER_MODEL}"
fi

if [ -n "${RESUME_CKPT}" ]; then
    TRAIN_ARGS="${TRAIN_ARGS} --resume ${RESUME_CKPT}"
    echo "[INFO] 恢复训练: ${RESUME_CKPT}"
fi

# ---- NCCL环境配置 ----
export NCCL_DEBUG=INFO
export NCCL_SOCKET_IFNAME=^docker0,lo
export NCCL_IB_DISABLE=1
export NCCL_P2P_DISABLE=0
export OMP_NUM_THREADS=8

# ---- 尝试DeepSpeed分布式训练 ----
echo "[INFO] 尝试使用 DeepSpeed ZeRO-2 启动分布式训练..."

deepspeed_retval=0
deepspeed --num_gpus=${NUM_GPUS} train.py \
    --distributed \
    ${TRAIN_ARGS} || deepspeed_retval=$?

if [ $deepspeed_retval -ne 0 ]; then
    echo "[WARNING] DeepSpeed分布式训练失败（退出码: ${deepspeed_retval}）"
    echo "[WARNING] 可能原因: NCCL通信故障、GPU间通信问题"
    echo "[INFO] 降级为单卡训练模式..."

    # ---- 降级为单卡训练 ----
    CUDA_VISIBLE_DEVICES=0 python train.py \
        ${TRAIN_ARGS} || {
        echo "[ERROR] 单卡训练也失败了，请检查配置和数据"
        exit 1
    }

    echo "[INFO] 单卡训练完成"
else
    echo "[INFO] DeepSpeed分布式训练完成"
fi

echo "============================================"
echo "训练结束"
echo "============================================"
