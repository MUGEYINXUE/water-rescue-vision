#!/bin/bash
# ============================================
# Water Rescue Vision - Model Export Script
# ============================================
# 一键模型导出脚本
# 依次执行 PyTorch→ONNX→ONNX Simplifier→TensorRT 转换流水线
#
# 使用方法:
#   bash scripts/export_model.sh [OPTIONS]
#
# 选项:
#   -m, --model PATH        模型权重路径 (默认: yolo11n.pt)
#   -o, --output DIR        输出目录 (默认: runs/export)
#   -p, --precision MODE    TensorRT精度模式: fp32/fp16/int8 (默认: fp16)
#   -b, --batch-size SIZE   最大batch size (默认: 4)
#   --no-simplify           跳过ONNX简化
#   --no-trt                跳过TensorRT转换
#   -h, --help              显示帮助信息
#
# 示例:
#   bash scripts/export_model.sh -m best.pt -p fp16 -b 4
#   bash scripts/export_model.sh -m best.pt --no-trt

set -e

# ---- 颜色输出 ----
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m'

log_info() { echo -e "${GREEN}[INFO]${NC} $1"; }
log_warn() { echo -e "${YELLOW}[WARN]${NC} $1"; }
log_error() { echo -e "${RED}[ERROR]${NC} $1"; }
log_step() { echo -e "${BLUE}[STEP]${NC} $1"; }

# ---- 默认参数 ----
MODEL_PATH="yolo11n.pt"
OUTPUT_DIR="runs/export"
PRECISION="fp16"
BATCH_SIZE=4
SIMPLIFY=true
CONVERT_TRT=true
LOG_FILE=""

# ---- 参数解析 ----
show_help() {
    echo "Water Rescue Vision - 模型导出脚本"
    echo ""
    echo "用法: bash scripts/export_model.sh [OPTIONS]"
    echo ""
    echo "选项:"
    echo "  -m, --model PATH        模型权重路径 (默认: yolo11n.pt)"
    echo "  -o, --output DIR        输出目录 (默认: runs/export)"
    echo "  -p, --precision MODE    TensorRT精度: fp32/fp16/int8 (默认: fp16)"
    echo "  -b, --batch-size SIZE   最大batch size (默认: 4)"
    echo "  --no-simplify           跳过ONNX简化"
    echo "  --no-trt                跳过TensorRT转换"
    echo "  -h, --help              显示帮助信息"
}

while [[ $# -gt 0 ]]; do
    case $1 in
        -m|--model)
            MODEL_PATH="$2"
            shift 2
            ;;
        -o|--output)
            OUTPUT_DIR="$2"
            shift 2
            ;;
        -p|--precision)
            PRECISION="$2"
            shift 2
            ;;
        -b|--batch-size)
            BATCH_SIZE="$2"
            shift 2
            ;;
        --no-simplify)
            SIMPLIFY=false
            shift
            ;;
        --no-trt)
            CONVERT_TRT=false
            shift
            ;;
        -h|--help)
            show_help
            exit 0
            ;;
        *)
            log_error "未知参数: $1"
            show_help
            exit 1
            ;;
    esac
done

# ---- 验证输入 ----
if [ ! -f "${MODEL_PATH}" ]; then
    log_error "模型文件不存在: ${MODEL_PATH}"
    exit 1
fi

# 创建输出目录
mkdir -p "${OUTPUT_DIR}"

# 日志文件
TIMESTAMP=$(date +%Y%m%d_%H%M%S)
LOG_FILE="${OUTPUT_DIR}/export_${TIMESTAMP}.log"

log_info "=========================================="
log_info "Water Rescue Vision - 模型导出流水线"
log_info "=========================================="
log_info "模型路径: ${MODEL_PATH}"
log_info "输出目录: ${OUTPUT_DIR}"
log_info "精度模式: ${PRECISION}"
log_info "Batch Size: ${BATCH_SIZE}"
log_info "ONNX简化: ${SIMPLIFY}"
log_info "TensorRT转换: ${CONVERT_TRT}"
log_info "日志文件: ${LOG_FILE}"
log_info "=========================================="

# 记录开始时间
START_TIME=$(date +%s)

# ---- Step 1: PyTorch → ONNX ----
log_step "Step 1/3: PyTorch → ONNX 导出"
ONNX_PATH="${OUTPUT_DIR}/model.onnx"

python -c "
import sys
import logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s [%(levelname)s] %(name)s: %(message)s')

import torch
from water_rescue_vision.models.detector.yolo_v11 import YOLOv11WaterRescue
from water_rescue_vision.deploy.export.onnx_exporter import ONNXExporter

# 加载模型
model = YOLOv11WaterRescue()
model.load_pretrained('${MODEL_PATH}')
model.eval()

# 导出ONNX
exporter = ONNXExporter(model, input_size=(1, 3, 640, 640))
success = exporter.export_onnx(
    '${ONNX_PATH}',
    simplify=${SIMPLIFY},
)
sys.exit(0 if success else 1)
" 2>&1 | tee -a "${LOG_FILE}"

if [ $? -ne 0 ]; then
    log_error "ONNX导出失败！请检查日志: ${LOG_FILE}"
    exit 1
fi
log_info "ONNX导出成功: ${ONNX_PATH}"

# ---- Step 2: ONNX Simplifier (如果未在Step 1中执行) ----
if [ "${SIMPLIFY}" = true ]; then
    # 检查简化后的文件是否存在（Step 1中可能已内嵌简化）
    if [ ! -f "${ONNX_PATH}" ]; then
        log_warn "ONNX文件不存在，跳过简化步骤"
    else
        log_step "Step 2/3: ONNX Simplifier (已在导出时执行)"
    fi
else
    log_step "Step 2/3: ONNX Simplifier (已跳过)"
fi

# ---- Step 3: ONNX → TensorRT ----
if [ "${CONVERT_TRT}" = true ]; then
    log_step "Step 3/3: ONNX → TensorRT 转换"
    ENGINE_PATH="${OUTPUT_DIR}/model.engine"

    python -c "
import sys
import logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s [%(levelname)s] %(name)s: %(message)s')

from water_rescue_vision.deploy.export.trt_converter import TRTConverter

converter = TRTConverter(
    precision='${PRECISION}',
    max_batch_size=${BATCH_SIZE},
    dynamic_batch=True,
)
success = converter.convert_tensorrt(
    '${ONNX_PATH}',
    '${ENGINE_PATH}',
    min_batch=1,
    opt_batch=1,
    max_batch=${BATCH_SIZE},
)
sys.exit(0 if success else 1)
" 2>&1 | tee -a "${LOG_FILE}"

    if [ $? -ne 0 ]; then
        log_error "TensorRT转换失败！请检查日志: ${LOG_FILE}"
        exit 1
    fi
    log_info "TensorRT转换成功: ${ENGINE_PATH}"
else
    log_step "Step 3/3: TensorRT转换 (已跳过)"
fi

# ---- 完成 ----
END_TIME=$(date +%s)
ELAPSED=$((END_TIME - START_TIME))

log_info "=========================================="
log_info "模型导出流水线完成！"
log_info "总耗时: ${ELAPSED}秒"
log_info "输出文件:"
if [ -f "${ONNX_PATH}" ]; then
    ONNX_SIZE=$(du -h "${ONNX_PATH}" | cut -f1)
    log_info "  ONNX: ${ONNX_PATH} (${ONNX_SIZE})"
fi
ENGINE_PATH="${OUTPUT_DIR}/model.engine"
if [ -f "${ENGINE_PATH}" ]; then
    ENGINE_SIZE=$(du -h "${ENGINE_PATH}" | cut -f1)
    log_info "  TensorRT: ${ENGINE_PATH} (${ENGINE_SIZE})"
fi
log_info "日志: ${LOG_FILE}"
log_info "=========================================="
