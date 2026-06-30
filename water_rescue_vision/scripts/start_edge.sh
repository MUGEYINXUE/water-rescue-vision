#!/bin/bash
# ============================================
# Water Rescue Vision - 边缘端Jetson启动脚本
# ============================================
# 在Jetson设备上启动推理服务的完整流程:
#   1. 检查环境依赖
#   2. 设置功耗模式
#   3. 启动推理服务
#   4. 健康检查循环
#
# 使用方法:
#   bash scripts/start_edge.sh [OPTIONS]
#
# 选项:
#   --model-path PATH      模型文件路径 (必填)
#   --stream-url URL       视频流地址
#   --mavlink CONN         MAVLink连接字符串
#   --power-mode MODE      功耗模式 (MAXN/15W/10W, 默认: MAXN)
#   --conf-threshold VAL   检测置信度阈值 (默认: 0.25)
#   --iou-threshold VAL    NMS IoU阈值 (默认: 0.65)
#   --no-docker            不使用Docker，直接运行
#   --health-retry N       健康检查重试次数 (默认: 30)
#   --health-interval SEC  健康检查间隔秒数 (默认: 5)
#   -h, --help             显示帮助信息
#
# 示例:
#   bash scripts/start_edge.sh --model-path /data/models/model.engine
#   bash scripts/start_edge.sh --model-path /data/models/model.engine --power-mode 15W --no-docker
# ============================================

set -euo pipefail

# ---- 颜色输出 ----
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m'

log_info()  { echo -e "${GREEN}[INFO]${NC} $(date '+%H:%M:%S') $1"; }
log_warn()  { echo -e "${YELLOW}[WARN]${NC} $(date '+%H:%M:%S') $1"; }
log_error() { echo -e "${RED}[ERROR]${NC} $(date '+%H:%M:%S') $1"; }
log_step()  { echo -e "${BLUE}[STEP]${NC} $(date '+%H:%M:%S') $1"; }

# ---- 默认参数 ----
MODEL_PATH=""
STREAM_URL="rtsp://192.168.1.100:554/stream"
MAVLINK_CONN="udp:127.0.0.1:14550"
POWER_MODE="MAXN"
CONF_THRESHOLD="0.25"
IOU_THRESHOLD="0.65"
NO_DOCKER=false
HEALTH_RETRY=30
HEALTH_INTERVAL=5
CONTAINER_NAME="water-rescue-inference"
API_PORT=8000
METRICS_PORT=9090

# 项目根目录
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
DEPLOY_DIR="${PROJECT_ROOT}/deploy"

# ---- 参数解析 ----
parse_args() {
    while [ $# -gt 0 ]; do
        case "$1" in
            --model-path)
                MODEL_PATH="$2"; shift 2 ;;
            --stream-url)
                STREAM_URL="$2"; shift 2 ;;
            --mavlink)
                MAVLINK_CONN="$2"; shift 2 ;;
            --power-mode)
                POWER_MODE="$2"; shift 2 ;;
            --conf-threshold)
                CONF_THRESHOLD="$2"; shift 2 ;;
            --iou-threshold)
                IOU_THRESHOLD="$2"; shift 2 ;;
            --no-docker)
                NO_DOCKER=true; shift ;;
            --health-retry)
                HEALTH_RETRY="$2"; shift 2 ;;
            --health-interval)
                HEALTH_INTERVAL="$2"; shift 2 ;;
            -h|--help)
                usage; exit 0 ;;
            *)
                log_error "未知参数: $1"
                usage; exit 1 ;;
        esac
    done

    if [ -z "${MODEL_PATH}" ]; then
        log_error "必须指定模型路径 (--model-path)"
        usage; exit 1
    fi

    if [ ! -f "${MODEL_PATH}" ]; then
        log_error "模型文件不存在: ${MODEL_PATH}"
        exit 1
    fi
}

usage() {
    cat <<EOF
Water Rescue Vision - 边缘端Jetson启动脚本

使用方法:
  bash scripts/start_edge.sh --model-path PATH [OPTIONS]

必填选项:
  --model-path PATH      模型文件路径

可选选项:
  --stream-url URL       视频流地址 (默认: rtsp://192.168.1.100:554/stream)
  --mavlink CONN         MAVLink连接字符串 (默认: udp:127.0.0.1:14550)
  --power-mode MODE      功耗模式 (MAXN/15W/10W, 默认: MAXN)
  --conf-threshold VAL   检测置信度阈值 (默认: 0.25)
  --iou-threshold VAL    NMS IoU阈值 (默认: 0.65)
  --no-docker            不使用Docker，直接运行
  --health-retry N       健康检查重试次数 (默认: 30)
  --health-interval SEC  健康检查间隔秒数 (默认: 5)
  -h, --help             显示帮助信息

示例:
  bash scripts/start_edge.sh --model-path /data/models/model.engine
  bash scripts/start_edge.sh --model-path /data/models/model.engine --power-mode 15W --no-docker
EOF
}

# ---- 步骤1: 检查环境依赖 ----
check_environment() {
    log_step "=== [1/4] 检查环境依赖 ==="

    # 检查Jetson平台
    if [ -f /etc/nv_tegra_release ]; then
        log_info "检测到Jetson平台: $(head -1 /etc/nv_tegra_release)"
    else
        log_warn "未检测到Jetson平台（/etc/nv_tegra_release 不存在）"
        log_warn "部分功能可能不可用"
    fi

    # 检查Docker
    if [ "${NO_DOCKER}" = false ]; then
        if ! command -v docker &> /dev/null; then
            log_error "Docker未安装，请先安装Docker或使用 --no-docker 模式"
            exit 1
        fi

        if ! docker info &> /dev/null; then
            log_error "Docker守护进程未运行"
            exit 1
        fi

        # 检查NVIDIA Container Runtime
        if ! docker info 2>/dev/null | grep -q "nvidia"; then
            log_warn "未检测到NVIDIA Container Runtime，GPU可能不可用"
        fi

        log_info "Docker环境检查通过"
    else
        # 不使用Docker时检查Python环境
        if ! command -v python3 &> /dev/null; then
            log_error "Python3未安装"
            exit 1
        fi

        # 检查关键Python包
        local missing_packages=()
        for pkg in tensorrt cv2 fastapi uvicorn prometheus_client; do
            if ! python3 -c "import ${pkg}" 2>/dev/null; then
                missing_packages+=("${pkg}")
            fi
        done

        if [ ${#missing_packages[@]} -gt 0 ]; then
            log_warn "缺少Python包: ${missing_packages[*]}"
            log_warn "请运行: pip3 install -r requirements-infer.txt"
        fi

        log_info "Python环境检查通过"
    fi

    # 检查模型文件
    log_info "模型文件: ${MODEL_PATH} ($(du -h "${MODEL_PATH}" | cut -f1))"

    # 检查磁盘空间
    local available_kb
    available_kb=$(df -k "$(dirname "${MODEL_PATH}")" | tail -1 | awk '{print $4}')
    local available_gb=$((available_kb / 1024 / 1024))
    if [ ${available_gb} -lt 2 ]; then
        log_warn "磁盘空间不足: ${available_gb}GB 可用（建议 >= 2GB）"
    else
        log_info "磁盘空间: ${available_gb}GB 可用"
    fi

    # 检查内存
    local total_mem_kb
    total_mem_kb=$(grep MemTotal /proc/meminfo | awk '{print $2}')
    local total_mem_gb=$((total_mem_kb / 1024 / 1024))
    log_info "系统内存: ${total_mem_gb}GB"

    log_info "环境依赖检查通过"
}

# ---- 步骤2: 设置功耗模式 ----
setup_power_mode() {
    log_step "=== [2/4] 设置Jetson功耗模式 ==="

    if [ ! -f /etc/nv_tegra_release ]; then
        log_warn "非Jetson平台，跳过功耗模式设置"
        return 0
    fi

    if [ -f "${DEPLOY_DIR}/jetson/power_mode.sh" ]; then
        log_info "切换功耗模式: ${POWER_MODE}"
        sudo bash "${DEPLOY_DIR}/jetson/power_mode.sh" "${POWER_MODE}"
    else
        log_warn "功耗模式脚本不存在，尝试手动设置..."

        # 手动设置功耗模式
        case "${POWER_MODE}" in
            MAXN)
                sudo nvpmodel -m 0 2>/dev/null || log_warn "nvpmodel设置失败"
                sudo jetson_clocks 2>/dev/null || log_warn "jetson_clocks设置失败"
                ;;
            15W)
                sudo nvpmodel -m 1 2>/dev/null || log_warn "nvpmodel设置失败"
                ;;
            10W)
                sudo nvpmodel -m 2 2>/dev/null || log_warn "nvpmodel设置失败"
                ;;
            *)
                log_warn "未知功耗模式: ${POWER_MODE}"
                ;;
        esac
    fi

    # 设置风扇最大转速
    if [ -f /sys/devices/pwm-fan/target_pwm ]; then
        sudo sh -c 'echo 255 > /sys/devices/pwm-fan/target_pwm' 2>/dev/null || true
        log_info "风扇已设置为最大转速"
    fi

    # 显示温度
    log_info "当前温度:"
    for zone in /sys/devices/virtual/thermal/thermal_zone*/temp; do
        if [ -f "$zone" ]; then
            temp=$(cat "$zone" 2>/dev/null || echo "0")
            temp_c=$(echo "scale=1; ${temp} / 1000" | bc 2>/dev/null || echo "${temp}")
            zone_name=$(cat "$(dirname $zone)/type" 2>/dev/null || echo "unknown")
            echo "  ${zone_name}: ${temp_c}°C"
        fi
    done

    log_info "功耗模式设置完成: ${POWER_MODE}"
}

# ---- 步骤3: 启动推理服务 ----
start_inference() {
    log_step "=== [3/4] 启动推理服务 ==="

    if [ "${NO_DOCKER}" = true ]; then
        start_inference_native
    else
        start_inference_docker
    fi
}

# 使用Docker启动
start_inference_docker() {
    log_info "使用Docker启动推理服务..."

    # 停止旧容器
    docker rm -f "${CONTAINER_NAME}" 2>/dev/null || true

    # 模型目录
    local model_dir
    model_dir="$(dirname "${MODEL_PATH}")"
    local model_file
    model_file="$(basename "${MODEL_PATH}")"

    # 启动容器
    docker run -d \
        --runtime nvidia \
        --name "${CONTAINER_NAME}" \
        --restart unless-stopped \
        --network host \
        -v "${model_dir}:/workspace/models:ro" \
        -e MODEL_PATH="/workspace/models/${model_file}" \
        -e TRT_ENGINE_PATH="/workspace/models/${model_file}" \
        -e VIDEO_STREAM_URL="${STREAM_URL}" \
        -e CONF_THRESHOLD="${CONF_THRESHOLD}" \
        -e IOU_THRESHOLD="${IOU_THRESHOLD}" \
        -e MAVLINK_CONNECTION="${MAVLINK_CONN}" \
        -e JETSON_POWER_MODE="${POWER_MODE}" \
        -e LOG_LEVEL=info \
        water-rescue-vision:inference

    log_info "Docker容器已启动: ${CONTAINER_NAME}"
}

# 直接运行（不使用Docker）
start_inference_native() {
    log_info "直接启动推理服务（非Docker模式）..."

    cd "${PROJECT_ROOT}"

    # 导出环境变量
    export MODEL_PATH
    export TRT_ENGINE_PATH="${MODEL_PATH}"
    export VIDEO_STREAM_URL="${STREAM_URL}"
    export CONF_THRESHOLD
    export IOU_THRESHOLD
    export MAVLINK_CONNECTION="${MAVLINK_CONN}"
    export JETSON_POWER_MODE="${POWER_MODE}"
    export LOG_LEVEL=info

    # 后台启动推理服务
    nohup python3 -m system.main \
        --engine "${MODEL_PATH}" \
        --stream "${STREAM_URL}" \
        --mavlink "${MAVLINK_CONN}" \
        --conf-threshold "${CONF_THRESHOLD}" \
        --iou-threshold "${IOU_THRESHOLD}" \
        > /workspace/logs/inference.log 2>&1 &

    local pid=$!
    log_info "推理服务已启动 (PID: ${pid})"

    # 记录PID以便后续管理
    echo "${pid}" > /tmp/water_rescue_inference.pid
}

# ---- 步骤4: 健康检查循环 ----
health_check_loop() {
    log_step "=== [4/4] 健康检查 ==="

    local retry=0
    local max_retry=${HEALTH_RETRY}
    local interval=${HEALTH_INTERVAL}

    log_info "开始健康检查 (最多重试 ${max_retry} 次, 间隔 ${interval}秒)..."

    while [ ${retry} -lt ${max_retry} ]; do
        retry=$((retry + 1))

        # 检查健康端点
        local health_response
        health_response=$(curl -sf "http://localhost:${API_PORT}/health" 2>/dev/null || echo "")

        if [ -n "${health_response}" ]; then
            log_info "健康检查通过! (第 ${retry} 次尝试)"
            log_info "响应: ${health_response}"

            # 显示服务信息
            echo ""
            echo "============================================"
            echo " 推理服务已启动"
            echo "============================================"
            echo " API地址:   http://localhost:${API_PORT}"
            echo " 健康检查:  http://localhost:${API_PORT}/health"
            echo " 就绪检查:  http://localhost:${API_PORT}/ready"
            echo " 指标地址:  http://localhost:${METRICS_PORT}/metrics"
            echo " 模型路径:  ${MODEL_PATH}"
            echo " 功耗模式:  ${POWER_MODE}"
            echo "============================================"
            echo ""

            # 持续监控循环
            monitor_loop
            return 0
        fi

        log_info "健康检查第 ${retry}/${max_retry} 次失败，${interval}秒后重试..."

        # 检查容器/进程是否还在运行
        if [ "${NO_DOCKER}" = false ]; then
            if ! docker ps --format '{{.Names}}' | grep -q "${CONTAINER_NAME}"; then
                log_error "容器已退出，查看日志:"
                docker logs "${CONTAINER_NAME}" --tail 50
                exit 1
            fi
        else
            if [ -f /tmp/water_rescue_inference.pid ]; then
                local pid
                pid=$(cat /tmp/water_rescue_inference.pid)
                if ! kill -0 "${pid}" 2>/dev/null; then
                    log_error "推理进程已退出，查看日志:"
                    tail -50 /workspace/logs/inference.log
                    exit 1
                fi
            fi
        fi

        sleep ${interval}
    done

    log_error "健康检查失败: 服务未在 ${$((max_retry * interval))}秒 内就绪"

    # 输出诊断日志
    if [ "${NO_DOCKER}" = false ]; then
        log_warn "=== 容器日志 ==="
        docker logs "${CONTAINER_NAME}" --tail 100
    else
        log_warn "=== 进程日志 ==="
        tail -100 /workspace/logs/inference.log
    fi

    exit 1
}

# ---- 持续监控循环 ----
monitor_loop() {
    log_info "进入持续监控模式 (Ctrl+C 退出)..."

    local check_interval=30
    local consecutive_failures=0
    local max_failures=3

    while true; do
        sleep ${check_interval}

        # 健康检查
        if curl -sf "http://localhost:${API_PORT}/health" > /dev/null 2>&1; then
            if [ ${consecutive_failures} -gt 0 ]; then
                log_info "服务恢复正常"
            fi
            consecutive_failures=0
        else
            consecutive_failures=$((consecutive_failures + 1))
            log_warn "健康检查失败 (${consecutive_failures}/${max_failures})"

            if [ ${consecutive_failures} -ge ${max_failures} ]; then
                log_error "连续 ${max_failures} 次健康检查失败，尝试重启服务..."
                restart_service
                consecutive_failures=0
            fi
        fi

        # 温度监控
        if [ -f /sys/devices/virtual/thermal/thermal_zone0/temp ]; then
            temp=$(cat /sys/devices/virtual/thermal/thermal_zone0/temp 2>/dev/null || echo "0")
            temp_c=$(echo "scale=1; ${temp} / 1000" | bc 2>/dev/null || echo "0")
            # 温度超过80°C告警
            if [ "$(echo "${temp_c} > 80" | bc 2>/dev/null || echo 0)" -eq 1 ]; then
                log_warn "CPU温度过高: ${temp_c}°C"
            fi
        fi
    done
}

# ---- 重启服务 ----
restart_service() {
    log_info "重启推理服务..."

    if [ "${NO_DOCKER}" = false ]; then
        docker restart "${CONTAINER_NAME}"
    else
        if [ -f /tmp/water_rescue_inference.pid ]; then
            local pid
            pid=$(cat /tmp/water_rescue_inference.pid)
            kill "${pid}" 2>/dev/null || true
            sleep 2
        fi
        # 重新启动
        start_inference_native
    fi

    log_info "服务已重启"
}

# ---- 信号处理 ----
cleanup() {
    log_info "收到退出信号，清理资源..."

    if [ "${NO_DOCKER}" = false ]; then
        log_info "停止Docker容器: ${CONTAINER_NAME}"
        docker stop "${CONTAINER_NAME}" 2>/dev/null || true
    else
        if [ -f /tmp/water_rescue_inference.pid ]; then
            local pid
            pid=$(cat /tmp/water_rescue_inference.pid)
            kill "${pid}" 2>/dev/null || true
            rm -f /tmp/water_rescue_inference.pid
        fi
    fi

    log_info "清理完成"
    exit 0
}

trap cleanup SIGINT SIGTERM

# ---- 主逻辑 ----
main() {
    parse_args "$@"

    echo ""
    echo "============================================"
    echo " Water Rescue Vision - 边缘端启动"
    echo "============================================"
    echo " 模型路径: ${MODEL_PATH}"
    echo " 视频流:   ${STREAM_URL}"
    echo " MAVLink:  ${MAVLINK_CONN}"
    echo " 功耗模式: ${POWER_MODE}"
    echo " 置信度:   ${CONF_THRESHOLD}"
    echo " IoU阈值:  ${IOU_THRESHOLD}"
    echo " Docker:   $([ "${NO_DOCKER}" = false ] && echo "是" || echo "否")"
    echo "============================================"
    echo ""

    check_environment
    setup_power_mode
    start_inference
    health_check_loop
}

main "$@"