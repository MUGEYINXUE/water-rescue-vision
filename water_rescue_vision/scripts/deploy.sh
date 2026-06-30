#!/bin/bash
# ============================================
# Water Rescue Vision - 一键部署脚本
# ============================================
# 使用方法:
#   bash scripts/deploy.sh [TARGET] [OPTIONS]
#
# 目标:
#   jetson   - 部署到Jetson边缘设备
#   k8s      - 部署到Kubernetes集群
#   local    - 本地Docker Compose部署
#
# 选项:
#   --image-tag TAG        镜像标签 (默认: latest)
#   --namespace NS         K8s命名空间 (默认: water-rescue)
#   --model-path PATH      模型文件路径
#   --registry REG         镜像仓库地址
#   --skip-build           跳过镜像构建
#   --skip-push            跳过镜像推送
#   --timeout SECONDS      K8s部署超时 (默认: 300)
#
# 示例:
#   bash scripts/deploy.sh k8s --image-tag v1.0 --namespace water-rescue
#   bash scripts/deploy.sh jetson --model-path /data/models/model.engine
#   bash scripts/deploy.sh local --skip-build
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
TARGET=""
IMAGE_TAG="latest"
NAMESPACE="water-rescue"
MODEL_PATH=""
REGISTRY=""
SKIP_BUILD=false
SKIP_PUSH=false
TIMEOUT=300

# 项目根目录（脚本所在目录的上级）
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
DEPLOY_DIR="${PROJECT_ROOT}/deploy"

# 中间产物跟踪（构建失败时清理）
BUILT_IMAGES=()
FAILED_STEP=""

# ---- 参数解析 ----
parse_args() {
    # 第一个位置参数为TARGET
    if [ $# -gt 0 ]; then
        TARGET="$1"
        shift
    fi

    while [ $# -gt 0 ]; do
        case "$1" in
            --image-tag)
                IMAGE_TAG="$2"; shift 2 ;;
            --namespace)
                NAMESPACE="$2"; shift 2 ;;
            --model-path)
                MODEL_PATH="$2"; shift 2 ;;
            --registry)
                REGISTRY="$2"; shift 2 ;;
            --skip-build)
                SKIP_BUILD=true; shift ;;
            --skip-push)
                SKIP_PUSH=true; shift ;;
            --timeout)
                TIMEOUT="$2"; shift 2 ;;
            -h|--help)
                usage; exit 0 ;;
            *)
                log_error "未知参数: $1"
                usage; exit 1 ;;
        esac
    done

    # 默认TARGET
    if [ -z "${TARGET}" ]; then
        TARGET="local"
    fi
}

usage() {
    cat <<EOF
Water Rescue Vision - 一键部署脚本

使用方法:
  bash scripts/deploy.sh [TARGET] [OPTIONS]

目标:
  jetson   - 部署到Jetson边缘设备
  k8s      - 部署到Kubernetes集群
  local    - 本地Docker Compose部署

选项:
  --image-tag TAG        镜像标签 (默认: latest)
  --namespace NS         K8s命名空间 (默认: water-rescue)
  --model-path PATH      模型文件路径
  --registry REG         镜像仓库地址
  --skip-build           跳过镜像构建
  --skip-push            跳过镜像推送
  --timeout SECONDS      K8s部署超时 (默认: 300)
  -h, --help             显示帮助信息

示例:
  bash scripts/deploy.sh k8s --image-tag v1.0 --namespace water-rescue
  bash scripts/deploy.sh jetson --model-path /data/models/model.engine
  bash scripts/deploy.sh local --skip-build
EOF
}

# ---- 前置检查 ----
check_prerequisites() {
    log_step "检查部署前置条件..."

    case "${TARGET}" in
        jetson|local)
            if ! command -v docker &> /dev/null; then
                log_error "Docker未安装，请先安装Docker"
                exit 1
            fi
            # 检查Docker是否运行
            if ! docker info &> /dev/null; then
                log_error "Docker守护进程未运行，请启动Docker"
                exit 1
            fi
            ;;
        k8s)
            if ! command -v kubectl &> /dev/null; then
                log_error "kubectl未安装，请先安装kubectl"
                exit 1
            fi
            if ! kubectl cluster-info &> /dev/null; then
                log_error "Kubernetes集群不可达，请检查kubeconfig"
                exit 1
            fi
            ;;
    esac

    # 检查项目目录
    if [ ! -f "${DEPLOY_DIR}/Dockerfile.inference" ]; then
        log_error "推理Dockerfile不存在: ${DEPLOY_DIR}/Dockerfile.inference"
        exit 1
    fi

    log_info "前置条件检查通过"
}

# ---- 构建Docker镜像 ----
build_image() {
    local dockerfile="$1"
    local image_name="$2"
    local full_tag="${image_name}:${IMAGE_TAG}"

    log_step "构建Docker镜像: ${full_tag}"
    log_info "Dockerfile: ${dockerfile}"

    if [ "${SKIP_BUILD}" = true ]; then
        log_warn "跳过镜像构建 (--skip-build)"
        return 0
    fi

    FAILED_STEP="build_${image_name}"

    # 构建镜像
    if ! docker build \
        -t "${full_tag}" \
        -f "${dockerfile}" \
        "${PROJECT_ROOT}"; then
        log_error "镜像构建失败: ${full_tag}"
        cleanup_on_failure
        exit 1
    fi

    BUILT_IMAGES+=("${full_tag}")
    log_info "镜像构建成功: ${full_tag}"

    # 如果指定了仓库地址，打上仓库标签
    if [ -n "${REGISTRY}" ]; then
        local registry_tag="${REGISTRY}/${full_tag}"
        docker tag "${full_tag}" "${registry_tag}"
        log_info "已打仓库标签: ${registry_tag}"
    fi
}

# ---- 推送Docker镜像 ----
push_image() {
    local image_name="$1"
    local full_tag="${image_name}:${IMAGE_TAG}"

    if [ "${SKIP_PUSH}" = true ]; then
        log_warn "跳过镜像推送 (--skip-push)"
        return 0
    fi

    if [ -z "${REGISTRY}" ]; then
        log_warn "未指定镜像仓库地址，跳过推送"
        return 0
    fi

    log_step "推送Docker镜像: ${REGISTRY}/${full_tag}"

    FAILED_STEP="push_${image_name}"

    if ! docker push "${REGISTRY}/${full_tag}"; then
        log_error "镜像推送失败: ${REGISTRY}/${full_tag}"
        cleanup_on_failure
        exit 1
    fi

    log_info "镜像推送成功: ${REGISTRY}/${full_tag}"
}

# ---- 构建失败时清理中间产物 ----
cleanup_on_failure() {
    log_warn "部署失败，清理中间产物..."

    # 删除已构建的镜像
    for img in "${BUILT_IMAGES[@]}"; do
        log_info "删除镜像: ${img}"
        docker rmi -f "${img}" 2>/dev/null || true
    done

    # 如果有仓库标签也清理
    if [ -n "${REGISTRY}" ]; then
        for img in "${BUILT_IMAGES[@]}"; do
            docker rmi -f "${REGISTRY}/${img}" 2>/dev/null || true
        done
    fi

    log_warn "清理完成。失败步骤: ${FAILED_STEP}"
}

# ---- 部署到Jetson ----
deploy_jetson() {
    log_step "=== 部署到Jetson边缘设备 ==="

    # 1. 设置功耗模式
    log_step "[1/4] 设置Jetson功耗模式..."
    if [ -f "${DEPLOY_DIR}/jetson/power_mode.sh" ]; then
        sudo bash "${DEPLOY_DIR}/jetson/power_mode.sh" MAXN
    else
        log_warn "功耗模式脚本不存在，跳过"
    fi

    # 2. 构建推理镜像
    log_step "[2/4] 构建推理Docker镜像..."
    build_image "${DEPLOY_DIR}/Dockerfile.inference" "water-rescue-vision"

    # 3. 停止旧容器
    log_step "[3/4] 停止旧容器..."
    docker rm -f water-rescue-inference 2>/dev/null || true

    # 4. 启动推理容器
    log_step "[4/4] 启动推理服务..."
    local model_mount=""
    if [ -n "${MODEL_PATH}" ]; then
        local model_dir="$(dirname "${MODEL_PATH}")"
        model_mount="-v ${model_dir}:/workspace/models:ro"
    else
        model_mount="-v YOUR_MODEL_ROOT_HERE:/workspace/models:ro"
        log_warn "未指定模型路径，请手动配置卷挂载"
    fi

    docker run -d \
        --runtime nvidia \
        --name water-rescue-inference \
        --restart unless-stopped \
        -p 8000:8000 \
        -p 9090:9090 \
        ${model_mount} \
        -e MODEL_PATH="${MODEL_PATH:-/workspace/models/model.engine}" \
        -e TRT_ENGINE_PATH="${MODEL_PATH:-/workspace/models/model.engine}" \
        -e VIDEO_STREAM_URL="${VIDEO_STREAM_URL:-rtsp://192.168.1.100:554/stream}" \
        -e CONF_THRESHOLD="${CONF_THRESHOLD:-0.25}" \
        -e IOU_THRESHOLD="${IOU_THRESHOLD:-0.65}" \
        -e MAVLINK_CONNECTION="${MAVLINK_CONNECTION:-udp:127.0.0.1:14550}" \
        -e JETSON_POWER_MODE=MAXN \
        -e LOG_LEVEL=info \
        "water-rescue-vision:${IMAGE_TAG}"

    log_info "Jetson部署完成"
    log_info "API地址: http://localhost:8000"
    log_info "指标地址: http://localhost:9090/metrics"

    # 等待服务就绪
    wait_for_healthy "localhost:8000" 60
}

# ---- 部署到Kubernetes ----
deploy_k8s() {
    log_step "=== 部署到Kubernetes集群 ==="

    # 1. 构建推理镜像
    log_step "[1/5] 构建推理Docker镜像..."
    build_image "${DEPLOY_DIR}/Dockerfile.inference" "water-rescue-vision"

    # 2. 推送镜像到仓库
    log_step "[2/5] 推送Docker镜像..."
    push_image "water-rescue-vision"

    # 3. 创建命名空间
    log_step "[3/5] 确保命名空间存在..."
    kubectl create namespace "${NAMESPACE}" 2>/dev/null || true

    # 4. 应用K8s配置
    log_step "[4/5] 应用Kubernetes配置..."

    FAILED_STEP="k8s_apply"

    # 替换镜像标签（如果指定了仓库地址）
    if [ -n "${REGISTRY}" ]; then
        local full_image="${REGISTRY}/water-rescue-vision:${IMAGE_TAG}"
        log_info "使用镜像: ${full_image}"
        # 使用sed替换镜像地址
        sed "s|image: water-rescue-vision:inference|image: ${full_image}|g" \
            "${DEPLOY_DIR}/k8s/inference-deployment.yaml" | \
            kubectl apply -f -
    else
        kubectl apply -f "${DEPLOY_DIR}/k8s/inference-deployment.yaml"
    fi

    kubectl apply -f "${DEPLOY_DIR}/k8s/inference-service.yaml"

    # 5. 等待部署就绪
    log_step "[5/5] 等待部署就绪 (超时: ${TIMEOUT}秒)..."

    FAILED_STEP="k8s_rollout"

    if ! kubectl rollout status deployment/water-rescue-inference \
        -n "${NAMESPACE}" \
        --timeout="${TIMEOUT}s"; then
        log_error "K8s部署超时，输出容器日志供诊断:"
        # 输出Pod日志
        local pod_name
        pod_name=$(kubectl get pods -n "${NAMESPACE}" \
            -l app=water-rescue-inference \
            -o jsonpath='{.items[0].metadata.name}' 2>/dev/null || echo "")
        if [ -n "${pod_name}" ]; then
            log_warn "=== Pod: ${pod_name} 日志 ==="
            kubectl logs "${pod_name}" -n "${NAMESPACE}" --tail=100 || true
            log_warn "=== Pod事件 ==="
            kubectl describe pod "${pod_name}" -n "${NAMESPACE}" | tail -30 || true
        else
            log_error "未找到Pod，检查Deployment状态:"
            kubectl get deployment -n "${NAMESPACE}" || true
            kubectl get pods -n "${NAMESPACE}" || true
        fi
        exit 1
    fi

    log_info "K8s部署完成"
    log_info "服务地址: water-rescue-inference-svc.${NAMESPACE}.svc.cluster.local:8000"
    log_info "指标地址: water-rescue-inference-svc.${NAMESPACE}.svc.cluster.local:9090"

    # 显示部署状态
    kubectl get deployment,svc,pods -n "${NAMESPACE}" -l app=water-rescue-inference
}

# ---- 本地Docker Compose部署 ----
deploy_local() {
    log_step "=== 本地Docker Compose部署 ==="

    # 1. 构建推理镜像
    log_step "[1/2] 构建推理Docker镜像..."
    build_image "${DEPLOY_DIR}/Dockerfile.inference" "water-rescue-vision"

    # 2. 启动服务
    log_step "[2/2] 启动Docker Compose服务..."

    FAILED_STEP="docker_compose_up"

    cd "${PROJECT_ROOT}"
    if ! docker-compose -f deploy/docker-compose.yml up -d inference; then
        log_error "Docker Compose启动失败"
        cleanup_on_failure
        exit 1
    fi

    log_info "本地部署完成"
    log_info "API地址: http://localhost:8000"
    log_info "指标地址: http://localhost:9090/metrics"

    # 等待服务就绪
    wait_for_healthy "localhost:8000" 60
}

# ---- 等待服务健康 ----
wait_for_healthy() {
    local endpoint="$1"
    local max_wait="$2"
    local elapsed=0

    log_info "等待服务就绪: http://${endpoint}/health (最长${max_wait}秒)..."

    while [ ${elapsed} -lt ${max_wait} ]; do
        if curl -sf "http://${endpoint}/health" > /dev/null 2>&1; then
            log_info "服务已就绪! (耗时 ${elapsed}秒)"
            return 0
        fi
        sleep 2
        elapsed=$((elapsed + 2))
    done

    log_warn "服务未在 ${max_wait}秒 内就绪，请检查日志"
    return 1
}

# ---- 主逻辑 ----
main() {
    parse_args "$@"

    echo ""
    echo "============================================"
    echo " Water Rescue Vision - 一键部署"
    echo "============================================"
    echo " 目标:     ${TARGET}"
    echo " 镜像标签: ${IMAGE_TAG}"
    echo " 命名空间: ${NAMESPACE}"
    if [ -n "${MODEL_PATH}" ]; then
        echo " 模型路径: ${MODEL_PATH}"
    fi
    if [ -n "${REGISTRY}" ]; then
        echo " 镜像仓库: ${REGISTRY}"
    fi
    echo "============================================"
    echo ""

    check_prerequisites

    case "${TARGET}" in
        jetson)
            deploy_jetson
            ;;
        k8s)
            deploy_k8s
            ;;
        local)
            deploy_local
            ;;
        *)
            log_error "未知目标: ${TARGET}"
            usage
            exit 1
            ;;
    esac

    echo ""
    log_info "部署完成! 🎉"
}

main "$@"
