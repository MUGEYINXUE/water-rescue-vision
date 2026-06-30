#!/bin/bash
# ============================================
# Jetson Power Mode Switch Script
# ============================================
# Jetson功耗模式切换脚本
# 支持模式: MAXN / 15W / 10W
#
# 使用方法:
#   bash power_mode.sh MAXN     # 最大功耗模式
#   bash power_mode.sh 15W      # 15W功耗模式
#   bash power_mode.sh 10W      # 10W功耗模式
#   bash power_mode.sh query    # 查询当前模式
#
# 需要sudo权限执行nvpmodel和jetson_clocks命令

set -e

# ---- 颜色输出 ----
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m' # No Color

log_info() {
    echo -e "${GREEN}[INFO]${NC} $1"
}

log_warn() {
    echo -e "${YELLOW}[WARN]${NC} $1"
}

log_error() {
    echo -e "${RED}[ERROR]${NC} $1"
}

# ---- 功耗模式定义 ----
# Jetson Xavier NX 模式映射:
#   MODE_0 = MAXN (15W, 2 CPU cores, GPU max)
#   MODE_1 = 15W (6 cores)
#   MODE_2 = 10W (4 cores)
#
# Jetson Orin Nano 模式映射:
#   MODE_0 = MAXN (15W)
#   MODE_1 = 7W

MODE_MAXN=0
MODE_15W=1
MODE_10W=2

# ---- 检查Jetson平台 ----
check_jetson() {
    if [ ! -f /etc/nv_tegra_release ]; then
        log_error "未检测到Jetson平台（/etc/nv_tegra_release 不存在）"
        log_error "此脚本仅适用于NVIDIA Jetson系列设备"
        exit 1
    fi

    # 检查nvpmodel是否可用
    if ! command -v nvpmodel &> /dev/null; then
        log_error "nvpmodel 命令未找到，请确认运行在Jetson平台上"
        exit 1
    fi

    log_info "检测到Jetson平台: $(head -1 /etc/nv_tegra_release)"
}

# ---- 查询当前功耗模式 ----
query_power_mode() {
    log_info "查询当前功耗模式..."
    sudo nvpmodel -q
    log_info "当前CPU频率:"
    for cpu in /sys/devices/system/cpu/cpu*/cpufreq/scaling_cur_freq; do
        if [ -f "$cpu" ]; then
            freq=$(cat "$cpu")
            freq_mhz=$(echo "scale=0; $freq / 1000" | bc 2>/dev/null || echo "$freq")
            echo "  $(basename $(dirname $(dirname $cpu))): ${freq_mhz} MHz"
        fi
    done
    log_warn "如需详细信息，请运行: sudo jetson_clocks --show"
}

# ---- 切换功耗模式 ----
set_power_mode() {
    local mode_name=$1
    local mode_id=$2

    log_info "切换功耗模式: ${mode_name} (id=${mode_id})..."

    # 使用nvpmodel切换
    sudo nvpmodel -m ${mode_id}
    if [ $? -ne 0 ]; then
        log_error "nvpmodel切换失败"
        exit 1
    fi

    log_info "功耗模式已切换为: ${mode_name}"

    # MAXN模式下使用jetson_clocks最大化频率
    if [ "${mode_name}" = "MAXN" ]; then
        log_info "MAXN模式: 执行jetson_clocks最大化频率..."
        if command -v jetson_clocks &> /dev/null; then
            sudo jetson_clocks
            if [ $? -eq 0 ]; then
                log_info "jetson_clocks执行成功，已最大化CPU/GPU/EMC频率"
            else
                log_warn "jetson_clocks执行失败"
            fi
        else
            log_warn "jetson_clocks命令未找到"
        fi

        # 设置风扇为最大转速
        log_info "设置风扇最大转速..."
        if [ -f /sys/devices/pwm-fan/target_pwm ]; then
            sudo sh -c 'echo 255 > /sys/devices/pwm-fan/target_pwm'
            log_info "风扇已设置为最大转速"
        else
            log_warn "风扇控制文件不存在: /sys/devices/pwm-fan/target_pwm"
        fi
    fi

    # 等待模式生效
    sleep 2

    # 显示当前状态
    log_info "当前功耗模式状态:"
    sudo nvpmodel -q

    # 显示温度
    log_info "当前温度:"
    for zone in /sys/devices/virtual/thermal/thermal_zone*/temp; do
        if [ -f "$zone" ]; then
            temp=$(cat "$zone")
            temp_c=$(echo "scale=1; $temp / 1000" | bc 2>/dev/null || echo "${temp}")
            zone_name=$(cat "$(dirname $zone)/type" 2>/dev/null || echo "unknown")
            echo "  ${zone_name}: ${temp_c}°C"
        fi
    done
}

# ---- 主逻辑 ----
main() {
    local target_mode=${1:-"query"}

    check_jetson

    case "${target_mode}" in
        MAXN|maxn)
            set_power_mode "MAXN" ${MODE_MAXN}
            ;;
        15W|15w)
            set_power_mode "15W" ${MODE_15W}
            ;;
        10W|10w)
            set_power_mode "10W" ${MODE_10W}
            ;;
        query|q)
            query_power_mode
            ;;
        *)
            log_error "未知的功耗模式: ${target_mode}"
            echo ""
            echo "用法: bash $0 {MAXN|15W|10W|query}"
            echo ""
            echo "可选模式:"
            echo "  MAXN   - 最大功耗模式（全核心，最高频率）"
            echo "  15W    - 15W功耗模式"
            echo "  10W    - 10W功耗模式（节能）"
            echo "  query  - 查询当前功耗模式"
            exit 1
            ;;
    esac
}

main "$@"
