#!/bin/bash
# ============================================
# Water Rescue Vision - Benchmark Script
# ============================================
# Usage: bash scripts/benchmark.sh [ENGINE_PATH]
# Example: bash scripts/benchmark.sh runs/export/model.engine

ENGINE_PATH=${1:-"runs/export/model.engine"}
NUM_WARMUP=50
NUM_ITER=200

echo "[INFO] Running benchmark..."
echo "[INFO] Engine: ${ENGINE_PATH}"
echo "[INFO] Warmup: ${NUM_WARMUP} iterations"
echo "[INFO] Benchmark: ${NUM_ITER} iterations"

python -c "
from evaluation.fps_benchmark import FpsBenchmark
benchmark = FpsBenchmark(engine_path='${ENGINE_PATH}')
results = benchmark.run(num_warmup=${NUM_WARMUP}, num_iter=${NUM_ITER})
print('=' * 50)
print(f'Average FPS: {results[\"avg_fps\"]:.1f}')
print(f'Average Latency: {results[\"avg_latency_ms\"]:.2f} ms')
print(f'P50 Latency: {results[\"p50_latency_ms\"]:.2f} ms')
print(f'P95 Latency: {results[\"p95_latency_ms\"]:.2f} ms')
print(f'P99 Latency: {results[\"p99_latency_ms\"]:.2f} ms')
print('=' * 50)
"

echo "[INFO] Benchmark completed"