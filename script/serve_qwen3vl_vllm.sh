#!/bin/bash
# ============================================================
# vLLM 部署 Qwen3-VL 推理服务
# 适配 vLLM >= 0.11.0
# 使用方式: bash serve_qwen3vl_vllm.sh
# ============================================================

# ---------- 可配置参数 ----------
MODEL_PATH="/remote-home/share/liangZhang/MTMM/models/qwen3-vl"
# 若评测脚本用 file:// 传视频, 需允许本地路径 (取消下行注释或改为你的数据根目录)
ALLOWED_MEDIA_PATH="/remote-home/share/liangZhang/MTMM/LongVideoBench"
# 如果模型路径不同请修改上面这行
PORT=8000
TENSOR_PARALLEL_SIZE=1
GPU_MEMORY_UTILIZATION=0.85
MAX_MODEL_LEN=32768
MAX_NUM_SEQS=4
# --------------------------------

echo "=========================================="
echo " Starting vLLM server for Qwen3-VL"
echo " Model: ${MODEL_PATH}"
echo " Port:  ${PORT}"
echo " TP:    ${TENSOR_PARALLEL_SIZE}"
echo "=========================================="

# 注意: vLLM 0.11.x 使用 "vllm serve" 命令（而非 python -m）
# --mm-processor-cache-gb 0 关闭多模态缓存，避免 "Expected a cached item for mm_hash" 报错
vllm serve "${MODEL_PATH}" \
    --port ${PORT} \
    --tensor-parallel-size ${TENSOR_PARALLEL_SIZE} \
    --gpu-memory-utilization ${GPU_MEMORY_UTILIZATION} \
    --max-model-len ${MAX_MODEL_LEN} \
    --max-num-seqs ${MAX_NUM_SEQS} \
    --trust-remote-code \
    --dtype auto \
    --served-model-name "qwen3-vl" \
    --allowed-local-media-path "${ALLOWED_MEDIA_PATH}" \