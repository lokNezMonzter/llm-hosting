#!/bin/bash

CONTAINER_NAME="vllm-teacher"
IMAGE_NAME="vllm-inference"
MODEL_ID="unsloth/medgemma-27b-text-it-bnb-4bit"
MAX_CTX=16384

echo "▶️  Building container image..."
docker build -t "$IMAGE_NAME" .

echo "⛔ Stopping and removing existing VLLM container ($CONTAINER_NAME) ..."
docker rm -f "$CONTAINER_NAME" 2>/dev/null

echo "🟠 Starting VLLM server with $MODEL_ID..."
docker run -d \
  --name "$CONTAINER_NAME" \
  --gpus all \
  --ipc=host \
  --stop-timeout 30 \
  -e PYTORCH_CUDA_ALLOC_CONF="expandable_segments: True" \
  -p 8000:8000 \
  --env-file .env \
  -e HF_HOME=/huggingface_cache \
  -e TRITON_CACHE_DIR=/triton_cache \
  -v /mnt/models/hf_cache:/huggingface_cache \
  -v /mnt/models/triton_cache:/triton_cache \
  -v /mnt/models/outputs:/data \
  -v "$(pwd):/serve" \
  "$IMAGE_NAME" \
  --model "$MODEL_ID" \
  --max-model-len "$MAX_CTX" \
  --gpu-memory-utilization 0.95 \
  --max-num-seqs 48 \
  --dtype bfloat16 \
  --quantization bitsandbytes \
  --load-format bitsandbytes \
  --kv-cache-dtype bfloat16 \
  --trust-remote-code

echo "✅ Container started successfully."
echo "⚠️  You can monitor the model downloading and loading via:"
echo "docker logs -f $CONTAINER_NAME"
