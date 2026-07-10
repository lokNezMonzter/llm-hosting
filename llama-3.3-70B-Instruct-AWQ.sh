#!/bin/bash

# Define variables
CONTAINER_NAME="vllm-teacher"
IMAGE_NAME="vllm-inference"
MODEL_ID="kosbu/Llama-3.3-70B-Instruct-AWQ"

# Qwen 3.6 supports upto 256k but 32k is enough
MAX_CTX=8192

echo "Building container image..."

# Image layers will now go to /mnt/models/docker-data due to daemon.json change
docker build -t $IMAGE_NAME .

echo "🛑 Stopping and removing existing vLLM container ($CONTAINER_NAME)..."
docker rm -f $CONTAINER_NAME 2>/dev/null

echo "🚀 Starting vLLM server with $MODEL_ID..."
docker run -d \
  --name $CONTAINER_NAME \
  --gpus all \
  --ipc=host \
  --stop-timeout 30 \
  -e PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True" \
  -p 8000:8000 \
  --env-file .env \
  -e HF_HOME=/huggingface_cache \
  -e TRITON_CACHE_DIR=/triton_cache \
  -v /mnt/models/hf_cache:/huggingface_cache \
  -v /mnt/models/triton_cache:/triton_cache \
  -v /mnt/models/outputs:/data \
  -v $(pwd):/serve \
  $IMAGE_NAME \
  --model $MODEL_ID \
  --max-model-len $MAX_CTX \
  --gpu-memory-utilization 0.96 \
  --max-num-seqs 16 \
  --enable-prefix-caching \
  --enable-chunked-prefill \
  --max-num-batched-tokens 2048 \
  --enforce-eager \
  --dtype auto \
  --quantization awq \
  --kv-cache-dtype auto \
  --trust-remote-code 

echo "✅ Container started successfully."
echo "🔍 You can monitor the model downloading and loading via:"
echo "docker logs -f $CONTAINER_NAME"
