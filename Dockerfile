# Use the official vLLM image as the base
FROM vllm/vllm-openai:latest

# Install additional utilities for medical data processing and faster downloads
RUN pip install --no-cache-dir bitsandbytes hf_transfer 

# Set environment variables for high-speed model downloading
ENV HF_HUB_ENABLE_HF_TRANSFER=1

# Working directory
WORKDIR /serve
