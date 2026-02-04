# ============================================================================
# Dockerfile - Deep MCCFR Poker AI
# ============================================================================
# Production Docker image optimized for NVIDIA RTX 4090 + CUDA 11.8
# ============================================================================

FROM nvidia/cuda:11.8.0-cudnn8-devel-ubuntu22.04

# Prevent interactive prompts during build
ENV DEBIAN_FRONTEND=noninteractive
ENV PYTHONUNBUFFERED=1

# Install system dependencies
RUN apt-get update && apt-get install -y \
    python3.10 \
    python3-pip \
    python3.10-dev \
    git \
    wget \
    curl \
    vim \
    htop \
    && rm -rf /var/lib/apt/lists/*

# Create symlinks for python
RUN ln -s /usr/bin/python3.10 /usr/bin/python && \
    ln -s /usr/bin/pip3 /usr/bin/pip

# Upgrade pip
RUN python -m pip install --no-cache-dir --upgrade pip setuptools wheel

# Install PyTorch 2.0.1 with CUDA 11.8 support
RUN pip install --no-cache-dir \
    torch==2.0.1 \
    torchvision==0.15.2 \
    --index-url https://download.pytorch.org/whl/cu118

# Install Python dependencies
RUN pip install --no-cache-dir \
    numpy==1.24.3 \
    tqdm==4.65.0 \
    treys==0.1.1 \
    tensorboard==2.13.0 \
    wandb==0.15.4 \
    psutil==5.9.5

# Set CUDA environment variables
ENV CUDA_HOME=/usr/local/cuda
ENV PATH=$CUDA_HOME/bin:$PATH
ENV LD_LIBRARY_PATH=$CUDA_HOME/lib64:$LD_LIBRARY_PATH

# Enable CUDA persistent cache
ENV CUDA_CACHE_DISABLE=0
ENV CUDA_CACHE_PATH=/app/.nv/ComputeCache

# Optimize for RTX 4090
ENV CUDA_LAUNCH_BLOCKING=0
ENV TORCH_CUDNN_V8_API_ENABLED=1

# Set working directory
WORKDIR /app

# Copy application code
COPY . /app/

# Create necessary directories
RUN mkdir -p /app/checkpoints /app/logs /app/.nv/ComputeCache

# Expose TensorBoard port
EXPOSE 6006

# Health check
HEALTHCHECK --interval=60s --timeout=10s --start-period=30s --retries=3 \
    CMD python -c "import torch; assert torch.cuda.is_available()" || exit 1

# Default command - production training with auto-resume
CMD ["python", "train_production.py", \
    "--auto-resume", \
    "--total-iterations", "1000000", \
    "--checkpoint-freq", "1000", \
    "--use-amp", \
    "--device", "cuda"]
