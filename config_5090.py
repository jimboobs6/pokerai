# ============================================================================
# RTX 5090 DDP Configuration
# ============================================================================

# Hardware
NUM_GPUS = 2
VRAM_PER_GPU = 32  # GB
TOTAL_VRAM = 64    # GB

# Batch Size (scaled for 64GB VRAM)
BATCH_SIZE = 8192        # Total batch size
PER_GPU_BATCH = 4096     # Per-GPU batch size
ACCUMULATION_STEPS = 1   # Can increase if needed

# Precision (Blackwell optimizations)
PRECISION = "bf16"       # bf16, fp16, or fp8 (experimental)

# Training
TOTAL_ITERATIONS = 1_000_000
CHECKPOINT_FREQ = 1000
UPDATE_FREQ = 100
BUFFER_CAPACITY = 500_000  # 5x larger than single GPU

# Network Architecture
CARD_EMBED_DIM = 64
HIDDEN_DIMS = (256, 256, 128)
DROPOUT = 0.1

#Learning Rate
LR = 1e-4
LR_MIN = 1e-6

# DDP Settings
MASTER_ADDR = "localhost"
MASTER_PORT = 29500
BACKEND = "nccl"  # NVIDIA NCCL for GPU communication

# Blackwell Optimizations
ENABLE_TF32 = True           # Tensor Float 32
ENABLE_CUDNN_BENCHMARK = True
FUSED_OPTIMIZER = True       # Fused Adam

# Expected Performance
# -----------------------------------------
# Throughput: ~40k iterations/hour (2x RTX 5090)
# Memory usage: ~50GB / 64GB (78%)
# Training time: 25 hours for 1M iterations
# Cost: $0 (local hardware)
