#!/bin/bash
# ============================================================================
# launch_ddp.sh - Launch Dual RTX 5090 DDP Training
# ============================================================================
# Uses torchrun for automatic DDP setup
# ============================================================================

set -e

echo "============================================================"
echo "Deep MCCFR - Dual RTX 5090 DDP Training"
echo "============================================================"

# Configuration
NUM_GPUS=2
BATCH_SIZE=8192  # Total batch size (4096 per GPU)
ITERATIONS=1000000
PRECISION="bf16"  # bf16 (recommended), fp16 (legacy), fp8 (experimental)

echo "GPUs: $NUM_GPUS"
echo "Total batch size: $BATCH_SIZE"
echo "Precision: $PRECISION"
echo "============================================================"
echo ""

# Launch with torchrun
torchrun \
    --nproc_per_node=$NUM_GPUS \
    --nnodes=1 \
    --node_rank=0 \
    --master_addr=localhost \
    --master_port=29500 \
    train_ddp.py \
    --total-iterations $ITERATIONS \
    --batch-size $BATCH_SIZE \
    --precision $PRECISION \
    --auto-resume \
    --checkpoint-freq 1000 \
    --buffer-capacity 500000 \
    --accumulation-steps 1

echo ""
echo "============================================================"
echo "Training complete!"
echo "============================================================"
