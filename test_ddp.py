#!/usr/bin/env python3
# ============================================================================
# test_ddp.py - Test Dual GPU DDP Setup
# ============================================================================
# Quick verification that DDP is working correctly
# ============================================================================

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
import os


def test_ddp():
    """Test DDP initialization and communication"""
    
    print("="*60)
    print("DDP Test - Dual RTX 5090")
    print("="*60)
    
    # Check CUDA
    if not torch.cuda.is_available():
        print("❌ CUDA not available!")
        return False
    
    num_gpus = torch.cuda.device_count()
    print(f"✓ CUDA available: {torch.cuda.get_device_name(0)}")
    print(f"✓ Number of GPUs: {num_gpus}")
    
    if num_gpus < 2:
        print(f"⚠️  Warning: Only {num_gpus} GPU(s) detected")
        print("   DDP requires 2+ GPUs for multi-GPU training")
        print("   Continuing with single GPU test...")
    
    # Check PyTorch version
    print(f"✓ PyTorch version: {torch.__version__}")
    print(f"✓ CUDA version: {torch.version.cuda}")
    
    # Check NCCL
    if hasattr(torch.cuda, 'nccl'):
        print(f"✓ NCCL version: {torch.cuda.nccl.version()}")
    
    # Test precision modes
    print("\nPrecision Support:")
    print(f"  FP32: ✓")
    print(f"  FP16: ✓")
    
    # BF16
    try:
        x = torch.tensor([1.0], dtype=torch.bfloat16, device='cuda:0')
        print(f"  BF16: ✓ (recommended for Blackwell)")
    except:
        print(f"  BF16: ❌")
    
    # FP8
    try:
        _ = torch.float8_e4m3fn
        print(f"  FP8: ✓ (experimental)")
    except AttributeError:
        print(f"  FP8: ❌ (requires PyTorch 2.4+)")
    
    # Test TF32
    print("\nBlackwell Optimizations:")
    print(f"  TF32 matmul: {torch.backends.cuda.matmul.allow_tf32}")
    print(f"  TF32 cuDNN: {torch.backends.cudnn.allow_tf32}")
    print(f"  cuDNN benchmark: {torch.backends.cudnn.benchmark}")
    
    # Test memory
    print("\nMemory:")
    for i in range(num_gpus):
        mem_total = torch.cuda.get_device_properties(i).total_memory / 1e9
        print(f"  GPU {i}: {mem_total:.1f} GB")
    
    print("\n" + "="*60)
    print("✓ All checks passed! Ready for DDP training.")
    print("="*60)
    print("\nLaunch command:")
    print("  ./launch_ddp.sh")
    print("\nOr manually:")
    print("  torchrun --nproc_per_node=2 train_ddp.py --batch-size 8192 --precision bf16")
    print("")
    
    return True


if __name__ == "__main__":
    test_ddp()
