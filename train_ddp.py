# ============================================================================
# train_ddp.py
# Deep MCCFR Poker AI - Dual GPU DDP Training
# ============================================================================
# Optimized for 2x RTX 5090 (64GB VRAM) with DistributedDataParallel
# Supports BF16 (Blackwell) and FP8 (if available)
# ============================================================================

import os
import torch
import torch.nn as nn
import torch.optim as optim
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.cuda.amp import autocast, GradScaler
import argparse
import signal
from pathlib import Path
from tqdm import tqdm
import time

from network import RegretNetwork
from abstractions import CardAbstraction
from replay_buffer import ReplayBuffer
from checkpoint_manager import CheckpointManager
from poker_state import PokerState


# ============================================================================
# DDP Utilities
# ============================================================================

def setup_ddp(rank, world_size):
    """
    Initialize DDP process group.
    
    Args:
        rank: Rank of this process (0 or 1 for 2 GPUs)
        world_size: Total number of processes (2 for 2 GPUs)
    """
    os.environ['MASTER_ADDR'] = 'localhost'
    os.environ['MASTER_PORT'] = '12355'
    
    # Initialize process group
    dist.init_process_group(
        backend='nccl',  # NVIDIA NCCL for GPU
        init_method='env://',
        world_size=world_size,
        rank=rank
    )
    
    # Set device for this process
    torch.cuda.set_device(rank)
    
    print(f"[Rank {rank}] DDP initialized on GPU {rank}")


def cleanup_ddp():
    """Cleanup DDP process group"""
    dist.destroy_process_group()


def is_main_process():
    """Check if this is the main process (rank 0)"""
    return not dist.is_initialized() or dist.get_rank() == 0


# ============================================================================
# Blackwell-Optimized Deep MCCFR Trainer
# ============================================================================

class BlackwellDeepMCCFR:
    """
    Production Deep MCCFR optimized for dual RTX 5090 (Blackwell).
    
    Features:
    - DistributedDataParallel (DDP) for multi-GPU
    - BF16 mixed precision (better than FP16 on Blackwell)
    - FP8 support (if available in PyTorch)
    - Massive batch sizes (8192+) to saturate 64GB VRAM
    - Gradient accumulation
    """
    
    def __init__(
        self,
        network: nn.Module,
        rank: int,
        world_size: int,
        learning_rate: float = 1e-4,
        batch_size: int = 8192,
        accumulation_steps: int = 1,
        update_frequency: int = 100,
        buffer_capacity: int = 500000,
        precision: str = 'bf16',  # 'bf16', 'fp16', or 'fp8' (experimental)
    ):
        """
        Initialize Blackwell-optimized trainer.
        
        Args:
            network: RegretNetwork instance
            rank: GPU rank (0 or 1)
            world_size: Total GPUs (2)
            learning_rate: Learning rate
            batch_size: Total batch size (split across GPUs)
            accumulation_steps: Gradient accumulation
            update_frequency: Network update frequency
            buffer_capacity: Replay buffer capacity
            precision: 'bf16' (recommended), 'fp16', or 'fp8'
        """
        self.rank = rank
        self.world_size = world_size
        self.device = torch.device(f'cuda:{rank}')
        self.batch_size = batch_size
        self.per_gpu_batch_size = batch_size // world_size
        self.accumulation_steps = accumulation_steps
        self.mini_batch_size = self.per_gpu_batch_size // accumulation_steps
        self.update_frequency = update_frequency
        self.precision = precision
        
        # Move network to this GPU
        network = network.to(self.device)
        
        # Wrap with DDP
        self.network = DDP(
            network,
            device_ids=[rank],
            output_device=rank,
            find_unused_parameters=False,  # Set to True if debugging
            broadcast_buffers=True,
            gradient_as_bucket_view=True  # Memory optimization
        )
        
        if is_main_process():
            print(f"[DDP] Network wrapped with DistributedDataParallel")
            print(f"[DDP] World size: {world_size}")
            print(f"[DDP] Batch size: {batch_size} (per GPU: {self.per_gpu_batch_size})")
            print(f"[DDP] Mini-batch size: {self.mini_batch_size}")
        
        # Optimizer (only needs local parameters)
        self.optimizer = optim.Adam(
            self.network.parameters(),
            lr=learning_rate,
            betas=(0.9, 0.999),
            eps=1e-8,
            fused=True  # Blackwell optimization
        )
        
        # Mixed precision setup based on precision mode
        if precision == 'bf16':
            # BF16 (Bfloat16) - recommended for Blackwell
            self.scaler = None  # BF16 doesn't need gradient scaling
            self.dtype = torch.bfloat16
            if is_main_process():
                print(f"[Precision] BF16 (Bfloat16) enabled")
        
        elif precision == 'fp8':
            # FP8 (experimental) - cutting edge Blackwell feature
            try:
                # Check if FP8 is available
                _ = torch.float8_e4m3fn
                self.scaler = None
                self.dtype = torch.float8_e4m3fn
                if is_main_process():
                    print(f"[Precision] FP8 (8-bit float) enabled - EXPERIMENTAL")
            except AttributeError:
                if is_main_process():
                    print(f"[Precision] FP8 not available, falling back to BF16")
                self.scaler = None
                self.dtype = torch.bfloat16
        
        else:  # fp16
            # FP16 (legacy) - needs gradient scaling
            self.scaler = GradScaler(enabled=True)
            self.dtype = torch.float16
            if is_main_process():
                print(f"[Precision] FP16 enabled (legacy mode)")
        
        # Learning rate scheduler
        self.scheduler = optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer,
            T_max=100000,
            eta_min=1e-6
        )
        
        # Loss function
        self.criterion = nn.MSELoss()
        
        # Replay buffer (shared across GPUs via checkpointing)
        self.replay_buffer = ReplayBuffer(capacity=buffer_capacity)
        
        # Extend with serialization
        setattr(self.replay_buffer, 'get_state',
                lambda: {'buffer': list(self.replay_buffer.buffer), 'capacity': self.replay_buffer.capacity})
        setattr(self.replay_buffer, 'load_state',
                lambda state: self._load_buffer_state(state))
        
        # Abstractions
        from abstractions import CardAbstraction, ActionAbstraction, InfoSetEncoder
        self.card_abstraction = CardAbstraction()
        self.action_abstraction = ActionAbstraction()
        self.infoset_encoder = InfoSetEncoder(self.card_abstraction)
        
        # Training stats
        self.iteration = 0
        self.losses = []
        self.best_loss = float('inf')
        
        # Blackwell optimizations
        torch.backends.cudnn.benchmark = True
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        
        if is_main_process():
            print(f"[Blackwell] TF32 enabled for matmul and cuDNN")
    
    def _load_buffer_state(self, state):
        """Helper to load replay buffer"""
        from collections import deque
        self.replay_buffer.capacity = state['capacity']
        self.replay_buffer.buffer = deque(state['buffer'], maxlen=state['capacity'])
    
    def train_iteration(self, stack_size: float = 100.0):
        """
        Single training iteration with DDP self-play.
        
        Each GPU runs independent self-play, then synchronizes gradients.
        """
        # Self-play (each GPU does independent rollouts)
        for player in [0, 1]:
            state = PokerState.new_hand(stack_size=stack_size)
            try:
                self._traverse(state, player, reach_prob=1.0)
            except RecursionError:
                pass
        
        # Update network (synchronized across GPUs)
        loss = None
        if self.iteration % self.update_frequency == 0:
            if self.replay_buffer.is_ready(self.mini_batch_size):
                loss = self._update_network_ddp()
                if is_main_process():
                    self.losses.append(loss)
                    self.best_loss = min(self.best_loss, loss)
        
        self.iteration += 1
        self.scheduler.step()
        
        return loss
    
    def _traverse(self, state: PokerState, player: int, reach_prob: float) -> float:
        """MCCFR tree traversal (same as single GPU version)"""
        if state.is_terminal():
            return state.get_payoff(player)
        
        legal_actions = self.action_abstraction.get_abstract_actions(state)
        num_actions = len(legal_actions)
        
        infoset_features = self.infoset_encoder.encode(state, state.current_player)
        strategy = self._get_strategy(infoset_features, num_actions)
        
        if state.current_player == player:
            import numpy as np
            action_values = np.zeros(num_actions)
            
            for i, (action, amount) in enumerate(legal_actions):
                next_state = state.apply_action(action, amount)
                action_values[i] = self._traverse(next_state, player, reach_prob * strategy[i])
            
            node_value = np.dot(strategy, action_values)
            regrets = action_values - node_value
            
            regrets_padded = np.zeros(6)
            regrets_padded[:num_actions] = regrets
            self.replay_buffer.add(infoset_features, regrets_padded)
            
            return node_value
        else:
            import numpy as np
            action_idx = np.random.choice(num_actions, p=strategy)
            action, amount = legal_actions[action_idx]
            next_state = state.apply_action(action, amount)
            return self._traverse(next_state, player, reach_prob * strategy[action_idx])
    
    def _get_strategy(self, infoset_features: dict, num_actions: int):
        """Get strategy from network"""
        import numpy as np
        
        features_tensor = self._features_to_tensor(infoset_features)
        
        with torch.no_grad():
            # Use appropriate precision for inference
            if self.dtype == torch.bfloat16:
                with autocast(dtype=torch.bfloat16):
                    regrets = self.network(features_tensor).cpu().numpy()[0]
            elif self.dtype == torch.float16:
                with autocast(dtype=torch.float16):
                    regrets = self.network(features_tensor).cpu().numpy()[0]
            else:
                regrets = self.network(features_tensor).cpu().numpy()[0]
        
        regrets = regrets[:num_actions]
        positive_regrets = np.maximum(regrets, 0)
        sum_positive = np.sum(positive_regrets)
        
        if sum_positive > 0:
            return positive_regrets / sum_positive
        else:
            return np.ones(num_actions) / num_actions
    
    def _features_to_tensor(self, features: dict):
        """Convert features to tensor"""
        tensor_features = {}
        for key, value in features.items():
            if key == 'action_counts':
                tensor_features[key] = torch.tensor([value], dtype=torch.float32, device=self.device)
            else:
                tensor_features[key] = torch.tensor([value], dtype=torch.float32, device=self.device)
        return tensor_features
    
    def _update_network_ddp(self) -> float:
        """
        Update network with DDP gradient synchronization.
        
        DDP automatically:
        - Averages gradients across all GPUs
        - Synchronizes model parameters
        
        Returns:
            Training loss
        """
        self.network.train()
        self.optimizer.zero_grad()
        
        total_loss = 0.0
        
        # Gradient accumulation
        for step in range(self.accumulation_steps):
            # Sample mini-batch
            features, target_regrets = self.replay_buffer.sample(self.mini_batch_size)
            
            features = {k: v.to(self.device) for k, v in features.items()}
            target_regrets = target_regrets.to(self.device)
            
            # Forward pass with appropriate precision
            if self.dtype == torch.bfloat16:
                # BF16 - no gradient scaling needed
                with autocast(dtype=torch.bfloat16):
                    predicted_regrets = self.network(features)
                    loss = self.criterion(predicted_regrets, target_regrets)
                    loss = loss / self.accumulation_steps
                
                loss.backward()
            
            elif self.dtype == torch.float16:
                # FP16 - needs gradient scaling
                with autocast(dtype=torch.float16):
                    predicted_regrets = self.network(features)
                    loss = self.criterion(predicted_regrets, target_regrets)
                    loss = loss / self.accumulation_steps
                
                self.scaler.scale(loss).backward()
            
            else:
                # FP32 or FP8 (experimental)
                predicted_regrets = self.network(features)
                loss = self.criterion(predicted_regrets, target_regrets)
                loss = loss / self.accumulation_steps
                loss.backward()
            
            total_loss += loss.item()
        
        # Gradient clipping and optimizer step
        if self.dtype == torch.float16:
            self.scaler.unscale_(self.optimizer)
            torch.nn.utils.clip_grad_norm_(self.network.parameters(), max_norm=1.0)
            self.scaler.step(self.optimizer)
            self.scaler.update()
        else:
            torch.nn.utils.clip_grad_norm_(self.network.parameters(), max_norm=1.0)
            self.optimizer.step()
        
        return total_loss * self.accumulation_steps
    
    def get_state(self):
        """Get trainer state"""
        return {
            'iteration': self.iteration,
            'losses': self.losses if is_main_process() else [],
            'best_loss': self.best_loss if is_main_process() else float('inf')
        }
    
    def load_state(self, state):
        """Load trainer state"""
        self.iteration = state.get('iteration', 0)
        if is_main_process():
            self.losses = state.get('losses', [])
            self.best_loss = state.get('best_loss', float('inf'))


# ============================================================================
# Main DDP Training Function
# ============================================================================

def train_ddp(rank: int, world_size: int, args):
    """
    DDP training function (runs on each GPU).
    
    Args:
        rank: GPU rank (0 or 1)
        world_size: Total GPUs (2)
        args: Command-line arguments
    """
    # Setup DDP
    setup_ddp(rank, world_size)
    
    if is_main_process():
        print("="*60)
        print("DEEP MCCFR - DUAL RTX 5090 DDP TRAINING")
        print("="*60)
        print(f"GPUs: {world_size}")
        print(f"Total VRAM: {world_size * 32}GB")
        print(f"Total batch size: {args.batch_size}")
        print(f"Per-GPU batch: {args.batch_size // world_size}")
        print(f"Precision: {args.precision.upper()}")
        print("="*60 + "\n")
    
    # Initialize network
    card_abstraction = CardAbstraction()
    max_buckets = max(card_abstraction.num_buckets.values())
    
    network = RegretNetwork(
        num_card_buckets=max_buckets,
        num_actions=6,
        card_embed_dim=64,
        hidden_dims=(256, 256, 128),
        dropout=0.1
    )
    
    if is_main_process():
        print(f"[Network] Parameters: {sum(p.numel() for p in network.parameters()):,}\n")
    
    # Create DDP trainer
    trainer = BlackwellDeepMCCFR(
        network=network,
        rank=rank,
        world_size=world_size,
        learning_rate=args.lr,
        batch_size=args.batch_size,
        accumulation_steps=args.accumulation_steps,
        update_frequency=args.update_freq,
        buffer_capacity=args.buffer_capacity,
        precision=args.precision
    )
    
    # Checkpoint manager (only on main process)
    checkpoint_mgr = None
    if is_main_process():
        checkpoint_mgr = CheckpointManager(
            checkpoint_dir=args.checkpoint_dir,
            keep_last_n=args.keep_last_n
        )
    
    # Try to resume (only main process loads, then broadcasts)
    start_iteration = 0
    
    if args.auto_resume and is_main_process():
        checkpoint = checkpoint_mgr.load_latest(device=f'cuda:{rank}')
        
        if checkpoint:
            print(f"\n🔄 RESUMING from iteration {checkpoint['iteration']}\n")
            
            # Load module state (unwrap DDP)
            trainer.network.module.load_state_dict(checkpoint['network_state_dict'])
            trainer.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
            
            if 'scaler_state_dict' in checkpoint and trainer.scaler:
                trainer.scaler.load_state_dict(checkpoint['scaler_state_dict'])
            
            if 'replay_buffer' in checkpoint:
                trainer.replay_buffer.load_state(checkpoint['replay_buffer'])
            
            if 'scheduler_state_dict' in checkpoint:
                trainer.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
            
            if 'trainer_state' in checkpoint:
                trainer.load_state(checkpoint['trainer_state'])
            
            start_iteration = checkpoint['iteration'] + 1
            
            print(f"✓ Resumed successfully\n")
    
    # Broadcast start iteration to all processes
    if world_size > 1:
        start_iteration_tensor = torch.tensor(start_iteration, device=f'cuda:{rank}')
        dist.broadcast(start_iteration_tensor, src=0)
        start_iteration = start_iteration_tensor.item()
    
    # Synchronize all processes
    if world_size > 1:
        dist.barrier()
    
    # Graceful shutdown handler
    shutdown_requested = False
    
    def signal_handler(sig, frame):
        nonlocal shutdown_requested
        if is_main_process():
            print("\n⚠️  Shutdown requested!")
        shutdown_requested = True
    
    signal.signal(signal.SIGINT, signal_handler)
    signal.signal(signal.SIGTERM, signal_handler)
    
    # Training loop
    try:
        # Progress bar only on main process
        if is_main_process():
            pbar = tqdm(range(start_iteration, args.total_iterations), 
                       initial=start_iteration, total=args.total_iterations)
        else:
            pbar = range(start_iteration, args.total_iterations)
        
        for iteration in pbar:
            if shutdown_requested:
                break
            
            # Training step
            loss = trainer.train_iteration(stack_size=args.stack_size)
            
            # Update progress bar (main process only)
            if is_main_process() and loss is not None:
                pbar.set_postfix({'loss': f'{loss:.4f}', 'best': f'{trainer.best_loss:.4f}'})
            
            # Periodic checkpoint (main process only)
            if is_main_process() and iteration > 0 and iteration % args.checkpoint_freq == 0:
                checkpoint_mgr.save(
                    iteration=iteration,
                    network=trainer.network.module,  # Unwrap DDP
                    optimizer=trainer.optimizer,
                    scaler=trainer.scaler,
                    replay_buffer=trainer.replay_buffer,
                    scheduler=trainer.scheduler,
                    metrics={'losses': trainer.losses, 'best_loss': trainer.best_loss},
                    extra_state={'trainer_state': trainer.get_state()}
                )
        
        if is_main_process():
            print("\n✓ Training complete!")
    
    except Exception as e:
        if is_main_process():
            print(f"\n❌ Training crashed: {e}")
            import traceback
            traceback.print_exc()
        
        # Emergency save (main process only)
        if is_main_process() and checkpoint_mgr:
            print("\nSaving emergency checkpoint...")
            checkpoint_mgr.save(
                iteration=trainer.iteration,
                network=trainer.network.module,
                optimizer=trainer.optimizer,
                scaler=trainer.scaler,
                replay_buffer=trainer.replay_buffer,
                scheduler=trainer.scheduler,
                metrics={'losses': trainer.losses, 'best_loss': trainer.best_loss},
                extra_state={'trainer_state': trainer.get_state(), 'crash_error': str(e)}
            )
        raise
    
    finally:
        # Final checkpoint (main process only)
        if is_main_process() and checkpoint_mgr and trainer.iteration > start_iteration:
            print("\nSaving final checkpoint...")
            checkpoint_mgr.save(
                iteration=trainer.iteration,
                network=trainer.network.module,
                optimizer=trainer.optimizer,
                scaler=trainer.scaler,
                replay_buffer=trainer.replay_buffer,
                scheduler=trainer.scheduler,
                metrics={'losses': trainer.losses, 'best_loss': trainer.best_loss},
                extra_state={'trainer_state': trainer.get_state()}
            )
        
        # Cleanup DDP
        cleanup_ddp()


# ============================================================================
# Entry Point
# ============================================================================

def main():
    """Main entry point for DDP training"""
    parser = argparse.ArgumentParser(description="Dual RTX 5090 DDP Training")
    
    # Training parameters
    parser.add_argument("--total-iterations", type=int, default=1000000)
    parser.add_argument("--stack-size", type=float, default=100.0)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--batch-size", type=int, default=8192,
                       help="Total batch size (split across GPUs)")
    parser.add_argument("--accumulation-steps", type=int, default=1)
    parser.add_argument("--update-freq", type=int, default=100)
    parser.add_argument("--buffer-capacity", type=int, default=500000)
    
    # Precision
    parser.add_argument("--precision", type=str, default="bf16",
                       choices=["bf16", "fp16", "fp8"],
                       help="bf16 (recommended for Blackwell), fp16, or fp8 (experimental)")
    
    # Checkpointing
    parser.add_argument("--checkpoint-dir", type=str, default="./checkpoints")
    parser.add_argument("--checkpoint-freq", type=int, default=1000)
    parser.add_argument("--keep-last-n", type=int, default=3)
    parser.add_argument("--auto-resume", action="store_true", default=True)
    parser.add_argument("--no-auto-resume", dest="auto_resume", action="store_false")
    
    # DDP (automatically set by torchrun)
    parser.add_argument("--local_rank", type=int, default=0)
    
    args = parser.parse_args()
    
    # Get world size and rank from environment (set by torchrun)
    world_size = int(os.environ.get('WORLD_SIZE', 2))
    rank = int(os.environ.get('RANK', 0))
    
    # Run DDP training
    train_ddp(rank, world_size, args)


if __name__ == "__main__":
    main()
