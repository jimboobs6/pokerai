# ============================================================================
# train_production.py
# Deep MCCFR Poker AI - Production Training Script
# ============================================================================
# Optimized for RTX 4090 with mixed precision, gradient accumulation,
# and fault-tolerant checkpointing for spot instances.
# ============================================================================

import torch
import torch.nn as nn
import torch.optim as optim
from torch.cuda.amp import autocast, GradScaler
import argparse
import sys
import signal
from pathlib import Path
from tqdm import tqdm
import time

from network import RegretNetwork
from abstractions import CardAbstraction
from replay_buffer import ReplayBuffer
from checkpoint_manager import CheckpointManager, SerializableReplayBuffer
from poker_state import PokerState


# ============================================================================
# Optimized Deep MCCFR Trainer
# ============================================================================

class ProductionDeepMCCFR:
    """
    Production-grade Deep MCCFR trainer with:
    - Mixed precision (FP16) training
    - Gradient accumulation for large effective batch sizes
    - Vectorized operations
    - Memory-efficient replay buffer
    """
    
    def __init__(
        self,
        network: nn.Module,
        learning_rate: float = 1e-4,
        batch_size: int = 256,
        accumulation_steps: int = 4,
        update_frequency: int = 100,
        buffer_capacity: int = 100000,
        device: str = 'cuda',
        use_amp: bool = True
    ):
        """
        Initialize production trainer.
        
        Args:
            network: RegretNetwork instance
            learning_rate: Learning rate
            batch_size: Effective batch size (will be split by accumulation_steps)
            accumulation_steps: Gradient accumulation steps
            update_frequency: Network update frequency (iterations)
            buffer_capacity: Replay buffer capacity
            device: Device for training
            use_amp: Use automatic mixed precision
        """
        self.device = device
        self.network = network.to(device)
        self.batch_size = batch_size
        self.accumulation_steps = accumulation_steps
        self.mini_batch_size = batch_size // accumulation_steps
        self.update_frequency = update_frequency
        self.use_amp = use_amp and device == 'cuda'
        
        # Optimizer
        self.optimizer = optim.Adam(
            self.network.parameters(),
            lr=learning_rate,
            betas=(0.9, 0.999),
            eps=1e-8
        )
        
        # Mixed precision scaler
        self.scaler = GradScaler(enabled=self.use_amp)
        
        # Learning rate scheduler
        self.scheduler = optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer,
            T_max=100000,
            eta_min=1e-6
        )
        
        # Loss function
        self.criterion = nn.MSELoss()
        
        # Replay buffer with serialization support
        self.replay_buffer = SerializableReplayBuffer(capacity=buffer_capacity)
        
        # Extend replay buffer with serialization methods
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
        
        # Enable cuDNN auto-tuner for performance
        if device == 'cuda':
            torch.backends.cudnn.benchmark = True
            print(f"[Trainer] Mixed precision: {self.use_amp}")
            print(f"[Trainer] Gradient accumulation: {accumulation_steps}x (effective batch: {batch_size})")
    
    def _load_buffer_state(self, state):
        """Helper to load replay buffer state"""
        from collections import deque
        self.replay_buffer.capacity = state['capacity']
        self.replay_buffer.buffer = deque(state['buffer'], maxlen=state['capacity'])
    
    def train_iteration(self, stack_size: float = 100.0):
        """
        Single training iteration with self-play.
        
        Args:
            stack_size: Starting stack size
        
        Returns:
            Training loss (if network was updated)
        """
        # Self-play for both players
        for player in [0, 1]:
            state = PokerState.new_hand(stack_size=stack_size)
            try:
                self._traverse(state, player, reach_prob=1.0)
            except RecursionError:
                # Skip this iteration if game tree is too deep
                pass
        
        # Update network
        loss = None
        if self.iteration % self.update_frequency == 0:
            if self.replay_buffer.is_ready(self.mini_batch_size):
                loss = self._update_network()
                self.losses.append(loss)
                self.best_loss = min(self.best_loss, loss)
        
        self.iteration += 1
        
        # Scheduler step
        self.scheduler.step()
        
        return loss
    
    def _traverse(self, state: PokerState, player: int, reach_prob: float) -> float:
        """MCCFR tree traversal (same as before but optimized)"""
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
            
            # Store in replay buffer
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
        """Get strategy from network via regret matching"""
        import numpy as np
        
        features_tensor = self._features_to_tensor(infoset_features)
        
        with torch.no_grad():
            if self.use_amp:
                with autocast():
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
        """Convert features to tensor dict"""
        tensor_features = {}
        for key, value in features.items():
            if key == 'action_counts':
                tensor_features[key] = torch.tensor([value], dtype=torch.float32, device=self.device)
            else:
                tensor_features[key] = torch.tensor([value], dtype=torch.float32, device=self.device)
        return tensor_features
    
    def _update_network(self) -> float:
        """
        Update network with gradient accumulation and mixed precision.
        
        Returns:
            Training loss
        """
        self.network.train()
        self.optimizer.zero_grad()
        
        total_loss = 0.0
        
        # Gradient accumulation loop
        for step in range(self.accumulation_steps):
            # Sample mini-batch
            features, target_regrets = self.replay_buffer.sample(self.mini_batch_size)
            
            features = {k: v.to(self.device) for k, v in features.items()}
            target_regrets = target_regrets.to(self.device)
            
            # Forward pass with mixed precision
            if self.use_amp:
                with autocast():
                    predicted_regrets = self.network(features)
                    loss = self.criterion(predicted_regrets, target_regrets)
                    loss = loss / self.accumulation_steps  # Scale by accumulation steps
                
                # Backward with scaled gradients
                self.scaler.scale(loss).backward()
            else:
                predicted_regrets = self.network(features)
                loss = self.criterion(predicted_regrets, target_regrets)
                loss = loss / self.accumulation_steps
                loss.backward()
            
            total_loss += loss.item()
        
        # Gradient clipping and optimizer step
        if self.use_amp:
            self.scaler.unscale_(self.optimizer)
            torch.nn.utils.clip_grad_norm_(self.network.parameters(), max_norm=1.0)
            self.scaler.step(self.optimizer)
            self.scaler.update()
        else:
            torch.nn.utils.clip_grad_norm_(self.network.parameters(), max_norm=1.0)
            self.optimizer.step()
        
        return total_loss * self.accumulation_steps
    
    def get_state(self):
        """Get complete trainer state for checkpointing"""
        return {
            'iteration': self.iteration,
            'losses': self.losses,
            'best_loss': self.best_loss
        }
    
    def load_state(self, state):
        """Restore trainer state"""
        self.iteration = state.get('iteration', 0)
        self.losses = state.get('losses', [])
        self.best_loss = state.get('best_loss', float('inf'))


# ============================================================================
# Main Training Function with Auto-Resume
# ============================================================================

def main(args):
    """
    Main training function with automatic checkpoint resume.
    
    Handles:
    - Auto-resume from latest checkpoint
    - Graceful interruption (saves checkpoint on Ctrl+C)
    - Crash recovery (saves checkpoint on exception)
    - Periodic checkpointing
    """
    print("="*60)
    print("DEEP MCCFR POKER AI - PRODUCTION TRAINING")
    print("="*60)
    print(f"Device: {args.device}")
    print(f"Total iterations: {args.total_iterations:,}")
    print(f"Batch size: {args.batch_size}")
    print(f"Accumulation steps: {args.accumulation_steps}")
    print(f"Checkpoint frequency: {args.checkpoint_freq}")
    print("="*60 + "\n")
    
    # Initialize components
    device = args.device
    
    card_abstraction = CardAbstraction()
    max_buckets = max(card_abstraction.num_buckets.values())
    
    network = RegretNetwork(
        num_card_buckets=max_buckets,
        num_actions=6,
        card_embed_dim=64,
        hidden_dims=(256, 256, 128),
        dropout=0.1
    )
    
    print(f"[Network] Parameters: {sum(p.numel() for p in network.parameters()):,}")
    
    # Create trainer
    trainer = ProductionDeepMCCFR(
        network=network,
        learning_rate=args.lr,
        batch_size=args.batch_size,
        accumulation_steps=args.accumulation_steps,
        update_frequency=args.update_freq,
        buffer_capacity=args.buffer_capacity,
        device=device,
        use_amp=args.use_amp
    )
    
    # Checkpoint manager
    checkpoint_mgr = CheckpointManager(
        checkpoint_dir=args.checkpoint_dir,
        keep_last_n=args.keep_last_n
    )
    
    # Try to resume from checkpoint
    start_iteration = 0
    
    if args.auto_resume:
        checkpoint = checkpoint_mgr.load_latest(device=device)
        
        if checkpoint:
            print(f"\n🔄 RESUMING from iteration {checkpoint['iteration']}\n")
            
            network.load_state_dict(checkpoint['network_state_dict'])
            trainer.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
            
            if 'scaler_state_dict' in checkpoint:
                trainer.scaler.load_state_dict(checkpoint['scaler_state_dict'])
            
            if 'replay_buffer' in checkpoint:
                trainer.replay_buffer.load_state(checkpoint['replay_buffer'])
            
            if 'scheduler_state_dict' in checkpoint:
                trainer.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
            
            if 'trainer_state' in checkpoint:
                trainer.load_state(checkpoint['trainer_state'])
            
            start_iteration = checkpoint['iteration'] + 1
            
            print(f"✓ Resumed successfully")
            print(f"  Buffer: {len(trainer.replay_buffer)} experiences")
            print(f"  Last losses: {trainer.losses[-5:]}\n")
        else:
            print("\n🆕 Starting NEW training run\n")
    
    # Graceful shutdown handler
    shutdown_requested = False
    
    def signal_handler(sig, frame):
        nonlocal shutdown_requested
        print("\n⚠️  Shutdown requested! Saving checkpoint...")
        shutdown_requested = True
    
    signal.signal(signal.SIGINT, signal_handler)
    signal.signal(signal.SIGTERM, signal_handler)
    
    # Training loop
    try:
        pbar = tqdm(range(start_iteration, args.total_iterations), initial=start_iteration, total=args.total_iterations)
        
        for iteration in pbar:
            # Check for shutdown
            if shutdown_requested:
                break
            
            # Training step
            loss = trainer.train_iteration(stack_size=args.stack_size)
            
            # Update progress bar
            if loss is not None:
                pbar.set_postfix({'loss': f'{loss:.4f}', 'best': f'{trainer.best_loss:.4f}'})
            
            # Periodic checkpoint
            if iteration > 0 and iteration % args.checkpoint_freq == 0:
                checkpoint_mgr.save(
                    iteration=iteration,
                    network=network,
                    optimizer=trainer.optimizer,
                    scaler=trainer.scaler,
                    replay_buffer=trainer.replay_buffer,
                    scheduler=trainer.scheduler,
                    metrics={'losses': trainer.losses, 'best_loss': trainer.best_loss},
                    extra_state={'trainer_state': trainer.get_state()}
                )
        
        print("\n✓ Training complete!")
        
    except Exception as e:
        print(f"\n❌ Training crashed: {e}")
        import traceback
        traceback.print_exc()
        
        # Emergency save
        print("\nSaving emergency checkpoint...")
        checkpoint_mgr.save(
            iteration=trainer.iteration,
            network=network,
            optimizer=trainer.optimizer,
            scaler=trainer.scaler,
            replay_buffer=trainer.replay_buffer,
            scheduler=trainer.scheduler,
            metrics={'losses': trainer.losses, 'best_loss': trainer.best_loss},
            extra_state={'trainer_state': trainer.get_state(), 'crash_error': str(e)}
        )
        raise
    
    finally:
        # Final checkpoint
        if trainer.iteration > start_iteration:
            print("\nSaving final checkpoint...")
            checkpoint_mgr.save(
                iteration=trainer.iteration,
                network=network,
                optimizer=trainer.optimizer,
                scaler=trainer.scaler,
                replay_buffer=trainer.replay_buffer,
                scheduler=trainer.scheduler,
                metrics={'losses': trainer.losses, 'best_loss': trainer.best_loss},
                extra_state={'trainer_state': trainer.get_state()}
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Production Deep MCCFR Training")
    
    # Training parameters
    parser.add_argument("--total-iterations", type=int, default=100000)
    parser.add_argument("--stack-size", type=float, default=100.0)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--accumulation-steps", type=int, default=4)
    parser.add_argument("--update-freq", type=int, default=100)
    parser.add_argument("--buffer-capacity", type=int, default=100000)
    
    # Optimization
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--use-amp", action="store_true", default=True)
    parser.add_argument("--no-amp", dest="use_amp", action="store_false")
    
    # Checkpointing
    parser.add_argument("--checkpoint-dir", type=str, default="./checkpoints")
    parser.add_argument("--checkpoint-freq", type=int, default=1000)
    parser.add_argument("--keep-last-n", type=int, default=3)
    parser.add_argument("--auto-resume", action="store_true", default=True)
    parser.add_argument("--no-auto-resume", dest="auto_resume", action="store_false")
    
    args = parser.parse_args()
    
    main(args)
