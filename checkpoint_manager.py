# ============================================================================
# checkpoint_manager.py
# Deep MCCFR Poker AI - Fault-Tolerant Checkpointing
# ============================================================================
# Robust checkpoint management for spot instances with auto-resume capability.
# ============================================================================

import os
import time
import torch
from pathlib import Path
from typing import Optional, Dict, Any
import shutil


class CheckpointManager:
    """
    Manages fault-tolerant checkpointing for spot/interruptible instances.
    
    Features:
    - Atomic saves (write to temp, then rename)
    - Auto-cleanup of old checkpoints
    - Complete state preservation (model, optimizer, scaler, buffer)
    - Fast recovery on restart
    """
    
    def __init__(self, checkpoint_dir: str = './checkpoints', keep_last_n: int = 3):
        """
        Initialize checkpoint manager.
        
        Args:
            checkpoint_dir: Directory to store checkpoints
            keep_last_n: Number of recent checkpoints to keep
        """
        self.checkpoint_dir = Path(checkpoint_dir)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        self.keep_last_n = keep_last_n
        
        print(f"[CheckpointManager] Initialized at {self.checkpoint_dir}")
    
    def save(
        self,
        iteration: int,
        network: torch.nn.Module,
        optimizer: torch.optim.Optimizer,
        scaler: Optional[Any] = None,
        replay_buffer: Optional[Any] = None,
        scheduler: Optional[Any] = None,
        metrics: Optional[Dict] = None,
        extra_state: Optional[Dict] = None
    ):
        """
        Save complete training state atomically.
        
        Args:
            iteration: Current training iteration
            network: Neural network model
            optimizer: Optimizer instance
            scaler: GradScaler for mixed precision (optional)
            replay_buffer: Replay buffer instance (optional)
            scheduler: Learning rate scheduler (optional)
            metrics: Training metrics dict (optional)
            extra_state: Any additional state to save (optional)
        """
        checkpoint = {
            'iteration': iteration,
            'timestamp': time.time(),
            'network_state_dict': network.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
        }
        
        # Optional components
        if scaler is not None:
            checkpoint['scaler_state_dict'] = scaler.state_dict()
        
        if replay_buffer is not None:
            checkpoint['replay_buffer'] = replay_buffer.get_state()
        
        if scheduler is not None:
            checkpoint['scheduler_state_dict'] = scheduler.state_dict()
        
        if metrics is not None:
            checkpoint['metrics'] = metrics
        
        if extra_state is not None:
            checkpoint['extra_state'] = extra_state
        
        # Save with iteration number
        checkpoint_path = self.checkpoint_dir / f'checkpoint_iter{iteration:07d}.pth'
        
        # Atomic save: write to temp file, then rename
        temp_path = checkpoint_path.with_suffix('.tmp')
        
        try:
            torch.save(checkpoint, temp_path)
            temp_path.replace(checkpoint_path)  # Atomic on Unix
            
            print(f"[Checkpoint] Saved iteration {iteration} -> {checkpoint_path.name}")
            
            # Also save as "latest" for easy recovery
            latest_path = self.checkpoint_dir / 'checkpoint_latest.pth'
            shutil.copy2(checkpoint_path, latest_path)
            
            # Cleanup old checkpoints
            self._cleanup_old_checkpoints()
            
        except Exception as e:
            print(f"[Checkpoint] ERROR saving: {e}")
            if temp_path.exists():
                temp_path.unlink()
            raise
    
    def load_latest(self, device: str = 'cuda') -> Optional[Dict]:
        """
        Find and load the most recent checkpoint.
        
        Args:
            device: Device to load checkpoint to
        
        Returns:
            Checkpoint dictionary or None if no checkpoint found
        """
        # Try latest first
        latest_path = self.checkpoint_dir / 'checkpoint_latest.pth'
        if latest_path.exists():
            try:
                print(f"[Checkpoint] Loading latest checkpoint...")
                checkpoint = torch.load(latest_path, map_location=device)
                print(f"[Checkpoint] ✓ Loaded iteration {checkpoint['iteration']}")
                return checkpoint
            except Exception as e:
                print(f"[Checkpoint] Warning: Failed to load latest.pth: {e}")
        
        # Fallback: find most recent numbered checkpoint
        checkpoints = sorted(
            self.checkpoint_dir.glob('checkpoint_iter*.pth'),
            key=lambda p: int(p.stem.split('iter')[1])
        )
        
        if not checkpoints:
            return None
        
        latest_checkpoint = checkpoints[-1]
        
        try:
            print(f"[Checkpoint] Loading {latest_checkpoint.name}...")
            checkpoint = torch.load(latest_checkpoint, map_location=device)
            print(f"[Checkpoint] ✓ Loaded iteration {checkpoint['iteration']}")
            return checkpoint
        except Exception as e:
            print(f"[Checkpoint] ERROR loading {latest_checkpoint.name}: {e}")
            return None
    
    def _cleanup_old_checkpoints(self):
        """Remove old checkpoints, keeping only the last N"""
        checkpoints = sorted(
            self.checkpoint_dir.glob('checkpoint_iter*.pth'),
            key=lambda p: int(p.stem.split('iter')[1])
        )
        
        # Remove all except last N
        for old_checkpoint in checkpoints[:-self.keep_last_n]:
            try:
                old_checkpoint.unlink()
                print(f"[Checkpoint] Removed old: {old_checkpoint.name}")
            except Exception as e:
                print(f"[Checkpoint] Warning: Could not remove {old_checkpoint.name}: {e}")
    
    def get_checkpoint_info(self) -> Dict:
        """Get info about available checkpoints"""
        checkpoints = sorted(
            self.checkpoint_dir.glob('checkpoint_iter*.pth'),
            key=lambda p: int(p.stem.split('iter')[1])
        )
        
        return {
            'total_checkpoints': len(checkpoints),
            'latest_iteration': int(checkpoints[-1].stem.split('iter')[1]) if checkpoints else None,
            'checkpoints': [p.name for p in checkpoints]
        }


# ============================================================================
# Serializable Replay Buffer Extension
# ============================================================================

class SerializableReplayBuffer:
    """
    Extension to ReplayBuffer that supports save/load for checkpointing.
    
    This is critical - without saving the replay buffer, resuming training
    loses all accumulated experience.
    """
    
    def get_state(self) -> Dict:
        """
        Serialize buffer state for checkpointing.
        
        Returns:
            Dictionary with buffer contents and metadata
        """
        return {
            'buffer': list(self.buffer),  # Convert deque to list
            'capacity': self.capacity
        }
    
    def load_state(self, state: Dict):
        """
        Restore buffer from serialized state.
        
        Args:
            state: Dictionary from get_state()
        """
        from collections import deque
        
        self.capacity = state['capacity']
        self.buffer = deque(state['buffer'], maxlen=self.capacity)
        
        print(f"[ReplayBuffer] Restored {len(self.buffer)} experiences")
    
    def __len__(self):
        """Required for proper checkpoint info"""
        return len(self.buffer)
