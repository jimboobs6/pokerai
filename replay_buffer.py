# ============================================================================
# replay_buffer.py
# Deep MCCFR Poker AI - Experience Replay Buffer
# ============================================================================
# Stores (InfoSet, Regret) pairs for training the neural network.
# ============================================================================

from collections import deque
import random
import torch
from typing import Dict, List, Tuple
import numpy as np


class ReplayBuffer:
    """
    Experience replay buffer for storing and sampling training data.
    
    Stores tuples of (infoset_features, regrets) where:
    - infoset_features: Dict of state features
    - regrets: Array of regret values for each action
    """
    
    def __init__(self, capacity: int = 100000):
        """
        Initialize replay buffer.
        
        Args:
            capacity: Maximum number of experiences to store
        """
        self.buffer = deque(maxlen=capacity)
        self.capacity = capacity
    
    def add(self, infoset_features: Dict, regrets: np.ndarray):
        """
        Add experience to buffer.
        
        Args:
            infoset_features: Dictionary of InfoSet features
            regrets: Array of regret values [num_actions]
        """
        self.buffer.append((infoset_features, regrets))
    
    def sample(self, batch_size: int) -> Tuple[Dict[str, torch.Tensor], torch.Tensor]:
        """
        Sample a batch of experiences.
        
        Args:
            batch_size: Number of samples to draw
        
        Returns:
            Tuple of (batched_features, batched_regrets)
        """
        if len(self.buffer) < batch_size:
            batch_size = len(self.buffer)
        
        samples = random.sample(self.buffer, batch_size)
        
        # Separate features and regrets
        features_list = [s[0] for s in samples]
        regrets_list = [s[1] for s in samples]
        
        # Batch features
        batched_features = self._batch_features(features_list)
        
        # Batch regrets
        batched_regrets = torch.tensor(
            np.array(regrets_list),
            dtype=torch.float32
        )
        
        return batched_features, batched_regrets
    
    def _batch_features(self, feature_list: List[Dict]) -> Dict[str, torch.Tensor]:
        """Batch feature dictionaries"""
        if not feature_list:
            return {}
        
        batched = {}
        keys = feature_list[0].keys()
        
        for key in keys:
            values = [f[key] for f in feature_list]
            
            if key == 'action_counts':
                # 2D feature
                batched[key] = torch.tensor(values, dtype=torch.float32)
            else:
                # 1D features
                batched[key] = torch.tensor(values, dtype=torch.float32)
        
        return batched
    
    def __len__(self) -> int:
        """Returns current buffer size"""
        return len(self.buffer)
    
    def clear(self):
        """Clear all experiences"""
        self.buffer.clear()
    
    def is_ready(self, min_size: int) -> bool:
        """Check if buffer has enough samples for training"""
        return len(self.buffer) >= min_size
