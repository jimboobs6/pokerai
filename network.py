# ============================================================================
# network.py
# Deep MCCFR Poker AI - Neural Network Architecture
# ============================================================================
# Implements the RegretNetwork that predicts counterfactual regrets for
# each action given an information set (public state + private cards).
# ============================================================================

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict
import numpy as np


class RegretNetwork(nn.Module):
    """
    Neural network that predicts regret values for each action.
    
    Architecture:
        Input: InfoSet features
            - Card bucket ID (embedded)
            - Pot size
            - Stack sizes
            - Street indicator
            - Action history features
        
        Output: Regret predictions for each action
            - [R_fold, R_call, R_raise_small, R_raise_med, R_raise_large, R_allin]
    
    The network learns to approximate the counterfactual regret minimization
    values that would normally be stored in a table.
    """
    
    def __init__(
        self,
        num_card_buckets: int = 200,
        num_actions: int = 6,
        card_embed_dim: int = 64,
        hidden_dims: tuple = (256, 256, 128),
        dropout: float = 0.1
    ):
        """
        Initialize RegretNetwork.
        
        Args:
            num_card_buckets: Total number of card abstraction buckets
            num_actions: Number of discrete actions
            card_embed_dim: Dimension of card bucket embedding
            hidden_dims: Hidden layer dimensions
            dropout: Dropout probability
        """
        super(RegretNetwork, self).__init__()
        
        self.num_card_buckets = num_card_buckets
        self.num_actions = num_actions
        
        # Card bucket embedding
        self.card_embedding = nn.Embedding(
            num_embeddings=num_card_buckets + 1,  # +1 for padding
            embedding_dim=card_embed_dim
        )
        
        # Street embedding
        self.street_embedding = nn.Embedding(
            num_embeddings=4,  # Preflop, Flop, Turn, River
            embedding_dim=16
        )
        
        # State features dimension
        # pot_size(1) + stack_0(1) + stack_1(1) + action_counts(4) = 7
        state_feature_dim = 7
        
        # Total input dimension
        input_dim = card_embed_dim + 16 + state_feature_dim
        
        # MLP layers
        layers = []
        prev_dim = input_dim
        
        for hidden_dim in hidden_dims:
            layers.extend([
                nn.Linear(prev_dim, hidden_dim),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.LayerNorm(hidden_dim)
            ])
            prev_dim = hidden_dim
        
        self.mlp = nn.Sequential(*layers)
        
        # Output head - regret for each action
        self.regret_head = nn.Linear(hidden_dims[-1], num_actions)
        
        # Initialize weights
        self._initialize_weights()
    
    def _initialize_weights(self):
        """Xavier initialization for better convergence"""
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Embedding):
                nn.init.normal_(module.weight, mean=0, std=0.1)
    
    def forward(self, features: Dict[str, torch.Tensor]) -> torch.Tensor:
        """
        Forward pass through the network.
        
        Args:
            features: Dictionary containing:
                - card_bucket: [batch_size] - Card bucket IDs
                - pot_size: [batch_size] - Normalized pot
                - stack_0: [batch_size] - Normalized stack player 0
                - stack_1: [batch_size] - Normalized stack player 1
                - street: [batch_size] - Street indicator (0-3)
                - action_counts: [batch_size, 4] - Action history
        
        Returns:
            regrets: [batch_size, num_actions] - Predicted regrets
        """
        # Extract features
        card_bucket = features['card_bucket'].long()
        pot_size = features['pot_size'].float().unsqueeze(-1)
        stack_0 = features['stack_0'].float().unsqueeze(-1)
        stack_1 = features['stack_1'].float().unsqueeze(-1)
        street = features['street'].long()
        action_counts = features['action_counts'].float()
        
        # Embed categorical features
        card_embed = self.card_embedding(card_bucket)  # [batch, embed_dim]
        street_embed = self.street_embedding(street)    # [batch, 16]
        
        # Concatenate all features
        state_features = torch.cat([
            pot_size,
            stack_0,
            stack_1,
            action_counts
        ], dim=-1)
        
        combined = torch.cat([
            card_embed,
            street_embed,
            state_features
        ], dim=-1)
        
        # Pass through MLP
        hidden = self.mlp(combined)
        
        # Predict regrets
        regrets = self.regret_head(hidden)
        
        return regrets
    
    def get_strategy(self, features: Dict[str, torch.Tensor]) -> torch.Tensor:
        """
        Converts regrets to strategy using regret matching.
        
        Args:
            features: InfoSet features
        
        Returns:
            strategy: [batch_size, num_actions] - Action probabilities
        """
        with torch.no_grad():
            regrets = self.forward(features)
            
            # Regret matching: σ(a) = max(R(a), 0) / Σ max(R(a'), 0)
            positive_regrets = torch.clamp(regrets, min=0)
            sum_regrets = positive_regrets.sum(dim=-1, keepdim=True)
            
            # Uniform strategy if no positive regrets
            strategy = torch.where(
                sum_regrets > 0,
                positive_regrets / sum_regrets,
                torch.ones_like(positive_regrets) / self.num_actions
            )
            
            return strategy


# ============================================================================
# Average Strategy Network (Optional)
# ============================================================================

class AverageStrategyNetwork(nn.Module):
    """
    Separate network to predict average strategy.
    
    This is an alternative approach where we train two networks:
    1. RegretNetwork - predicts immediate regrets
    2. AverageStrategyNetwork - predicts cumulative average strategy
    
    The average strategy network is what we use for execution.
    """
    
    def __init__(
        self,
        num_card_buckets: int = 200,
        num_actions: int = 6,
        card_embed_dim: int = 64,
        hidden_dims: tuple = (256, 256, 128)
    ):
        super(AverageStrategyNetwork, self).__init__()
        
        self.num_actions = num_actions
        
        # Same architecture as RegretNetwork
        self.card_embedding = nn.Embedding(
            num_embeddings=num_card_buckets + 1,
            embedding_dim=card_embed_dim
        )
        
        self.street_embedding = nn.Embedding(
            num_embeddings=4,
            embedding_dim=16
        )
        
        state_feature_dim = 7
        input_dim = card_embed_dim + 16 + state_feature_dim
        
        layers = []
        prev_dim = input_dim
        for hidden_dim in hidden_dims:
            layers.extend([
                nn.Linear(prev_dim, hidden_dim),
                nn.ReLU(),
                nn.LayerNorm(hidden_dim)
            ])
            prev_dim = hidden_dim
        
        self.mlp = nn.Sequential(*layers)
        
        # Strategy head - outputs logits (will softmax)
        self.strategy_head = nn.Linear(hidden_dims[-1], num_actions)
    
    def forward(self, features: Dict[str, torch.Tensor]) -> torch.Tensor:
        """
        Forward pass - predicts average strategy.
        
        Args:
            features: InfoSet features
        
        Returns:
            strategy: [batch_size, num_actions] - Action probabilities
        """
        # Extract and embed features (same as RegretNetwork)
        card_bucket = features['card_bucket'].long()
        pot_size = features['pot_size'].float().unsqueeze(-1)
        stack_0 = features['stack_0'].float().unsqueeze(-1)
        stack_1 = features['stack_1'].float().unsqueeze(-1)
        street = features['street'].long()
        action_counts = features['action_counts'].float()
        
        card_embed = self.card_embedding(card_bucket)
        street_embed = self.street_embedding(street)
        
        state_features = torch.cat([
            pot_size, stack_0, stack_1, action_counts
        ], dim=-1)
        
        combined = torch.cat([
            card_embed, street_embed, state_features
        ], dim=-1)
        
        # Pass through MLP
        hidden = self.mlp(combined)
        
        # Output strategy (softmax for valid probabilities)
        logits = self.strategy_head(hidden)
        strategy = F.softmax(logits, dim=-1)
        
        return strategy


# ============================================================================
# Utility Functions
# ============================================================================

def features_to_tensor(features: Dict[str, any], device: str = 'cpu') -> Dict[str, torch.Tensor]:
    """
    Converts feature dict with numpy/list values to torch tensors.
    
    Args:
        features: Dictionary with feature values
        device: Target device
    
    Returns:
        Dictionary with torch tensors
    """
    tensor_features = {}
    
    for key, value in features.items():
        if isinstance(value, (int, float)):
            tensor_features[key] = torch.tensor([value], device=device)
        elif isinstance(value, (list, np.ndarray)):
            tensor_features[key] = torch.tensor(value, device=device)
        else:
            tensor_features[key] = value
    
    return tensor_features


def batch_features(feature_list: list) -> Dict[str, torch.Tensor]:
    """
    Batches a list of feature dicts into a single batched dict.
    
    Args:
        feature_list: List of feature dictionaries
    
    Returns:
        Batched feature dictionary
    """
    if not feature_list:
        return {}
    
    batched = {}
    keys = feature_list[0].keys()
    
    for key in keys:
        values = [f[key] for f in feature_list]
        
        if key == 'action_counts':
            # Special case - 2D feature
            batched[key] = torch.stack([
                torch.tensor(v) if not isinstance(v, torch.Tensor) else v
                for v in values
            ])
        else:
            # 1D features
            batched[key] = torch.stack([
                torch.tensor([v]) if not isinstance(v, torch.Tensor) else v
                for v in values
            ]).squeeze(-1)
    
    return batched
