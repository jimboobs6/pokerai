# ============================================================================
# deep_mccfr.py
# Deep MCCFR Poker AI - Training Algorithm
# ============================================================================
# Implements Deep Monte Carlo Counterfactual Regret Minimization.
# Combines MCCFR tree traversal with deep neural network function approximation.
# ============================================================================

import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from typing import Dict, List, Tuple, Optional
import random
from tqdm import tqdm

from poker_state import PokerState, Action, Street
from abstractions import ActionAbstraction, CardAbstraction, InfoSetEncoder
from network import RegretNetwork
from replay_buffer import ReplayBuffer


class DeepMCCFR:
    """
    Deep Monte Carlo Counterfactual Regret Minimization trainer.
    
    Combines self-play tree traversal with neural network function approximation
    to learn near-optimal poker strategies.
    """
    
    def __init__(
        self,
        network: RegretNetwork,
        learning_rate: float = 1e-4,
        buffer_capacity: int = 100000,
        batch_size: int = 256,
        update_frequency: int = 100,
        device: str = 'cpu'
    ):
        """
        Initialize Deep MCCFR trainer.
        
        Args:
            network: RegretNetwork instance
            learning_rate: Learning rate for optimizer
            buffer_capacity: Replay buffer size
            batch_size: Training batch size
            update_frequency: Network update frequency (iterations)
            device: 'cpu' or 'cuda'
        """
        self.network = network.to(device)
        self.device = device
        
        # Optimizer
        self.optimizer = optim.Adam(self.network.parameters(), lr=learning_rate)
        
        # Loss function
        self.criterion = nn.MSELoss()
        
        # Replay buffer
        self.replay_buffer = ReplayBuffer(capacity=buffer_capacity)
        
        # Training config
        self.batch_size = batch_size
        self.update_frequency = update_frequency
        
        # Abstractions
        self.card_abstraction = CardAbstraction()
        self.action_abstraction = ActionAbstraction()
        self.infoset_encoder = InfoSetEncoder(self.card_abstraction)
        
        # Training stats
        self.iteration = 0
        self.losses = []
    
    def train(self, num_iterations: int, stack_size: float = 100.0):
        """
        Main training loop.
        
        Args:
            num_iterations: Number of training iterations
            stack_size: Starting stack size (in big blinds)
        """
        print(f"[Deep MCCFR] Starting training for {num_iterations} iterations")
        
        for i in tqdm(range(num_iterations), desc="Training"):
            self.iteration = i + 1
            
            # Self-play: Traverse game tree for both players
            state = PokerState.new_hand(stack_size=stack_size)
            
            # Player 0 perspective
            self.traverse(state, player=0, reach_prob=1.0)
            
            # Player 1 perspective
            state = PokerState.new_hand(stack_size=stack_size)
            self.traverse(state, player=1, reach_prob=1.0)
            
            # Update network
            if self.iteration % self.update_frequency == 0:
                if self.replay_buffer.is_ready(self.batch_size):
                    loss = self.update_network()
                    self.losses.append(loss)
                    
                    if self.iteration % (self.update_frequency * 10) == 0:
                        print(f"\n[Iter {self.iteration}] Loss: {loss:.4f}, "
                              f"Buffer: {len(self.replay_buffer)}")
        
        print(f"\n[Deep MCCFR] Training complete. Final loss: {self.losses[-1]:.4f}")
    
    def traverse(
        self,
        state: PokerState,
        player: int,
        reach_prob: float
    ) -> float:
        """
        MCCFR tree traversal from perspective of 'player'.
        
        Args:
            state: Current game state
            player: Player we're computing regrets for (0 or 1)
            reach_prob: Probability of reaching this state
        
        Returns:
            Expected value for 'player' at this node
        """
        # Terminal state - return payoff
        if state.is_terminal():
            return state.get_payoff(player)
        
        # Get legal actions
        legal_actions = self.action_abstraction.get_abstract_actions(state)
        num_actions = len(legal_actions)
        
        # Encode InfoSet
        infoset_features = self.infoset_encoder.encode(state, state.current_player)
        
        # Get strategy from network
        strategy = self._get_strategy(infoset_features, num_actions)
        
        # Current player's turn
        if state.current_player == player:
            # Compute counterfactual values for each action
            action_values = np.zeros(num_actions)
            
            for i, (action, amount) in enumerate(legal_actions):
                next_state = state.apply_action(action, amount)
                action_values[i] = self.traverse(
                    next_state,
                    player,
                    reach_prob * strategy[i]
                )
            
            # Node value (expected value)
            node_value = np.dot(strategy, action_values)
            
            # Compute regrets
            regrets = action_values - node_value
            
            # Store in replay buffer
            # Pad regrets to fixed size (6 actions)
            regrets_padded = np.zeros(6)
            regrets_padded[:num_actions] = regrets
            
            self.replay_buffer.add(infoset_features, regrets_padded)
            
            return node_value
        
        else:
            # Opponent's turn - sample action and recurse
            action_idx = np.random.choice(num_actions, p=strategy)
            action, amount = legal_actions[action_idx]
            
            next_state = state.apply_action(action, amount)
            
            return self.traverse(
                next_state,
                player,
                reach_prob * strategy[action_idx]
            )
    
    def _get_strategy(self, infoset_features: Dict, num_actions: int) -> np.ndarray:
        """
        Get strategy from network using regret matching.
        
        Args:
            infoset_features: InfoSet encoding
            num_actions: Number of legal actions
        
        Returns:
            Strategy (action probabilities)
        """
        # Convert features to tensors
        features_tensor = self._features_to_tensor(infoset_features)
        
        # Get regrets from network
        with torch.no_grad():
            regrets = self.network(features_tensor).cpu().numpy()[0]
        
        # Regret matching
        regrets = regrets[:num_actions]  # Only consider legal actions
        positive_regrets = np.maximum(regrets, 0)
        sum_positive = np.sum(positive_regrets)
        
        if sum_positive > 0:
            strategy = positive_regrets / sum_positive
        else:
            # Uniform strategy if no positive regrets
            strategy = np.ones(num_actions) / num_actions
        
        return strategy
    
    def _features_to_tensor(self, features: Dict) -> Dict[str, torch.Tensor]:
        """Convert feature dict to tensor dict with batch dimension"""
        tensor_features = {}
        
        for key, value in features.items():
            if key == 'action_counts':
                tensor_features[key] = torch.tensor(
                    [value], dtype=torch.float32, device=self.device
                )
            else:
                tensor_features[key] = torch.tensor(
                    [value], dtype=torch.float32, device=self.device
                )
        
        return tensor_features
    
    def update_network(self) -> float:
        """
        Update network using sampled batch from replay buffer.
        
        Returns:
            Training loss
        """
        # Sample batch
        features, target_regrets = self.replay_buffer.sample(self.batch_size)
        
        # Move to device
        features = {k: v.to(self.device) for k, v in features.items()}
        target_regrets = target_regrets.to(self.device)
        
        # Forward pass
        predicted_regrets = self.network(features)
        
        # Compute loss
        loss = self.criterion(predicted_regrets, target_regrets)
        
        # Backward pass
        self.optimizer.zero_grad()
        loss.backward()
        
        # Gradient clipping for stability
        torch.nn.utils.clip_grad_norm_(self.network.parameters(), max_norm=1.0)
        
        self.optimizer.step()
        
        return loss.item()
    
    def save_checkpoint(self, filepath: str):
        """Save model checkpoint"""
        checkpoint = {
            'iteration': self.iteration,
            'network_state_dict': self.network.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'losses': self.losses
        }
        torch.save(checkpoint, filepath)
        print(f"[Deep MCCFR] Checkpoint saved to {filepath}")
    
    def load_checkpoint(self, filepath: str):
        """Load model checkpoint"""
        checkpoint = torch.load(filepath, map_location=self.device)
        self.network.load_state_dict(checkpoint['network_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.iteration = checkpoint['iteration']
        self.losses = checkpoint['losses']
        print(f"[Deep MCCFR] Checkpoint loaded from {filepath} (iteration {self.iteration})")


# ============================================================================
# Regret Matching Utility
# ============================================================================

def regret_matching(regrets: np.ndarray) -> np.ndarray:
    """
    Convert regrets to strategy using regret matching.
    
    Formula: σ(a) = max(R⁺(a), 0) / Σ max(R⁺(a'), 0)
    
    Args:
        regrets: Array of regret values
    
    Returns:
        Strategy (probability distribution)
    """
    positive_regrets = np.maximum(regrets, 0)
    sum_positive = np.sum(positive_regrets)
    
    if sum_positive > 0:
        return positive_regrets / sum_positive
    else:
        # Uniform strategy
        return np.ones(len(regrets)) / len(regrets)
