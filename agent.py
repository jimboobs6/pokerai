# ============================================================================
# agent.py
# Deep MCCFR Poker AI - Execution Strategy
# ============================================================================
# Provides get_action function for using the trained model in gameplay.
# ============================================================================

import torch
import numpy as np
from typing import Tuple

from poker_state import PokerState, Action
from network import RegretNetwork
from abstractions import ActionAbstraction, CardAbstraction, InfoSetEncoder


class PokerAgent:
    """
    Poker AI agent that uses trained RegretNetwork for decision making.
    
    Uses average strategy derived from regret minimization for optimal play.
    """
    
    def __init__(
        self,
        network: RegretNetwork,
        device: str = 'cpu',
        exploration_epsilon: float = 0.0
    ):
        """
        Initialize poker agent.
        
        Args:
            network: Trained RegretNetwork
            device: 'cpu' or 'cuda'
            exploration_epsilon: Probability of random action (0 = greedy)
        """
        self.network = network.to(device)
        self.network.eval()  # Set to evaluation mode
        self.device = device
        self.exploration_epsilon = exploration_epsilon
        
        # Abstractions
        self.card_abstraction = CardAbstraction()
        self.action_abstraction = ActionAbstraction()
        self.infoset_encoder = InfoSetEncoder(self.card_abstraction)
    
    def get_action(
        self,
        state: PokerState,
        deterministic: bool = True
    ) -> Tuple[Action, float]:
        """
        Select action for current state.
        
        Args:
            state: Current game state
            deterministic: If True, select argmax action. If False, sample from strategy.
        
        Returns:
            Tuple of (action, amount)
        """
        # Get legal actions
        legal_actions = self.action_abstraction.get_abstract_actions(state)
        num_actions = len(legal_actions)
        
        # Exploration: random action
        if np.random.random() < self.exploration_epsilon:
            idx = np.random.randint(num_actions)
            return legal_actions[idx]
        
        # Encode InfoSet
        player = state.current_player
        infoset_features = self.infoset_encoder.encode(state, player)
        
        # Get strategy from network
        strategy = self._get_strategy(infoset_features, num_actions)
        
        # Select action
        if deterministic:
            # Argmax (best action)
            action_idx = np.argmax(strategy)
        else:
            # Sample from strategy
            action_idx = np.random.choice(num_actions, p=strategy)
        
        return legal_actions[action_idx]
    
    def _get_strategy(self, infoset_features: dict, num_actions: int) -> np.ndarray:
        """
        Get strategy from network via regret matching.
        
        Args:
            infoset_features: Encoded InfoSet
            num_actions: Number of legal actions
        
        Returns:
            Action probabilities [num_actions]
        """
        # Convert to tensors
        features_tensor = self._features_to_tensor(infoset_features)
        
        # Get regrets from network
        with torch.no_grad():
            regrets = self.network(features_tensor).cpu().numpy()[0]
        
        # Apply regret matching
        regrets = regrets[:num_actions]
        positive_regrets = np.maximum(regrets, 0)
        sum_positive = np.sum(positive_regrets)
        
        if sum_positive > 0:
            strategy = positive_regrets / sum_positive
        else:
            strategy = np.ones(num_actions) / num_actions
        
        return strategy
    
    def _features_to_tensor(self, features: dict) -> dict:
        """Convert features to tensor dict with batch dimension"""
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
    
    def get_action_distribution(self, state: PokerState) -> dict:
        """
        Get full strategy distribution for analysis.
        
        Args:
            state: Current game state
        
        Returns:
            Dictionary mapping actions to probabilities
        """
        legal_actions = self.action_abstraction.get_abstract_actions(state)
        num_actions = len(legal_actions)
        
        # Encode InfoSet
        infoset_features = self.infoset_encoder.encode(state, state.current_player)
        
        # Get strategy
        strategy = self._get_strategy(infoset_features, num_actions)
        
        # Build distribution
        distribution = {}
        for i, (action, amount) in enumerate(legal_actions):
            action_name = f"{action.name}"
            if amount > 0:
                action_name += f" ({amount:.1f})"
            distribution[action_name] = strategy[i]
        
        return distribution


# ============================================================================
# Standalone get_action Function
# ============================================================================

def get_action(
    state: PokerState,
    model: RegretNetwork,
    device: str = 'cpu'
) -> Tuple[Action, float]:
    """
    Standalone function to get optimal action from trained model.
    
    This is the main execution interface requested in Step 4.
    
    Args:
        state: Current game state
        model: Trained RegretNetwork
        device: Device for inference
    
    Returns:
        Tuple of (action, amount) - the optimal action to take
    
    Example:
        >>> model = RegretNetwork()
        >>> model.load_state_dict(torch.load('checkpoint.pth'))
        >>> state = PokerState.new_hand()
        >>> action, amount = get_action(state, model)
    """
    agent = PokerAgent(model, device=device, exploration_epsilon=0.0)
    return agent.get_action(state, deterministic=True)


# ============================================================================
# Evaluation Functions
# ============================================================================

def evaluate_against_random(
    agent: PokerAgent,
    num_hands: int = 1000,
    stack_size: float = 100.0
) -> dict:
    """
    Evaluate agent against a random opponent.
    
    Args:
        agent: PokerAgent to evaluate
        num_hands: Number of hands to play
        stack_size: Starting stack size
    
    Returns:
        Dictionary with win rate and profit statistics
    """
    from poker_state import PokerState, Action
    
    profits = []
    
    for _ in range(num_hands):
        state = PokerState.new_hand(stack_size=stack_size)
        initial_stack = stack_size
        
        while not state.is_terminal():
            if state.current_player == 0:
                # Agent's turn
                action, amount = agent.get_action(state, deterministic=False)
            else:
                # Random opponent
                legal_actions = ActionAbstraction.get_abstract_actions(state)
                action, amount = legal_actions[np.random.randint(len(legal_actions))]
            
            state = state.apply_action(action, amount)
        
        # Get result for agent (player 0)
        profit = state.get_payoff(0)
        profits.append(profit)
    
    return {
        'avg_profit': np.mean(profits),
        'std_profit': np.std(profits),
        'win_rate': np.mean([p > 0 for p in profits]),
        'total_hands': num_hands
    }


def print_action_analysis(state: PokerState, agent: PokerAgent):
    """
    Print detailed analysis of agent's strategy at current state.
    
    Args:
        state: Current game state
        agent: PokerAgent
    """
    from poker_state import hand_to_string
    
    print("\n" + "="*60)
    print("POKER AI ACTION ANALYSIS")
    print("="*60)
    
    # State info
    print(f"\nStreet: {state.street.name}")
    print(f"Pot: {state.pot:.1f}")
    print(f"Player {state.current_player} to act")
    print(f"Hole cards: {hand_to_string(state.hole_cards[state.current_player])}")
    if state.community_cards:
        print(f"Board: {hand_to_string(state.community_cards)}")
    
    # Strategy distribution
    distribution = agent.get_action_distribution(state)
    
    print(f"\nStrategy:")
    for action_name, prob in sorted(distribution.items(), key=lambda x: -x[1]):
        bar = "█" * int(prob * 40)
        print(f"  {action_name:20s} {prob:6.2%} {bar}")
    
    # Recommended action
    action, amount = agent.get_action(state, deterministic=True)
    print(f"\nRecommended action: {action.name}", end="")
    if amount > 0:
        print(f" ({amount:.1f})")
    else:
        print()
    print("="*60 + "\n")
