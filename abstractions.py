# ============================================================================
# abstractions.py
# Deep MCCFR Poker AI - Action and Card Abstraction
# ============================================================================
# Implements action abstraction (discretized bet sizing) and card abstraction
# (clustering similar hands into buckets) to reduce game tree complexity.
# ============================================================================

from typing import List, Tuple
from poker_state import PokerState, Action, Street
from hand_eval import hand_strength
import numpy as np
import pickle
import os


# ============================================================================
# Action Abstraction
# ============================================================================

class ActionAbstraction:
    """
    Reduces continuous bet sizing to discrete action buckets.
    
    Abstraction scheme:
    - Fold (if facing bet)
    - Call/Check
    - Raise 0.5x pot
    - Raise 1.0x pot
    - Raise 2.0x pot (if deep enough)
    - All-in
    """
    
    @staticmethod
    def get_abstract_actions(state: PokerState) -> List[Tuple[Action, float]]:
        """
        Returns discretized action set.
        
        Args:
            state: Current poker state
            
        Returns:
            List of (Action, amount) tuples
        """
        actions = []
        player = state.current_player
        opponent = 1 - player
        
        to_call = state.contributions[opponent] - state.contributions[player]
        remaining_stack = state.stacks[player]
        pot = state.pot
        
        # Fold (if facing a bet)
        if to_call > 0:
            actions.append((Action.FOLD, 0))
        
        # Call or Check
        if to_call > 0:
            if remaining_stack >= to_call:
                actions.append((Action.CALL, to_call))
            else:
                # All-in for less
                actions.append((Action.ALLIN, remaining_stack))
                return actions  # Can't raise if all-in
        else:
            actions.append((Action.CHECK, 0))
        
        # Raise options
        if remaining_stack > to_call:
            remaining = remaining_stack - to_call
            
            # Always include all-in
            actions.append((Action.ALLIN, remaining_stack))
            
            # Discretized raises
            raise_sizes = [0.5, 1.0, 2.0]  # Multiples of pot
            
            for multiplier in raise_sizes:
                raise_amount = pot * multiplier
                total_investment = to_call + raise_amount
                
                # Only include if we have enough chips
                if remaining >= raise_amount:
                    actions.append((Action.RAISE, total_investment))
        
        return actions


# ============================================================================
# Card Abstraction
# ============================================================================

class CardAbstraction:
    """
    Clusters similar hands into buckets using K-Means on hand strength.
    
    Buckets per street:
    - Preflop: 50 buckets
    - Flop: 200 buckets
    - Turn: 200 buckets
    - River: 200 buckets
    """
    
    def __init__(self):
        self.buckets = {}
        self.num_buckets = {
            Street.PREFLOP: 50,
            Street.FLOP: 200,
            Street.TURN: 200,
            Street.RIVER: 200
        }
        self._load_or_create_buckets()
    
    def _load_or_create_buckets(self):
        """Load precomputed buckets or create new ones"""
        cache_file = "card_abstraction_cache.pkl"
        
        if os.path.exists(cache_file):
            with open(cache_file, 'rb') as f:
                self.buckets = pickle.load(f)
            print(f"[CardAbstraction] Loaded cached buckets from {cache_file}")
        else:
            print("[CardAbstraction] No cache found. Using runtime bucketing.")
            # Note: Precomputing all buckets is computationally expensive
            # For now, we'll bucket on-the-fly during training
            # Production systems precompute these offline
    
    def get_bucket(self, hole_cards: List[int], board: List[int], street: Street) -> int:
        """
        Returns bucket ID for given hand.
        
        Args:
            hole_cards: Player's 2 hole cards
            board: Community cards
            street: Current street
            
        Returns:
            Bucket ID (0 to num_buckets-1)
        """
        if street == Street.PREFLOP:
            return self._get_preflop_bucket(hole_cards)
        else:
            return self._get_postflop_bucket(hole_cards, board, street)
    
    def _get_preflop_bucket(self, hole_cards: List[int]) -> int:
        """
        Preflop bucketing based on hand equity.
        
        Simple scheme:
        - Compute hand strength vs random hand
        - Map to bucket based on percentile
        """
        # Compute hand strength (equity vs random opponent)
        equity = hand_strength(hole_cards, [], num_simulations=100)
        
        # Map equity to bucket (linear bucketing)
        num_buckets = self.num_buckets[Street.PREFLOP]
        bucket = int(equity * num_buckets)
        
        return min(bucket, num_buckets - 1)
    
    def _get_postflop_bucket(self, hole_cards: List[int], board: List[int], 
                             street: Street) -> int:
        """
        Postflop bucketing based on hand strength + potential.
        
        Features:
        - Current hand strength
        - Potential (for turn/flop - 0 for river)
        """
        num_buckets = self.num_buckets[street]
        
        # Current hand strength
        hs = hand_strength(hole_cards, board, num_simulations=100)
        
        # Potential (simplified - just use HS for now)
        # In production, compute positive/negative potential
        potential = 0.0
        
        # Combine features (weighted)
        feature = 0.8 * hs + 0.2 * potential
        
        # Map to bucket
        bucket = int(feature * num_buckets)
        
        return min(bucket, num_buckets - 1)
    
    def get_num_buckets(self, street: Street) -> int:
        """Returns number of buckets for given street"""
        return self.num_buckets[street]


# ============================================================================
# InfoSet Encoding
# ============================================================================

class InfoSetEncoder:
    """
    Encodes game state into neural network input features.
    
    Features:
    - Card bucket ID (will be embedded)
    - Pot size (normalized)
    - Stack sizes (normalized)
    - Street indicator (one-hot)
    - Action history encoding (simplified - count of each action type)
    """
    
    def __init__(self, card_abstraction: CardAbstraction):
        self.card_abstraction = card_abstraction
    
    def encode(self, state: PokerState, player: int) -> dict:
        """
        Encodes state into features for neural network.
        
        Args:
            state: Current game state
            player: Player perspective
            
        Returns:
            Dictionary of features:
                - card_bucket: int
                - pot_size: float
                - stack_0: float
                - stack_1: float
                - street: int (0-3)
                - action_counts: [fold, call, raise, allin] counts
        """
        # Card bucket
        card_bucket = self.card_abstraction.get_bucket(
            state.hole_cards[player],
            state.community_cards,
            state.street
        )
        
        # Normalize pot and stacks by big blind
        bb = state.big_blind
        pot_normalized = state.pot / (bb * 100)  # Normalize by 100bb
        stack_0 = state.stacks[0] / (bb * 100)
        stack_1 = state.stacks[1] / (bb * 100)
        
        # Street encoding (0-3)
        street_map = {
            Street.PREFLOP: 0,
            Street.FLOP: 1,
            Street.TURN: 2,
            Street.RIVER: 3
        }
        street_idx = street_map[state.street]
        
        # Action history encoding (simplified - count each action type)
        action_counts = [0, 0, 0, 0]  # [fold, call/check, raise, allin]
        for record in state.action_history:
            if record.street == state.street:  # Only current street
                if record.action == Action.FOLD:
                    action_counts[0] += 1
                elif record.action in [Action.CALL, Action.CHECK]:
                    action_counts[1] += 1
                elif record.action == Action.RAISE:
                    action_counts[2] += 1
                elif record.action == Action.ALLIN:
                    action_counts[3] += 1
        
        return {
            'card_bucket': card_bucket,
            'pot_size': pot_normalized,
            'stack_0': stack_0,
            'stack_1': stack_1,
            'street': street_idx,
            'action_counts': action_counts
        }


# ============================================================================
# Utility
# ============================================================================

def get_action_index(action: Action, num_actions: int = 6) -> int:
    """
    Maps action to index for neural network output.
    
    Action indices:
    0: Fold
    1: Call/Check
    2: Raise 0.5x pot
    3: Raise 1.0x pot
    4: Raise 2.0x pot
    5: All-in
    """
    action_map = {
        Action.FOLD: 0,
        Action.CALL: 1,
        Action.CHECK: 1,
        Action.RAISE: 2,  # Will distinguish by amount
        Action.ALLIN: 5
    }
    
    return action_map.get(action, 1)
