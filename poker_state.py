# ============================================================================
# poker_state.py
# Deep MCCFR Poker AI - Environment Implementation
# ============================================================================
# Implements the game state for Heads-Up No-Limit Texas Hold'em.
# Tracks pot, stacks, cards, actions, and provides game logic.
# ============================================================================

from dataclasses import dataclass, field
from typing import List, Tuple, Optional
from enum import Enum, auto
import random


class Action(Enum):
    """Available actions in poker"""
    FOLD = auto()
    CALL = auto()
    CHECK = auto()
    RAISE = auto()
    ALLIN = auto()


class Street(Enum):
    """Game stages in Texas Hold'em"""
    PREFLOP = auto()
    FLOP = auto()
    TURN = auto()
    RIVER = auto()


@dataclass
class ActionRecord:
    """Record of a single action taken"""
    player: int
    action: Action
    amount: float
    street: Street


@dataclass
class PokerState:
    """
    Complete state representation for Heads-Up No-Limit Texas Hold'em.
    
    Attributes:
        stacks: Chip counts for each player [P0, P1]
        pot: Current pot size
        contributions: Current round contributions [P0, P1]
        community_cards: Flop/Turn/River cards
        hole_cards: Private cards for each player [[P0_card1, P0_card2], [P1_card1, P1_card2]]
        street: Current game stage
        current_player: Player to act (0 or 1)
        action_history: List of all actions taken
        button: Player on button (acts last postflop)
    """
    stacks: List[float]
    pot: float
    contributions: List[float]
    community_cards: List[int]  # Card IDs (0-51)
    hole_cards: List[List[int]]  # [[P0 cards], [P1 cards]]
    street: Street
    current_player: int
    action_history: List[ActionRecord] = field(default_factory=list)
    button: int = 0
    small_blind: float = 1.0
    big_blind: float = 2.0
    _terminal: bool = False
    _winner: Optional[int] = None
    
    @classmethod
    def new_hand(cls, stack_size: float = 100.0, sb: float = 1.0, bb: float = 2.0):
        """
        Creates a new hand with blinds posted.
        
        Args:
            stack_size: Starting stack for each player
            sb: Small blind amount
            bb: Big blind amount
            
        Returns:
            PokerState with blinds posted, ready for preflop action
        """
        # Deal hole cards
        deck = list(range(52))
        random.shuffle(deck)
        hole_cards = [[deck[0], deck[1]], [deck[2], deck[3]]]
        
        # Post blinds (player 0 is SB/button in heads-up)
        stacks = [stack_size - sb, stack_size - bb]
        contributions = [sb, bb]
        pot = sb + bb
        
        return cls(
            stacks=stacks,
            pot=pot,
            contributions=contributions,
            community_cards=[],
            hole_cards=hole_cards,
            street=Street.PREFLOP,
            current_player=0,  # SB acts first preflop
            button=0,
            small_blind=sb,
            big_blind=bb
        )
    
    def get_legal_actions(self) -> List[Tuple[Action, float]]:
        """
        Returns list of legal (action, amount) tuples.
        
        Returns:
            List of (Action, amount) tuples
        """
        if self._terminal:
            return []
        
        actions = []
        opponent = 1 - self.current_player
        to_call = self.contributions[opponent] - self.contributions[self.current_player]
        
        # Can always fold if facing a bet
        if to_call > 0:
            actions.append((Action.FOLD, 0))
        
        # Call or check
        if to_call > 0:
            # Can call if we have chips
            if self.stacks[self.current_player] >= to_call:
                actions.append((Action.CALL, to_call))
            # Otherwise can only go all-in for less
            elif self.stacks[self.current_player] > 0:
                actions.append((Action.ALLIN, self.stacks[self.current_player]))
        else:
            # Can check if no bet to call
            actions.append((Action.CHECK, 0))
        
        # Raise options (if we have chips beyond call)
        if self.stacks[self.current_player] > to_call:
            remaining = self.stacks[self.current_player] - to_call
            
            # All-in
            actions.append((Action.ALLIN, self.stacks[self.current_player]))
            
            # Standard raises (only if we have enough chips)
            # This will be abstracted further in abstractions.py
            # For now, just allow a generic raise
            min_raise = max(self.big_blind, 2 * to_call)
            if remaining >= min_raise:
                actions.append((Action.RAISE, to_call + min_raise))
        
        return actions
    
    def apply_action(self, action: Action, amount: float = 0) -> 'PokerState':
        """
        Applies an action and returns a new state.
        
        Args:
            action: Action type
            amount: Bet/raise amount (0 for fold/check)
            
        Returns:
            New PokerState after action
        """
        # Create new state (immutable approach)
        new_state = PokerState(
            stacks=self.stacks.copy(),
            pot=self.pot,
            contributions=self.contributions.copy(),
            community_cards=self.community_cards.copy(),
            hole_cards=[hand.copy() for hand in self.hole_cards],
            street=self.street,
            current_player=self.current_player,
            action_history=self.action_history.copy(),
            button=self.button,
            small_blind=self.small_blind,
            big_blind=self.big_blind,
            _terminal=self._terminal,
            _winner=self._winner
        )
        
        # Record action
        new_state.action_history.append(ActionRecord(
            player=self.current_player,
            action=action,
            amount=amount,
            street=self.street
        ))
        
        # Apply action
        if action == Action.FOLD:
            new_state._terminal = True
            new_state._winner = 1 - self.current_player
            return new_state
        
        elif action == Action.CHECK:
            # Check - no chips added
            pass
        
        elif action == Action.CALL:
            # Call - match opponent's bet
            new_state.stacks[self.current_player] -= amount
            new_state.contributions[self.current_player] += amount
            new_state.pot += amount
        
        elif action == Action.RAISE or action == Action.ALLIN:
            # Raise/All-in - add chips
            new_state.stacks[self.current_player] -= amount
            new_state.contributions[self.current_player] += amount
            new_state.pot += amount
        
        # Check if betting round is over
        if new_state._is_betting_round_over():
            new_state._advance_street()
        else:
            # Switch player
            new_state.current_player = 1 - self.current_player
        
        return new_state
    
    def _is_betting_round_over(self) -> bool:
        """Check if current betting round is complete"""
        # Betting round is over when:
        # 1. Contributions are equal
        # 2. Both players have acted at least once this street
        
        if self.contributions[0] != self.contributions[1]:
            return False
        
        # Count actions this street
        actions_this_street = [a for a in self.action_history if a.street == self.street]
        
        # Need at least 2 actions (both players acted)
        # OR one action if it was a check in response to a check
        if len(actions_this_street) >= 2:
            return True
        
        # Special case: preflop with blinds posted
        if self.street == Street.PREFLOP and len(actions_this_street) >= 1:
            # If SB called BB, round is over
            last_action = actions_this_street[-1]
            if last_action.action in [Action.CALL, Action.CHECK]:
                return True
        
        return False
    
    def _advance_street(self):
        """Advance to next street and deal cards"""
        # Reset contributions for new betting round
        self.contributions = [0.0, 0.0]
        
        # Deal community cards and advance street
        if self.street == Street.PREFLOP:
            # Preflop -> Flop (deal 3 cards)
            deck = [c for c in range(52) 
                    if c not in self.hole_cards[0] + self.hole_cards[1] + self.community_cards]
            random.shuffle(deck)
            self.community_cards = deck[:3]
            self.street = Street.FLOP
            self.current_player = 1 - self.button  # OOP acts first postflop
        
        elif self.street == Street.FLOP:
            # Flop -> Turn (deal 1 card)
            deck = [c for c in range(52) 
                    if c not in self.hole_cards[0] + self.hole_cards[1] + self.community_cards]
            random.shuffle(deck)
            self.community_cards.append(deck[0])
            self.street = Street.TURN
            self.current_player = 1 - self.button
        
        elif self.street == Street.TURN:
            # Turn -> River (deal 1 card)
            deck = [c for c in range(52) 
                    if c not in self.hole_cards[0] + self.hole_cards[1] + self.community_cards]
            random.shuffle(deck)
            self.community_cards.append(deck[0])
            self.street = Street.RIVER
            self.current_player = 1 - self.button
        
        elif self.street == Street.RIVER:
            # River -> Showdown
            self._terminal = True
            self._determine_winner()
    
    def _determine_winner(self):
        """Determine winner at showdown using hand evaluation"""
        # Placeholder - integrate with treys library for real hand evaluation
        # For now, random winner (will be replaced)
        from hand_eval import evaluate_hand
        
        hand_0 = evaluate_hand(self.hole_cards[0], self.community_cards)
        hand_1 = evaluate_hand(self.hole_cards[1], self.community_cards)
        
        if hand_0 < hand_1:  # Lower rank = better hand
            self._winner = 0
        elif hand_1 < hand_0:
            self._winner = 1
        else:
            self._winner = None  # Tie
    
    def is_terminal(self) -> bool:
        """Returns True if game is over"""
        return self._terminal
    
    def get_payoff(self, player: int) -> float:
        """
        Returns payoff for specified player.
        
        Args:
            player: Player index (0 or 1)
            
        Returns:
            Payoff in chips (positive = win, negative = loss)
        """
        if not self._terminal:
            return 0.0
        
        if self._winner is None:
            # Tie - split pot
            return 0.0
        
        if self._winner == player:
            # Won pot (minus our contribution)
            opponent = 1 - player
            return self.pot - (self.contributions[player] + 
                              sum(a.amount for a in self.action_history if a.player == player))
        else:
            # Lost - return negative contribution
            return -(sum(a.amount for a in self.action_history if a.player == player))
    
    def get_infoset_key(self, player: int) -> str:
        """
        Returns a unique key for this information set.
        Used for tabular CFR (not used in Deep CFR).
        
        Args:
            player: Player index
            
        Returns:
            String key representing this infoset
        """
        # Private cards + public state
        cards_str = f"{self.hole_cards[player]}"
        board_str = f"{self.community_cards}"
        actions_str = "_".join([f"{a.action.name}{a.amount}" for a in self.action_history])
        
        return f"{cards_str}|{board_str}|{actions_str}|{self.street.name}"


# ============================================================================
# Utility Functions
# ============================================================================

def card_to_string(card_id: int) -> str:
    """
    Converts card ID (0-51) to human-readable string.
    
    Args:
        card_id: Integer 0-51
        
    Returns:
        String like "As" (Ace of spades)
    """
    ranks = "23456789TJQKA"
    suits = "shdc"  # spades, hearts, diamonds, clubs
    
    rank = ranks[card_id // 4]
    suit = suits[card_id % 4]
    
    return f"{rank}{suit}"


def hand_to_string(cards: List[int]) -> str:
    """Converts list of card IDs to readable string"""
    return " ".join([card_to_string(c) for c in cards])
