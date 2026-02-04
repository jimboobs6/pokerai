# ============================================================================
# hand_eval.py
# Deep MCCFR Poker AI - Hand Evaluation
# ============================================================================
# Wrapper around treys library for Texas Hold'em hand evaluation.
# ============================================================================

try:
    from treys import Card, Evaluator
    TREYS_AVAILABLE = True
except ImportError:
    TREYS_AVAILABLE = False
    print("Warning: treys library not installed. Install with: pip install treys")


def evaluate_hand(hole_cards: list, community_cards: list) -> int:
    """
    Evaluates a poker hand using the treys library.
    
    Args:
        hole_cards: List of 2 card IDs (0-51)
        community_cards: List of community card IDs (0-5 cards)
        
    Returns:
        Hand rank (lower is better, 1 = royal flush)
    """
    if not TREYS_AVAILABLE:
        # Fallback: random evaluation
        import random
        return random.randint(1, 7462)
    
    # Convert our card IDs (0-51) to treys format
    evaluator = Evaluator()
    
    # treys uses a different card representation
    # Our format: 0-51 (rank*4 + suit)
    # Need to convert to treys Card format
    
    def convert_card(card_id):
        """Convert our 0-51 ID to treys Card"""
        ranks = "23456789TJQKA"
        suits = "shdc"
        
        rank = ranks[card_id // 4]
        suit = suits[card_id % 4]
        
        return Card.new(rank + suit)
    
    try:
        treys_hole = [convert_card(c) for c in hole_cards]
        treys_board = [convert_card(c) for c in community_cards]
        
        # Evaluate hand
        if len(treys_board) >= 3:
            rank = evaluator.evaluate(treys_board, treys_hole)
            return rank
        else:
            # Preflop/not enough board cards - return random
            import random
            return random.randint(1, 7462)
    except Exception as e:
        print(f"Hand evaluation error: {e}")
        import random
        return random.randint(1, 7462)


def hand_strength(hole_cards: list, community_cards: list, num_simulations: int = 1000) -> float:
    """
    Estimates hand strength via Monte Carlo simulation.
    
    Args:
        hole_cards: Our 2 hole cards
        community_cards: Current board
        num_simulations: Number of random opponent hands to try
        
    Returns:
        Win probability (0.0 to 1.0)
    """
    if not TREYS_AVAILABLE:
        import random
        return random.random()
    
    evaluator = Evaluator()
    
    # Get remaining deck
    used_cards = set(hole_cards + community_cards)
    deck = [c for c in range(52) if c not in used_cards]
    
    wins = 0
    total = 0
    
    import random
    
    for _ in range(num_simulations):
        # Sample opponent hand
        opp_cards = random.sample(deck, 2)
        remaining_deck = [c for c in deck if c not in opp_cards]
        
        # Complete the board if needed
        board = community_cards.copy()
        cards_needed = 5 - len(board)
        if cards_needed > 0:
            board.extend(random.sample(remaining_deck, cards_needed))
        
        # Evaluate both hands
        our_rank = evaluate_hand(hole_cards, board)
        opp_rank = evaluate_hand(opp_cards, board)
        
        if our_rank < opp_rank:
            wins += 1
        elif our_rank == opp_rank:
            wins += 0.5
        
        total += 1
    
    return wins / total if total > 0 else 0.5
