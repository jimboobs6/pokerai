# ============================================================================
# eval.py
# Deep MCCFR Poker AI - Evaluation Script
# ============================================================================
# Evaluate trained model against baseline opponents.
# ============================================================================

import torch
import argparse
import numpy as np

from network import RegretNetwork
from agent import PokerAgent, evaluate_against_random, print_action_analysis
from poker_state import PokerState
from abstractions import CardAbstraction


def main(args):
    """Main evaluation function"""
    
    print("="*60)
    print("DEEP MCCFR POKER AI - EVALUATION")
    print("="*60)
    
    # Load model
    print(f"\n[Eval] Loading model from {args.checkpoint}")
    
    card_abstraction = CardAbstraction()
    max_buckets = max(card_abstraction.num_buckets.values())
    
    network = RegretNetwork(
        num_card_buckets=max_buckets,
        num_actions=6,
        card_embed_dim=64,
        hidden_dims=(256, 256, 128)
    )
    
    checkpoint = torch.load(args.checkpoint, map_location=args.device)
    network.load_state_dict(checkpoint['network_state_dict'])
    
    print(f"[Eval] Loaded checkpoint from iteration {checkpoint.get('iteration', 'unknown')}")
    
    # Create agent
    agent = PokerAgent(network, device=args.device, exploration_epsilon=0.0)
    
    # Evaluate vs random
    if args.eval_random:
        print(f"\n[Eval] Evaluating vs random opponent ({args.num_hands} hands)...")
        results = evaluate_against_random(agent, num_hands=args.num_hands)
        
        print("\nResults vs Random:")
        print(f"  Average profit: {results['avg_profit']:.2f} BB/hand")
        print(f"  Std deviation: {results['std_profit']:.2f}")
        print(f"  Win rate: {results['win_rate']:.1%}")
        print(f"  Total hands: {results['total_hands']}")
    
    # Interactive analysis
    if args.interactive:
        print("\n[Eval] Interactive mode - analyze specific situations")
        
        while True:
            state = PokerState.new_hand(stack_size=args.stack_size)
            print_action_analysis(state, agent)
            
            response = input("Press Enter for another hand, or 'q' to quit: ")
            if response.lower() == 'q':
                break
    
    print("\n" + "="*60)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate Deep MCCFR Poker AI")
    
    parser.add_argument("checkpoint", type=str,
                       help="Path to model checkpoint")
    
    parser.add_argument("--eval-random", action="store_true",
                       help="Evaluate against random opponent")
    parser.add_argument("--num-hands", type=int, default=1000,
                       help="Number of hands for evaluation")
    parser.add_argument("--stack-size", type=float, default=100.0,
                       help="Stack size in big blinds")
    
    parser.add_argument("--interactive", action="store_true",
                       help="Interactive mode for analyzing specific hands")
    
    parser.add_argument("--device", type=str, default="cpu",
                       choices=["cpu", "cuda"],
                       help="Device for evaluation")
    
    args = parser.parse_args()
    
    main(args)
