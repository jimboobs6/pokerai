# ============================================================================
# train.py
# Deep MCCFR Poker AI - Main Training Script
# ============================================================================
# Main entry point for training the poker AI.
# ============================================================================

import torch
import argparse
from datetime import datetime

from network import RegretNetwork
from deep_mccfr import DeepMCCFR
from abstractions import CardAbstraction


def main(args):
    """Main training function"""
    
    print("="*60)
    print("DEEP MCCFR POKER AI - TRAINING")
    print("="*60)
    print(f"Iterations: {args.iterations}")
    print(f"Stack size: {args.stack_size} BB")
    print(f"Learning rate: {args.lr}")
    print(f"Batch size: {args.batch_size}")
    print(f"Device: {args.device}")
    print("="*60 + "\n")
    
    # Initialize card abstraction
    card_abstraction = CardAbstraction()
    max_buckets = max(card_abstraction.num_buckets.values())
    
    # Create network
    network = RegretNetwork(
        num_card_buckets=max_buckets,
        num_actions=6,
        card_embed_dim=64,
        hidden_dims=(256, 256, 128),
        dropout=0.1
    )
    
    print(f"[Network] Total parameters: {sum(p.numel() for p in network.parameters()):,}")
    
    # Load checkpoint if specified
    if args.load_checkpoint:
        print(f"[Training] Loading checkpoint from {args.load_checkpoint}")
        checkpoint = torch.load(args.load_checkpoint, map_location=args.device)
        network.load_state_dict(checkpoint['network_state_dict'])
    
    # Create trainer
    trainer = DeepMCCFR(
        network=network,
        learning_rate=args.lr,
        buffer_capacity=args.buffer_capacity,
        batch_size=args.batch_size,
        update_frequency=args.update_freq,
        device=args.device
    )
    
    # Train
    try:
        trainer.train(
            num_iterations=args.iterations,
            stack_size=args.stack_size
        )
    except KeyboardInterrupt:
        print("\n[Training] Interrupted by user")
    
    # Save final checkpoint
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    save_path = f"checkpoint_iter{trainer.iteration}_{timestamp}.pth"
    trainer.save_checkpoint(save_path)
    
    print(f"\n[Training] Complete! Model saved to {save_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train Deep MCCFR Poker AI")
    
    # Training parameters
    parser.add_argument("--iterations", type=int, default=10000,
                       help="Number of training iterations")
    parser.add_argument("--stack-size", type=float, default=100.0,
                       help="Starting stack size in big blinds")
    
    # Network parameters
    parser.add_argument("--lr", type=float, default=1e-4,
                       help="Learning rate")
    parser.add_argument("--batch-size", type=int, default=256,
                       help="Batch size for network training")
    parser.add_argument("--buffer-capacity", type=int, default=100000,
                       help="Replay buffer capacity")
    parser.add_argument("--update-freq", type=int, default=100,
                       help="Network update frequency (iterations)")
    
    # Device
    parser.add_argument("--device", type=str, default="cpu",
                       choices=["cpu", "cuda"],
                       help="Device for training")
    
    # Checkpoint
    parser.add_argument("--load-checkpoint", type=str, default=None,
                       help="Path to checkpoint to resume training")
    
    args = parser.parse_args()
    
    main(args)
