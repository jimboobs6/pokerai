#!/usr/bin/env python3
# ============================================================================
# demo.py
# Deep MCCFR Poker AI - Demonstration & Testing
# ============================================================================
# Quick demo script to test all components.
# ============================================================================

import torch
import numpy as np

print("="*60)
print("DEEP MCCFR POKER AI - COMPONENT DEMO")
print("="*60)

# Test 1: PokerState
print("\n[Test 1] PokerState")
from poker_state import PokerState, hand_to_string

state = PokerState.new_hand(stack_size=100.0)
print(f"  Initial state created")
print(f"  Pot: {state.pot}")
print(f"  Player 0 cards: {hand_to_string(state.hole_cards[0])}")
print(f"  Player 1 cards: {hand_to_string(state.hole_cards[1])}")
print(f"  ✓ PokerState working")

# Test 2: Action Abstraction
print("\n[Test 2] Action Abstraction")
from abstractions import ActionAbstraction

actions = ActionAbstraction.get_abstract_actions(state)
print(f"  Legal actions: {len(actions)}")
for action, amount in actions[:3]:
    print(f"    - {action.name}: {amount:.1f}")
print(f"  ✓ Action abstraction working")

# Test 3: Card Abstraction
print("\n[Test 3] Card Abstraction")
from abstractions import CardAbstraction

card_abs = CardAbstraction()
bucket = card_abs.get_bucket(state.hole_cards[0], state.community_cards, state.street)
print(f"  Card bucket: {bucket}")
print(f"  ✓ Card abstraction working")

# Test 4: InfoSet Encoder
print("\n[Test 4] InfoSet Encoder")
from abstractions import InfoSetEncoder

encoder = InfoSetEncoder(card_abs)
features = encoder.encode(state, player=0)
print(f"  Features: {list(features.keys())}")
print(f"  Card bucket: {features['card_bucket']}")
print(f"  Pot size: {features['pot_size']:.3f}")
print(f"  ✓ InfoSet encoder working")

# Test 5: RegretNetwork
print("\n[Test 5] RegretNetwork")
from network import RegretNetwork

network = RegretNetwork(num_card_buckets=200, num_actions=6)
num_params = sum(p.numel() for p in network.parameters())
print(f"  Network parameters: {num_params:,}")

# Forward pass
features_tensor = {
    'card_bucket': torch.tensor([features['card_bucket']]),
    'pot_size': torch.tensor([features['pot_size']]),
    'stack_0': torch.tensor([features['stack_0']]),
    'stack_1': torch.tensor([features['stack_1']]),
    'street': torch.tensor([features['street']]),
    'action_counts': torch.tensor([features['action_counts']])
}

with torch.no_grad():
    regrets = network(features_tensor)

print(f"  Output shape: {regrets.shape}")
print(f"  Sample regrets: {regrets[0][:3].numpy()}")
print(f"  ✓ Network forward pass working")

# Test 6: Replay Buffer
print("\n[Test 6] Replay Buffer")
from replay_buffer import ReplayBuffer

buffer = ReplayBuffer(capacity=1000)
buffer.add(features, np.random.randn(6))
buffer.add(features, np.random.randn(6))
print(f"  Buffer size: {len(buffer)}")
print(f"  ✓ Replay buffer working")

# Test 7: Deep MCCFR (mini training)
print("\n[Test 7] Deep MCCFR Training (10 iterations)")
from deep_mccfr import DeepMCCFR

trainer = DeepMCCFR(
    network=network,
    learning_rate=1e-3,
    batch_size=32,
    update_frequency=5
)

trainer.train(num_iterations=10, stack_size=100.0)
print(f"  Training iterations completed: {trainer.iteration}")
print(f"  ✓ Deep MCCFR training working")

# Test 8: Agent Execution
print("\n[Test 8] Agent Execution")
from agent import PokerAgent, get_action

agent = PokerAgent(network)
action, amount = agent.get_action(state, deterministic=True)
print(f"  Recommended action: {action.name}")
if amount > 0:
    print(f"  Amount: {amount:.1f}")

# Test standalone function
action2, amount2 = get_action(state, network)
print(f"  get_action() result: {action2.name}")
print(f"  ✓ Agent execution working")

# Summary
print("\n" + "="*60)
print("ALL TESTS PASSED ✓")
print("="*60)
print("\nNext steps:")
print("  1. Train model: python train.py --iterations 10000")
print("  2. Evaluate: python eval.py checkpoint.pth --eval-random")
print("  3. Interactive: python eval.py checkpoint.pth --interactive")
print("="*60 + "\n")
