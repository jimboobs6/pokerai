# ============================================================================
# cost_calculator.py
# Deep MCCFR Poker AI - Cost Analysis Tool
# ============================================================================
# Calculate training costs across different providers and configurations
# ============================================================================

from dataclasses import dataclass
from typing import List
import argparse


@dataclass
class Provider:
    """GPU provider configuration"""
    name: str
    gpu_model: str
    vram_gb: int
    price_per_hour: float
    iterations_per_hour: int  # Estimated throughput
    
    @property
    def price_per_million_iter(self) -> float:
        """Cost per 1M iterations"""
        hours_per_million = 1_000_000 / self.iterations_per_hour
        return hours_per_million * self.price_per_hour
    
    @property
    def hours_for_million(self) -> float:
        """Hours needed for 1M iterations"""
        return 1_000_000 / self.iterations_per_hour


# Provider database
PROVIDERS = [
    Provider("AWS g5.xlarge", "A10G", 24, 1.006, 5000),
    Provider("AWS g5.2xlarge", "A10G", 24, 1.212, 5000),
    Provider("AWS g5.4xlarge", "A10G", 24, 1.624, 5000),
    Provider("Vast.ai RTX 4090", "RTX 4090", 24, 0.35, 10000),
    Provider("Vast.ai RTX 4090 (spot)", "RTX 4090", 24, 0.25, 10000),
    Provider("RunPod RTX 4090", "RTX 4090", 24, 0.44, 10000),
    Provider("RunPod RTX 4090 (spot)", "RTX 4090", 24, 0.34, 10000),
    Provider("Paperspace RTX 4000", "RTX 4000", 8, 0.51, 3000),
    Provider("Local RTX 4090 (electricity)", "RTX 4090", 24, 0.12, 10000),  # 400W @ $0.12/kWh
]


def analyze_costs(total_iterations: int = 1_000_000):
    """
    Analyze training costs across all providers.
    
    Args:
        total_iterations: Total training iterations needed
    """
    print("="*80)
    print(f"DEEP MCCFR POKER AI - COST ANALYSIS")
    print(f"Target: {total_iterations:,} iterations")
    print("="*80)
    print()
    
    # Sort by total cost
    providers_sorted = sorted(PROVIDERS, key=lambda p: p.price_per_million_iter * (total_iterations / 1_000_000))
    
    print(f"{'Provider':<30} {'GPU':<15} {'$/hr':<8} {'Iter/hr':<10} {'Hours':<8} {'Total Cost':<12} {'$/M iter':<10}")
    print("-"*110)
    
    for provider in providers_sorted:
        hours_needed = total_iterations / provider.iterations_per_hour
        total_cost = hours_needed * provider.price_per_hour
        cost_per_million = provider.price_per_million_iter
        
        print(f"{provider.name:<30} {provider.gpu_model:<15} ${provider.price_per_hour:<7.2f} "
              f"{provider.iterations_per_hour:<10,} {hours_needed:<8.1f} ${total_cost:<11.2f} ${cost_per_million:<10.2f}")
    
    print()
    print("="*80)
    
    # Winner
    winner = providers_sorted[0]
    aws_baseline = next(p for p in PROVIDERS if p.name == "AWS g5.xlarge")
    
    savings = (aws_baseline.price_per_million_iter * (total_iterations / 1_000_000)) - \
              (winner.price_per_million_iter * (total_iterations / 1_000_000))
    savings_pct = (savings / (aws_baseline.price_per_million_iter * (total_iterations / 1_000_000))) * 100
    
    print(f"🏆 WINNER: {winner.name}")
    print(f"   Total cost: ${winner.price_per_million_iter * (total_iterations / 1_000_000):.2f}")
    print(f"   Savings vs AWS: ${savings:.2f} ({savings_pct:.1f}%)")
    print(f"   Training time: {total_iterations / winner.iterations_per_hour:.1f} hours ({total_iterations / winner.iterations_per_hour / 24:.1f} days)")
    print()


def break_even_analysis():
    """
    Calculate when buying local GPU breaks even vs cloud.
    """
    print("="*80)
    print("BREAK-EVEN ANALYSIS: Local RTX 4090 vs Cloud")
    print("="*80)
    print()
    
    local_purchase_cost = 1599  # RTX 4090 MSRP
    local_electricity_per_hour = 0.12  # 400W @ $0.12/kWh
    
    cloud_provider = next(p for p in PROVIDERS if p.name == "Vast.ai RTX 4090")
    cloud_cost_per_hour = cloud_provider.price_per_hour
    
    # Cost difference per hour
    savings_per_hour = cloud_cost_per_hour - local_electricity_per_hour
    
    # Break-even hours
    break_even_hours = local_purchase_cost / savings_per_hour
    break_even_iterations = break_even_hours * 10000  # 10k iter/hour
    
    print(f"Local GPU cost: ${local_purchase_cost}")
    print(f"Cloud cost: ${cloud_cost_per_hour:.2f}/hour")
    print(f"Local electricity: ${local_electricity_per_hour:.2f}/hour")
    print(f"Savings per hour: ${savings_per_hour:.2f}/hour")
    print()
    print(f"Break-even point:")
    print(f"  {break_even_hours:,.0f} hours ({break_even_hours/24:.0f} days)")
    print(f"  {break_even_iterations:,.0f} training iterations")
    print()
    
    # Example projects
    for iterations in [100_000, 1_000_000, 10_000_000]:
        hours = iterations / 10000
        cloud_cost = hours * cloud_cost_per_hour
        local_cost = local_purchase_cost + (hours * local_electricity_per_hour)
        
        print(f"{iterations:,} iterations:")
        print(f"  Cloud: ${cloud_cost:.2f}")
        print(f"  Local: ${local_cost:.2f}")
        print(f"  {'Local cheaper' if local_cost < cloud_cost else 'Cloud cheaper'} by ${abs(cloud_cost - local_cost):.2f}")
        print()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Deep MCCFR Cost Calculator")
    parser.add_argument("--iterations", type=int, default=1_000_000,
                       help="Total training iterations")
    parser.add_argument("--break-even", action="store_true",
                       help="Show break-even analysis for local GPU")
    
    args = parser.parse_args()
    
    analyze_costs(args.iterations)
    
    if args.break_even:
        print()
        break_even_analysis()
