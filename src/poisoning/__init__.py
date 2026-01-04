"""
Poisoning strategy modules
"""

from .base import BasePoisoningStrategy
from .class_flipping import ClassFlippingPoisoning
from .feature_targeted import FeatureTargetedPoisoning
from .influence_aware import InfluenceAwarePoisoning
from .disagreement_based import DisagreementBasedPoisoning
from .temporal_window import TemporalWindowPoisoning
from .graph_localized import GraphLocalizedPoisoning

__all__ = [
    'BasePoisoningStrategy',
    'ClassFlippingPoisoning',
    'FeatureTargetedPoisoning',
    'InfluenceAwarePoisoning',
    'DisagreementBasedPoisoning',
    'TemporalWindowPoisoning',
    'GraphLocalizedPoisoning'
]


def get_poisoning_strategy(strategy_name: str, **kwargs) -> BasePoisoningStrategy:
    """Factory function to get poisoning strategy"""
    strategies = {
        'class_flipping': ClassFlippingPoisoning,
        'feature_targeted': FeatureTargetedPoisoning,
        'influence_aware': InfluenceAwarePoisoning,
        'disagreement_based': DisagreementBasedPoisoning,
        'temporal_window': TemporalWindowPoisoning,
        'graph_localized': GraphLocalizedPoisoning
    }
    
    if strategy_name not in strategies:
        raise ValueError(
            f"Unknown poisoning strategy: {strategy_name}. "
            f"Available strategies: {list(strategies.keys())}"
        )
    
    return strategies[strategy_name](**kwargs)
