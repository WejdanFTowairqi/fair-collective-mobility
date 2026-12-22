"""fair-collective-mobility: decentralized, fairness-aware collective decision-making."""
from .baselines import centralized, selfish
from .collective import collective
from .objectives import Weights, evaluate, selfish_reference
from .scenario import make_campus_scenario

__all__ = [
    "Weights",
    "centralized",
    "collective",
    "evaluate",
    "make_campus_scenario",
    "selfish",
    "selfish_reference",
]
__version__ = "0.1.0"
