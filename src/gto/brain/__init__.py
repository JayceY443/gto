"""Brain module - CFR algorithm implementation."""

from .regret import regret_matching
from .cfr import CFRSolver

__all__ = [
    "regret_matching",
    "CFRSolver",
]
