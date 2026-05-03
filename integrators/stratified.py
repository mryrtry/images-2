"""Стратифицированная выборка."""

from typing import List, Tuple
import numpy as np
from .base import MonteCarloIntegrator
from config import A, B
from integrand import f

class StratifiedSampler(MonteCarloIntegrator):
    def __init__(self, step: float) -> None:
        edges = np.arange(A, B + 1e-12, step)
        if edges[-1] < B:
            edges = np.append(edges, B)
        self.strata: List[Tuple[float, float]] = [
            (edges[i], edges[i + 1]) for i in range(len(edges) - 1)
        ]

    def integrate(self, sample_size: int, rng: np.random.Generator) -> float:
        total_strata = len(self.strata)
        base_per_stratum = sample_size // total_strata
        remainder = sample_size % total_strata
        integral = 0.0
        for idx, (low, high) in enumerate(self.strata):
            n = base_per_stratum + (1 if idx < remainder else 0)
            xs = rng.uniform(low, high, n)
            stratum_mean = np.mean(f(xs))
            integral += (high - low) * stratum_mean
        return integral