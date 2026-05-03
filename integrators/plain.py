"""Простой метод Монте-Карло."""

import numpy as np
from .base import MonteCarloIntegrator
from config import A, B
from integrand import f

class PlainMonteCarlo(MonteCarloIntegrator):
    def integrate(self, sample_size: int, rng: np.random.Generator) -> float:
        xs = rng.uniform(A, B, sample_size)
        return (B - A) * np.mean(f(xs))