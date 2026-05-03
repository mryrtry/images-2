"""Метод русской рулетки."""

import numpy as np
from .base import MonteCarloIntegrator
from config import A, B
from integrand import f

class RussianRouletteIntegrator(MonteCarloIntegrator):
    def __init__(self, survival_rate: float) -> None:
        self.survival_rate = survival_rate

    def integrate(self, sample_size: int, rng: np.random.Generator) -> float:
        xs = rng.uniform(A, B, sample_size)
        russian_roll = rng.uniform(0, 1, sample_size)
        survived = russian_roll <= self.survival_rate
        contributions = np.where(survived, f(xs) / self.survival_rate, 0.0)
        return (B - A) * np.mean(contributions)