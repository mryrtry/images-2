"""Многократная выборка по значимости (MIS) с balance heuristic."""

from typing import Tuple
import numpy as np
from .base import MonteCarloIntegrator
from .importance import ImportanceDensity

class MultipleImportanceSampler(MonteCarloIntegrator):
    def __init__(
        self,
        density1: ImportanceDensity,
        density2: ImportanceDensity,
        weight_type: str,
    ) -> None:
        self.density1 = density1
        self.density2 = density2
        self.weight_type = weight_type

    def _normalized_pdfs(self, x: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        p1_unnorm = self.density1.unnormalized_pdf(x)
        p2_unnorm = self.density2.unnormalized_pdf(x)
        p1_norm = p1_unnorm / self.density1.norm_constant
        p2_norm = p2_unnorm / self.density2.norm_constant
        return p1_norm, p2_norm

    def _weights(self, x: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        p1_norm, p2_norm = self._normalized_pdfs(x)
        if self.weight_type == 'average':
            denom = p1_norm + p2_norm
            w1 = p1_norm / denom
            w2 = p2_norm / denom
        else:  # squared
            p1_sq = p1_norm ** 2
            p2_sq = p2_norm ** 2
            denom = p1_sq + p2_sq
            w1 = p1_sq / denom
            w2 = p2_sq / denom
        return w1, w2

    def integrate(self, sample_size: int, rng: np.random.Generator) -> float:
        half1 = sample_size // 2
        half2 = sample_size - half1

        xs1 = self.density1.sample(half1, rng)
        xs2 = self.density2.sample(half2, rng)

        w1_for_xs1, _ = self._weights(xs1)
        _, w2_for_xs2 = self._weights(xs2)

        contrib1 = np.sum(w1_for_xs1 * self.density1.f_over_normalized_pdf(xs1))
        contrib2 = np.sum(w2_for_xs2 * self.density2.f_over_normalized_pdf(xs2))

        # Балансовая эвристика: I = (1/half1)*Σ w1*f/p1 + (1/half2)*Σ w2*f/p2
        # При half1 = half2 = sample_size/2 каждая сумма домножается на 2/N
        return (2.0 * contrib1 + 2.0 * contrib2) / sample_size