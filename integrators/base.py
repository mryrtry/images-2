"""Абстрактный базовый класс для всех методов Монте-Карло."""

from abc import ABC, abstractmethod
import numpy as np

class MonteCarloIntegrator(ABC):
    @abstractmethod
    def integrate(self, sample_size: int, rng: np.random.Generator) -> float:
        ...