"""Функции для запуска методов и сбора результатов."""

from typing import List, Tuple
import numpy as np
from config import SEED, SAMPLE_SIZES, TRUE_INTEGRAL
from integrators.base import MonteCarloIntegrator
from results import IntegrationResult

def run_method(
    method: MonteCarloIntegrator,
    method_label: str,
    samples_sizes: Tuple[int, ...] = SAMPLE_SIZES,
) -> List[IntegrationResult]:
    results = []
    for n in samples_sizes:
        rng = np.random.default_rng(SEED)
        estimate = method.integrate(n, rng)
        results.append(IntegrationResult(method_label, n, estimate, TRUE_INTEGRAL))
    return results