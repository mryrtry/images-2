"""Структура для хранения результата интегрирования и функция вывода."""

from dataclasses import dataclass
from typing import List
import numpy as np

@dataclass(frozen=True)
class IntegrationResult:
    method_name: str
    sample_size: int
    estimate: float
    true_value: float

    @property
    def absolute_error(self) -> float:
        return abs(self.estimate - self.true_value)

    @property
    def estimated_error(self) -> float:
        return self.true_value / np.sqrt(self.sample_size)


def print_results_table(results: List[IntegrationResult]) -> None:
    header = f"{'N':<8} {'Estimate':<14} {'Abs Error':<14} {'Est Error ΔI':<14}"
    print(header)
    print("-" * len(header))
    for r in results:
        print(f"{r.sample_size:<8} {r.estimate:<14.6f} {r.absolute_error:<14.6f} {r.estimated_error:<14.6f}")