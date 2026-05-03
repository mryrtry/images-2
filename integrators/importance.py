"""Выборка по значимости: класс плотности и интегратор."""

from typing import Callable
import numpy as np
from .base import MonteCarloIntegrator

class ImportanceDensity:
    def __init__(
        self,
        name: str,
        unnormalized_pdf: Callable[[np.ndarray], np.ndarray],
        inverse_cdf: Callable[[np.ndarray], np.ndarray],
        f_over_normalized_pdf: Callable[[np.ndarray], np.ndarray],
        norm_constant: float                     # новая обязательная часть
    ) -> None:
        self.name = name
        self.unnormalized_pdf = unnormalized_pdf
        self.inverse_cdf = inverse_cdf
        self.f_over_normalized_pdf = f_over_normalized_pdf
        self.norm_constant = norm_constant

    def sample(self, size: int, rng: np.random.Generator) -> np.ndarray:
        u = rng.uniform(0, 1, size)
        return self.inverse_cdf(u)


class ImportanceSamplingIntegrator(MonteCarloIntegrator):
    def __init__(self, density: ImportanceDensity) -> None:
        self.density = density

    def integrate(self, sample_size: int, rng: np.random.Generator) -> float:
        xs = self.density.sample(sample_size, rng)
        values = self.density.f_over_normalized_pdf(xs)
        return np.mean(values)


# Фабрики трёх плотностей (с нормировочными константами)

def build_density_p1() -> ImportanceDensity:
    """p(x) ∝ x на [2,5], C = ∫₂⁵ x dx = 10.5"""
    norm = 10.5
    def unnormalized_pdf(x: np.ndarray) -> np.ndarray:
        return x
    def inverse_cdf(u: np.ndarray) -> np.ndarray:
        return np.sqrt(21.0 * u + 4.0)
    def f_over_p(x: np.ndarray) -> np.ndarray:
        return norm * x
    return ImportanceDensity("p(x)=x", unnormalized_pdf, inverse_cdf, f_over_p, norm)


def build_density_p2() -> ImportanceDensity:
    """p(x) ∝ x² на [2,5], C = ∫₂⁵ x² dx = 39"""
    norm = 39.0
    def unnormalized_pdf(x: np.ndarray) -> np.ndarray:
        return x**2
    def inverse_cdf(u: np.ndarray) -> np.ndarray:
        return np.cbrt(117.0 * u + 8.0)
    def f_over_p(x: np.ndarray) -> np.ndarray:
        return np.full_like(x, norm)      # f(x)/p(x) = x² / (x²/39) = 39
    return ImportanceDensity("p(x)=x^2", unnormalized_pdf, inverse_cdf, f_over_p, norm)


def build_density_p3() -> ImportanceDensity:
    """p(x) ∝ x³ на [2,5], C = ∫₂⁵ x³ dx = 609/4 = 152.25"""
    norm = 152.25
    def unnormalized_pdf(x: np.ndarray) -> np.ndarray:
        return x**3
    def inverse_cdf(u: np.ndarray) -> np.ndarray:
        return (609.0 * u + 16.0) ** 0.25
    def f_over_p(x: np.ndarray) -> np.ndarray:
        return norm / x                     # f(x)/p(x) = x² / (x³/norm) = norm / x
    return ImportanceDensity("p(x)=x^3", unnormalized_pdf, inverse_cdf, f_over_p, norm)