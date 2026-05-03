"""Точка входа: вычисление интеграла всеми методами и вывод таблиц."""

from config import RUSSIAN_ROULETTE_RATES
from integrators.plain import PlainMonteCarlo
from integrators.stratified import StratifiedSampler
from integrators.importance import (
    ImportanceSamplingIntegrator,
    build_density_p1,
    build_density_p2,
    build_density_p3,
)
from integrators.mis import MultipleImportanceSampler
from integrators.russian_roulette import RussianRouletteIntegrator
from runner import run_method
from results import print_results_table

def main() -> None:
    print("Истинное значение интеграла = 39\n")

    # 1. Простой Монте-Карло
    plain_results = run_method(PlainMonteCarlo(), "Простой МК")
    print("=== Простой метод Монте-Карло ===")
    print_results_table(plain_results)

    # 2. Стратификация
    for step, label in [(1.0, "шаг=1"), (0.5, "шаг=0.5")]:
        strat_results = run_method(StratifiedSampler(step=step), f"Стратификация ({label})")
        print(f"\n=== Стратификация ({label}) ===")
        print_results_table(strat_results)

    # 3. Выборка по значимости
    for builder, label in [
        (build_density_p1, "p(x)=x"),
        (build_density_p2, "p(x)=x^2"),
        (build_density_p3, "p(x)=x^3"),
    ]:
        density = builder()
        is_results = run_method(ImportanceSamplingIntegrator(density), f"Выборка по значимости {label}")
        print(f"\n=== {label} ===")
        print_results_table(is_results)

    # 4. Многократная выборка по значимости
    density_x = build_density_p1()
    density_x3 = build_density_p3()
    for wtype, wlabel in [("average", "средние веса"), ("squared", "среднеквадратичные веса")]:
        mis = MultipleImportanceSampler(density_x, density_x3, wtype)
        mis_results = run_method(mis, f"МВЗ p(x)=x и p(x)=x^3 ({wlabel})")
        print(f"\n=== Многократная выборка по значимости [{wlabel}] ===")
        print_results_table(mis_results)

    # 5. Русская рулетка
    for rate in RUSSIAN_ROULETTE_RATES:
        rr = RussianRouletteIntegrator(rate)
        rr_results = run_method(rr, f"Русская рулетка R={rate}")
        print(f"\n=== Русская рулетка (R={rate}) ===")
        print_results_table(rr_results)

if __name__ == "__main__":
    main()