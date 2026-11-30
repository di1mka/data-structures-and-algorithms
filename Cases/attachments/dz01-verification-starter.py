#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""ДЗ 1. Верификация ИИ-сгенерированной сортировки (вариант 7)."""

from __future__ import annotations

import argparse
import importlib.util
import random
import statistics
import time
from collections import Counter
from pathlib import Path

# ---------------------------------------------------------------------------
# 0. Загрузка проверяемого кода
# ---------------------------------------------------------------------------

AI_CODE_PATH = Path(__file__).with_name("dz01-ai-code.py")


def load_quicksort():
    """Загружает функцию quicksort из соседнего файла dz01-ai-code.py."""
    spec = importlib.util.spec_from_file_location("dz01_ai_code", AI_CODE_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.quicksort


quicksort = load_quicksort()

# ---------------------------------------------------------------------------
# 1. Шаг 1 методики: инварианты сортировки
# ---------------------------------------------------------------------------


def is_sorted(a: list[int]) -> bool:
    """Инвариант 1: последовательность упорядочена по неубыванию."""
    return all(a[i] <= a[i + 1] for i in range(len(a) - 1))


def same_multiset(a: list[int], b: list[int]) -> bool:
    """Инвариант 2: b — перестановка a (мультимножества элементов совпадают)."""
    return Counter(a) == Counter(b)


def check_invariants(original: list[int], result: list[int]) -> list[str]:
    """Возвращает список нарушенных инвариантов (пустой список — нарушений нет)."""
    violations = []
    if not is_sorted(result):
        violations.append("Нарушен Инвариант 1: массив не отсортирован")
    if not same_multiset(original, result):
        violations.append(
            "Нарушен Инвариант 2: потеряны или добавлены элементы (мультимножества не совпадают)"
        )
    return violations


# ---------------------------------------------------------------------------
# 2. Шаг 2 методики: репрезентативные тесты
# ---------------------------------------------------------------------------


def representative_cases(rng: random.Random) -> list[tuple[str, list[int]]]:
    """Именованные тестовые входы по классам методики."""
    return [
        ("граничный (пустой)", []),
        ("граничный (один элемент)", [42]),
        ("граничный (два отсортированных)", [1, 2]),
        ("граничный (два обратно отсортированных)", [2, 1]),
        ("вырожденный (все элементы равны)", [7, 7, 7, 7, 7]),
        ("вырожденный (уже отсортированный)", list(range(100))),
        ("вырожденный (обратно отсортированный)", list(range(100, 0, -1))),
        ("случайный с дубликатами", [rng.randint(-5, 5) for _ in range(20)]),
        ("случайный с отрицательными", [rng.randint(-100, 100) for _ in range(20)]),
    ]


def run_representative_tests(rng: random.Random) -> None:
    """Прогоняет quicksort по всем классам входов и печатает нарушения инвариантов."""
    print("\n--- Шаг 2. Репрезентативные тесты ---")
    for name, data in representative_cases(rng):
        try:
            result = quicksort(data)
            violations = check_invariants(data, result)
            if violations:
                print(f"[ ПРОВАЛ ] {name:<40}: {', '.join(violations)}")
                print(f"  Вход:  {data}")
                print(f"  Выход: {result}")
            else:
                print(f"[ OK ]     {name}")
        except Exception as e:
            print(f"[ ОШИБКА ] {name:<40}: {type(e).__name__} - {e}")


# ---------------------------------------------------------------------------
# 3. Шаг 3 методики: сравнение с эталоном sorted()
# ---------------------------------------------------------------------------


def compare_with_reference(rng: random.Random, runs: int = 300) -> None:
    """Сверка quicksort с sorted() на сотнях случайных входов."""
    print(f"\n--- Шаг 3. Массовая сверка с эталоном ({runs} тестов) ---")
    discrepancies = 0
    min_counterexample = None

    for _ in range(runs):
        n = rng.randint(0, 50)
        data = [rng.randint(-10, 10) for _ in range(n)]

        try:
            result = quicksort(data)
            expected = sorted(data)
            if result != expected:
                discrepancies += 1
                if min_counterexample is None or len(data) < len(min_counterexample):
                    min_counterexample = data
        except Exception:
            discrepancies += 1
            if min_counterexample is None or len(data) < len(min_counterexample):
                min_counterexample = data

    print(f"Расхождений с эталоном: {discrepancies} из {runs}")
    if min_counterexample is not None:
        print(f"Минимальный контрпример, вызвавший ошибку: {min_counterexample}")


# ---------------------------------------------------------------------------
# 4. Шаг 4 методики: бенчмарк на трёх классах входов
# ---------------------------------------------------------------------------

SIZES = [500, 1_000, 2_000, 4_000, 8_000]
REPEATS = 5
INPUT_KINDS = ("random", "sorted", "reversed")


def make_input(rng: random.Random, n: int, kind: str) -> list[int]:
    """Вход размера n одного из трёх классов: random / sorted / reversed."""
    a = [rng.randint(-1000, 1000) for _ in range(n)]
    if kind == "sorted":
        a.sort()
    elif kind == "reversed":
        a.sort(reverse=True)
    return a


def bench(fn, data: list[int]) -> float:
    """Медиана времени выполнения fn(data) по REPEATS запускам, с прогревом."""
    try:
        fn(data)  # прогрев
    except RecursionError:
        raise
    times = []
    for _ in range(REPEATS):
        t0 = time.perf_counter()
        fn(data)
        times.append(time.perf_counter() - t0)
    return statistics.median(times)


def run_benchmarks(seed: int) -> None:
    """Замеры quicksort на трёх классах входов; аварийные завершения фиксируются."""
    rng = random.Random(seed)
    print("\n--- Шаг 4. Бенчмарк производительности (t, сек) ---")

    for kind in INPUT_KINDS:
        print(f"\nкласс входа: {kind}")
        for n in SIZES:
            data = make_input(rng, n, kind)
            try:
                t = bench(quicksort, data)
                print(f"  n={n:>6}  t={t:.6f} c")
            except RecursionError:
                print(f"  n={n:>6}  RecursionError (превышен предел глубины рекурсии)")


# ---------------------------------------------------------------------------
# 5. Самопроверка каркаса (граничные случаи + сверка с эталоном stdlib)
# ---------------------------------------------------------------------------


def self_check() -> None:
    """Проверяет вспомогательные функции до основной верификации."""
    assert is_sorted([]) and is_sorted([7]) and is_sorted([1, 2, 2, 3])
    assert not is_sorted([3, 1, 2])
    assert same_multiset([], []) and same_multiset([2, 1, 2], [1, 2, 2])
    assert not same_multiset([1, 1, 2], [1, 2, 2])
    rng = random.Random(0)
    for _ in range(100):
        a = [rng.randint(-20, 20) for _ in range(rng.randint(0, 30))]
        assert is_sorted(sorted(a))
        assert same_multiset(a, sorted(a))
    print("self_check: OK")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--variant", type=int, required=True, help="номер варианта")
    args = ap.parse_args()
    seed = 30 + args.variant
    random.seed(seed)
    print(f"Запуск верификации: вариант {args.variant}, seed={seed}")

    self_check()
    rng = random.Random(seed)

    run_representative_tests(rng)  # шаги 1–2
    compare_with_reference(rng, runs=300)  # шаг 3
    run_benchmarks(seed)  # шаг 4


if __name__ == "__main__":
    main()
