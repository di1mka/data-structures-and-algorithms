#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""ДЗ 4. Кейс hh.ru «Семантический подбор резюме и вакансий» (Вариант 7)."""

from __future__ import annotations

import argparse
import json
import math
import random
import statistics
import time
from pathlib import Path

import numpy as np

Vector = list[float]

# ---------------------------------------------------------------------------
# 0. Параметры
# ---------------------------------------------------------------------------
K = 10  # k ближайших вакансий
M_BITS = [4, 8, 12, 16]  # число гиперплоскостей (бит подписи)
REPEATS = 5  # повторов на замер


def load_embeddings(path: str) -> list[Vector]:
    """Читает CSV, автоматически пропуская заголовок и первый столбец с ID."""
    data = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            # Пропускаем пустые строки и строку заголовка
            if not line or line.startswith("id"):
                continue

            parts = line.split(",")
            # Если первый столбец — текст (например, 'v_001'), начинаем со второго
            try:
                float(parts[0])
                start_idx = 0
            except ValueError:
                start_idx = 1

            data.append([float(x) for x in parts[start_idx:]])
    return data


# ---------------------------------------------------------------------------
# 1. Точный поиск: косинусная близость и линейный скан
# ---------------------------------------------------------------------------


def cosine_similarity(u: Vector, v: Vector) -> float:
    """Косинусная близость (векторизованно через numpy). Сложность: O(d)."""
    nu = np.array(u)
    nv = np.array(v)
    return float(np.dot(nu, nv) / (np.linalg.norm(nu) * np.linalg.norm(nv)))


def exact_top_k(query: Vector, base: list[Vector], k: int) -> list[int]:
    """Линейный скан: индексы k ближайших к query векторов. Сложность: O(N * d)."""
    q_arr = np.array(query)
    base_arr = np.array(base)

    # Оптимизированный косинус для всей базы сразу
    dots = np.dot(base_arr, q_arr)
    norms_base = np.linalg.norm(base_arr, axis=1)
    norm_q = np.linalg.norm(q_arr)

    sims = dots / (norms_base * norm_q)

    # Сортировка по убыванию близости
    order = np.argsort(-sims)

    if k > len(base):
        return order.tolist()
    return order[:k].tolist()


# ---------------------------------------------------------------------------
# 2. Ускорение: LSH-подпись и BucketHashTable
# ---------------------------------------------------------------------------


def random_hyperplanes(m: int, dim: int, rng: random.Random) -> list[Vector]:
    """m случайных гиперплоскостей: нормали размерности dim."""
    return [[rng.gauss(0.0, 1.0) for _ in range(dim)] for _ in range(m)]


def lsh_signature(v: Vector, planes: list[Vector]) -> int:
    """LSH-подпись вектора: целое из m бит. Сложность: O(m * d)."""
    sig = 0
    v_arr = np.array(v)
    for i, p in enumerate(planes):
        if np.dot(v_arr, np.array(p)) >= 0:
            sig |= 1 << i
    return sig


class BucketHashTable:
    """Хеш-таблица «подпись -> список индексов векторов», метод цепочек."""

    def __init__(self, n_slots: int = 2048) -> None:
        self.n_slots = n_slots
        self._slots: list[list[tuple[int, list[int]]]] = [[] for _ in range(n_slots)]

    def _slot_index(self, signature: int) -> int:
        """Номер слота для подписи (хеш-функция). Сложность: O(1)."""
        return (signature * 2654435761) % self.n_slots

    def add(self, signature: int, index: int) -> None:
        """Добавить индекс вектора в бакет его подписи. Сложность амортиз.: O(1)."""
        slot = self._slot_index(signature)
        chain = self._slots[slot]
        for i, (sig, indices) in enumerate(chain):
            if sig == signature:
                indices.append(index)
                return
        chain.append((signature, [index]))

    def get(self, signature: int) -> list[int]:
        """Список индексов бакета подписи. Сложность амортиз.: O(1)."""
        slot = self._slot_index(signature)
        chain = self._slots[slot]
        for sig, indices in chain:
            if sig == signature:
                return indices
        return []


def lsh_top_k(
    query: Vector,
    base: list[Vector],
    k: int,
    planes: list[Vector],
    table: BucketHashTable,
) -> list[int]:
    """Приближённый поиск. Сложность запроса: O(m*d + |bucket|*d)."""
    sig = lsh_signature(query, planes)
    candidates = table.get(sig)

    if not candidates:
        return []

    # Извлекаем векторы только кандидатов
    c_base = [base[i] for i in candidates]

    # Точный поиск только по малому числу кандидатов
    top_c_indices = exact_top_k(query, c_base, k)

    # Возвращаем оригинальные индексы в базе
    return [candidates[i] for i in top_c_indices]


def recall_at_k(exact_ids: list[int], approx_ids: list[int]) -> float:
    """Доля точных top-k ответов, найденных приближённым поиском."""
    if not exact_ids:
        return 0.0
    return len(set(exact_ids) & set(approx_ids)) / len(exact_ids)


# ---------------------------------------------------------------------------
# 3. Верификация
# ---------------------------------------------------------------------------


def _reference_cosine(u: Vector, v: Vector) -> float:
    dot = math.fsum(x * y for x, y in zip(u, v))
    norm_u = math.sqrt(math.fsum(x * x for x in u))
    norm_v = math.sqrt(math.fsum(y * y for y in v))
    return dot / (norm_u * norm_v)


def _reference_top_k(query: Vector, base: list[Vector], k: int) -> list[int]:
    order = sorted(
        range(len(base)), key=lambda i: (-_reference_cosine(query, base[i]), i)
    )
    return order[:k]


def self_check() -> None:
    assert math.isclose(cosine_similarity([1.0, 0.0], [2.0, 0.0]), 1.0)
    assert math.isclose(cosine_similarity([1.0, 0.0], [0.0, 3.0]), 0.0, abs_tol=1e-12)
    assert math.isclose(cosine_similarity([1.0, 2.0], [-1.0, -2.0]), -1.0)

    assert exact_top_k([1.0, 0.0], [[5.0, 0.0]], 1) == [0]
    assert set(exact_top_k([1.0, 0.0], [[1.0, 1.0], [1.0, 0.1]], 5)) == {0, 1}

    rng = random.Random(0)
    for _ in range(200):
        base = [
            [rng.gauss(0.0, 1.0) for _ in range(5)] for _ in range(rng.randint(1, 40))
        ]
        query = [rng.gauss(0.0, 1.0) for _ in range(5)]
        k = rng.randint(1, len(base) + 2)
        assert exact_top_k(query, base, k) == _reference_top_k(query, base, k)

    planes = random_hyperplanes(6, 5, random.Random(2))
    assert len(planes) == 6 and all(len(p) == 5 for p in planes)
    vec = [0.5, -1.0, 2.0, 0.1, -0.3]
    sig = lsh_signature(vec, planes)
    assert 0 <= sig < 2**6
    assert lsh_signature([2.0 * x for x in vec], planes) == sig

    table = BucketHashTable(n_slots=8)
    reference: dict[int, list[int]] = {}
    rng = random.Random(1)
    for idx in range(300):
        signature = rng.randrange(64)
        table.add(signature, idx)
        reference.setdefault(signature, []).append(idx)
    for signature in range(64):
        assert table.get(signature) == reference.get(signature, [])

    assert recall_at_k([1, 2, 3, 4], [1, 2, 3, 4]) == 1.0
    assert recall_at_k([1, 2, 3, 4], [5, 6, 7, 8]) == 0.0
    assert recall_at_k([1, 2, 3, 4], [1, 2, 9, 9]) == 0.5
    print("self_check: OK\n")


# ---------------------------------------------------------------------------
# 4. Эксперимент: время запроса и recall@k
# ---------------------------------------------------------------------------


def bench_per_query(fn, queries: list[Vector]) -> float:
    fn(queries[0])
    times = []
    for _ in range(REPEATS):
        t0 = time.perf_counter()
        for q in queries:
            fn(q)
        times.append((time.perf_counter() - t0) / len(queries))
    return statistics.median(times)


def run_experiment(seed: int, data_dir: Path) -> None:
    rng = random.Random(seed)

    # Загрузка данных варианта
    try:
        vacancies = load_embeddings(data_dir / "embeddings_vacancies.csv")
        resumes = load_embeddings(data_dir / "embeddings_resumes.csv")
    except Exception as e:
        print(
            f"Ошибка загрузки данных: {e}. Сгенерируйте данные: scripts/generate_data.py --variant {seed-30} --only embeddings"
        )
        return

    dim = len(vacancies[0])
    print(
        f"Загружено: {len(vacancies)} вакансий, {len(resumes)} резюме. Размерность d={dim}"
    )
    print("\n--- Эксперимент: Поиск K=10 ближайших соседей ---")

    # Точный поиск
    exact_answers = [exact_top_k(q, vacancies, K) for q in resumes]
    t_exact = bench_per_query(lambda q: exact_top_k(q, vacancies, K), resumes)
    print(
        f"Линейный скан (Точный):  t = {t_exact * 1e3:8.3f} мс/запрос   recall@{K} = 1.000"
    )

    # Приближенный поиск (LSH)
    results = {"m": [], "time": [], "recall": []}
    for m in M_BITS:
        planes = random_hyperplanes(m, dim, rng)
        table = BucketHashTable(n_slots=2 ** min(14, m))

        # Построение индекса (бакетизация)
        for j, v in enumerate(vacancies):
            table.add(lsh_signature(v, planes), j)

        t_lsh = bench_per_query(
            lambda q: lsh_top_k(q, vacancies, K, planes, table), resumes
        )

        recall = statistics.fmean(
            recall_at_k(exact_answers[i], lsh_top_k(q, vacancies, K, planes, table))
            for i, q in enumerate(resumes)
        )
        print(
            f"LSH m = {m:>2}:               t = {t_lsh * 1e3:8.3f} мс/запрос   recall@{K} = {recall:.3f}"
        )

        results["m"].append(m)
        results["time"].append(t_lsh * 1e3)
        results["recall"].append(recall)

    plot_results(results, data_dir)


def plot_results(res: dict, out_dir: Path) -> None:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("\nmatplotlib не установлен — график пропущен.")
        return

    fig, ax1 = plt.subplots(figsize=(8, 5))

    color = "tab:red"
    ax1.set_xlabel("Число гиперплоскостей (m бит)")
    ax1.set_ylabel("Время запроса (мс)", color=color)
    ax1.plot(res["m"], res["time"], marker="o", color=color, label="Время запроса (t)")
    ax1.tick_params(axis="y", labelcolor=color)

    ax2 = ax1.twinx()
    color = "tab:blue"
    ax2.set_ylabel("Recall@10", color=color)
    ax2.plot(res["m"], res["recall"], marker="s", color=color, label="Полнота (recall)")
    ax2.tick_params(axis="y", labelcolor=color)
    ax2.set_ylim(-0.05, 1.05)

    fig.tight_layout()
    plt.title("Компромисс «Скорость — Полнота» (LSH)")
    out_path = out_dir / "dz04_semantic_lsh.png"
    fig.savefig(out_path, dpi=150)
    print(f"\nГрафик сохранён:\n  {out_path}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--variant", type=int, required=True, help="номер варианта")
    args = ap.parse_args()
    seed = 30 + args.variant
    random.seed(seed)

    # Определяем путь к данным варианта
    data_dir = Path(__file__).resolve().parents[2] / "data" / "generated"

    self_check()
    run_experiment(seed, data_dir)


if __name__ == "__main__":
    main()
