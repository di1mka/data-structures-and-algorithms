#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""ДЗ 2. Эксперимент: высота BST и деградация операций (Вариант 7)."""

from __future__ import annotations

import argparse
import random
import statistics
import time
import math
from pathlib import Path

# ---------------------------------------------------------------------------
# 1. Узел и итеративная вставка (без рекурсии)
# ---------------------------------------------------------------------------


class Node:
    """Узел BST: ключ и ссылки на левое и правое поддеревья."""

    __slots__ = ("key", "left", "right")

    def __init__(self, key: int) -> None:
        self.key = key
        self.left: Node | None = None
        self.right: Node | None = None


def insert_iter(root: Node | None, key: int) -> Node:
    """Итеративная вставка ключа в BST; возвращает корень дерева."""
    if root is None:
        return Node(key)

    current = root
    while True:
        if key == current.key:
            return root  # Дубликаты игнорируем
        elif key < current.key:
            if current.left is None:
                current.left = Node(key)
                return root
            current = current.left
        else:
            if current.right is None:
                current.right = Node(key)
                return root
            current = current.right


def build_bst(keys: list[int]) -> Node | None:
    """Строит BST последовательной итеративной вставкой ключей."""
    root: Node | None = None
    for key in keys:
        root = insert_iter(root, key)
    return root


# ---------------------------------------------------------------------------
# 2. Измеряемые величины (все строго итеративно)
# ---------------------------------------------------------------------------


def tree_height(root: Node | None) -> int:
    """Высота дерева: число рёбер на самом длинном пути от корня до листа."""
    if root is None:
        return -1

    # Итеративный обход в ширину (BFS) с использованием списка как очереди
    queue = [(root, 0)]
    max_h = 0
    while queue:
        node, depth = queue.pop(0)
        max_h = depth
        if node.left:
            queue.append((node.left, depth + 1))
        if node.right:
            queue.append((node.right, depth + 1))
    return max_h


def sum_depths(root: Node | None) -> int:
    """Сумма глубин всех узлов (глубина корня — 0). Итеративно BFS."""
    if root is None:
        return 0

    queue = [(root, 0)]
    total = 0
    while queue:
        node, depth = queue.pop(0)
        total += depth
        if node.left:
            queue.append((node.left, depth + 1))
        if node.right:
            queue.append((node.right, depth + 1))
    return total


def count_nodes(root: Node | None) -> int:
    """Число узлов дерева. Итеративно."""
    if root is None:
        return 0

    queue = [root]
    count = 0
    while queue:
        node = queue.pop(0)
        count += 1
        if node.left:
            queue.append(node.left)
        if node.right:
            queue.append(node.right)
    return count


def avg_depth(root: Node | None) -> float:
    """Средняя глубина узла (0.0 для пустого)."""
    if root is None:
        return 0.0
    return sum_depths(root) / count_nodes(root)


def inorder_keys(root: Node | None) -> list[int]:
    """Ключи in-order-обхода (итеративно, с явным стеком) — для верификации."""
    result = []
    stack = []
    current = root
    while current or stack:
        while current:
            stack.append(current)
            current = current.left
        current = stack.pop()
        result.append(current.key)
        current = current.right
    return result


# ---------------------------------------------------------------------------
# 3. Верификация (шаги 1–3 методики)
# ---------------------------------------------------------------------------


def self_check() -> None:
    """Граничные деревья, аналитические значения, сверка с эталоном sorted()."""
    assert tree_height(None) == -1
    assert avg_depth(None) == 0.0
    single = build_bst([42])
    assert tree_height(single) == 0
    assert count_nodes(single) == 1

    small = build_bst([2, 1, 3])
    assert tree_height(small) == 1
    assert sum_depths(small) == 2

    n = 100
    degenerate = build_bst(list(range(1, n + 1)))
    assert tree_height(degenerate) == n - 1
    assert avg_depth(degenerate) == (n - 1) / 2

    rng = random.Random(0)
    for _ in range(200):
        keys = rng.sample(range(-1000, 1000), rng.randint(1, 60))
        root = build_bst(keys)
        assert inorder_keys(root) == sorted(keys)
        assert count_nodes(root) == len(keys)
    print("self_check: OK")


# ---------------------------------------------------------------------------
# 4. Эксперимент, бенчмарк и графики
# ---------------------------------------------------------------------------

SIZES = [100, 300, 1_000, 3_000, 10_000]
REPEATS = 5


def random_keys(n: int, rng: random.Random) -> list[int]:
    return rng.sample(range(10 * n), n)


def ordered_keys(n: int) -> list[int]:
    return list(range(1, n + 1))


def bench_search(root: Node | None, queries: list[int]) -> float:
    def run() -> None:
        for q in queries:
            node = root
            while node is not None and node.key != q:
                node = node.left if q < node.key else node.right

    run()  # прогрев
    times = []
    for _ in range(REPEATS):
        t0 = time.perf_counter()
        run()
        times.append(time.perf_counter() - t0)
    return statistics.median(times)


def run_experiment(seed: int, out_dir: Path) -> None:
    rng = random.Random(seed)

    results = {
        "n": SIZES,
        "h_rand": [],
        "d_rand": [],
        "t_rand": [],
        "h_ord": [],
        "d_ord": [],
        "t_ord": [],
    }

    print("\n--- Замеры: Высота, Глубина и Время поиска (t на все n запросов, сек) ---")
    header = (
        f"{'n':>7} | {'h_случ':>7} {'d_случ':>7} {'t_случ':>9} | "
        f"{'h_упор':>7} {'d_упор':>7} {'t_упор':>9} | {'log2(n)':>7}"
    )
    print(header)
    print("-" * len(header))

    for n in SIZES:
        keys_rand = random_keys(n, rng)
        keys_ord = ordered_keys(n)

        root_rand = build_bst(keys_rand)
        root_ord = build_bst(keys_ord)

        # Перемешиваем запросы, чтобы время поиска было честным
        queries_rand = keys_rand.copy()
        rng.shuffle(queries_rand)
        queries_ord = keys_ord.copy()
        rng.shuffle(queries_ord)

        h_r = tree_height(root_rand)
        d_r = avg_depth(root_rand)
        t_r = bench_search(root_rand, queries_rand)

        h_o = tree_height(root_ord)
        d_o = avg_depth(root_ord)
        t_o = bench_search(root_ord, queries_ord)

        results["h_rand"].append(h_r)
        results["d_rand"].append(d_r)
        results["t_rand"].append(t_r)
        results["h_ord"].append(h_o)
        results["d_ord"].append(d_o)
        results["t_ord"].append(t_o)

        print(
            f"{n:>7} | {h_r:>7} {d_r:>7.1f} {t_r:>9.5f} | "
            f"{h_o:>7} {d_o:>7.1f} {t_o:>9.5f} | {math.log2(n):>7.1f}"
        )

    plot_results(results, out_dir)


def plot_results(res: dict, out_dir: Path) -> None:
    """Построение графиков h(n) и d(n) на фоне log2(n) и n."""
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("\nmatplotlib не установлен — графики пропущены.")
        return

    n_vals = res["n"]
    log2_n = [math.log2(n) for n in n_vals]
    linear_n = n_vals

    fig, axes = plt.subplots(1, 2, figsize=(16, 6))

    # График 1: Логарифмический масштаб (чтобы рассмотреть случайное дерево)
    ax1 = axes[0]
    ax1.plot(
        n_vals, res["h_rand"], marker="o", color="blue", label="Высота h(n) (случайный)"
    )
    ax1.plot(
        n_vals,
        res["d_rand"],
        marker="s",
        color="cyan",
        label="Глубина d(n) (случайный)",
    )
    ax1.plot(n_vals, log2_n, linestyle="--", color="black", label="log2(n)")
    ax1.set_xscale("log", base=10)
    ax1.set_yscale("log", base=10)
    ax1.set_title("Случайный поток (Лог. масштаб)")
    ax1.set_xlabel("Число ключей n (log-scale)")
    ax1.set_ylabel("Высота / Глубина (log-scale)")
    ax1.grid(True, which="both", linestyle="--")
    ax1.legend()

    # График 2: Линейный масштаб (вырождение упорядоченного дерева)
    ax2 = axes[1]
    ax2.plot(
        n_vals,
        res["h_ord"],
        marker="o",
        color="red",
        label="Высота h(n) (упорядоченный)",
    )
    ax2.plot(
        n_vals,
        res["d_ord"],
        marker="s",
        color="orange",
        label="Глубина d(n) (упорядоченный)",
    )
    ax2.plot(
        n_vals, linear_n, linestyle="--", color="black", label="O(n) - линейная функция"
    )
    ax2.set_title("Упорядоченный поток (Линейный масштаб)")
    ax2.set_xlabel("Число ключей n")
    ax2.set_ylabel("Высота / Глубина")
    ax2.grid(True, linestyle="--")
    ax2.legend()

    fig.tight_layout()
    out_path = out_dir / "dz02_bst.png"
    fig.savefig(out_path, dpi=150)
    print(f"\nГрафик сохранён:\n  {out_path}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--variant", type=int, required=True, help="номер варианта")
    ap.add_argument(
        "--out",
        type=Path,
        default=Path(__file__).resolve().parent,
        help="каталог для сохранения графика",
    )
    args = ap.parse_args()

    seed = 30 + args.variant
    print(f"Запуск эксперимента: вариант {args.variant}, seed={seed}")
    random.seed(seed)
    self_check()
    run_experiment(seed, args.out)


if __name__ == "__main__":
    main()
