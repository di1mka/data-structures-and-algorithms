#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Fast sorting utilities (FIXED VERSION)."""

from __future__ import annotations


def quicksort(data: list[int]) -> list[int]:
    """Sort a list of integers using the quicksort algorithm.

    Fixed version: handles duplicates correctly and uses a middle
    pivot to avoid O(n^2) degradation on sorted distributions.
    """
    if len(data) <= 1:
        return list(data)

    # ИСПРАВЛЕНИЕ 2: Опорный элемент из середины, чтобы не падать на отсортированном
    pivot = data[len(data) // 2]

    smaller = [x for x in data if x < pivot]
    # ИСПРАВЛЕНИЕ 1: Собираем ВСЕ элементы, равные опорному
    equal = [x for x in data if x == pivot]
    larger = [x for x in data if x > pivot]

    return quicksort(smaller) + equal + quicksort(larger)
