"""Unit tests for slime.utils.seqlen_balancing."""

from __future__ import annotations

import copy
import heapq
import random

import pytest

from slime.utils.seqlen_balancing import (
    _split_bin_by_tokens,
    expand_bins_by_splitting,
    first_fit_pack,
    get_seqlen_balanced_partitions,
    karmarkar_karp,
)


def _reference_karmarkar_karp(seqlen_list, k_partitions: int, equal_size: bool):
    class Set:
        def __init__(self) -> None:
            self.sum = 0
            self.items = []

        def add(self, idx: int, val):
            self.items.append((idx, val))
            self.sum += val

        def merge(self, other):
            for idx, val in other.items:
                self.items.append((idx, val))
                self.sum += val

        def __lt__(self, other):
            if self.sum != other.sum:
                return self.sum < other.sum
            if len(self.items) != len(other.items):
                return len(self.items) < len(other.items)
            return self.items < other.items

    class State:
        def __init__(self, items, k: int) -> None:
            self.k = k
            self.sets = [Set() for _ in range(k)]
            for i, (idx, seqlen) in enumerate(items):
                self.sets[i].add(idx=idx, val=seqlen)
            self.sets = sorted(self.sets, reverse=True)

        def merge(self, other):
            for i in range(self.k):
                self.sets[i].merge(other.sets[self.k - 1 - i])
            self.sets = sorted(self.sets, reverse=True)

        @property
        def spread(self):
            return self.sets[0].sum - self.sets[-1].sum

        def __lt__(self, other):
            if self.spread != other.spread:
                return self.spread > other.spread
            return self.sets[0] > other.sets[0]

    sorted_seqlen_list = sorted((seqlen, i) for i, seqlen in enumerate(seqlen_list))
    states_pq = []
    if equal_size:
        for offset in range(0, len(sorted_seqlen_list), k_partitions):
            items = [(idx, seqlen) for seqlen, idx in sorted_seqlen_list[offset : offset + k_partitions]]
            heapq.heappush(states_pq, State(items=items, k=k_partitions))
    else:
        for seqlen, idx in sorted_seqlen_list:
            heapq.heappush(states_pq, State(items=[(idx, seqlen)], k=k_partitions))
    while len(states_pq) > 1:
        s0 = heapq.heappop(states_pq)
        s1 = heapq.heappop(states_pq)
        s0.merge(s1)
        heapq.heappush(states_pq, s0)
    return [[idx for idx, _ in s.items] for s in states_pq[0].sets]


def _reference_first_fit_pack(total_lengths, max_tokens_per_bin):
    bins: list[list[int]] = []
    bin_sums: list[int] = []
    for idx, length in enumerate(total_lengths):
        for j in range(len(bins)):
            if bin_sums[j] + length <= max_tokens_per_bin:
                bins[j].append(idx)
                bin_sums[j] += length
                break
        else:
            bins.append([idx])
            bin_sums.append(length)
    return bins


def _reference_expand_bins(bins: list[list[int]], target_count: int, lengths) -> None:
    while len(bins) < target_count:
        candidates = [(sum(lengths[i] for i in b), idx) for idx, b in enumerate(bins) if len(b) > 1]
        if not candidates:
            break
        _, idx = max(candidates)
        left, right = _split_bin_by_tokens(bins[idx], lengths)
        bins[idx] = left
        bins.append(right)


@pytest.mark.parametrize("equal_size", [False, True])
@pytest.mark.parametrize("k_partitions", [1, 2, 3, 4, 8, 16])
def test_karmarkar_karp_matches_reference(equal_size: bool, k_partitions: int) -> None:
    rng = random.Random(1000 + k_partitions * 10 + int(equal_size))
    for mode in ("random", "ties_and_zeros", "identical", "negative"):
        n = k_partitions * 5 if equal_size else max(k_partitions, k_partitions * 3 + 3)
        if mode == "random":
            lens = [rng.randint(1, 10_000) for _ in range(n)]
        elif mode == "ties_and_zeros":
            lens = [rng.choice([0, 1, 2, 3]) for _ in range(n)]
        elif mode == "identical":
            lens = [64] * n
        else:
            lens = [rng.randint(-8, 24) for _ in range(n)]
        assert karmarkar_karp(lens, k_partitions, equal_size) == _reference_karmarkar_karp(
            lens, k_partitions, equal_size
        )


def test_get_seqlen_balanced_partitions_float_workloads() -> None:
    rng = random.Random(2026)
    for k in (2, 4, 8):
        for equal_size in (False, True):
            n = k * 6
            workloads = [float(rng.randint(100, 50_000)) * 0.5 for _ in range(n)]
            got = get_seqlen_balanced_partitions(workloads, k, equal_size=equal_size)
            ref = [sorted(p) for p in _reference_karmarkar_karp(workloads, k, equal_size=equal_size)]
            assert got == ref


@pytest.mark.parametrize("n", [0, 1, 16, 32, 33, 64, 128, 257])
def test_first_fit_pack_matches_reference(n: int) -> None:
    rng = random.Random(42 + n)
    for cap in (0, 10, 100, 1000):
        for lens in (
            [rng.randint(1, 1500) for _ in range(n)],
            [rng.choice([0, 1, 5, 10, 20]) for _ in range(n)],
            [cap] * n,
        ):
            assert first_fit_pack(lens, cap) == _reference_first_fit_pack(lens, cap)


def test_expand_bins_by_splitting_matches_reference_and_tiebreaks() -> None:
    rng = random.Random(77)
    for n, cap, extra in ((20, 30, 15), (120, 200, 50), (200, 100, 200)):
        lens = [rng.choice([1, 5, 10, 10, 20, 20, 50]) for _ in range(n)]
        bins_got = first_fit_pack(lens, cap)
        bins_ref = copy.deepcopy(bins_got)
        target = len(bins_got) + extra
        expand_bins_by_splitting(bins_got, target, lens)
        _reference_expand_bins(bins_ref, target, lens)
        assert bins_got == bins_ref

    # No-op when already at or above target_count
    bins = [[0, 1], [2, 3]]
    expand_bins_by_splitting(bins, 2, [5, 5, 5, 5])
    assert bins == [[0, 1], [2, 3]]
