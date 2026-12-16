# Copied from https://github.com/volcengine/verl/blob/468adf22c43b744348051fccd7a5d830c6c3c36a/verl/utils/seqlen_balancing.py
# Copyright 2024 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import heapq


class _PartitionSet:
    __slots__ = ("sum", "items")

    def __init__(self, total=0, items=None) -> None:
        self.sum = total
        self.items = [] if items is None else items

    def __lt__(self, other: "_PartitionSet") -> bool:
        if self.sum != other.sum:
            return self.sum < other.sum
        self_len = len(self.items)
        other_len = len(other.items)
        if self_len != other_len:
            return self_len < other_len
        return self.items < other.items


class _PartitionState:
    __slots__ = ("k", "sets", "singleton_idx", "singleton_val", "_top_items")

    def __init__(self, sets=None, k: int = 0, singleton_idx: int = -1, singleton_val=0) -> None:
        self.k = k
        self.sets = sets
        self.singleton_idx = singleton_idx
        self.singleton_val = singleton_val
        self._top_items = sets[0].items if sets is not None else [(singleton_idx, singleton_val)]

    def __lt__(self, other: "_PartitionState") -> bool:
        # Heap entries compare (-spread, -top_sum, -top_len, state); Python only
        # enters __lt__ on an exact 3-way tie, matching `self.sets[0] > other.sets[0]`.
        return self._top_items > other._top_items


def _reposition_last_descending(sets: list[_PartitionSet], item: _PartitionSet) -> None:
    """Re-insert ``item`` (currently at ``sets[-1]`` after growing) into descending ``sets[:-1]``."""
    lo = 0
    hi = len(sets) - 1
    while lo < hi:
        mid = (lo + hi) >> 1
        if sets[mid] < item:
            hi = mid
        else:
            lo = mid + 1
    if lo < len(sets) - 1:
        sets[lo + 1 :] = sets[lo:-1]
        sets[lo] = item


def karmarkar_karp(seqlen_list: list[int], k_partitions: int, equal_size: bool):
    # see: https://en.wikipedia.org/wiki/Largest_differencing_method
    n = len(seqlen_list)
    sorted_seqlen_list = sorted((seqlen, i) for i, seqlen in enumerate(seqlen_list))
    states_pq = []

    if equal_size:
        assert n % k_partitions == 0, f"{n} % {k_partitions} != 0"
        for offset in range(0, n, k_partitions):
            sets = [
                _PartitionSet(seqlen, [(idx, seqlen)])
                for seqlen, idx in sorted_seqlen_list[offset : offset + k_partitions]
            ]
            sets.sort(reverse=True)
            state = _PartitionState(sets=sets, k=k_partitions)
            top = sets[0]
            spread = top.sum - sets[-1].sum
            states_pq.append((-spread, -top.sum, -len(top.items), state))
        heapq.heapify(states_pq)
    elif k_partitions >= 2 and (not sorted_seqlen_list or sorted_seqlen_list[0][0] >= 0):
        # Lazy singleton states avoid allocating n * k empty _PartitionSet objects
        # upfront; singletons materialize on demand when merged.
        for seqlen, idx in sorted_seqlen_list:
            state = _PartitionState(sets=None, k=k_partitions, singleton_idx=idx, singleton_val=seqlen)
            states_pq.append((-seqlen, -seqlen, -1, state))
        heapq.heapify(states_pq)
    else:
        for seqlen, idx in sorted_seqlen_list:
            sets = [_PartitionSet() for _ in range(k_partitions)]
            sets[0].sum = seqlen
            sets[0].items.append((idx, seqlen))
            sets.sort(reverse=True)
            state = _PartitionState(sets=sets, k=k_partitions)
            top = sets[0]
            spread = top.sum - sets[-1].sum
            heapq.heappush(states_pq, (-spread, -top.sum, -len(top.items), state))

    heappop = heapq.heappop
    heappush = heapq.heappush
    k = k_partitions

    while len(states_pq) > 1:
        _, _, _, s0 = heappop(states_pq)
        _, _, _, s1 = heappop(states_pq)

        if s0.sets is not None and s1.sets is None:
            # Merging a singleton into a full state only updates the smallest bucket.
            target = s0.sets[-1]
            target.items.append((s1.singleton_idx, s1.singleton_val))
            target.sum += s1.singleton_val
            _reposition_last_descending(s0.sets, target)
            top = s0.sets[0]
            s0._top_items = top.items
            spread = top.sum - s0.sets[-1].sum
            heappush(states_pq, (-spread, -top.sum, -len(top.items), s0))
        elif s0.sets is None and s1.sets is None:
            b0 = _PartitionSet(s0.singleton_val, [(s0.singleton_idx, s0.singleton_val)])
            b1 = _PartitionSet(s1.singleton_val, [(s1.singleton_idx, s1.singleton_val)])
            sets = [b0, b1] if not (b0 < b1) else [b1, b0]
            if k > 2:
                sets.extend(_PartitionSet() for _ in range(k - 2))
            state = _PartitionState(sets=sets, k=k)
            top = sets[0]
            spread = top.sum - sets[-1].sum
            heappush(states_pq, (-spread, -top.sum, -len(top.items), state))
        elif s0.sets is None and s1.sets is not None:
            sets = s1.sets
            target = sets[-1]
            target.items = [(s0.singleton_idx, s0.singleton_val), *target.items]
            target.sum += s0.singleton_val
            _reposition_last_descending(sets, target)
            top = sets[0]
            s1._top_items = top.items
            spread = top.sum - sets[-1].sum
            heappush(states_pq, (-spread, -top.sum, -len(top.items), s1))
        else:
            sets0 = s0.sets
            sets1 = s1.sets
            for i in range(k):
                other = sets1[k - 1 - i]
                if other.items:
                    dst = sets0[i]
                    dst.items.extend(other.items)
                    dst.sum += other.sum
            sets0.sort(reverse=True)
            top = sets0[0]
            s0._top_items = top.items
            spread = top.sum - sets0[-1].sum
            heappush(states_pq, (-spread, -top.sum, -len(top.items), s0))

    final_state = states_pq[0][3]
    if final_state.sets is None:
        partitions = [[final_state.singleton_idx]] + [[] for _ in range(k - 1)]
    else:
        partitions = [[idx for idx, _ in s.items] for s in final_state.sets]

    if equal_size:
        for partition in partitions:
            assert len(partition) * k_partitions == n, f"{len(partition)} * {k_partitions} != {n}"
    return partitions


def get_seqlen_balanced_partitions(seqlen_list: list[int], k_partitions: int, equal_size: bool):
    """get order of seq lengths to make partitions balanced, this is
        used in balacing sum of seqlength across dp ranks and microbatches
    Parameters:
        seqlen_list (List[int]):
            seq lengths of each items
        k_partitions (int):
            resulting number of partitions
        equal_size (bool):
            if True, number of items in each partitions must be equal.
            if False, only consider balancing the sum, each partition can have
            variable number of items
    Returns:
        partitions (List[List[int]]):
            return k_partitions list containing the index of items.
    """
    assert len(seqlen_list) >= k_partitions, f"number of items:[{len(seqlen_list)}] < k_partitions:[{k_partitions}]"

    def _check_and_sort_partitions(partitions):
        assert len(partitions) == k_partitions, f"{len(partitions)} != {k_partitions}"
        seen_idx = set()
        sorted_partitions = [None] * k_partitions
        for i, partition in enumerate(partitions):
            assert len(partition) > 0, f"the {i}-th partition is empty"
            for idx in partition:
                seen_idx.add(idx)
            sorted_partitions[i] = sorted(partition)
        assert seen_idx == set(range(len(seqlen_list)))
        return sorted_partitions

    partitions = karmarkar_karp(seqlen_list=seqlen_list, k_partitions=k_partitions, equal_size=equal_size)
    return _check_and_sort_partitions(partitions)


def first_fit_pack(total_lengths, max_tokens_per_bin):
    """First-fit bin packing.

    Returns ``list[list[int]]`` — each bin is a list of indices into ``total_lengths``.
    Bin sums are ``<= max_tokens_per_bin`` whenever every individual ``length`` fits;
    an oversized sample lands alone in its own bin with sum equal to its length.
    """
    n = len(total_lengths)
    if n == 0:
        return []
    bins: list[list[int]] = []
    if n <= 32:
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

    # Iterative max-segment tree over remaining bin capacities for O(n log b) first-fit.
    # Unused leaves hold -inf so even length == 0 never matches an unopened bin.
    size = 1
    while size < n:
        size <<= 1
    tree = [float("-inf")] * (2 * size)

    for idx, length in enumerate(total_lengths):
        if tree[1] >= length:
            node = 1
            while node < size:
                left = node << 1
                node = left if tree[left] >= length else left + 1
            bins[node - size].append(idx)
            tree[node] -= length
        else:
            node = size + len(bins)
            bins.append([idx])
            tree[node] = max_tokens_per_bin - length

        node >>= 1
        while node:
            left_val = tree[node << 1]
            right_val = tree[(node << 1) | 1]
            tree[node] = left_val if left_val >= right_val else right_val
            node >>= 1
    return bins


def _split_bin_by_tokens_with_sums(bin_indices: list[int], lengths) -> tuple[list[int], int, list[int], int]:
    left: list[int] = []
    right: list[int] = []
    sum_left = 0
    sum_right = 0
    for idx in sorted(bin_indices, key=lambda i: -lengths[i]):
        w = lengths[idx]
        if sum_left <= sum_right:
            left.append(idx)
            sum_left += w
        else:
            right.append(idx)
            sum_right += w
    return left, sum_left, right, sum_right


def _split_bin_by_tokens(bin_indices: list[int], lengths) -> list[list[int]]:
    """Split a bin's indices into two halves balanced by total tokens (LPT heuristic).

    Returns ``[left, right]`` where both lists together cover ``bin_indices``. Because
    each half is a strict subset of ``bin_indices``, both have token sums ``<=`` the
    original bin's sum — useful when you need to grow a bin packing without ever
    creating a bin larger than the originals.
    """
    left, _, right, _ = _split_bin_by_tokens_with_sums(bin_indices, lengths)
    return [left, right]


def expand_bins_by_splitting(bins: list[list[int]], target_count: int, lengths) -> None:
    """Grow ``bins`` in place to ``target_count`` by repeatedly splitting the largest
    multi-sample bin via :func:`_split_bin_by_tokens`. Stops early if every remaining
    bin is a singleton (no bin can be split further)."""
    if len(bins) >= target_count:
        return
    # Max-heap keyed by (-sum, -idx) matches max((sum, idx)) tie-breaking exactly.
    heap = [(-sum(lengths[i] for i in b), -idx) for idx, b in enumerate(bins) if len(b) > 1]
    heapq.heapify(heap)
    heappop = heapq.heappop
    heappush = heapq.heappush
    while len(bins) < target_count and heap:
        _, neg_idx = heappop(heap)
        idx = -neg_idx
        left, sum_left, right, sum_right = _split_bin_by_tokens_with_sums(bins[idx], lengths)
        bins[idx] = left
        new_idx = len(bins)
        bins.append(right)
        if len(left) > 1:
            heappush(heap, (-sum_left, -idx))
        if len(right) > 1:
            heappush(heap, (-sum_right, -new_idx))
