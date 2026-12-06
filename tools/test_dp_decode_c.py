import numpy as np

from dp_decode_c_wrapper import nussinov_map_single


MIN_LOOP = 3


def reference_decode(scores, mask):
    length = scores.shape[0]
    table = np.zeros((length, length), dtype=np.float64)
    decision = np.zeros((length, length), dtype=np.int8)
    partner = np.full((length, length), -1, dtype=np.int64)
    for span in range(1, length):
        if span <= MIN_LOOP:
            continue
        for i in range(length - span):
            j = i + span
            best = table[i, j - 1]
            choice = 0
            value = table[i + 1, j]
            if value > best:
                best, choice = value, 1
            if mask[i, j]:
                value = table[i + 1, j - 1] + scores[i, j]
                if value > best:
                    best, choice = value, 2
            for k in range(i + 1, j - MIN_LOOP):
                if not mask[k, j]:
                    continue
                left = table[i, k - 1] if k - 1 >= i else 0.0
                right = table[k + 1, j - 1] if k + 1 <= j - 1 else 0.0
                value = left + right + scores[k, j]
                if value > best:
                    best, choice, partner[i, j] = value, 3, k
            table[i, j] = best
            decision[i, j] = choice

    def trace(i, j):
        if i > j:
            return []
        if decision[i, j] == 0:
            return trace(i, j - 1)
        if decision[i, j] == 1:
            return trace(i + 1, j)
        if decision[i, j] == 2:
            return [(i, j)] + trace(i + 1, j - 1)
        k = int(partner[i, j])
        return trace(i, k - 1) + [(k, j)] + trace(k + 1, j - 1)

    return sorted(trace(0, length - 1))


def test_c_decoder_matches_reference_on_random_small_cases():
    rng = np.random.default_rng(20261206)
    for length in (8, 10, 12):
        for _ in range(10):
            scores = rng.integers(-5, 6, size=(length, length)).astype(np.float64)
            mask = rng.random((length, length)) > 0.35
            for i in range(length):
                for j in range(length):
                    if j - i <= MIN_LOOP:
                        mask[i, j] = False
                    if not mask[i, j]:
                        scores[i, j] = -np.inf
            expected = reference_decode(scores, mask)
            actual = sorted(map(tuple, nussinov_map_single(scores, mask)))
            assert actual == expected
