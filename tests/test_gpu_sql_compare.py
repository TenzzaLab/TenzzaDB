# SPDX-License-Identifier: Apache-2.0
"""Tolerance matching and SQL ORDER BY peer semantics, with independent oracles."""
from decimal import Decimal
from itertools import permutations
import json
import math
import random

import pytest

from verification.differential.compare import compare, compare_rows, digest, encode


def _point(*coords):
    return [encode(x * 1e-9) for x in coords]


@pytest.mark.parametrize("first", [(0, 0), (0.1, 0.2)])
def test_exact_and_greedy_matches_must_be_reversible(first):
    # A can take either candidate. B needs R. Even when A == R, the
    # only complete assignment is A -> S, B -> R. Sorting alone also fails.
    a, b = _point(0, 0), _point(0.5, 0.8)
    r, s = _point(*first), _point(0.9, -0.8)
    for left in permutations((a, b)):
        for right in permutations((r, s)):
            assert not compare_rows(left, right, False)
            assert not compare_rows(right, left, False)
    assert not compare_rows([a, b] * 500, [r, s] * 500, False)
    # Every row has a candidate, but too many copies of B need the same R.
    assert compare_rows([a, a, b, b], [r, s, s, s], False)
    assert compare_rows([r, s, s, s], [a, a, b, b], False)


def test_matching_handles_long_reassignments_without_recursion():
    common = [_point(0, i * 0.9) for i in range(1200)]
    low = _point(0.3, -0.9)
    high = _point(0.3, len(common) * 0.9)
    assert not compare_rows(common + [low], common + [high], False)
    assert compare_rows(common + [low], common + [_point(0.3, 2000)], False)


def test_small_bags_against_permutation_oracle():
    rng = random.Random(1957)
    for base, scale in ((0, 1e-9), (-1e12, 1e6), (1e3, 1e-3)):
        for _ in range(70):
            n = rng.randint(1, 5)
            def draw():
                return [(base + rng.randint(-3, 3) * 0.6 * scale,
                         base + rng.randint(-3, 3) * 0.6 * scale) for _ in range(n)]

            left, right = draw(), draw()
            exists = any(all(math.isclose(x, y, rel_tol=1e-6, abs_tol=1e-9)
                             for a, b in zip(left, order) for x, y in zip(a, b))
                         for order in permutations(right))
            a = [[encode(v) for v in row] for row in left]
            b = [[encode(v) for v in row] for row in right]
            assert (not compare_rows(a, b, False)) == exists, (left, right)


def test_tolerance_preserves_exact_types_structure_and_specials():
    a = [encode({"f": [1.0, None], "k": "x"}), encode(Decimal("1.001"))]
    b = [encode({"f": [1.0000007, None], "k": "x"}), encode(Decimal("1.001"))]
    literal = [encode(["f", "ordinary string"]), encode(("f", "0x123"))]
    inf, nan = float("inf"), float("nan")
    for ordered in (True, False):
        assert not compare_rows([a, literal], [b, literal], ordered)
        assert not compare_rows([[encode(nan), encode(-0.0)]], [[encode(nan), encode(0.0)]], ordered)
        assert not compare_rows([[encode(inf)]], [[encode(inf)]], ordered)
        for x, y in [(inf, -inf), (nan, None), (nan, inf), (True, 1), (2**100, 2**100+1),
                     (Decimal("1.0"), Decimal("1.1")), ([True], [1]), ([1], (1,)),
                     ({"a": 1.0}, {"b": 1.0}), ([1.0, None], [None, 1.0])]:
            assert compare_rows([[encode(x)]], [[encode(y)]], ordered)
    # Independently sorting the two float columns would accept these rows.
    assert compare_rows([_point(0, 0), _point(3, 3)], [_point(0, 3), _point(3, 0)], False)


@pytest.mark.parametrize("columns", [(1, 2), [1, 2]])
def test_ordered_peer_groups_preserve_group_sequence_and_duplicate_counts(columns):
    a, b, c, d = ["a", 7, None], ["b", 7, None], ["c", 7, 2], ["d", 9, None]
    expected = [a, b, b, c, d]
    actual = [b, b, a, c, d]
    assert not compare_rows(expected, actual, columns)
    assert compare_rows(expected, actual, True)
    for wrong in ([a, a, b, c, d], [b, c, b, a, d], [c, a, b, b, d], [d, c, b, a, b]):
        assert compare_rows(expected, wrong, columns)
    assert not compare_rows(expected, list(reversed(expected)), False)
    assert not compare_rows([], [], columns)
    assert compare_rows(expected, actual[:-1], columns)


def test_same_key_floats_use_full_matching_inside_each_group():
    a, b = _point(0, 0), _point(0.5, 0.8)
    s = _point(0.9, -0.8)
    expected = [[None] + a, [None] + b, [1] + b]
    actual = [[None] + a, [None] + s, [1] + b]
    assert not compare_rows(expected, actual, [0])
    assert compare_rows(expected, [[None] + a, [None] + b, [1] + s], [0])
    # Arithmetic tolerance cannot make different ORDER BY keys into peers.
    x, y = [encode(1.0), 4], [encode(1.0000003), 4]
    assert not compare_rows([x, y], [y, x], True)
    assert compare_rows([x, y], [y, x], (0,))
    for k1, k2 in ((0.0, -0.0), (float("nan"), float("nan"))):
        left = [[encode(k1), "a"], [encode(k2), "b"]]
        assert not compare_rows(left, left[::-1], (0,))


def test_digest_canonicalizes_only_permitted_permutations():
    a = {"types": ["INTEGER", "VARCHAR"], "rows": [[1, "z"], [1, "a"], [2, "b"]]}
    b = dict(a, rows=[[1, "a"], [1, "z"], [2, "b"]])
    c = dict(a, rows=[[2, "b"], [1, "a"], [1, "z"]])
    as_json = json.loads(json.dumps((0,)))
    assert not compare(a, b, (0,))
    assert compare(a, c, as_json)
    assert digest(a, (0,)) == digest(b, as_json) != digest(c, (0,))
    assert digest(a, True) != digest(b, True)
    assert digest(a, False) == digest(c, False)
    assert compare(a, dict(a, types=["BIGINT", "VARCHAR"]), (0,))
    failure = {"error": "OutOfRangeException"}
    assert not compare(failure, failure, (0,))
    assert compare(a, failure, (0,))


def test_invalid_ordering_indices_are_rejected():
    empty = {"types": ["INTEGER"], "rows": []}
    for columns in ((-1,), ("0",), (True,), [1], 0, "all"):
        with pytest.raises(ValueError):
            compare(empty, empty, columns)
        with pytest.raises(ValueError):
            digest(empty, columns)
    assert compare_rows([[0, 1]], [[0]], [1])
