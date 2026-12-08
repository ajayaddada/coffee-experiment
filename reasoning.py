"""Exact sequence decoding for five action cards and a known prerequisite graph."""

from dataclasses import dataclass
from itertools import permutations

import numpy as np


ACTIONS = ("Place filter", "Grind beans", "Add grounds", "Heat water", "Pour water")
# Each edge is (prerequisite, dependent). Actions without a path between them
# can be reordered. The printed numbers are identifiers, not a required order.
EDGES = ((0, 2), (1, 2), (2, 4), (3, 4))
N_ACTIONS = len(ACTIONS)
ORDERS = np.array(list(permutations(range(N_ACTIONS))), dtype=int)
POSITIONS = np.argsort(ORDERS, axis=1)
BROKEN = np.sum([POSITIONS[:, a] > POSITIONS[:, b] for a, b in EDGES], axis=0)
LEGAL = np.flatnonzero(BROKEN == 0)
ILLEGAL = np.flatnonzero(BROKEN > 0)
ONE_VIOLATION = np.flatnonzero(BROKEN == 1)


@dataclass
class Decoding:
    visual: np.ndarray
    unrestricted: np.ndarray
    legal: np.ndarray
    illegal: np.ndarray
    margin: np.ndarray


def decode(probabilities):
    """Each input row is a 5x5 matrix: times by action probabilities."""
    p = np.asarray(probabilities, dtype=float)
    if p.ndim != 3 or p.shape[1:] != (N_ACTIONS, N_ACTIONS):
        raise ValueError("Expected (number of sequences, 5 times, 5 action classes)")
    if not np.isfinite(p).all() or np.any(p < 0) or not np.allclose(p.sum(axis=2), 1):
        raise ValueError("Each time step needs five finite probabilities summing to one")
    logp = np.log(np.maximum(p, np.finfo(float).tiny))
    # For each order, look up the time assigned to each class. Summing in
    # fixed class order also makes indistinguishable frames tie exactly.
    scores = logp[:, POSITIONS, np.arange(N_ACTIONS)].sum(axis=2)
    rows = np.arange(len(p))
    legal = LEGAL[np.argmax(scores[:, LEGAL], axis=1)]
    illegal = ILLEGAL[np.argmax(scores[:, ILLEGAL], axis=1)]
    margin = scores[rows, illegal] - scores[rows, legal]
    return Decoding(
        visual=p.argmax(axis=2),
        unrestricted=ORDERS[scores.argmax(axis=1)],
        legal=ORDERS[legal],
        illegal=ORDERS[illegal],
        margin=margin,
    )


def threshold_from_valid(scores, target_false_alarm):
    """Largest allowed alert count is floor(n * budget). Ties stay unflagged."""
    values = np.sort(np.asarray(scores, dtype=float))
    if values.ndim != 1 or len(values) == 0 or not np.isfinite(values).all():
        raise ValueError("Supply a nonempty vector of finite validation scores")
    if not 0 < target_false_alarm < 1:
        raise ValueError("The false-alarm budget must be between zero and one")
    allowed = int(np.floor(len(values) * target_false_alarm))
    return float(values[len(values) - allowed - 1])


def broken_edges(order):
    positions = {step: t for t, step in enumerate(order)}
    return [(a, b) for a, b in EDGES if positions[a] > positions[b]]
