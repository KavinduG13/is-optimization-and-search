# student_sa.py
from __future__ import annotations

from typing import Callable, List, Optional, Set, Tuple
import collections
import math
import random

"""
===========================================================
Simulated Annealing — Overall Pseudocode (Path Improvement)
===========================================================
Goal: improve a feasible start-to-goal path on a grid by local mutations.
"""

# ----------------------------
# Types
# ----------------------------
Coord = Tuple[int, int]

# ----------------------------
# Small Utilities
# ----------------------------
def _bfs_path(start: Coord, goal: Coord, neighbors_fn: Callable[[Coord], List[Coord]]) -> List[Coord]:
    """Return a feasible start-to-goal path using BFS, or [] if unreachable."""
    if start == goal:
        return [start]
    queue = collections.deque([start])
    parent: dict[Coord, Optional[Coord]] = {start: None}
    while queue:
        node = queue.popleft()
        for nxt in neighbors_fn(node):
            if nxt not in parent:
                parent[nxt] = node
                if nxt == goal:
                    path: List[Coord] = [nxt]
                    while parent[path[-1]] is not None:
                        path.append(parent[path[-1]])
                    path.reverse()
                    return path
                queue.append(nxt)
    return []

def _turns_in_path(path: List[Coord]) -> int:
    if len(path) < 3:
        return 0
    def step(a: Coord, b: Coord) -> Coord:
        return (b[0] - a[0], b[1] - a[1])
    turns = 0
    for i in range(2, len(path)):
        if step(path[i - 2], path[i - 1]) != step(path[i - 1], path[i]):
            turns += 1
    return turns

def _cost_default(path: List[Coord]) -> float:
    if not path:
        return float("inf")
    return float(len(path) + 0.2 * _turns_in_path(path))

def _splice(base: List[Coord], i: int, j: int, mid: List[Coord]) -> List[Coord]:
    """Return base[:i+1] + mid[1:-1] + base[j:], preserving endpoints."""
    if not base or i < 0 or j >= len(base) or i >= j:
        return base[:]
    out = base[:i + 1]
    core = mid[:]
    if core and core[0] == base[i]:
        core = core[1:]
    if core and core[-1] == base[j]:
        core = core[:-1]
    out.extend(core)
    out.extend(base[j:])
    return out

def _random_walk_connect(
    a: Coord,
    b: Coord,
    neighbors_fn: Callable[[Coord], List[Coord]],
    rng: random.Random,
    budget: int = 24,
) -> List[Coord]:
    """Biased random walk toward b; returns a..b path or [] if unable."""
    def manhattan(u: Coord, v: Coord) -> int:
        return abs(u[0] - v[0]) + abs(u[1] - v[1])

    cur = a
    path = [cur]
    seen = {cur}
    for _ in range(budget):
        nbrs = neighbors_fn(cur)
        if not nbrs:
            break
        nbrs.sort(key=lambda x: (manhattan(x, b), rng.random()))
        chosen = None
        for cand in nbrs[:3]:
            if cand not in seen:
                chosen = cand
                break
        if chosen is None:
            chosen = rng.choice(nbrs)
        cur = chosen
        path.append(cur)
        seen.add(cur)
        if cur == b:
            return path
    return []

# ----------------------------
# Mutation Operators
# ----------------------------
def _mutate_shortcut(
    path: List[Coord],
    neighbors_fn: Callable[[Coord], List[Coord]],
    rng: random.Random,
) -> List[Coord]:
    """Try to shortcut a small segment. Returns the mutated path (or copy if no better)."""
    n = len(path)
    if n < 6:
        return path[:]
    i = rng.randrange(1, n - 3)
    j = rng.randrange(i + 2, min(i + 6, n - 1))
    a, b = path[i], path[j]
    mid = _random_walk_connect(a, b, neighbors_fn, rng, budget=18)
    if mid and len(mid) < (j - i + 1):
        return _splice(path, i, j, mid)
    return path[:]

def _mutate_detour(
    path: List[Coord],
    neighbors_fn: Callable[[Coord], List[Coord]],
    rng: random.Random,
) -> List[Coord]:
    """Try a small detour between two points to encourage exploration."""
    n = len(path)
    if n < 6:
        return path[:]
    i = rng.randrange(1, n - 3)
    j = rng.randrange(i + 2, min(i + 6, n - 1))
    a, b = path[i], path[j]
    mid = _random_walk_connect(a, b, neighbors_fn, rng, budget=30)
    if mid:
        return _splice(path, i, j, mid)
    return path[:]

# ----------------------------
# Simulated Annealing
# ----------------------------
def simulated_annealing(
    neighbors_fn: Callable[[Coord], List[Coord]],
    objective_fn: Callable[[List[Coord]], float],
    obstacles: Set[Coord],
    seed: str,
    iters: int = 1200,
    T0: float = 1.3,
    alpha: float = 0.995,
):
    """
    Return (best_path, history). History logs best-so-far cost after each iteration.

    Key student decisions:
      - Mutation policy: balance shortcuts (exploit) vs detours (explore).
      - Acceptance: Metropolis rule for uphill moves.
      - Cooling: geometric schedule with factor alpha.
      - Optional restarts when stagnating.
    """
    rng = random.Random(str(seed))

    # Build an initial path via BFS heuristics.
    common_starts = [(0, 0), (0, 1), (1, 0)]
    common_goals = [(5, 5), (5, 4), (4, 5)]
    path0: List[Coord] = []
    for s in common_starts:
        for g in common_goals:
            candidate = _bfs_path(s, g, neighbors_fn)
            if candidate:
                path0 = candidate
                break
        if path0:
            break
    if not path0:
        candidate = _bfs_path((0, 0), (5, 5), neighbors_fn)
        if candidate:
            path0 = candidate
    if not path0:
        return ([], [])

    def safe_cost(pth: List[Coord]) -> float:
        try:
            val = objective_fn(pth)
            if val is None or not math.isfinite(val):
                return _cost_default(pth)
            return float(val)
        except Exception:
            return _cost_default(pth)

    current = path0[:]
    best = path0[:]
    cur_cost = safe_cost(current)
    best_cost = cur_cost
    history: List[float] = [best_cost]
    T = float(T0)

    no_improve = 0
    for k in range(1, int(iters) + 1):
        mutate = _mutate_shortcut if rng.random() < 0.7 else _mutate_detour
        candidate = mutate(current, neighbors_fn, rng)
        cand_cost = safe_cost(candidate)
        delta = cand_cost - cur_cost

        accept = delta < 0
        if not accept and T > 0:
            prob = math.exp(-delta / T)
            if rng.random() < prob:
                accept = True

        if accept:
            current = candidate
            cur_cost = cand_cost

        if cur_cost < best_cost:
            best = current[:]
            best_cost = cur_cost
            no_improve = 0
        else:
            no_improve += 1

        history.append(best_cost)

        T = max(alpha * T, 1e-6)

        if no_improve > 250 and k < int(iters * 0.9):
            current = best[:]
            cur_cost = best_cost
            current = _mutate_detour(current, neighbors_fn, rng)
            cur_cost = safe_cost(current)
            no_improve = 0

    return best, history
