# student_astar.py
# ============================================================
# TASK
#   Implement A* search that returns (path, cost).
#
# SIGNATURE (do not change):
#   astar(start, goal, neighbors_fn, heuristic_fn, trace) -> (List[Coord], float)
#
# PARAMETERS
#   start, goal:           grid coordinates
#   neighbors_fn(u):       returns valid 4-neighbors of u
#   heuristic_fn(u, goal): returns a non-negative estimate to goal
#   trace:                 MUST call trace.expand(u) whenever you pop u
#                         from the PRIORITY QUEUE to expand it.
#
# EDGE COSTS
#   Assume unit step cost (=1) unless your runner specifies otherwise.
#   (If your runner supplies a graph.cost(u,v), adapt here if needed.)
#
# RETURN
#   (path, cost) where path is the list of coordinates from start to goal,
#   and cost is the sum of step costs along that path (float).
#   If no path exists, return ([], 0.0).
#
# IMPLEMENTATION HINT
# - Use min-heap over f = g + h.
# - Keep g[u] (cost from start), parent map, and a closed set.
# - On goal, reconstruct path and also compute cost (sum of steps).
# ============================================================

from typing import List, Tuple, Callable, Dict, Optional, Set
import heapq

Coord = Tuple[int, int]

def astar(start: Coord,
          goal: Coord,
          neighbors_fn: Callable[[Coord], List[Coord]],
          heuristic_fn: Callable[[Coord, Coord], float],
          trace) -> Tuple[List[Coord], float]:
    """
    REQUIRED: call trace.expand(u) when you pop u from the PQ to expand.
    """
    if start == goal:
        return [start], 0.0

    open_heap: List[Tuple[float, Coord]] = []
    heapq.heappush(open_heap, (float(heuristic_fn(start, goal)), start))

    parent: Dict[Coord, Optional[Coord]] = {start: None}
    g_cost: Dict[Coord, float] = {start: 0.0}
    closed: Set[Coord] = set()

    while open_heap:
        _, current = heapq.heappop(open_heap)
        if current in closed:
            continue

        trace.expand(current)

        if current == goal:
            path: List[Coord] = []
            node: Optional[Coord] = current
            while node is not None:
                path.append(node)
                node = parent[node]
            path.reverse()
            return path, g_cost[current]

        closed.add(current)

        for neighbor in neighbors_fn(current):
            tentative = g_cost[current] + 1.0  # unit step cost
            if tentative < g_cost.get(neighbor, float("inf")):
                parent[neighbor] = current
                g_cost[neighbor] = tentative
                f_score = tentative + float(heuristic_fn(neighbor, goal))
                heapq.heappush(open_heap, (f_score, neighbor))

    return [], 0.0

# --- (ONLY IF YOUR RUNNER PASSES A Graph INSTEAD OF neighbors_fn) ---
# def astar_graph(graph, start, goal, heuristic_fn, trace):
#     return astar(start, goal, graph.neighbors, heuristic_fn, trace)
