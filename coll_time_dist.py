"""
Reads/replicates the same simulation and plots the distribution of collisions over time.

Outputs:
1) Line plot: collisions_per_time[t]  (pairwise collisions per time step)
2) Histogram: distribution of collisions_per_time values
3) Summary stats printed to terminal

Install:
  pip install numpy matplotlib

Run:
  python3 collision_time_distribution.py
"""

import random
from collections import deque, defaultdict
from dataclasses import dataclass
from typing import List, Tuple, Dict

import numpy as np
import matplotlib.pyplot as plt

# 
# Config (keep consistent with tensor_anim_3d_counts.py)
SEED = 7
random.seed(SEED)
np.random.seed(SEED)

GRID_N_START = 14
NUM_PAIRS = 16

T_MAX = 250
REQUEST_PROB_PER_STATION = 0.06
RETURN_TO_STATION = True
MAX_ACTIVE_CARS = 2000

# 
# Grid helpers
# 
GRID_N = None

def neighbors(node: Tuple[int, int]) -> List[Tuple[int, int]]:
    x, y = node
    out = []
    if x > 0: out.append((x - 1, y))
    if x < GRID_N - 1: out.append((x + 1, y))
    if y > 0: out.append((x, y - 1))
    if y < GRID_N - 1: out.append((x, y + 1))
    return out

def is_interior(node: Tuple[int, int]) -> bool:
    x, y = node
    return 0 < x < GRID_N - 1 and 0 < y < GRID_N - 1

# 
# Layout
# 
def capacity_for_pairs(n: int) -> int:
    xs = list(range(2, n - 2, 3))
    ys = list(range(2, n - 3, 3))
    return len(xs) * len(ys)

def auto_grid_n(start_n: int, num_pairs: int) -> int:
    n = max(start_n, 6)
    while capacity_for_pairs(n) < num_pairs:
        n += 1
    return n

def build_pairs(num_pairs: int):
    stations = []
    storages = []
    occupied = set()

    xs = list(range(2, GRID_N - 2, 3))
    ys = list(range(2, GRID_N - 3, 3))

    for y in ys:
        for x in xs:
            s = (x, y)
            g = (x, y + 1)
            if not (is_interior(s) and is_interior(g)):
                continue
            if s in occupied or g in occupied:
                continue

            ok = True
            for nb in neighbors(s) + neighbors(g) + [s, g]:
                if nb in occupied:
                    ok = False
                    break
            if not ok:
                continue

            stations.append(s)
            storages.append(g)
            occupied.add(s); occupied.add(g)

            if len(stations) >= num_pairs:
                return stations, storages

    raise ValueError(f"GRID_N={GRID_N} too small for {num_pairs} pairs")

# 
# BFS shortest path
# 
def bfs_path(start: Tuple[int, int], goal: Tuple[int, int]) -> List[Tuple[int, int]]:
    if start == goal:
        return [start]
    q = deque([start])
    prev = {start: None}
    while q:
        u = q.popleft()
        for v in neighbors(u):
            if v in prev:
                continue
            prev[v] = u
            if v == goal:
                path = [v]
                cur = u
                while cur is not None:
                    path.append(cur)
                    cur = prev[cur]
                path.reverse()
                return path
            q.append(v)
    return [start]

def build_paths(stations, storages):
    S = len(stations)
    G = len(storages)
    paths = np.empty((S, G), dtype=object)
    for si, s in enumerate(stations):
        for gi, g in enumerate(storages):
            paths[si, gi] = bfs_path(s, g)
    return paths

# 
# Simulation (only collisions_per_time needed)
# 
@dataclass
class Car:
    si: int
    gi: int
    path: List[Tuple[int, int]]
    idx: int
    phase: int  # 0 outbound, 1 return

def simulate_collisions_per_time(stations, storages, paths_obj):
    S, G = paths_obj.shape
    active: List[Car] = []
    collisions_per_time = np.zeros(T_MAX, dtype=np.int32)

    for t in range(T_MAX):
        # spawn
        for si in range(S):
            if len(active) >= MAX_ACTIVE_CARS:
                break
            if random.random() < REQUEST_PROB_PER_STATION:
                gi = random.randrange(G)
                p = paths_obj[si, gi]
                active.append(Car(si=si, gi=gi, path=p, idx=0, phase=0))

        # count positions
        counts: Dict[Tuple[int, int], int] = {}
        for c in active:
            x, y = c.path[c.idx]
            counts[(x, y)] = counts.get((x, y), 0) + 1

        # pairwise collisions at time t = sum over nodes of (k-1) for k>=2
        pairwise_this_t = 0
        for k in counts.values():
            if k >= 2:
                pairwise_this_t += (k - 1)
        collisions_per_time[t] = pairwise_this_t

        # advance
        next_active = []
        for c in active:
            if c.idx + 1 < len(c.path):
                c.idx += 1
                next_active.append(c)
            else:
                if RETURN_TO_STATION and c.phase == 0:
                    cur_node = c.path[-1]
                    back = bfs_path(cur_node, stations[c.si])
                    c.path = back
                    c.idx = 0
                    c.phase = 1
                    next_active.append(c)
        active = next_active

    return collisions_per_time

# 
# Plotting
# 
def main():
    global GRID_N
    random.seed(SEED)
    np.random.seed(SEED)

    GRID_N = auto_grid_n(GRID_N_START, NUM_PAIRS)
    stations, storages = build_pairs(NUM_PAIRS)
    paths_obj = build_paths(stations, storages)

    collisions_per_time = simulate_collisions_per_time(stations, storages, paths_obj)

    # stats
    total = int(collisions_per_time.sum())
    nonzero = int((collisions_per_time > 0).sum())
    peak = int(collisions_per_time.max())
    t_peak = int(collisions_per_time.argmax())

    print("Collision distribution over time (pairwise collisions per time step):")
    print(f"  T_MAX={T_MAX}")
    print(f"  total pairwise collisions = {total}")
    print(f"  timesteps with collisions = {nonzero} ({nonzero/T_MAX:.1%})")
    print(f"  peak collisions in a step = {peak} at t={t_peak}")
    print(f"  mean collisions/step      = {collisions_per_time.mean():.3f}")
    print(f"  std collisions/step       = {collisions_per_time.std():.3f}")

    # 1) time series
    plt.figure()
    plt.plot(np.arange(T_MAX), collisions_per_time)
    plt.xlabel("time step t")
    plt.ylabel("pairwise collisions at t (sum of (k-1))")
    plt.title("Collisions over time")
    plt.grid(True, alpha=0.3)

    # 2) histogram
    plt.figure()
    bins = min(50, max(10, int(np.sqrt(T_MAX))))
    plt.hist(collisions_per_time, bins=bins)
    plt.xlabel("pairwise collisions per time step")
    plt.ylabel("frequency")
    plt.title("Distribution of collisions per time step")
    plt.grid(True, alpha=0.3)

    plt.show()

if __name__ == "__main__":
    main()
