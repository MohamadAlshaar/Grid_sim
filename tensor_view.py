import random
from collections import deque, defaultdict
from dataclasses import dataclass
from typing import List, Tuple, Dict

import numpy as np
import plotly.graph_objects as go

# Config
SEED = 7
random.seed(SEED)
np.random.seed(SEED)

GRID_N_START = 14
NUM_PAIRS = 16

T_MAX = 250
REQUEST_PROB_PER_STATION = 0.06

RETURN_TO_STATION = True
MAX_ACTIVE_CARS = 2000

FRAME_MS = 60
PLOT_SUBSAMPLE = 1.0  # 1.0 plots all occ==1 nodes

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
# Layout: paired stations/storages with one-line gap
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
    ys = list(range(2, GRID_N - 3, 3))  # storage at y+1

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
# Simulation
# 
@dataclass
class Car:
    si: int
    gi: int
    path: List[Tuple[int, int]]
    idx: int
    phase: int  # 0 outbound, 1 return

def simulate_frames(stations, storages, paths_obj):
    """
    Returns:
      car_points[t]       = list of (x,y) for occ==1 nodes (optionally subsampled)
      collision_points[t] = list of (x,y,k) for nodes with occ>=2, k=multiplicity

      collision_event_count    = number of (node,time) with k>=2
      collision_pairwise_count = sum over collisions of (k-1)
      collisions_per_node      = dict[(x,y)] -> sum over time of (k-1)
      collisions_per_time      = list[t] -> sum over nodes of (k-1) at time t
    """
    S, G = paths_obj.shape
    active: List[Car] = []

    car_points = []
    collision_points = []

    collision_event_count = 0
    collision_pairwise_count = 0
    collisions_per_node = defaultdict(int)
    collisions_per_time = [0] * T_MAX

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

        # collisions
        cols = []
        pairwise_this_t = 0
        for (x, y), k in counts.items():
            if k >= 2:
                cols.append((x, y, k))
                collision_event_count += 1
                collision_pairwise_count += (k - 1)
                collisions_per_node[(x, y)] += (k - 1)
                pairwise_this_t += (k - 1)

        collisions_per_time[t] = pairwise_this_t
        collision_points.append(cols)

        # occ==1 nodes for car markers
        cars_xy = [(x, y) for (x, y), k in counts.items() if k == 1]
        if PLOT_SUBSAMPLE < 1.0 and len(cars_xy) > 0:
            m = max(1, int(len(cars_xy) * PLOT_SUBSAMPLE))
            idx = np.random.choice(len(cars_xy), size=m, replace=False)
            cars_xy = [cars_xy[i] for i in idx]
        car_points.append(cars_xy)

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

    return (car_points, collision_points,
            collision_event_count, collision_pairwise_count,
            collisions_per_node, collisions_per_time)

# 
# Plotly animation builder
# 
def build_plotly_animation(stations, storages, car_points, collision_points):
    station_id = {node: i for i, node in enumerate(stations)}
    storage_id = {node: i for i, node in enumerate(storages)}

    stx = [p[0] for p in stations]
    sty = [p[1] for p in stations]
    sgx = [p[0] for p in storages]
    sgy = [p[1] for p in storages]

    base_station = go.Scatter3d(
        x=stx, y=sty, z=[0]*len(stations),
        mode="markers+text",
        marker=dict(size=5, color="deepskyblue"),
        text=[str(station_id[p]) for p in stations],
        textposition="top center",
        name="Stations (z=0)",
        hovertemplate="Station %{text}<br>(x=%{x}, y=%{y})<extra></extra>",
    )
    base_storage = go.Scatter3d(
        x=sgx, y=sgy, z=[0]*len(storages),
        mode="markers+text",
        marker=dict(size=5, color="lightgreen"),
        text=[str(storage_id[p]) for p in storages],
        textposition="top center",
        name="Storages (z=0)",
        hovertemplate="Storage %{text}<br>(x=%{x}, y=%{y})<extra></extra>",
    )

    cars0 = car_points[0]
    c0x = [p[0] for p in cars0]
    c0y = [p[1] for p in cars0]
    cars_trace = go.Scatter3d(
        x=c0x, y=c0y, z=[0]*len(c0x),
        mode="markers",
        marker=dict(size=4, color="gold", opacity=0.75),
        name="Cars (occ==1 nodes)",
        hovertemplate="(x=%{x}, y=%{y}, t=%{z})<extra></extra>",
    )

    col0 = collision_points[0]
    col0x = [p[0] for p in col0]
    col0y = [p[1] for p in col0]
    col0c = [p[2] for p in col0]
    collision_trace = go.Scatter3d(
        x=col0x, y=col0y, z=[0]*len(col0x),
        mode="markers",
        marker=dict(size=[6 + 2*min(6, c) for c in col0c], color="red", opacity=0.85),
        name="Collisions (occ>=2)",
        hovertemplate="COLLISION (x=%{x}, y=%{y}, t=%{z})<extra></extra>",
    )

    frames = []
    for t in range(len(car_points)):
        cars_t = car_points[t]
        cx = [p[0] for p in cars_t]
        cy = [p[1] for p in cars_t]

        col_t = collision_points[t]
        rx = [p[0] for p in col_t]
        ry = [p[1] for p in col_t]
        rc = [p[2] for p in col_t]
        rsize = [6 + 2*min(6, c) for c in rc]

        frames.append(
            go.Frame(
                name=str(t),
                data=[
                    go.Scatter3d(x=cx, y=cy, z=[t]*len(cx), mode="markers",
                                 marker=dict(size=4, color="gold", opacity=0.75)),
                    go.Scatter3d(x=rx, y=ry, z=[t]*len(rx), mode="markers",
                                 marker=dict(size=rsize, color="red", opacity=0.85)),
                ],
                traces=[0, 1],
            )
        )

    fig = go.Figure(
        data=[cars_trace, collision_trace, base_station, base_storage],
        frames=frames,
    )

    fig.update_layout(
        title="3D animated tensor: cars + collisions (x,y,t)",
        scene=dict(
            xaxis_title="x",
            yaxis_title="y",
            zaxis_title="t",
            aspectmode="cube",
        ),
        margin=dict(l=0, r=0, t=60, b=0),
        legend=dict(itemsizing="constant"),
        updatemenus=[
            dict(
                type="buttons",
                showactive=False,
                x=0.02,
                y=0.98,
                xanchor="left",
                yanchor="top",
                buttons=[
                    dict(
                        label="Play",
                        method="animate",
                        args=[
                            None,
                            dict(
                                frame=dict(duration=FRAME_MS, redraw=True),
                                transition=dict(duration=0),
                                fromcurrent=True,
                                mode="immediate",
                            ),
                        ],
                    ),
                    dict(
                        label="Pause",
                        method="animate",
                        args=[
                            [None],
                            dict(
                                frame=dict(duration=0, redraw=False),
                                transition=dict(duration=0),
                                mode="immediate",
                            ),
                        ],
                    ),
                ],
            )
        ],
        sliders=[
            dict(
                x=0.02,
                y=0.02,
                len=0.96,
                currentvalue=dict(prefix="t="),
                steps=[
                    dict(
                        method="animate",
                        args=[[str(t)], dict(mode="immediate",
                                            frame=dict(duration=0, redraw=True),
                                            transition=dict(duration=0))],
                        label=str(t)
                    )
                    for t in range(len(car_points))
                ],
            )
        ],
    )
    return fig

# 
# Main
# 
def main():
    global GRID_N
    GRID_N = auto_grid_n(GRID_N_START, NUM_PAIRS)
    stations, storages = build_pairs(NUM_PAIRS)
    paths_obj = build_paths(stations, storages)

    (car_points, collision_points,
     collision_event_count, collision_pairwise_count,
     collisions_per_node, collisions_per_time) = simulate_frames(stations, storages, paths_obj)

    print("Collision totals over the whole simulation:")
    print(f"  node-time collision events = {collision_event_count}")
    print(f"  pairwise collision count   = {collision_pairwise_count}")
    print("Top collision nodes (by pairwise count):")
    top = sorted(collisions_per_node.items(), key=lambda kv: kv[1], reverse=True)[:10]
    for (x, y), v in top:
        print(f"  ({x},{y}) -> {v}")

    fig = build_plotly_animation(stations, storages, car_points, collision_points)
    fig.show()

if __name__ == "__main__":
    main()
