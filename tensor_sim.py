# tensor_sim.py
import random
from collections import deque, defaultdict
from dataclasses import dataclass
import numpy as np

# 
# Config (match your sim.py logic)
# 
SEED = 7
random.seed(SEED)
np.random.seed(SEED)

GRID_N_START = 14
NUM_PAIRS = 16

# Request model
T_MAX = 250                     # number of discrete time steps to simulate
REQUEST_PROB_PER_STATION = 0.04 # per time step per station (Bernoulli)

# Motion model (discrete)
# Each time step, a car advances by 1 node along its precomputed shortest path.
# No collision avoidance is applied here; we want to *measure* collisions.
DESPAWN_ON_ARRIVAL = True       # if True: car disappears when reaching storage
RETURN_TO_STATION = False       # if True: after reaching storage, it returns on shortest path

# 
# Grid helpers
# 
GRID_N = None

def neighbors(node):
    x, y = node
    out = []
    if x > 0: out.append((x - 1, y))
    if x < GRID_N - 1: out.append((x + 1, y))
    if y > 0: out.append((x, y - 1))
    if y < GRID_N - 1: out.append((x, y + 1))
    return out

def is_interior(node):
    x, y = node
    return 0 < x < GRID_N - 1 and 0 < y < GRID_N - 1

# 
# Layout: (station at (x,y), storage at (x,y+1)) with a one-line gap
# 
def capacity_for_pairs(n):
    xs = list(range(2, n - 2, 3))
    ys = list(range(2, n - 3, 3))
    return len(xs) * len(ys)

def auto_grid_n(start_n, num_pairs):
    n = max(start_n, 6)
    while capacity_for_pairs(n) < num_pairs:
        n += 1
    return n

def build_pairs(num_pairs):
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

            # enforce a "gap": no adjacency with already occupied nodes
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

    raise ValueError(f"GRID_N={GRID_N} too small for {num_pairs} pairs.")

# 
# Shortest paths: BFS (unweighted)
# 
def bfs_path(start, goal):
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
                # reconstruct
                path = [v]
                cur = u
                while cur is not None:
                    path.append(cur)
                    cur = prev[cur]
                path.reverse()
                return path
            q.append(v)
    return [start]  # connected grid => shouldn't happen

# 
# Tensor build
# 
def build_path_tensor(stations, storages):
    """
    Returns:
      paths_obj: object array shape (S,G), each entry is a list of nodes [(x,y),...]
      path_tensor: int array shape (S,G,L,2) padded with -1
    """
    S = len(stations)
    G = len(storages)

    paths = [[None]*G for _ in range(S)]
    max_len = 0
    for si, s in enumerate(stations):
        for gi, g in enumerate(storages):
            p = bfs_path(s, g)
            paths[si][gi] = p
            max_len = max(max_len, len(p))

    path_tensor = -np.ones((S, G, max_len, 2), dtype=np.int32)
    for si in range(S):
        for gi in range(G):
            p = paths[si][gi]
            for k, (x, y) in enumerate(p):
                path_tensor[si, gi, k, 0] = x
                path_tensor[si, gi, k, 1] = y

    paths_obj = np.empty((S, G), dtype=object)
    for si in range(S):
        for gi in range(G):
            paths_obj[si, gi] = paths[si][gi]

    return paths_obj, path_tensor

# 
# Simulation of requests on the tensor
# 
@dataclass
class Car:
    si: int
    gi: int
    path: list  # list of nodes
    idx: int    # current index in path (node at path[idx])
    phase: int  # 0 = outbound, 1 = return (optional)

def node_to_id(x, y):
    return y * GRID_N + x

def simulate_requests(stations, storages, paths_obj):
    """
    Simulate in discrete time. Cars follow their precomputed shortest path.
    Collision definition:
      - node collision: >=2 cars at same node at same time step
      - optional edge-swap collision: two cars swap nodes in opposite directions in same step
    Returns:
      occ_counts: (N_nodes, T_MAX) counts
      node_collisions: list of (t, node_id, count)
      edge_swaps: list of (t, (u,v), count_pairs)
    """
    S, G = paths_obj.shape
    N_nodes = GRID_N * GRID_N

    occ_counts = np.zeros((N_nodes, T_MAX), dtype=np.int32)

    active = []
    node_collisions = []
    edge_swaps = []

    for t in range(T_MAX):
        # spawn events
        for si in range(S):
            if random.random() < REQUEST_PROB_PER_STATION:
                gi = random.randrange(G)
                p = paths_obj[si, gi]
                active.append(Car(si=si, gi=gi, path=p, idx=0, phase=0))

        # record current positions (before moving)
        positions = []
        for c in active:
            x, y = c.path[c.idx]
            nid = node_to_id(x, y)
            occ_counts[nid, t] += 1
            positions.append(nid)

        # node collisions at time t
        # (collect only nodes with count>1)
        if len(active) >= 2:
            # sparse extraction
            col_nodes = np.where(occ_counts[:, t] > 1)[0]
            for nid in col_nodes:
                node_collisions.append((t, nid, int(occ_counts[nid, t])))

        # compute next positions + edge swaps
        move_edges = defaultdict(int)  # (u,v) directed edge count
        next_active = []

        for c in active:
            if c.idx + 1 < len(c.path):
                u = node_to_id(*c.path[c.idx])
                v = node_to_id(*c.path[c.idx + 1])
                move_edges[(u, v)] += 1
                c.idx += 1
                next_active.append(c)
            else:
                # reached end of outbound path
                if RETURN_TO_STATION:
                    if c.phase == 0:
                        # build return path storage->station
                        s_node = stations[c.si]
                        cur_node = c.path[-1]
                        back = bfs_path(cur_node, s_node)
                        c.path = back
                        c.idx = 0
                        c.phase = 1
                        next_active.append(c)
                    else:
                        # finished return
                        if not DESPAWN_ON_ARRIVAL:
                            next_active.append(c)
                else:
                    # no return
                    if not DESPAWN_ON_ARRIVAL:
                        next_active.append(c)

        # edge swap collisions (u->v and v->u both used at same time step)
        # count swap pairs as min(count(u->v), count(v->u))
        checked = set()
        for (u, v), cnt_uv in move_edges.items():
            if (u, v) in checked:
                continue
            cnt_vu = move_edges.get((v, u), 0)
            if cnt_vu > 0:
                pairs = min(cnt_uv, cnt_vu)
                if pairs > 0:
                    edge_swaps.append((t, (u, v), pairs))
            checked.add((u, v))
            checked.add((v, u))

        active = next_active

    return occ_counts, node_collisions, edge_swaps

# 
# Main
# 
def main():
    global GRID_N
    GRID_N = auto_grid_n(GRID_N_START, NUM_PAIRS)
    stations, storages = build_pairs(NUM_PAIRS)

    paths_obj, path_tensor = build_path_tensor(stations, storages)

    # "Tensor faces":
    # - paths_obj[si, gi] is the full shortest path list
    # - path_tensor[si, gi, :, :] is the padded (x,y) sequence
    print(f"GRID_N={GRID_N}, stations={len(stations)}, storages={len(storages)}")
    print(f"path_tensor shape = {path_tensor.shape}  (S,G,L,2)")

    occ_counts, node_cols, edge_swaps = simulate_requests(stations, storages, paths_obj)

    print(f"T_MAX={T_MAX}")
    print(f"node-collisions: {len(node_cols)} events")
    if node_cols:
        # show a few
        for e in node_cols[:10]:
            t, nid, c = e
            x = nid % GRID_N
            y = nid // GRID_N
            print(f"  t={t:3d} node=({x},{y}) count={c}")

    print(f"edge-swap collisions: {len(edge_swaps)} events")
    if edge_swaps:
        for e in edge_swaps[:10]:
            t, (u, v), pairs = e
            ux, uy = (u % GRID_N, u // GRID_N)
            vx, vy = (v % GRID_N, v // GRID_N)
            print(f"  t={t:3d} swap ({ux},{uy})<->({vx},{vy}) pairs={pairs}")

    # Optional: build a 3D "occupancy volume" view:
    # occ_volume[x,y,t] = number of cars at node (x,y) at time t
    occ_volume = occ_counts.reshape((GRID_N, GRID_N, T_MAX), order="F")  # careful: we used nid=y*GRID_N+x
    # The line above uses Fortran order reshape; if you want explicit:
    # occ_volume = np.zeros((GRID_N, GRID_N, T_MAX), dtype=np.int32)
    # for nid in range(GRID_N*GRID_N):
    #     x = nid % GRID_N; y = nid // GRID_N
    #     occ_volume[x,y,:] = occ_counts[nid,:]

    # Example access:
    # - "3D tensor" occupancy at node (x,y) over time:
    #   occ_volume[x,y,:]
    # - "face" path from station si to storage gi:
    #   path_tensor[si,gi,:,:]  (padded)
    print("done.")

if __name__ == "__main__":
    main()
