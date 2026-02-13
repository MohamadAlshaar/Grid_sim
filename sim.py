"""
Grid traffic simulator with paired layout + numbering.

Layout:
- Each station has exactly one storage directly under it (distance = 1 edge).
- Pairs are placed on a coarse lattice (step=3) so there is at least one empty line between pairs.
- Stations/storages are NOT on the boundary.

Requests:
- When a car spawns at a station, it chooses a RANDOM storage from all storages,
  goes there, then returns to its station.

Rules:
1) No intersection collisions: at most one car can enter a node per tick (reservation system).
2) No immediate backtracking unless at boundary nodes (edges are U-turn points).
3) Cars MAY pass through any stations/storages (no blocking).

Path choice:
- Each tick, each car tries to take the next step on a BFS shortest path (fewest edges).
- If that next step is not legal (occupied/reserved), it takes a legal alternative that best
  reduces Manhattan distance (ties random), otherwise it waits.

Install:
  pip install pygame

Run:
  python3 sim.py
"""

import random
from collections import deque
import pygame

# 
# Config
# 
SEED = 7
random.seed(SEED)

GRID_N_START = 14            # will be auto-increased if too small for NUM_PAIRS
CELL = 50
MARGIN = 60

NUM_PAIRS = 16               # number of (station, storage-under-it) pairs

SPAWN_PROB_PER_STATION = 0.02
TICK_HZ = 30
CAR_SPEED = 0.22
MAX_CARS = 800

# Colors
BG = (18, 18, 22)
GRID = (60, 60, 70)
NODE_DOT = (90, 90, 105)
BOUNDARY = (130, 130, 145)
STATION = (80, 160, 255)
STORAGE = (90, 220, 140)
CAR = (255, 90, 90)
TEXT = (235, 235, 235)

# 
# Globals (set after auto-sizing)
# 
GRID_N = None

# 
# Helpers
# 
def is_boundary(node):
    x, y = node
    return x == 0 or y == 0 or x == GRID_N - 1 or y == GRID_N - 1

def is_interior(node):
    x, y = node
    return 0 < x < GRID_N - 1 and 0 < y < GRID_N - 1

def neighbors(node):
    x, y = node
    out = []
    if x > 0: out.append((x - 1, y))
    if x < GRID_N - 1: out.append((x + 1, y))
    if y > 0: out.append((x, y - 1))
    if y < GRID_N - 1: out.append((x, y + 1))
    return out

def manhattan(a, b):
    return abs(a[0] - b[0]) + abs(a[1] - b[1])

def node_to_px(node):
    x, y = node
    return (MARGIN + x * CELL, MARGIN + y * CELL)

def lerp(a, b, t):
    return (a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t)

# 
# Layout: paired stations/storages with gaps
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
    """
    Returns ordered lists for numbering.
    Place (station at (x,y), storage at (x,y+1)) on a coarse lattice with step=3.
    """
    stations = []
    storages = []
    occupied = set()

    xs = list(range(2, GRID_N - 2, 3))
    ys = list(range(2, GRID_N - 3, 3))  # station at y, storage at y+1

    for y in ys:
        for x in xs:
            s = (x, y)
            g = (x, y + 1)

            if not (is_interior(s) and is_interior(g)):
                continue
            if s in occupied or g in occupied:
                continue

            # Ensure at least one-line gap: no adjacency with already-occupied nodes
            ok = True
            for nb in neighbors(s) + neighbors(g) + [s, g]:
                if nb in occupied:
                    ok = False
                    break
            if not ok:
                continue

            stations.append(s)
            storages.append(g)
            occupied.add(s)
            occupied.add(g)

            if len(stations) >= num_pairs:
                return stations, storages

    raise ValueError(
        f"GRID_N={GRID_N} too small to place {num_pairs} pairs with gaps. "
        f"Increase GRID_N or reduce NUM_PAIRS."
    )

# 
# Pathfinding (BFS shortest path in hops)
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
    return [start]

# 
# Car agent
# 
class Car:
    __slots__ = ("id", "station", "target", "phase", "u", "v", "t", "prev_node")

    def __init__(self, car_id, station_node, target_node):
        self.id = car_id
        self.station = station_node
        self.target = target_node
        self.phase = "to_storage"  # then "to_station"
        self.u = station_node
        self.v = station_node
        self.t = 0.0
        self.prev_node = None

    def at_node(self):
        return self.u == self.v and self.t == 0.0

    def destination_node(self):
        return self.target if self.phase == "to_storage" else self.station

    def pos_px(self):
        if self.at_node():
            return node_to_px(self.u)
        return lerp(node_to_px(self.u), node_to_px(self.v), self.t)

    def pick_next_node(self, occupied_nodes, reserved_nodes):
        """
        - No two cars can enter the same node in the same tick (reservation).
        - No immediate backtracking unless at boundary nodes (U-turn).
        - Prefer BFS next step; else choose legal move minimizing manhattan distance.
        """
        cur = self.u
        goal = self.destination_node()

        legal = []
        for nb in neighbors(cur):
            if nb in occupied_nodes or nb in reserved_nodes:
                continue

            going_back = (self.prev_node is not None and nb == self.prev_node)
            if going_back and not is_boundary(cur):
                continue

            legal.append(nb)

        if not legal:
            return None

        sp = bfs_path(cur, goal)
        if len(sp) >= 2 and sp[1] in legal:
            return sp[1]

        best_d = min(manhattan(nb, goal) for nb in legal)
        best = [nb for nb in legal if manhattan(nb, goal) == best_d]
        return random.choice(best)

# 
# Initialize world (auto-size GRID_N)
# 
def init_world():
    global GRID_N
    GRID_N = auto_grid_n(GRID_N_START, NUM_PAIRS)
    stations_list, storages_list = build_pairs(NUM_PAIRS)
    station_id = {node: i for i, node in enumerate(stations_list)}
    storage_id = {node: i for i, node in enumerate(storages_list)}
    return stations_list, storages_list, station_id, storage_id

stations_list, storages_list, station_id, storage_id = init_world()
stations = set(stations_list)
storages = set(storages_list)

cars = []
next_car_id = 0
paused = False

# 
# Pygame init
# 
pygame.init()
W = MARGIN * 2 + (GRID_N - 1) * CELL
H = MARGIN * 2 + (GRID_N - 1) * CELL + 120
screen = pygame.display.set_mode((W, H))
pygame.display.set_caption("Paired Stations/Storages (BFS routing + numbering)")
clock = pygame.time.Clock()
font = pygame.font.SysFont("consolas", 18)
small = pygame.font.SysFont("consolas", 14)

# 
# Simulation step
# 
def step():
    global next_car_id, cars

    # spawn
    if len(cars) < MAX_CARS:
        stor_list = tuple(storages_list)
        for s in stations_list:
            if random.random() < SPAWN_PROB_PER_STATION:
                tgt = random.choice(stor_list)
                cars.append(Car(next_car_id, s, tgt))
                next_car_id += 1

    # current occupancy (cars at nodes)
    occupied_now = {c.u for c in cars if c.at_node()}

    # reservation for nodes entered this tick
    reserved = set()
    chosen_next = {}  # car_id -> ("move"/"wait"/"despawn", next_node)

    idxs = list(range(len(cars)))
    random.shuffle(idxs)

    # decide moves for cars at nodes
    for i in idxs:
        c = cars[i]
        if not c.at_node():
            continue

        # phase logic
        if c.phase == "to_storage" and c.u == c.target:
            c.phase = "to_station"
        elif c.phase == "to_station" and c.u == c.station:
            chosen_next[c.id] = ("despawn", None)
            continue

        nb = c.pick_next_node(occupied_now, reserved)
        if nb is None:
            chosen_next[c.id] = ("wait", None)
        else:
            reserved.add(nb)
            chosen_next[c.id] = ("move", nb)

    # despawn
    cars = [c for c in cars if chosen_next.get(c.id, ("", None))[0] != "despawn"]

    # apply moves / advance
    for c in cars:
        if c.at_node():
            decision, nb = chosen_next.get(c.id, ("wait", None))
            if decision == "move":
                c.prev_node = c.u
                c.v = nb
                c.t = 0.0
        else:
            c.t += CAR_SPEED
            if c.t >= 1.0:
                c.u = c.v
                c.t = 0.0

# 
# Draw
# 
def blit_centered(text_surf, x, y):
    r = text_surf.get_rect(center=(x, y))
    screen.blit(text_surf, r.topleft)

def draw():
    screen.fill(BG)

    # grid edges
    for x in range(GRID_N):
        for y in range(GRID_N):
            p = node_to_px((x, y))
            if x < GRID_N - 1:
                pygame.draw.line(screen, GRID, p, node_to_px((x + 1, y)), 2)
            if y < GRID_N - 1:
                pygame.draw.line(screen, GRID, p, node_to_px((x, y + 1)), 2)

    # nodes + boundary highlight
    for x in range(GRID_N):
        for y in range(GRID_N):
            node = (x, y)
            col = BOUNDARY if is_boundary(node) else NODE_DOT
            pygame.draw.circle(screen, col, node_to_px(node), 3 if not is_boundary(node) else 4)

    # storages (green squares) with numbers
    for g in storages_list:
        px, py = node_to_px(g)
        pygame.draw.rect(screen, STORAGE, pygame.Rect(px - 7, py - 7, 14, 14), border_radius=3)
        txt = small.render(str(storage_id[g]), True, TEXT)
        blit_centered(txt, px, py - 16)

    # stations (blue circles) with numbers
    for s in stations_list:
        px, py = node_to_px(s)
        pygame.draw.circle(screen, STATION, (px, py), 9)
        txt = small.render(str(station_id[s]), True, TEXT)
        blit_centered(txt, px, py - 16)

    # cars
    for c in cars:
        x, y = c.pos_px()
        pygame.draw.circle(screen, CAR, (int(x), int(y)), 4)

    hud_y = MARGIN * 2 + (GRID_N - 1) * CELL + 15
    info1 = f"GRID_N={GRID_N}  pairs={len(stations_list)}  cars={len(cars)}  paused={paused}"
    info2 = f"spawn_per_station={SPAWN_PROB_PER_STATION:.4f}  speed={CAR_SPEED:.2f}"
    info3 = "Routing: BFS shortest-path step; if blocked, Manhattan-best alternative; else wait."
    info4 = "Controls: SPACE pause | R reset | +/- spawn | ESC quit"
    screen.blit(font.render(info1, True, TEXT), (MARGIN, hud_y))
    screen.blit(font.render(info2, True, TEXT), (MARGIN, hud_y + 22))
    screen.blit(font.render(info3, True, TEXT), (MARGIN, hud_y + 44))
    screen.blit(font.render(info4, True, TEXT), (MARGIN, hud_y + 66))

    pygame.display.flip()

def reset():
    global stations_list, storages_list, station_id, storage_id, stations, storages
    global cars, next_car_id, paused, SPAWN_PROB_PER_STATION

    random.seed(SEED)
    stations_list, storages_list, station_id, storage_id = init_world()
    stations = set(stations_list)
    storages = set(storages_list)
    cars = []
    next_car_id = 0
    paused = False
    SPAWN_PROB_PER_STATION = 0.02

# 
# Main loop
# 
running = True
while running:
    clock.tick(TICK_HZ)

    for event in pygame.event.get():
        if event.type == pygame.QUIT:
            running = False
        elif event.type == pygame.KEYDOWN:
            if event.key == pygame.K_ESCAPE:
                running = False
            elif event.key == pygame.K_SPACE:
                paused = not paused
            elif event.key == pygame.K_r:
                reset()
            elif event.key in (pygame.K_PLUS, pygame.K_EQUALS, pygame.K_KP_PLUS):
                SPAWN_PROB_PER_STATION = min(0.3, SPAWN_PROB_PER_STATION * 1.25)
            elif event.key in (pygame.K_MINUS, pygame.K_KP_MINUS):
                SPAWN_PROB_PER_STATION = max(0.0005, SPAWN_PROB_PER_STATION / 1.25)

    if not paused:
        step()

    draw()

pygame.quit()
