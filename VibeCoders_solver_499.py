"""
VibeCoders Solver v417
----------------------
Road-network aware solver that favours high fulfillment and low cost while
respecting vehicle distance limits. Distances are always taken from
`LogisticsEnvironment.get_distance`, so validation metrics match the
environment precisely.
"""

from __future__ import annotations

from typing import Dict, List, Tuple, Optional, Set
from collections import defaultdict, deque
import random
import time

from robin_logistics import LogisticsEnvironment

BIG = 1_000_000.0
TIME_LIMIT = 20 * 60  # seconds
DISTANCE_SAFETY = 0.90  # hard limit for feasibility checks
ROUTE_REUSE_THRESHOLD = 0.85  # stop reusing a route once it reaches 85% of max distance


# ============================================================================
# ROAD-AWARE PATHFINDING
# ============================================================================

def find_shortest_path(env: LogisticsEnvironment,
                       start: int,
                       end: int,
                       adj_list: Dict) -> Optional[List[int]]:
    """BFS limited to edges that exist in the road distance table."""
    if start == end:
        return [start]

    start, end = int(start), int(end)
    queue = deque([start])
    parents = {start: None}

    while queue:
        node = queue.popleft()
        neighbours = adj_list.get(node) or adj_list.get(str(node), [])
        for neigh in neighbours:
            try:
                neigh = int(neigh)
            except Exception:
                continue
            if env.get_distance(node, neigh) is None:
                continue
            if neigh in parents:
                continue
            parents[neigh] = node
            if neigh == end:
                path = [end]
                while parents[path[-1]] is not None:
                    path.append(parents[path[-1]])
                path.reverse()
                return path
            queue.append(neigh)

    return None


def safe_distance(env: LogisticsEnvironment,
                  a: int,
                  b: int,
                  adj_list: Dict,
                  nodes: Dict,  # unused but retained for interface parity
                  cache: Dict[Tuple[int, int], Optional[float]],
                  path_cache: Dict[Tuple[int, int], List[int]]) -> Optional[float]:
    """Return true road distance between nodes or None if no path exists."""
    if a == b:
        path_cache[(a, b)] = [a]
        return 0.0

    key = (a, b)
    if key in cache:
        return cache[key]

    path = find_shortest_path(env, a, b, adj_list)
    if not path or len(path) < 2:
        cache[key] = None
        return None

    dist = 0.0
    for i in range(len(path) - 1):
        edge_dist = env.get_distance(path[i], path[i + 1])
        if edge_dist is None:
            cache[key] = None
            return None
        dist += edge_dist

    cache[key] = dist
    cache[(b, a)] = dist
    path_cache[(a, b)] = list(path)
    return dist


# ============================================================================
# SOLUTION DATA STRUCTURES
# ============================================================================

class Visit:
    __slots__ = ("node_id", "kind", "ref_id", "sku_delta")

    def __init__(self, node_id, kind, ref_id, sku_delta):
        self.node_id = node_id
        self.kind = kind
        self.ref_id = ref_id
        self.sku_delta = dict(sku_delta)


class Route:
    __slots__ = ("vehicle_id", "home_wh", "visits", "distance", "cost",
                 "peak_weight", "peak_volume")

    def __init__(self, vehicle_id, home_wh):
        self.vehicle_id = vehicle_id
        self.home_wh = home_wh
        self.visits: List[Visit] = []
        self.distance = 0.0
        self.cost = 0.0
        self.peak_weight = 0.0
        self.peak_volume = 0.0


class Plan:
    __slots__ = ("routes", "inventory_left", "served_orders", "total_cost",
                 "total_distance", "fully_fulfilled", "fulfillment_ratio", "is_feasible")

    def __init__(self, inventory_left: Dict[str, Dict[str, int]]):
        self.routes: Dict[str, Route] = {}
        self.inventory_left = {wh: dict(inv) for wh, inv in inventory_left.items()}
        self.served_orders: Set[str] = set()
        self.total_cost = 0.0
        self.total_distance = 0.0
        self.fully_fulfilled = 0
        self.fulfillment_ratio = 0.0
        self.is_feasible = True


def clone_route(route: Route) -> Route:
    clone = Route(route.vehicle_id, route.home_wh)
    clone.visits = [Visit(v.node_id, v.kind, v.ref_id, v.sku_delta) for v in route.visits]
    clone.distance = route.distance
    clone.cost = route.cost
    clone.peak_weight = route.peak_weight
    clone.peak_volume = route.peak_volume
    return clone


def clone_plan(plan: Plan) -> Plan:
    cloned = Plan(plan.inventory_left)
    cloned.routes = {vid: clone_route(r) for vid, r in plan.routes.items()}
    cloned.served_orders = set(plan.served_orders)
    cloned.total_cost = plan.total_cost
    cloned.total_distance = plan.total_distance
    cloned.fully_fulfilled = plan.fully_fulfilled
    cloned.fulfillment_ratio = plan.fulfillment_ratio
    cloned.is_feasible = plan.is_feasible
    return cloned


# ============================================================================
# UTILITY FUNCTIONS
# ============================================================================

def compute_load_profile(env: LogisticsEnvironment,
                         visits: List[Visit]) -> Tuple[bool, float, float]:
    load_by_sku = defaultdict(float)
    current_w = current_v = 0.0
    peak_w = peak_v = 0.0

    for vis in visits:
        delta_w = delta_v = 0.0
        for sku_id, qty in vis.sku_delta.items():
            load_by_sku[sku_id] += qty
            if load_by_sku[sku_id] < -1e-9:
                return (False, 0.0, 0.0)
            sku = env.skus.get(sku_id)
            if sku is None:
                continue
            delta_w += sku.weight * qty
            delta_v += sku.volume * qty

        current_w += delta_w
        current_v += delta_v
        if current_w < -1e-6 or current_v < -1e-6:
            return (False, 0.0, 0.0)

        peak_w = max(peak_w, current_w)
        peak_v = max(peak_v, current_v)

    return (True, peak_w, peak_v)


def order_weight_volume(env: LogisticsEnvironment, order_id: str) -> Tuple[float, float]:
    req = env.get_order_requirements(order_id)
    total_w = total_v = 0.0
    for sku_id, qty in req.items():
        sku = env.skus.get(sku_id)
        if sku is None:
            continue
        total_w += sku.weight * qty
        total_v += sku.volume * qty
    return total_w, total_v


def can_fit_vehicle(env: LogisticsEnvironment,
                    vehicle_id: str,
                    add_weight: float,
                    add_volume: float) -> bool:
    vehicle = env.get_vehicle_by_id(vehicle_id)
    return add_weight <= vehicle.capacity_weight + 1e-9 and add_volume <= vehicle.capacity_volume + 1e-9


def plan_objective(plan: Plan) -> float:
    return BIG * (1.0 - plan.fulfillment_ratio) + plan.total_cost


def better(a: Plan, b: Plan) -> bool:
    if abs(a.fulfillment_ratio - b.fulfillment_ratio) > 1e-9:
        return a.fulfillment_ratio > b.fulfillment_ratio
    if abs(a.total_cost - b.total_cost) > 1e-6:
        return a.total_cost < b.total_cost
    return a.total_distance < b.total_distance


# ============================================================================
# PICKUP & INSERTION LOGIC
# ============================================================================

def plan_pickups_greedy(env, inventory_left, req, start_wh,
                        adj_list, nodes, cache, path_cache):
    need = dict(req)
    sequence = []
    wh_nodes = {wh: env.get_warehouse_by_id(wh).location.id for wh in inventory_left}
    current_node = wh_nodes[start_wh]

    for _ in range(1 + 2 * len(inventory_left)):
        if all(q <= 0 for q in need.values()):
            break

        best = None
        for wh, inv in inventory_left.items():
            take = {}
            useful = 0
            for sku, remaining in need.items():
                if remaining > 0:
                    pulled = min(remaining, inv.get(sku, 0))
                    if pulled > 0:
                        take[sku] = pulled
                        useful += pulled
            if useful == 0:
                continue

            dist = safe_distance(env, current_node, wh_nodes[wh], adj_list, nodes, cache, path_cache)
            if dist is None:
                continue

            score = dist / (1e-6 + useful)
            if best is None or score < best[0]:
                best = (score, wh, take)

        if best is None:
            return None

        _, wh, take = best
        sequence.append((wh, take))
        current_node = wh_nodes[wh]
        for sku, qty in take.items():
            need[sku] -= qty

    if any(q > 0 for q in need.values()):
        return None

    return sequence


def eval_insertion_cost(env, route, home_node, new_visits, pos, plan,
                        vehicle_id, adj_list, nodes, cache, path_cache):
    seq_old = [home_node] + [v.node_id for v in route.visits] + [home_node]
    seq_new = (
        [home_node] +
        [v.node_id for v in route.visits[:pos]] +
        [v.node_id for v in new_visits] +
        [v.node_id for v in route.visits[pos:]] +
        [home_node]
    )

    new_dist = 0.0
    for i in range(len(seq_new) - 1):
        d = safe_distance(env, seq_new[i], seq_new[i + 1], adj_list, nodes, cache, path_cache)
        if d is None:
            return (False, float("inf"))
        new_dist += d

    old_dist = 0.0
    for i in range(len(seq_old) - 1):
        d = safe_distance(env, seq_old[i], seq_old[i + 1], adj_list, nodes, cache, path_cache)
        if d is None:
            return (False, float("inf"))
        old_dist += d

    vehicle = env.get_vehicle_by_id(vehicle_id)
    if new_dist > vehicle.max_distance * DISTANCE_SAFETY:
        return (False, float("inf"))

    temp_inventory = {wh: dict(inv) for wh, inv in plan.inventory_left.items()}
    for vis in new_visits:
        if vis.kind == "pickup":
            wh = vis.ref_id
            for sku, qty in vis.sku_delta.items():
                temp_inventory.setdefault(wh, {})
                temp_inventory[wh][sku] = temp_inventory[wh].get(sku, 0) - qty
                if temp_inventory[wh][sku] < -1e-9:
                    return (False, float("inf"))

    candidate_visits = route.visits[:pos] + new_visits + route.visits[pos:]
    ok, peak_w, peak_v = compute_load_profile(env, candidate_visits)
    if not ok:
        return (False, float("inf"))
    if peak_w > vehicle.capacity_weight + 1e-6 or peak_v > vehicle.capacity_volume + 1e-6:
        return (False, float("inf"))

    delta_cost = (new_dist - old_dist) * vehicle.cost_per_km
    if len(route.visits) == 0:
        delta_cost += vehicle.fixed_cost
    return (True, delta_cost)


def apply_insertion(env, plan, route, home_wh, new_visits, pos,
                    vehicle_id, adj_list, nodes, cache, path_cache):
    route.visits[pos:pos] = new_visits

    home_node = env.get_warehouse_by_id(home_wh).location.id
    seq = [home_node] + [v.node_id for v in route.visits] + [home_node]
    dist = 0.0
    for i in range(len(seq) - 1):
        d = safe_distance(env, seq[i], seq[i + 1], adj_list, nodes, cache, path_cache)
        if d is None:
            raise RuntimeError("Encountered invalid edge while updating route")
        dist += d

    vehicle = env.get_vehicle_by_id(vehicle_id)
    if dist > vehicle.max_distance * DISTANCE_SAFETY + 1e-6:
        raise RuntimeError("Distance constraint exceeded after insertion")

    route.distance = dist
    route.cost = vehicle.fixed_cost + route.distance * vehicle.cost_per_km

    ok, peak_w, peak_v = compute_load_profile(env, route.visits)
    if not ok:
        raise RuntimeError("Load profile invalid after insertion")
    route.peak_weight = peak_w
    route.peak_volume = peak_v


def try_insert_order(env, plan, vehicle_id, home_wh, pickup_seq, order_id,
                     adj_list, nodes, cache, path_cache):
    if vehicle_id not in plan.routes:
        plan.routes[vehicle_id] = Route(vehicle_id, home_wh)

    route = plan.routes[vehicle_id]
    home_node = env.get_warehouse_by_id(home_wh).location.id
    order_node = env.get_order_location(order_id)
    req = env.get_order_requirements(order_id)

    visits = []
    for wh, take in pickup_seq:
        wh_node = env.get_warehouse_by_id(wh).location.id
        visits.append(Visit(wh_node, "pickup", wh, take))
    visits.append(Visit(order_node, "delivery", order_id,
                       {sku: -qty for sku, qty in req.items()}))

    best_pos = None
    best_cost = float("inf")
    for pos in range(len(route.visits) + 1):
        ok, delta_cost = eval_insertion_cost(env, route, home_node, visits, pos,
                                             plan, vehicle_id, adj_list, nodes, cache, path_cache)
        if ok and delta_cost < best_cost:
            best_cost = delta_cost
            best_pos = pos

    if best_pos is None:
        return False

    apply_insertion(env, plan, route, home_wh, visits, best_pos,
                    vehicle_id, adj_list, nodes, cache, path_cache)
    for wh, take in pickup_seq:
        for sku, qty in take.items():
            plan.inventory_left[wh][sku] -= qty

    plan.served_orders.add(order_id)
    return True


def finalize_plan_costs(env, plan, total_orders,
                        adj_list, nodes, cache, path_cache):
    plan.total_distance = 0.0
    plan.total_cost = 0.0

    for vid, route in plan.routes.items():
        if not route.visits:
            continue

        home_node = env.get_warehouse_by_id(route.home_wh).location.id
        seq = [home_node] + [v.node_id for v in route.visits] + [home_node]

        dist = 0.0
        for i in range(len(seq) - 1):
            d = safe_distance(env, seq[i], seq[i + 1], adj_list, nodes, cache, path_cache)
            if d is None:
                raise RuntimeError("Route distance evaluation failed")
            dist += d

        vehicle = env.get_vehicle_by_id(vid)
        if dist > vehicle.max_distance * DISTANCE_SAFETY + 1e-6:
            raise RuntimeError("Route exceeds vehicle max distance constraint")

        route.distance = dist
        route.cost = vehicle.fixed_cost + route.distance * vehicle.cost_per_km
        plan.total_distance += route.distance
        plan.total_cost += route.cost

        ok, peak_w, peak_v = compute_load_profile(env, route.visits)
        if not ok:
            raise RuntimeError("Route became infeasible during finalisation")
        route.peak_weight = peak_w
        route.peak_volume = peak_v

    plan.fully_fulfilled = len(plan.served_orders)
    plan.fulfillment_ratio = plan.fully_fulfilled / max(1, total_orders)
    plan.is_feasible = True


# ============================================================================
# PLAN CONSTRUCTION & REPAIR
# ============================================================================

def generate_order_sequences(env, warehouses, inventory,
                             adj_list, nodes, cache, path_cache):
    orders = list(env.get_all_order_ids())

    sku_total = {}
    for inv in inventory.values():
        for sku, qty in inv.items():
            sku_total[sku] = sku_total.get(sku, 0) + qty

    def scarcity_score(oid):
        req = env.get_order_requirements(oid)
        scarcity = sum(q / (1e-6 + sku_total.get(sku, 0)) for sku, q in req.items())
        node = env.get_order_location(oid)
        best = float("inf")
        for wh in warehouses:
            wh_node = env.get_warehouse_by_id(wh).location.id
            d = safe_distance(env, wh_node, node, adj_list, nodes, cache, path_cache)
            if d is not None:
                best = min(best, d)
        return (-scarcity, -best)

    def demand_score(oid):
        return -sum(env.get_order_requirements(oid).values())

    def proximity_score(oid):
        node = env.get_order_location(oid)
        best = float("inf")
        for wh in warehouses:
            wh_node = env.get_warehouse_by_id(wh).location.id
            d = safe_distance(env, wh_node, node, adj_list, nodes, cache, path_cache)
            if d is not None:
                best = min(best, d)
        return best

    sequences = [
        ("scarcity", sorted(orders, key=scarcity_score)),
        ("demand", sorted(orders, key=demand_score)),
        ("proximity", sorted(orders, key=proximity_score)),
    ]

    for seed in range(3):
        rng = random.Random(700 + seed)
        shuffled = orders[:]
        rng.shuffle(shuffled)
        sequences.append((f"random_{seed}", shuffled))

    return sequences


def build_plan_with_sequence(env, warehouses, order_sequence,
                             adj_list, nodes, cache, path_cache,
                             inventory_template) -> Tuple[Plan, List[str]]:
    plan = Plan(inventory_left=inventory_template)

    wh_vehicles = {wh: [] for wh in warehouses}
    for vid in env.get_available_vehicles():
        vehicle = env.get_vehicle_by_id(vid)
        wh_vehicles[vehicle.home_warehouse_id].append(vid)
    for wh, vids in wh_vehicles.items():
        vids.sort(key=lambda vid: env.get_vehicle_by_id(vid).fixed_cost)

    failed = []

    for oid in order_sequence:
        req = env.get_order_requirements(oid)
        weight, volume = order_weight_volume(env, oid)
        inserted = False

        for wh in warehouses:
            for vid in wh_vehicles[wh]:
                route = plan.routes.get(vid)
                if route is None:
                    continue
                vehicle = env.get_vehicle_by_id(vid)
                if route.distance >= vehicle.max_distance * ROUTE_REUSE_THRESHOLD:
                    continue
                if not can_fit_vehicle(env, vid, weight, volume):
                    continue
                pickup_seq = plan_pickups_greedy(env, plan.inventory_left, req, wh,
                                                 adj_list, nodes, cache, path_cache)
                if pickup_seq is None:
                    continue
                if try_insert_order(env, plan, vid, wh, pickup_seq, oid,
                                     adj_list, nodes, cache, path_cache):
                    inserted = True
                    break
            if inserted:
                break

        if not inserted:
            for wh in warehouses:
                for vid in wh_vehicles[wh]:
                    route = plan.routes.get(vid)
                    if route and route.visits:
                        continue
                    if not can_fit_vehicle(env, vid, weight, volume):
                        continue
                    pickup_seq = plan_pickups_greedy(env, plan.inventory_left, req, wh,
                                                     adj_list, nodes, cache, path_cache)
                    if pickup_seq is None:
                        continue
                    if try_insert_order(env, plan, vid, wh, pickup_seq, oid,
                                         adj_list, nodes, cache, path_cache):
                        inserted = True
                        break
                if inserted:
                    break

        if not inserted:
            failed.append(oid)

    finalize_plan_costs(env, plan, len(order_sequence), adj_list, nodes, cache, path_cache)
    return plan, failed


def greedy_repair_unserved(env, plan, failed_orders,
                           adj_list, nodes, cache, path_cache):
    if not failed_orders:
        return

    warehouses = list(env.warehouses.keys())
    wh_vehicles = {wh: [] for wh in warehouses}
    for vid in env.get_available_vehicles():
        vehicle = env.get_vehicle_by_id(vid)
        wh_vehicles[vehicle.home_warehouse_id].append(vid)
    for wh, vids in wh_vehicles.items():
        vids.sort(key=lambda vid: env.get_vehicle_by_id(vid).fixed_cost)

    for oid in list(failed_orders):
        req = env.get_order_requirements(oid)
        weight, volume = order_weight_volume(env, oid)
        inserted = False

        for wh in warehouses:
            for vid in wh_vehicles[wh]:
                pickup_seq = plan_pickups_greedy(env, plan.inventory_left, req, wh,
                                                 adj_list, nodes, cache, path_cache)
                if pickup_seq is None:
                    continue
                route = plan.routes.get(vid)
                if route:
                    vehicle = env.get_vehicle_by_id(vid)
                    if route.distance >= vehicle.max_distance * ROUTE_REUSE_THRESHOLD:
                        continue
                if not can_fit_vehicle(env, vid, weight, volume):
                    continue
                if try_insert_order(env, plan, vid, wh, pickup_seq, oid,
                                     adj_list, nodes, cache, path_cache):
                    inserted = True
                    break
            if inserted:
                break

        if inserted:
            failed_orders.remove(oid)


# ============================================================================
# LOCAL SEARCH
# ============================================================================

def route_sequence_feasible(env, vehicle_id, visits):
    feasible, peak_w, peak_v = compute_load_profile(env, visits)
    if not feasible:
        return False
    vehicle = env.get_vehicle_by_id(vehicle_id)
    if peak_w > vehicle.capacity_weight + 1e-6:
        return False
    if peak_v > vehicle.capacity_volume + 1e-6:
        return False
    return True


def improve_plan_2opt(env, plan, adj_list, nodes, cache, path_cache, time_limit):
    start = time.time()

    for vehicle_id, route in list(plan.routes.items()):
        if time.time() - start > time_limit:
            break
        if len(route.visits) < 4:
            continue

        improved = True
        while improved and time.time() - start < time_limit:
            improved = False
            for i in range(len(route.visits) - 1):
                for j in range(i + 2, len(route.visits)):
                    new_visits = route.visits[:i + 1] + route.visits[i + 1:j + 1][::-1] + route.visits[j + 1:]
                    if not route_sequence_feasible(env, vehicle_id, new_visits):
                        continue

                    home_node = env.get_warehouse_by_id(route.home_wh).location.id
                    seq = [home_node] + [v.node_id for v in new_visits] + [home_node]
                    dist = 0.0
                    valid = True
                    for k in range(len(seq) - 1):
                        d = safe_distance(env, seq[k], seq[k + 1], adj_list, nodes, cache, path_cache)
                        if d is None:
                            valid = False
                            break
                        dist += d
                    if not valid:
                        continue

                    vehicle = env.get_vehicle_by_id(vehicle_id)
                    if dist > vehicle.max_distance * DISTANCE_SAFETY:
                        continue

                    if dist < route.distance - 0.01:
                        route.visits = new_visits
                        route.distance = dist
                        route.cost = vehicle.fixed_cost + route.distance * vehicle.cost_per_km
                        feasible, peak_w, peak_v = compute_load_profile(env, new_visits)
                        if feasible:
                            route.peak_weight = peak_w
                            route.peak_volume = peak_v
                            improved = True
                            break
                if improved:
                    break


# ============================================================================
# SOLUTION CONVERSION
# ============================================================================

def convert_to_solution(env, plan, adj_list, path_cache):
    solution = {'routes': []}

    for vid, route in plan.routes.items():
        if not route.visits:
            continue

        home_node = env.get_warehouse_by_id(route.home_wh).location.id
        steps = []

        def ensure_step(node_id):
            if not steps or steps[-1]['node_id'] != node_id:
                steps.append({'node_id': node_id, 'pickups': [], 'deliveries': [], 'unloads': []})
            return steps[-1]

        current_node = home_node
        ensure_step(home_node)
        i = 0

        while i < len(route.visits):
            destination = route.visits[i].node_id
            if destination != current_node:
                path = path_cache.get((current_node, destination))
                if not path:
                    path = find_shortest_path(env, current_node, destination, adj_list)
                if not path:
                    raise RuntimeError(f"Missing path from {current_node} to {destination}")
                for a, b in zip(path, path[1:]):
                    if env.get_distance(a, b) is None:
                        raise RuntimeError(f"Edge {a}->{b} absent in road network")
                    ensure_step(b)
                current_node = destination

            pickups = []
            deliveries = []
            while i < len(route.visits) and route.visits[i].node_id == destination:
                vis = route.visits[i]
                if vis.kind == "pickup":
                    for sku, qty in vis.sku_delta.items():
                        pickups.append({'warehouse_id': vis.ref_id, 'sku_id': sku, 'quantity': qty})
                else:
                    for sku, qty in vis.sku_delta.items():
                        deliveries.append({'order_id': vis.ref_id, 'sku_id': sku, 'quantity': -qty})
                i += 1

            step = ensure_step(destination)
            step['pickups'].extend(pickups)
            step['deliveries'].extend(deliveries)

        if current_node != home_node:
            path_back = path_cache.get((current_node, home_node))
            if not path_back:
                path_back = find_shortest_path(env, current_node, home_node, adj_list)
            if not path_back:
                raise RuntimeError(f"Missing path from {current_node} to home {home_node}")
            for a, b in zip(path_back, path_back[1:]):
                if env.get_distance(a, b) is None:
                    raise RuntimeError(f"Edge {a}->{b} absent in road network")
                ensure_step(b)

        solution['routes'].append({'vehicle_id': vid, 'steps': steps})

    return solution


# ============================================================================
# MAIN SOLVER
# ============================================================================

def solver(env: LogisticsEnvironment):
    random.seed(42)
    start_time = time.time()

    print("=" * 70)
    print("VIBECODERS ROBUST SOLVER v417")
    print("=" * 70)

    road_network = env.get_road_network_data()
    adj_list = road_network.get('adjacency_list', {})
    nodes = env.nodes
    cache: Dict[Tuple[int, int], Optional[float]] = {}
    path_cache: Dict[Tuple[int, int], List[int]] = {}

    warehouses = list(env.warehouses.keys())
    inventory_template = {wh: dict(env.get_warehouse_inventory(wh)) for wh in warehouses}
    total_orders = len(env.get_all_order_ids())

    sequences = generate_order_sequences(env, warehouses, inventory_template,
                                         adj_list, nodes, cache, path_cache)

    best_plan: Optional[Plan] = None
    best_failures: List[str] = []
    best_score = float("inf")
    best_full_plan: Optional[Plan] = None
    best_full_score = float("inf")

    print("Building candidate plans...")
    for name, order_sequence in sequences:
        plan, fails = build_plan_with_sequence(env, warehouses, order_sequence,
                                               adj_list, nodes, cache, path_cache,
                                               inventory_template)
        print(f"  {name:<10s}: {plan.fulfillment_ratio:.1%} fulfillment, "
              f"cost=${plan.total_cost:.2f}, failures={len(fails)}")
        score = plan_objective(plan)
        if best_plan is None or score < best_score:
            best_score = score
            best_plan = plan
            best_failures = fails
        if plan.fulfillment_ratio >= 1.0 and score < best_full_score:
            best_full_score = score
            best_full_plan = clone_plan(plan)
            best_failures = []
        if time.time() - start_time > TIME_LIMIT - 60:
            break

    restarts = 0
    while time.time() - start_time < TIME_LIMIT - 90 and restarts < 25:
        restarts += 1
        rng = random.Random(900 + restarts)
        shuffled = list(env.get_all_order_ids())
        rng.shuffle(shuffled)
        plan, fails = build_plan_with_sequence(env, warehouses, shuffled,
                                               adj_list, nodes, cache, path_cache,
                                               inventory_template)
        print(f"  restart#{restarts:<2d}: {plan.fulfillment_ratio:.1%} fulfillment, "
              f"cost=${plan.total_cost:.2f}, failures={len(fails)}")
        score = plan_objective(plan)
        if score < best_score:
            best_score = score
            best_plan = plan
            best_failures = fails
        if plan.fulfillment_ratio >= 1.0 and score < best_full_score:
            best_full_score = score
            best_full_plan = clone_plan(plan)
            best_failures = []

    if best_full_plan is not None:
        best_plan = best_full_plan
        best_failures = []

    assert best_plan is not None

    if best_failures:
        greedy_repair_unserved(env, best_plan, best_failures, adj_list, nodes, cache, path_cache)
        finalize_plan_costs(env, best_plan, total_orders, adj_list, nodes, cache, path_cache)
        print(f"Post-repair: {best_plan.fulfillment_ratio:.1%} fulfillment, "
              f"cost=${best_plan.total_cost:.2f}, remaining failures={len(best_failures)}")

    elapsed = time.time() - start_time
    time_remaining = TIME_LIMIT - elapsed
    if best_plan.fulfillment_ratio >= 1.0 and time_remaining > 60:
        print("Applying 2-opt improvements...")
        baseline = clone_plan(best_plan)
        baseline_score = plan_objective(best_plan)
        improve_plan_2opt(env, best_plan, adj_list, nodes, cache, path_cache,
                          min(240, time_remaining - 30))
        finalize_plan_costs(env, best_plan, total_orders, adj_list, nodes, cache, path_cache)
        improved_score = plan_objective(best_plan)
        if improved_score <= baseline_score + 1e-6:
            print(f"After 2-opt: cost=${best_plan.total_cost:.2f}, "
                  f"distance={best_plan.total_distance:.2f}")
        else:
            print("2-opt worsened objective; reverting.")
            best_plan = baseline
            finalize_plan_costs(env, best_plan, total_orders, adj_list, nodes, cache, path_cache)
    elif best_plan.fulfillment_ratio < 1.0:
        print("Warning: unable to reach full fulfillment with current heuristics.")

    solution = convert_to_solution(env, best_plan, adj_list, path_cache)

    elapsed = time.time() - start_time
    print(f"Complete in {elapsed:.1f}s")
    print("=" * 70)

    return solution


my_solver = solver


if __name__ == '__main__':
    env = LogisticsEnvironment()
    result = solver(env)
    print("\nValidating solution...")
    ok, msg, summary = env.validate_solution_complete(result)
    print(f"Validation: {ok} - {msg}")
    if ok:
        stats = env.get_solution_statistics(result, summary)
        print(f"Orders served: {stats.get('unique_orders_served', 0)}/{stats.get('total_orders', 0)}")
        print(f"Total cost: ${stats.get('total_cost', 0):,.2f}")
        print(f"Total distance: {stats.get('total_distance', 0):.2f} km")
