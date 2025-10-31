"""
VibeCoders Solver v452
---------------------------------
Goals:
    • maximise fulfillment (target 100%)
    • reduce total cost (particularly fixed vehicle cost)
    • keep runtime within the available 20-minute budget if needed

Strategy:
    1. Build several candidate solutions using different order sequences
       (scarcity, demand, proximity, random shuffles).
    2. Pick the best candidate by fulfillment, then cost.
    3. Opportunistically repair any remaining unserved orders.
    4. Run a conservative 2-opt improvement while respecting vehicle limits.
    5. Export routes using cached shortest paths to stay validator-friendly.

All heavy lifting is done against the LogisticsEnvironment API exposed to
participants; no private internals are touched.
"""

from __future__ import annotations

from typing import Dict, List, Tuple, Optional, Set
from collections import defaultdict, deque
import math
import random
import time

from robin_logistics import LogisticsEnvironment

BIG = 1_000_000.0
TIME_LIMIT = 20 * 60  # focus on quality, we can use up to 20 minutes
DISTANCE_SAFETY = 0.95  # keep route distance under 95% of max_distance


# ============================================================================
# PATHFINDING HELPERS
# ============================================================================

def find_shortest_path(env: LogisticsEnvironment, start: int, end: int, adj_list: Dict) -> Optional[List[int]]:
    """Simple BFS shortest path over the directed road graph."""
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


def haversine_km(lat1, lon1, lat2, lon2):
    """Great-circle distance between two geo points."""
    R = 6371.0
    lat1_r = math.radians(lat1)
    lat2_r = math.radians(lat2)
    dlat = math.radians(lat2 - lat1)
    dlon = math.radians(lon2 - lon1)
    a = math.sin(dlat / 2) ** 2 + math.cos(lat1_r) * math.cos(lat2_r) * math.sin(dlon / 2) ** 2
    return R * 2 * math.atan2(math.sqrt(a), math.sqrt(1 - a))


def safe_distance(env: LogisticsEnvironment,
                  a: int,
                  b: int,
                  adj_list: Dict,
                  nodes: Dict,
                  cache: Dict[Tuple[int, int], Optional[float]],
                  path_cache: Dict[Tuple[int, int], List[int]]) -> Optional[float]:
    """Distance lookup with memoisation on both distance and path."""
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
    path_cache[(a, b)] = list(path)
    return dist


# ============================================================================
# SOLUTION CONTAINERS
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
# SUPPORTING UTILITIES
# ============================================================================

def compute_load_profile(env: LogisticsEnvironment,
                         visits: List[Visit]) -> Tuple[bool, float, float]:
    """
    Returns (feasible, peak_weight, peak_volume) while ensuring per-SKU load never
    drops below zero and overall weight/volume stay non-negative.
    """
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


def can_fit_vehicle(env: LogisticsEnvironment, vehicle_id: str,
                    add_weight: float, add_volume: float) -> bool:
    vehicle = env.get_vehicle_by_id(vehicle_id)
    return (add_weight <= vehicle.capacity_weight + 1e-9
            and add_volume <= vehicle.capacity_volume + 1e-9)


def plan_objective(plan: Plan) -> float:
    return BIG * (1.0 - plan.fulfillment_ratio) + plan.total_cost


def better(a: Plan, b: Plan) -> bool:
    if abs(a.fulfillment_ratio - b.fulfillment_ratio) > 1e-9:
        return a.fulfillment_ratio > b.fulfillment_ratio
    if abs(a.total_cost - b.total_cost) > 1e-6:
        return a.total_cost < b.total_cost
    return a.total_distance < b.total_distance


# ============================================================================
# PICKUP & INSERTION
# ============================================================================

def plan_pickups_greedy(env, inventory_left, req, start_wh, adj_list, nodes,
                        cache, path_cache, allow_partial=False):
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
            return None if not allow_partial else sequence

        _, wh, take = best
        sequence.append((wh, take))
        current_node = wh_nodes[wh]
        for sku, qty in take.items():
            need[sku] -= qty

    if not allow_partial and any(q > 0 for q in need.values()):
        return None

    return sequence


def eval_insertion_cost(env, route, home_node, new_visits, pos, plan,
                        vehicle_id, adj_list, nodes, cache, path_cache):
    seq_old = [home_node] + [v.node_id for v in route.visits] + [home_node]
    seq_new = [home_node] + [v.node_id for v in route.visits[:pos]] + \
        [v.node_id for v in new_visits] + \
        [v.node_id for v in route.visits[pos:]] + [home_node]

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
        ok, delta_cost = eval_insertion_cost(env, route, home_node, visits, pos, plan,
                                             vehicle_id, adj_list, nodes, cache, path_cache)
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


def finalize_plan_costs(env, plan, total_orders, adj_list, nodes, cache, path_cache):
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
# PLAN CONSTRUCTION
# ============================================================================

def generate_order_sequences(env, warehouses, inventory, adj_list, nodes, cache, path_cache):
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

    sequences = []
    sequences.append(("scarcity", sorted(orders, key=scarcity_score)))
    sequences.append(("demand", sorted(orders, key=demand_score)))
    sequences.append(("proximity", sorted(orders, key=proximity_score)))

    for seed in range(3):
        rng = random.Random(500 + seed)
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
                if vid not in plan.routes:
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

    total_orders = len(order_sequence)
    finalize_plan_costs(env, plan, total_orders, adj_list, nodes, cache, path_cache)
    return plan, failed


def greedy_repair_unserved(env, plan, failed_orders, adj_list, nodes, cache, path_cache):
    """Attempts to serve outstanding orders using remaining inventory/vehicles."""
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
    ok, peak_w, peak_v = compute_load_profile(env, visits)
    if not ok:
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
                        ok, peak_w, peak_v = compute_load_profile(env, new_visits)
                        if ok:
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
    solution = {'routes': [], 'total_distance': 0.0}
    total_solution_distance = 0.0

    for vid, route in plan.routes.items():
        if not route.visits:
            continue

        wh = env.get_warehouse_by_id(route.home_wh)
        home_node = wh.location.id
        steps = [{'node_id': home_node, 'pickups': [], 'deliveries': [], 'unloads': []}]
        node_sequence = [home_node]
        current_node = home_node
        i = 0
        route_distance = 0.0

        while i < len(route.visits):
            destination = route.visits[i].node_id
            path = path_cache.get((current_node, destination))
            if not path:
                path = find_shortest_path(env, current_node, destination, adj_list)
            if not path:
                raise RuntimeError(f"Missing path from {current_node} to {destination}")

            for idx in range(len(path) - 1):
                edge_dist = env.get_distance(path[idx], path[idx + 1])
                if edge_dist is None:
                    raise RuntimeError(f"Invalid edge {path[idx]}->{path[idx + 1]} while exporting route")
                route_distance += edge_dist

            for node in path[1:-1]:
                steps.append({'node_id': node, 'pickups': [], 'deliveries': [], 'unloads': []})
                node_sequence.append(node)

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

            steps.append({'node_id': destination, 'pickups': pickups, 'deliveries': deliveries, 'unloads': []})
            node_sequence.append(destination)
            current_node = destination

        path_back = path_cache.get((current_node, home_node))
        if not path_back:
            path_back = find_shortest_path(env, current_node, home_node, adj_list)
        if not path_back:
            raise RuntimeError(f"Missing path from {current_node} to home {home_node}")

        for idx in range(len(path_back) - 1):
            edge_dist = env.get_distance(path_back[idx], path_back[idx + 1])
            if edge_dist is None:
                raise RuntimeError(f"Invalid edge {path_back[idx]}->{path_back[idx + 1]} on return to depot")
            route_distance += edge_dist

        for node in path_back[1:]:
            steps.append({'node_id': node, 'pickups': [], 'deliveries': [], 'unloads': []})
            node_sequence.append(node)

        solution['routes'].append({
            'vehicle_id': vid,
            'distance': route_distance,
            'steps': steps
        })
        total_solution_distance += route_distance

    solution['total_distance'] = total_solution_distance

    return solution


# ============================================================================
# MAIN SOLVER ENTRY
# ============================================================================

def solver(env: LogisticsEnvironment):
    random.seed(42)
    start_time = time.time()

    print("=" * 70)
    print("VIBECODERS ROBUST SOLVER v452")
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

    print("Building candidate plans...")
    for name, order_sequence in sequences:
        plan, fails = build_plan_with_sequence(env, warehouses, order_sequence,
                                               adj_list, nodes, cache, path_cache,
                                               inventory_template)
        print(f"  {name:<10s}: {plan.fulfillment_ratio:.1%} fulfillment, "
              f"cost=${plan.total_cost:.2f}, failures={len(fails)}")
        if best_plan is None or better(plan, best_plan):
            best_plan = plan
            best_failures = fails
        if best_plan.fulfillment_ratio >= 1.0:
            break

    assert best_plan is not None

    if best_failures:
        greedy_repair_unserved(env, best_plan, best_failures, adj_list, nodes, cache, path_cache)
        finalize_plan_costs(env, best_plan, total_orders, adj_list, nodes, cache, path_cache)
        print(f"Post-repair: {best_plan.fulfillment_ratio:.1%} fulfillment, "
              f"cost=${best_plan.total_cost:.2f}, remaining failures={len(best_failures)}")

    if best_plan.fulfillment_ratio >= 1.0:
        elapsed = time.time() - start_time
        time_remaining = TIME_LIMIT - elapsed
        if time_remaining > 60:
            print("Applying 2-opt improvements...")
            improve_plan_2opt(env, best_plan, adj_list, nodes, cache, path_cache,
                              min(180, time_remaining - 30))
            finalize_plan_costs(env, best_plan, total_orders, adj_list, nodes, cache, path_cache)
            print(f"After 2-opt: cost=${best_plan.total_cost:.2f}, "
                  f"distance={best_plan.total_distance:.2f}")
    else:
        print("Warning: unable to reach full fulfillment with current heuristics.")

    solution = convert_to_solution(env, best_plan, adj_list, path_cache)

    elapsed = time.time() - start_time
    print(f"Complete in {elapsed:.1f}s")
    print("=" * 70)

    return solution


my_solver = solver


if __name__ == '__main__':
    env = LogisticsEnvironment()
    sol = solver(env)
    print("\nValidating solution...")
    valid, msg, details = env.validate_solution_complete(sol)
    print(f"Validation: {valid} - {msg}")
    if valid:
        stats = env.get_solution_statistics(sol, details)
        print(f"Orders served: {stats.get('unique_orders_served', 0)}/{stats.get('total_orders', 0)}")
        print(f"Total cost: ${stats.get('total_cost', 0):,.2f}")
        print(f"Total distance: {stats.get('total_distance', 0):.2f} km")
